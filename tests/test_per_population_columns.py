"""A windowed request that names two or more populations.

Each single-population statistic gets one column for each population, named
``<statistic>_<population>``, and its value is the scalar function on that
population's rows of the window. Under 'exclude' a site counts for a
statistic when the populations of that statistic have no missing call
there, so the value does not depend on what else is in the request or on
the engine that serves it. ``n_variants`` is one column for the row: under
'exclude' it counts the sites complete in every named population.

The matrix has three groups of rows. p1 is complete. p2 has missing calls
at some sites. The last rows are in no population and have missing calls at
other sites, so "every named population" and "every row" give different
counts.
"""
import importlib
import warnings

import cupy as cp
import numpy as np
import pandas as pd
import pytest

from pg_gpu import HaplotypeMatrix, divergence, diversity, windowed_analysis

from .conftest import force_chunked_engine

# pg_gpu.windowed_analysis names the function, so the module needs its path.
wa = importlib.import_module("pg_gpu.windowed_analysis")
WindowedAnalyzer = wa.WindowedAnalyzer

N_VAR, SPACING, WINDOW = 120, 100, 3000
POPS = {"p1": list(range(8)), "p2": list(range(8, 16))}
P2_MISSING = np.arange(5, N_VAR, 9)        # sites where p2 has a missing call
OUTSIDE_MISSING = np.arange(2, N_VAR, 7)   # sites where an unnamed row has one
WINDOWS = [(lo, lo + WINDOW) for lo in range(0, N_VAR * SPACING, WINDOW)]


def _hap():
    rng = np.random.default_rng(3)
    hap = rng.integers(0, 2, (20, N_VAR)).astype(np.int8)
    hap[9, P2_MISSING] = -1
    hap[17, OUTSIDE_MISSING] = -1
    return hap


POSITIONS = np.arange(N_VAR) * SPACING + 1


def _hm(sample_sets=POPS, hap=None):
    return HaplotypeMatrix(_hap() if hap is None else hap, POSITIONS, 0,
                           N_VAR * SPACING - 1, sample_sets=dict(sample_sets))


def _scalar(fn, population, missing_data, **kw):
    """``fn`` on each window, on the rows of ``population``."""
    hm = _hm()
    return np.array([fn(hm.get_subset_from_range(lo, hi), population=population,
                        missing_data=missing_data, **kw) for lo, hi in WINDOWS])


# Requests with pi and a companion. The companion decides which engine
# serves pi for one population, or adds a two-population statistic to the
# request; pi must not notice either.
REQUESTS = {
    "scatter": ["pi", "theta_w"],
    "fused": ["pi", "mu_var"],
    "garud": ["pi", "garud_h1"],
    "with_two_population": ["pi", "fst"],
    "with_two_population_and_fused": ["pi", "fst", "zns"],
}
# The requests that reach the fused engine, which has a chunked form.
FUSED_REQUESTS = ("fused", "garud", "with_two_population_and_fused")
CASES = ([(name, False) for name in REQUESTS]
         + [(name, True) for name in FUSED_REQUESTS])


@pytest.mark.parametrize("missing_data", ["include", "exclude"])
@pytest.mark.parametrize("request_name,chunked", CASES,
                         ids=[n + ("-chunked" if c else "") for n, c in CASES])
def test_pi_of_each_population_is_the_scalar_value(request_name, chunked, missing_data, monkeypatch):
    if chunked:
        force_chunked_engine(monkeypatch, chunk=40)
    df = windowed_analysis(_hm(), WINDOW, statistics=REQUESTS[request_name],
                           populations=["p1", "p2"], missing_data=missing_data,
                           span_normalize=False)
    assert "pi" not in df.columns
    for pop in ("p1", "p2"):
        np.testing.assert_allclose(
            df[f"pi_{pop}"], _scalar(diversity.pi, pop, missing_data, span_normalize=False),
            rtol=1e-10, err_msg=pop)


@pytest.mark.parametrize("missing_data", ["include", "exclude"])
def test_every_single_population_column_gets_the_suffix(missing_data):
    stats = ["pi", "tajimas_d", "singletons", "zns", "garud_h1", "mean_nsl", "daf_hist", "fst", "dxy"]
    df = windowed_analysis(_hm(), WINDOW, statistics=stats, populations=["p1", "p2"],
                           missing_data=missing_data)
    columns = [c for c in df.columns if c not in wa.CANONICAL_WINDOW_PREFIX]
    assert {"fst", "dxy"} <= set(columns)
    single = [c for c in columns if c not in ("fst", "dxy")]
    assert all(c.endswith(("_p1", "_p2")) for c in single), single
    for name in ("pi", "tajimas_d", "singletons", "zns", "garud_h1", "mean_nsl",
                 "daf_bin_0", "n_complete_haplotypes"):
        assert {f"{name}_p1", f"{name}_p2"} <= set(columns), name


@pytest.mark.parametrize("missing_data", ["include", "exclude"])
def test_every_single_population_column_has_its_own_value(missing_data):
    # Each population's column holds the value of a request for that
    # population alone, and the two-population columns the value of a
    # request for the pair alone.
    single = ["pi", "tajimas_d", "singletons", "zns", "garud_h1", "mean_nsl", "daf_hist"]
    pair = ["fst", "dxy"]
    kw = dict(missing_data=missing_data, span_normalize=False)
    split = windowed_analysis(_hm(), WINDOW, statistics=single + pair,
                              populations=["p1", "p2"], **kw)
    for pop in ("p1", "p2"):
        own = windowed_analysis(_hm(), WINDOW, statistics=single, populations=[pop], **kw)
        for column in own.columns.drop(list(wa.CANONICAL_WINDOW_PREFIX)):
            np.testing.assert_allclose(split[f"{column}_{pop}"].to_numpy(float),
                                       own[column].to_numpy(float), rtol=1e-12,
                                       equal_nan=True, err_msg=f"{column}_{pop}")
    own_pair = windowed_analysis(_hm(), WINDOW, statistics=pair, populations=["p1", "p2"], **kw)
    for column in pair:
        np.testing.assert_allclose(split[column].to_numpy(float),
                                   own_pair[column].to_numpy(float), rtol=1e-12,
                                   equal_nan=True, err_msg=column)


@pytest.mark.parametrize("missing_data", ["include", "exclude"])
def test_split_columns_match_the_scalar_functions(missing_data):
    # The values of a split request, window by window, against the scalar
    # function on that population's rows (fst on the pair's). mean_nsl
    # averages the scores of one nSL scan over the population's whole
    # region, so its reference bins the scalar nsl of those rows.
    from pg_gpu import ld_statistics, selection
    from pg_gpu._utils import population_rows
    df = windowed_analysis(_hm(), WINDOW, statistics=["tajimas_d", "zns", "mean_nsl", "fst"],
                           populations=["p1", "p2"], missing_data=missing_data)
    hm = _hm()
    for pop in ("p1", "p2"):
        np.testing.assert_allclose(df[f"tajimas_d_{pop}"],
                                   _scalar(diversity.tajimas_d, pop, missing_data),
                                   rtol=1e-10, equal_nan=True, err_msg=f"tajimas_d_{pop}")
        rows = population_rows(hm, pop)
        zns = [ld_statistics.zns(rows.get_subset_from_range(lo, hi), missing_data=missing_data)
               for lo, hi in WINDOWS]
        np.testing.assert_allclose(df[f"zns_{pop}"], zns, rtol=1e-10, equal_nan=True,
                                   err_msg=f"zns_{pop}")
        scores = np.asarray(selection.nsl(rows, missing_data=missing_data), dtype=float)
        kept = (hm.exclude_missing_sites(populations=[pop]) if missing_data == "exclude"
                else hm).positions
        kept = cp.asnumpy(kept)
        nsl = []
        for lo, hi in WINDOWS:
            in_window = np.isin(kept, cp.asnumpy(hm.get_subset_from_range(lo, hi).positions))
            values = scores[in_window]
            nsl.append(values[np.isfinite(values)].mean() if np.isfinite(values).any() else np.nan)
        np.testing.assert_allclose(df[f"mean_nsl_{pop}"], nsl, rtol=1e-10, equal_nan=True,
                                   err_msg=f"mean_nsl_{pop}")
    fst = [divergence.fst(hm.get_subset_from_range(lo, hi), "p1", "p2", missing_data=missing_data)
           for lo, hi in WINDOWS]
    np.testing.assert_allclose(df["fst"], fst, rtol=1e-10, equal_nan=True, err_msg="fst")


@pytest.mark.parametrize("stats", [["n_variants"], ["pi"], ["pi", "fst", "zns"]],
                         ids=["alone", "scatter", "fused"])
def test_n_variants_counts_sites_complete_in_every_named_population(stats):
    in_window = [(POSITIONS >= lo) & (POSITIONS < hi) for lo, hi in WINDOWS]
    complete = np.ones(N_VAR, dtype=bool)
    complete[P2_MISSING] = False        # the unnamed rows' missing calls do not count
    exclude = windowed_analysis(_hm(), WINDOW, statistics=stats, populations=["p1", "p2"],
                                missing_data="exclude")
    np.testing.assert_array_equal(exclude["n_variants"], [(w & complete).sum() for w in in_window])
    include = windowed_analysis(_hm(), WINDOW, statistics=stats, populations=["p1", "p2"],
                                missing_data="include")
    np.testing.assert_array_equal(include["n_variants"], [w.sum() for w in in_window])


# The single-population statistics that the fused engine and the per-window
# fallback both compute.
SHARED = sorted((wa._FUSED_STATS - wa._TWO_POP_STATS) & wa._fallback_stats())
REGIONS = pd.DataFrame({"start": [0, 2500, 7000], "end": [2000, 6500, 12000]})


@pytest.mark.parametrize("missing_data", ["include", "exclude"])
@pytest.mark.parametrize("mask", [False, True], ids=["no-mask", "mask"])
@pytest.mark.parametrize("window_type", ["bp", "regions"])
def test_two_populations_match_the_per_window_fallback(window_type, mask, missing_data, tmp_path):
    # The per-window fallback computes every population from the scalar
    # functions, and counts n_variants over every named population. The
    # split request must give its columns, each from a fast engine.
    def matrix():
        hm = _hm()
        if mask:
            bed = tmp_path / "accessible.bed"
            bed.write_text("1\t0\t4300\n1\t5100\t12000\n")
            hm.set_accessible_mask(str(bed), chrom="1")
        return hm

    kw = dict(statistics=SHARED + ["fst"], populations=["p1", "p2"], missing_data=missing_data)
    kw |= (dict(window_type="regions", regions=REGIONS) if window_type == "regions"
           else dict(window_size=WINDOW))
    split = windowed_analysis(matrix(), **({"window_size": WINDOW} | kw))
    fallback = WindowedAnalyzer(progress_bar=False, **kw).compute(matrix())
    fallback = fallback.rename(columns={"fst_p1_p2": "fst"})
    assert len(split) == len(fallback)
    assert sorted(split.columns) == sorted(fallback.columns)
    for column in split.columns.drop("chrom"):
        np.testing.assert_allclose(split[column].to_numpy(float), fallback[column].to_numpy(float),
                                   rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=column)


def test_three_populations():
    sets = {**POPS, "p3": [16, 18, 19]}
    df = windowed_analysis(_hm(sets), WINDOW, statistics=["pi", "fst"],
                           populations=["p1", "p2", "p3"])
    assert {"pi_p1", "pi_p2", "pi_p3", "fst_p1_p2", "fst_p1_p3", "fst_p2_p3"} <= set(df.columns)


def test_population_given_as_rows():
    rows = [list(range(8)), list(range(8, 16))]
    df = windowed_analysis(_hm(), WINDOW, statistics=["pi"], populations=rows, span_normalize=False)
    named = windowed_analysis(_hm(), WINDOW, statistics=["pi"], populations=["p1", "p2"],
                              span_normalize=False)
    for row_list, name in zip(rows, ("p1", "p2")):
        np.testing.assert_allclose(df[f"pi_{row_list}"], named[f"pi_{name}"], rtol=1e-12)


def test_custom_statistic_stays_one_column():
    def n_rows(window):
        return window.matrix.num_haplotypes

    df = windowed_analysis(_hm(), WINDOW, statistics=["pi", n_rows], populations=["p1", "p2"])
    assert {"pi_p1", "pi_p2", "n_rows"} <= set(df.columns)
    assert (df["n_rows"] == 20).all()


def test_population_with_no_complete_site_gets_a_nan_column():
    hap = _hap()
    hap[9, :] = -1
    df = windowed_analysis(_hm(hap=hap), WINDOW, statistics=["pi"], populations=["p1", "p2"],
                           missing_data="exclude")
    assert len(df) == len(WINDOWS)
    assert np.isfinite(df["pi_p1"]).all()
    assert np.isnan(df["pi_p2"]).all()
    assert (df["n_variants"] == 0).all()


@pytest.mark.parametrize("missing_data", ["include", "exclude"])
@pytest.mark.parametrize("stats,window_type", [
    (["pi"], "bp"), (["pi", "garud_h1"], "bp"), (["pi", "mu_var"], "bp"),
    (["pi"], "snp"), (["pi", "garud_h1"], "snp"),
], ids=["scatter", "garud", "fused", "snp", "snp-garud"])
def test_one_named_population_gives_bare_columns(stats, window_type, missing_data):
    size = WINDOW if window_type == "bp" else 30
    df = windowed_analysis(_hm(), size, statistics=stats, populations=["p1"],
                           missing_data=missing_data, window_type=window_type)
    assert set(stats) <= set(df.columns)
    assert not [c for c in df.columns if c.endswith("_p1")]


def test_snp_windows_name_columns_as_bp_windows_do():
    df = windowed_analysis(_hm(), 30, statistics=["pi", "fst"], populations=["p1", "p2"],
                           window_type="snp")
    assert {"pi_p1", "pi_p2", "fst"} <= set(df.columns)


def test_duplicate_populations_raise():
    with pytest.raises(ValueError, match="distinct"):
        windowed_analysis(_hm(), WINDOW, statistics=["pi"], populations=["p1", "p1"])


def test_mix_without_one_engine_is_served_for_each_population():
    # zns (fused engine) and a callable (fallback) have no common engine, so
    # the request raises with one population. With two, zns runs in the
    # per-population requests and the callable in the request for the rest.
    def n_sites(window):
        return window.matrix.num_variants

    with pytest.raises(ValueError, match="No single windowed engine"):
        windowed_analysis(_hm(), WINDOW, statistics=["zns", n_sites], populations=["p1"])
    df = windowed_analysis(_hm(), WINDOW, statistics=["zns", n_sites], populations=["p1", "p2"])
    assert {"zns_p1", "zns_p2", "n_sites"} <= set(df.columns)
