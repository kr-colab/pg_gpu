"""windowed_analysis under missing_data='exclude' for statistics the per-window
fallback does not compute: the diploS/HIC statistics, mean_nsl, theta_h,
singletons, fay_wu_h and max_daf.

'exclude' keeps the sites with no missing call in the rows the request
reads. Each windowed value must equal the scalar statistic on that window's
complete sites, the window grid must not move, and n_variants counts the
complete sites.
"""
import cupy as cp
import numpy as np
import pandas as pd
import pytest

from pg_gpu import HaplotypeMatrix, diversity, divergence, distance_stats, ld_statistics, selection
from pg_gpu.windowed_analysis import (
    windowed_analysis, windowed_statistics_fused, windowed_statistics_fused_chunked,
)

from .conftest import founder_haplotypes, simulate_hm, snp_window_args

N_HAP, N_VAR, SPACING, WIN = 60, 600, 10, 1500
POPS = {"p1": list(range(30)), "p2": list(range(30, 60))}
WINDOWS = [(lo, lo + WIN) for lo in range(0, N_VAR * SPACING, WIN)]


def _data(seed=0, rate=0.004):
    # Founder haplotypes give real LD; private flips keep sites segregating
    # at varied frequencies.
    rng = np.random.default_rng(seed)
    hap = founder_haplotypes(rng, N_HAP, N_VAR, 8)
    hap ^= (rng.random(hap.shape) < 0.02).astype(np.int8)
    hap[rng.random(hap.shape) < rate] = -1
    # One site missing only in p2: complete for p1 alone, not for both.
    hap[:, 7] = np.where(np.arange(N_HAP) < 30, hap[:, 7] % 2, -1)
    return hap


def _hm(hap, sample_sets=None):
    return HaplotypeMatrix(hap.copy(), np.arange(N_VAR, dtype=np.int64) * SPACING,
                           0, N_VAR * SPACING - 1, sample_sets=sample_sets)


def _gaps(sub):
    return np.diff(cp.asnumpy(sub.positions)).astype(np.float64)


def _mean_nsl(sub, nsl_by_pos):
    v = np.array([nsl_by_pos[p] for p in cp.asnumpy(sub.positions)])
    return v[np.isfinite(v)].mean()


# Scalar reference for each statistic on one window's complete sites.
SCALAR = {
    "zns": lambda sub, nsl: ld_statistics.zns(sub),
    "omega": lambda sub, nsl: ld_statistics.omega(sub),
    "mu_ld": lambda sub, nsl: ld_statistics.mu_ld(sub),
    "mu_sfs": lambda sub, nsl: diversity.mu_sfs(sub),
    "mu_var": lambda sub, nsl: sub.num_variants / WIN,
    "mean_nsl": _mean_nsl,
    **{s: (lambda sub, nsl, i=i: distance_stats.dist_moments(sub)[i])
       for i, s in enumerate(("dist_var", "dist_skew", "dist_kurt"))},
    **{s: (lambda sub, nsl, f=f: f(_gaps(sub)))
       for s, f in (("snp_dist_mean", np.mean), ("snp_dist_var", np.var),
                    ("snp_dist_min", np.min), ("snp_dist_max", np.max))},
}


@pytest.fixture(scope="module")
def case():
    hap = _data()
    complete = _hm(hap).exclude_missing_sites()
    nsl = np.asarray(selection.nsl(complete), dtype=np.float64).reshape(complete.num_variants, -1)[:, 0]
    return hap, complete, dict(zip(cp.asnumpy(complete.positions), nsl))


def _exclude(hap, stats, sample_sets=None, **kw):
    return windowed_analysis(_hm(hap, sample_sets), window_size=WIN, step_size=WIN,
                             statistics=stats, missing_data="exclude", **kw)


def _include(matrix, stats, **kw):
    return windowed_analysis(matrix, window_size=WIN, step_size=WIN, statistics=stats, **kw)


@pytest.mark.parametrize("stat", list(SCALAR))
def test_exclude_matches_scalar_on_complete_sites(case, stat):
    hap, complete, nsl_by_pos = case
    df = _exclude(hap, [stat])
    assert list(df["start"]) == [lo for lo, _ in WINDOWS]
    for k, (lo, hi) in enumerate(WINDOWS):
        sub = complete.get_subset_from_range(lo, hi)
        assert df["n_variants"].iloc[k] == sub.num_variants
        np.testing.assert_allclose(df[stat].iloc[k], SCALAR[stat](sub, nsl_by_pos),
                                   rtol=1e-9, atol=1e-12)


def test_mu_var_zero_for_accessible_window_with_no_variants():
    # SCALAR["mu_var"] (sub.num_variants / WIN) is 0.0 for a window with
    # accessible bases but no complete sites; windowed mu_var must agree
    # rather than carry over the initial NaN fill used for the snp_dist_*
    # columns, which do need at least one gap.
    rng = np.random.default_rng(0)
    hap = rng.integers(0, 2, (20, 10)).astype(np.int8)
    hm = HaplotypeMatrix(hap, np.arange(10, dtype=np.int64) * 100 + 1, 1, 3000)

    df = windowed_analysis(hm, window_size=1000, step_size=1000, statistics=["mu_var"])
    assert list(df["n_variants"]) == [10, 0, 0]
    np.testing.assert_array_equal(df["mu_var"], [0.01, 0.0, 0.0])

    raw = windowed_analysis(hm, window_size=1000, step_size=1000,
                            statistics=["mu_var"], span_normalize=False)
    np.testing.assert_array_equal(raw["mu_var"], [10.0, 0.0, 0.0])


def test_mixed_exclude_request_matches_single_requests(case):
    # A request mixing these statistics with pi gives each column the value
    # it has alone, and pi the value from the complete sites.
    hap, complete, _ = case
    stats = list(SCALAR)
    mixed = _exclude(hap, stats + ["pi"])
    for s in stats:
        np.testing.assert_allclose(mixed[s], _exclude(hap, [s])[s], rtol=1e-12)
    np.testing.assert_allclose(mixed["pi"], _include(complete, ["pi"])["pi"], rtol=1e-12)


def test_exclude_daf_hist_matches_scalar(case):
    hap, complete, _ = case
    df = _exclude(hap, ["daf_hist"])
    cols = sorted((c for c in df.columns if c.startswith("daf_bin_")),
                  key=lambda c: int(c.rsplit("_", 1)[1]))
    for k, (lo, hi) in enumerate(WINDOWS):
        sub = complete.get_subset_from_range(lo, hi)
        np.testing.assert_allclose(df[cols].iloc[k].to_numpy(dtype=np.float64),
                                   np.asarray(diversity.daf_histogram(sub)[0], dtype=np.float64),
                                   rtol=1e-12)


@pytest.mark.parametrize("stat", ["theta_h", "singletons", "fay_wu_h", "max_daf"])
def test_exclude_single_population_statistics_with_garud_and_with_two_populations(case, stat):
    # With a Garud statistic the request skips the scatter engine, and the
    # statistic keeps its value on the complete sites. With two populations
    # each one gets a column, on the sites complete in that population.
    hap, complete, _ = case
    with_garud = _exclude(hap, [stat, "garud_h1"])
    np.testing.assert_allclose(with_garud[stat], _include(complete, [stat])[stat], rtol=1e-12)

    two_pops = _exclude(hap, [stat], sample_sets=POPS, populations=["p1", "p2"])
    for pop in ("p1", "p2"):
        pop_complete = _hm(hap, POPS).exclude_missing_sites(populations=[pop])
        np.testing.assert_allclose(two_pops[f"{stat}_{pop}"],
                                   _include(pop_complete, [stat], populations=[pop])[stat],
                                   rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("engine", [windowed_statistics_fused, windowed_statistics_fused_chunked])
def test_direct_engines_apply_exclude(case, engine):
    # Each engine, called directly, drops incomplete sites under 'exclude'
    # and gives the same values as 'include' on the complete sites.
    hap, complete, _ = case
    stats = ("zns", "mu_sfs", "pi", "mean_nsl", "snp_dist_mean")
    edges = np.arange(0, N_VAR * SPACING + 1, WIN)
    got = engine(_hm(hap), bp_bins=edges, statistics=stats, missing_data="exclude")
    ref = engine(complete, bp_bins=edges, statistics=stats, missing_data="include")
    for s in stats + ("n_variants",):
        np.testing.assert_allclose(np.asarray(got[s], dtype=np.float64),
                                   np.asarray(ref[s], dtype=np.float64), equal_nan=True)


def test_chunked_and_unchunked_agree_with_two_populations(case):
    # The chunked engine hands zns to the unchunked one; that hand-off must
    # not filter again over a different set of rows. Rows 40-59 belong to
    # neither population, so a second filter over every row would drop the
    # sites missing only there.
    hap, _, _ = case
    pops = {"p1": list(range(20)), "p2": list(range(20, 40))}
    edges = np.arange(0, N_VAR * SPACING + 1, WIN)
    kw = dict(bp_bins=edges, statistics=("pi", "fst", "zns"), pop1="p1", pop2="p2",
              missing_data="exclude")
    chunked = windowed_statistics_fused_chunked(_hm(hap, pops), **kw)
    plain = windowed_statistics_fused(_hm(hap, pops), **kw)
    for s in ("pi", "fst", "zns", "n_variants"):
        np.testing.assert_allclose(np.asarray(chunked[s], dtype=np.float64),
                                   np.asarray(plain[s], dtype=np.float64),
                                   rtol=1e-12, equal_nan=True)


def test_exclude_judges_completeness_within_the_population(case):
    # Site 7 is complete for p1 but not for p1 and p2 together. A
    # single-population statistic on p1 keeps it, also in a request that
    # reads p2; a two-population statistic drops it.
    hap, _, _ = case
    hm = _hm(hap, POPS)
    p1_complete = hm.exclude_missing_sites(populations=["p1"])
    both_complete = hm.exclude_missing_sites(populations=["p1", "p2"])
    site7 = 7 * SPACING
    assert site7 in cp.asnumpy(p1_complete.positions)
    assert site7 not in cp.asnumpy(both_complete.positions)

    single = _exclude(hap, ["zns"], sample_sets=POPS, populations=["p1"])
    ref1 = _include(p1_complete, ["zns"], populations=["p1"])
    np.testing.assert_allclose(single["zns"], ref1["zns"], rtol=1e-12)
    np.testing.assert_array_equal(single["n_variants"], ref1["n_variants"])

    mixed = _exclude(hap, ["zns", "fst"], sample_sets=POPS, populations=["p1", "p2"])
    np.testing.assert_allclose(mixed["zns_p1"], ref1["zns"], rtol=1e-12)
    ref2 = _include(both_complete, ["fst"], populations=["p1", "p2"])
    np.testing.assert_allclose(mixed["fst"], ref2["fst"], rtol=1e-12, equal_nan=True)
    # One count for the row: the sites complete in every named population.
    np.testing.assert_array_equal(mixed["n_variants"], ref2["n_variants"])


@pytest.mark.parametrize("populations", [None, ["p1"]], ids=["all-rows", "p1"])
@pytest.mark.parametrize("stats", [["garud_h1"], ["garud_h1", "zns"], ["pi"], ["pi", "n_singletons"],
                                   ["pi", "n_variants"]],
                         ids=["garud-only", "fused", "scatter", "fallback", "fallback-statistic"])
def test_exclude_n_variants_counts_complete_sites_on_every_path(case, stats, populations):
    # Whichever engine serves the request, n_variants counts the sites with
    # no missing call in the rows the request reads.
    hap, _, _ = case
    complete = _hm(hap, POPS).exclude_missing_sites(populations=populations)
    df = _exclude(hap, stats, sample_sets=POPS, populations=populations)
    expected = [complete.get_subset_from_range(lo, hi).num_variants for lo, hi in WINDOWS]
    np.testing.assert_array_equal(df["n_variants"], expected)


@pytest.mark.parametrize("engine", [windowed_statistics_fused, windowed_statistics_fused_chunked])
def test_direct_engines_count_complete_sites_for_garud_only(case, engine):
    # A Garud-only request is not filtered before the engine, so the engine
    # itself must count the complete sites.
    hap, complete, _ = case
    edges = np.arange(0, N_VAR * SPACING + 1, WIN)
    got = engine(_hm(hap), bp_bins=edges, statistics=("garud_h1",), missing_data="exclude")
    ref = engine(complete, bp_bins=edges, statistics=("garud_h1",), missing_data="include")
    np.testing.assert_array_equal(got["n_variants"], ref["n_variants"])
    np.testing.assert_allclose(got["garud_h1"], ref["garud_h1"], rtol=1e-12)


@pytest.mark.parametrize("window_type", ["bp", "snp"])
@pytest.mark.parametrize("population", ["p1", None], ids=["p1", "all-rows"])
@pytest.mark.parametrize("engine", [windowed_statistics_fused, windowed_statistics_fused_chunked])
def test_direct_engines_give_each_group_its_own_sites(case, engine, population,
                                                      window_type, monkeypatch):
    # In one direct call, the single-population statistics judge completeness
    # over their own rows and the two-population ones over pop1 and pop2, so
    # neither changes when the other joins the request. Site 7 is complete
    # for p1 only. Small chunks make the chunked engine split the data. The
    # same holds whether the windows come from bp edges or snp variant-index
    # ranges (anchored on the unfiltered sites, remapped onto the kept ones).
    monkeypatch.setattr("pg_gpu._memutil.estimate_fused_chunk_size",
                        lambda n, memory_fraction=0.35: 100)
    hap, _, _ = case
    hm = _hm(hap, POPS)
    if window_type == "bp":
        win = dict(bp_bins=np.arange(0, N_VAR * SPACING + 1, WIN))
    else:
        win = snp_window_args(hm.positions, window_size=100, step_size=100)
    kw = dict(missing_data="exclude", **win)
    single = ("pi", "theta_w", "tajimas_d", "het_expected", "zns")
    pair = ("fst", "dxy", "da")
    mixed = engine(hm, statistics=single + pair, population=population,
                   pop1="p1", pop2="p2", **kw)
    alone = engine(hm, statistics=single, population=population, **kw)
    pair_only = engine(hm, statistics=pair, pop1="p1", pop2="p2", **kw)
    for s, ref in [(s, alone) for s in single] + [(s, pair_only) for s in pair]:
        np.testing.assert_allclose(np.asarray(mixed[s], dtype=np.float64),
                                   np.asarray(ref[s], dtype=np.float64),
                                   rtol=1e-12, equal_nan=True, err_msg=s)
    # One count for the row: the sites complete in every named population.
    if window_type == "bp":
        complete = hm.exclude_missing_sites(populations=["p1", "p2"])
        expected = [complete.get_subset_from_range(lo, hi).num_variants
                    for lo, hi in WINDOWS]
    else:
        complete_mask = ~(hap[POPS["p1"] + POPS["p2"]] < 0).any(axis=0)
        expected = [int(complete_mask[a:b].sum()) for a, b in
                    zip(win["var_starts"].get(), win["var_stops"].get())]
    np.testing.assert_array_equal(mixed["n_variants"], expected)


@pytest.mark.filterwarnings("ignore::pg_gpu._warnings.MultiallelicCapWarning")
@pytest.mark.parametrize("missing_data", ["include", "exclude"])
@pytest.mark.parametrize("engine", [windowed_statistics_fused, windowed_statistics_fused_chunked])
def test_direct_engines_judge_the_allele_cap_per_group(case, engine, missing_data):
    # A site over the fused allele cap in p2 only drops out of the
    # two-population statistics, not out of a single-population one on p1.
    hap, _, _ = case
    hap = hap.copy()
    hap[30, 100] = 9
    hm = _hm(hap, POPS)
    kw = dict(bp_bins=np.arange(0, N_VAR * SPACING + 1, WIN), missing_data=missing_data)
    mixed = engine(hm, statistics=("pi", "theta_w", "fst"), population="p1",
                   pop1="p1", pop2="p2", **kw)
    alone = engine(hm, statistics=("pi", "theta_w"), population="p1", **kw)
    pair_only = engine(hm, statistics=("fst",), pop1="p1", pop2="p2", **kw)
    for s, ref in (("pi", alone), ("theta_w", alone), ("fst", pair_only)):
        np.testing.assert_allclose(np.asarray(mixed[s], dtype=np.float64),
                                   np.asarray(ref[s], dtype=np.float64),
                                   rtol=1e-12, equal_nan=True, err_msg=s)


@pytest.mark.parametrize("missing_data", ["include", "exclude"])
@pytest.mark.parametrize("engine", [windowed_statistics_fused, windowed_statistics_fused_chunked])
def test_direct_engines_require_both_populations(engine, missing_data):
    hm = HaplotypeMatrix(np.zeros((40, 40), dtype=np.int8), np.arange(40, dtype=np.int64) * 10)
    with pytest.raises(ValueError, match="pop1 and pop2 required"):
        engine(hm, bp_bins=np.arange(0, 401, 200), statistics=("fst",), missing_data=missing_data)


def test_exclude_keeps_the_grid_when_an_end_site_is_incomplete():
    # The last site is incomplete. Without chromosome bounds the grid comes
    # from the variant hull, which must be taken before the filter.
    hap = _data(seed=3)
    hap[0, -1] = -1
    hm = HaplotypeMatrix(hap.copy(), np.arange(N_VAR, dtype=np.int64) * SPACING)
    inc = windowed_analysis(hm, window_size=WIN, step_size=WIN, statistics=["mu_sfs"])
    exc = windowed_analysis(hm, window_size=WIN, step_size=WIN, statistics=["mu_sfs"],
                            missing_data="exclude")
    np.testing.assert_array_equal(inc["start"], exc["start"])
    np.testing.assert_array_equal(inc["end"], exc["end"])


def test_max_daf_nan_when_exclude_empties_a_window_with_data():
    # Window 0 has two sites, each with a missing call -- 'exclude' drops
    # both, so nothing is left to measure: NaN, not 0.0. Window 1 has no
    # variant at all, a different case (nothing was ever there), and stays
    # 0.0. The scatter and fused engines both filter the whole matrix before
    # windowing, which loses the distinction unless each window's pre-filter
    # variant count is checked too.
    hap = np.array([[0, 1],
                    [1, -1],
                    [-1, 0],
                    [1, 1]], dtype=np.int8)
    pos = np.array([10, 20])
    hm = HaplotypeMatrix(hap, pos, 0, 199)

    scatter = windowed_analysis(hm, window_size=100, step_size=100,
                                statistics=['max_daf'], missing_data='exclude',
                                span_normalize=False)
    assert scatter['n_variants'].tolist() == [0, 0]
    assert np.isnan(scatter['max_daf'].iloc[0])
    assert scatter['max_daf'].iloc[1] == 0.0

    bp = np.array([0.0, 100.0, 200.0])
    fused = windowed_statistics_fused(hm, bp_bins=bp, statistics=('max_daf',),
                                      missing_data='exclude', per_base=False)
    np.testing.assert_array_equal(fused['n_variants'], [0, 0])
    assert np.isnan(fused['max_daf'][0])
    assert fused['max_daf'][1] == 0.0

    chunked = windowed_statistics_fused_chunked(
        hm, bp_bins=bp, statistics=('max_daf',), missing_data='exclude',
        per_base=False)
    np.testing.assert_array_equal(chunked['n_variants'], [0, 0])
    assert np.isnan(chunked['max_daf'][0])
    assert chunked['max_daf'][1] == 0.0

    # Pinned against the scalar function directly, not just a mutual check.
    window0 = HaplotypeMatrix(hap, pos, 0, 100)
    assert np.isnan(diversity.max_daf(window0, missing_data='exclude'))


def test_max_daf_nan_when_every_call_at_a_site_is_missing():
    # A site with no call at all observes no allele, same as a window with
    # no site -- but a site existed here, so 'exclude' leaves it undefined
    # (NaN), not 0.0.
    hap = np.array([[-1], [-1], [-1], [-1]], dtype=np.int8)
    hm = HaplotypeMatrix(hap, np.array([10]))
    assert np.isnan(diversity.max_daf(hm, missing_data='exclude'))
    assert diversity.max_daf(hm, missing_data='include') == 0.0


def test_rate_stats_nan_when_exclude_empties_a_window_with_data():
    # Same two-site, two-window matrix as the max_daf case above: window 0's
    # two sites are each missing a call, so 'exclude' drops both -- NaN, not
    # 0.0; window 1 never had a variant, and stays 0.0.
    hap = np.array([[0, 1],
                    [1, -1],
                    [-1, 0],
                    [1, 1]], dtype=np.int8)
    pos = np.array([10, 20])
    hm = HaplotypeMatrix(hap, pos, 0, 199)
    rate_stats = ['pi', 'theta_w', 'theta_h', 'theta_l']

    scatter = windowed_analysis(hm, window_size=100, step_size=100,
                                statistics=rate_stats, missing_data='exclude',
                                span_normalize=False)
    assert scatter['n_variants'].tolist() == [0, 0]
    for name in rate_stats:
        assert np.isnan(scatter[name].iloc[0]), name
        assert scatter[name].iloc[1] == 0.0, name

    bp = np.array([0.0, 100.0, 200.0])
    fused_stats = ['pi', 'theta_w', 'theta_h']  # theta_l has no fused path
    fused = windowed_statistics_fused(hm, bp_bins=bp, statistics=tuple(fused_stats),
                                      missing_data='exclude', per_base=False)
    np.testing.assert_array_equal(fused['n_variants'], [0, 0])
    for name in fused_stats:
        assert np.isnan(fused[name][0]), name
        assert fused[name][1] == 0.0, name

    chunked = windowed_statistics_fused_chunked(
        hm, bp_bins=bp, statistics=tuple(fused_stats), missing_data='exclude',
        per_base=False)
    np.testing.assert_array_equal(chunked['n_variants'], [0, 0])
    for name in fused_stats:
        assert np.isnan(chunked[name][0]), name
        assert chunked[name][1] == 0.0, name

    # Pinned against the scalar functions directly, not just a mutual check.
    window0 = HaplotypeMatrix(hap, pos, 0, 100)
    assert np.isnan(diversity.pi(window0, missing_data='exclude'))
    assert np.isnan(diversity.theta_w(window0, missing_data='exclude'))
    assert np.isnan(diversity.theta_h(window0, missing_data='exclude'))
    assert np.isnan(diversity.theta_l(window0, missing_data='exclude'))


def test_dxy_da_nan_when_exclude_empties_a_window_with_data():
    # Two populations of two haplotypes each; window 0's two sites each have
    # a missing call in one population, so 'exclude' drops both -- NaN, not
    # 0.0; window 1 never had a variant, and stays 0.0.
    hap = np.array([[0, 1],
                    [1, -1],
                    [-1, 0],
                    [1, 1]], dtype=np.int8)
    pos = np.array([10, 20])
    hm = HaplotypeMatrix(hap, pos, 0, 199)
    hm.sample_sets = {"p1": [0, 1], "p2": [2, 3]}

    scatter = windowed_analysis(hm, window_size=100, step_size=100,
                                statistics=['dxy', 'da'], populations=['p1', 'p2'],
                                missing_data='exclude', span_normalize=False)
    assert scatter['n_variants'].tolist() == [0, 0]
    for name in ('dxy', 'da'):
        assert np.isnan(scatter[name].iloc[0]), name
        assert scatter[name].iloc[1] == 0.0, name

    bp = np.array([0.0, 100.0, 200.0])
    fused = windowed_statistics_fused(hm, bp_bins=bp, statistics=('dxy', 'da'),
                                      pop1='p1', pop2='p2',
                                      missing_data='exclude', per_base=False)
    np.testing.assert_array_equal(fused['n_variants'], [0, 0])
    for name in ('dxy', 'da'):
        assert np.isnan(fused[name][0]), name
        assert fused[name][1] == 0.0, name

    chunked = windowed_statistics_fused_chunked(
        hm, bp_bins=bp, statistics=('dxy', 'da'), pop1='p1', pop2='p2',
        missing_data='exclude', per_base=False)
    np.testing.assert_array_equal(chunked['n_variants'], [0, 0])
    for name in ('dxy', 'da'):
        assert np.isnan(chunked[name][0]), name
        assert chunked[name][1] == 0.0, name

    # Pinned against the scalar functions directly, not just a mutual check.
    window0 = HaplotypeMatrix(hap, pos, 0, 100)
    window0.sample_sets = {"p1": [0, 1], "p2": [2, 3]}
    assert np.isnan(divergence.dxy(window0, "p1", "p2", missing_data='exclude'))
    assert np.isnan(divergence.da(window0, "p1", "p2", missing_data='exclude'))


def _unordered_overlapping_region_case():
    # Two sites (10, 20) missing in every sample; three complete sites
    # (30, 40, 50). Regions given out of order and overlapping:
    #   [25, 100) -- complete data, 3 variants
    #   [0, 30)   -- 2 variants (10, 20), both excluded -- emptied
    #   [100, 200) -- no variant at all
    #   [5, 25)   -- overlaps [0, 30), same 2 variants excluded -- emptied
    rng = np.random.default_rng(3)
    hap = rng.integers(0, 2, (8, 5)).astype(np.int8)
    hap[:, 0] = -1
    hap[:, 1] = -1
    pos = np.array([10, 20, 30, 40, 50])
    hm = HaplotypeMatrix(hap, pos, 0, 300)
    hm.sample_sets = {"p1": [0, 1, 2, 3], "p2": [4, 5, 6, 7]}
    regions = pd.DataFrame({'start': [25, 0, 100, 5], 'end': [100, 30, 200, 25]})
    return hm, regions


def test_rate_stats_nan_for_region_windows_emptied_by_exclude():
    # Overlapping, unordered window_type='regions' windows on the scatter
    # engine follow the same exclude-emptied rule as bp windows, for two
    # windows that lose all their data to 'exclude' (rows 1 and 3, which
    # overlap) at once.
    hm, regions = _unordered_overlapping_region_case()
    rate_stats = ['pi', 'theta_w', 'theta_h', 'theta_l']

    scatter = windowed_analysis(hm, window_type='regions', regions=regions,
                                statistics=rate_stats, missing_data='exclude',
                                span_normalize=False)
    assert scatter['n_variants'].tolist() == [3, 0, 0, 0]
    for name in rate_stats:
        assert np.isfinite(scatter[name].iloc[0]), name
        assert np.isnan(scatter[name].iloc[1]), name
        assert scatter[name].iloc[2] == 0.0, name
        assert np.isnan(scatter[name].iloc[3]), name

    ws = regions['start'].to_numpy(dtype=np.float64)
    we = regions['end'].to_numpy(dtype=np.float64)
    fused_stats = ['pi', 'theta_w', 'theta_h']  # theta_l has no fused path
    for engine in (windowed_statistics_fused, windowed_statistics_fused_chunked):
        out = engine(hm, statistics=tuple(fused_stats), _win_starts=ws, _win_stops=we,
                     missing_data='exclude', per_base=False)
        np.testing.assert_array_equal(out['n_variants'], [3, 0, 0, 0])
        for name in fused_stats:
            assert np.isfinite(out[name][0]), name
            assert np.isnan(out[name][1]), name
            assert out[name][2] == 0.0, name
            assert np.isnan(out[name][3]), name


def test_dxy_da_nan_for_region_windows_emptied_by_exclude():
    # Same overlapping, unordered regions as the rate-stats case, for the
    # two-population scatter and fused engines.
    hm, regions = _unordered_overlapping_region_case()

    scatter = windowed_analysis(hm, window_type='regions', regions=regions,
                                statistics=['dxy', 'da'], populations=['p1', 'p2'],
                                missing_data='exclude', span_normalize=False)
    assert scatter['n_variants'].tolist() == [3, 0, 0, 0]
    for name in ('dxy', 'da'):
        assert np.isfinite(scatter[name].iloc[0]), name
        assert np.isnan(scatter[name].iloc[1]), name
        assert scatter[name].iloc[2] == 0.0, name
        assert np.isnan(scatter[name].iloc[3]), name

    ws = regions['start'].to_numpy(dtype=np.float64)
    we = regions['end'].to_numpy(dtype=np.float64)
    for engine in (windowed_statistics_fused, windowed_statistics_fused_chunked):
        out = engine(hm, statistics=('dxy', 'da'), pop1='p1', pop2='p2',
                     _win_starts=ws, _win_stops=we,
                     missing_data='exclude', per_base=False)
        np.testing.assert_array_equal(out['n_variants'], [3, 0, 0, 0])
        for name in ('dxy', 'da'):
            assert np.isfinite(out[name][0]), name
            assert np.isnan(out[name][1]), name
            assert out[name][2] == 0.0, name
            assert np.isnan(out[name][3]), name


def test_streaming_exclude_matches_scalar(tmp_path):
    hm = simulate_hm(n_samples=20, seq_length=50_000, seed=42, mutation_model='binary')
    hap = cp.asnumpy(hm.haplotypes).astype(np.int8)
    pos = cp.asnumpy(hm.positions)
    rng = np.random.default_rng(71)
    hap[rng.random(hap.shape) < 0.002] = -1
    hm = HaplotypeMatrix(hap, pos, 0, 50_000)
    hm.samples = [f"s{i}" for i in range(hap.shape[0] // 2)]
    path = str(tmp_path / "missing.vcz")
    hm.to_zarr(path, format="vcz", contig_name="1")

    stream = windowed_analysis(
        HaplotypeMatrix.from_zarr(path, streaming="always", chunk_bp=10_000),
        window_size=5_000, step_size=5_000, statistics=["zns", "mu_sfs", "snp_dist_mean"],
        missing_data="exclude")
    complete = hm.exclude_missing_sites()
    assert complete.num_variants < hm.num_variants
    for k, (lo, hi) in enumerate(zip(stream["start"], stream["end"])):
        sub = complete.get_subset_from_range(lo, hi)
        assert stream["n_variants"].iloc[k] == sub.num_variants
        np.testing.assert_allclose(stream["zns"].iloc[k], ld_statistics.zns(sub), rtol=1e-9)
        np.testing.assert_allclose(stream["mu_sfs"].iloc[k], diversity.mu_sfs(sub), rtol=1e-12)
        np.testing.assert_allclose(stream["snp_dist_mean"].iloc[k], _gaps(sub).mean(), rtol=1e-12)
