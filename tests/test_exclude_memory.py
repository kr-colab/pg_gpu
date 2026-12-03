"""The windowed engines apply missing_data='exclude' without copying the matrix.

The chunked engine runs when the matrix does not fit on the GPU twice, so a
filtered copy of the complete sites could fail before the first chunk. The
fused engines keep an index of the kept sites instead and gather through it;
the scatter engines keep the complete sites' entries of their per-site arrays.
"""

import importlib
import warnings

import cupy as cp
import numpy as np
import pytest
from cupy.cuda import memory_hook

from pg_gpu import HaplotypeMatrix
from pg_gpu.windowed_analysis import (
    _TWO_POP_STATS, windowed_analysis, windowed_statistics_fused,
    windowed_statistics_fused_chunked)

from .conftest import snp_window_args
# pg_gpu.windowed_analysis names the function, so the module needs its path.
wa = importlib.import_module("pg_gpu.windowed_analysis")

POPS = {'a': list(range(0, 40)), 'b': list(range(40, 80))}


class _PeakBytes(memory_hook.MemoryHook):
    """Peak of the bytes the CuPy pool hands out while the hook is active."""
    name = 'peak-bytes'

    def __init__(self):
        self.current = self.peak = 0
        self._sizes = {}

    def malloc_postprocess(self, **kw):
        self._sizes[kw['mem_ptr']] = kw['mem_size']
        self.current += kw['mem_size']
        self.peak = max(self.peak, self.current)

    def free_postprocess(self, **kw):
        self.current -= self._sizes.pop(kw['mem_ptr'], 0)


def _data(n_var, seed=0, missing_sites=0.1):
    rng = np.random.default_rng(seed)
    hap = rng.integers(0, 2, (80, n_var)).astype(np.int8)
    cols = rng.choice(n_var, int(n_var * missing_sites), replace=False)
    hap[rng.integers(0, 80, cols.size), cols] = -1
    return hap, np.arange(n_var, dtype=np.int64) * 10 + 1


def _hm(hap, pos):
    return HaplotypeMatrix(cp.asarray(hap), cp.asarray(pos), 1,
                           int(pos[-1]) + 9, sample_sets=POPS)


@pytest.fixture(params=[5_000, 100_000], ids=["small-chunks", "large-chunks"])
def small_blocks(request, monkeypatch):
    """Chunks and row blocks smaller than the test matrix, as they are for a
    matrix that needs the chunked engine. The large chunks are a third of
    the matrix, so a copy of a few chunks shows in the peak too."""
    monkeypatch.setattr("pg_gpu._memutil.estimate_fused_chunk_size",
                        lambda n, memory_fraction=0.35: request.param)
    monkeypatch.setattr("pg_gpu.haplotype_matrix._ROW_BLOCK_BYTES", 2 ** 20)
    monkeypatch.setattr("pg_gpu._memutil.estimate_nsl_block_size",
                        lambda *args, **kwargs: request.param)
    return request.param


@pytest.mark.parametrize("stats, kw", [
    (('pi', 'theta_w', 'tajimas_d'), {}),
    (('pi', 'mu_sfs', 'daf_hist', 'het_expected'), {}),
    (('pi',), {'population': 'a'}),
    (('dxy', 'fst', 'da'), {'pop1': 'a', 'pop2': 'b'}),
    (('pi', 'mean_nsl'), {}),
], ids=["single", "per-site", "one-pop", "two-pop", "nsl"])
def test_chunked_exclude_peak_is_near_include(small_blocks, stats, kw):
    hap, pos = _data(300_000)
    bins = np.arange(1, 3_000_002, 100_000, dtype=float)

    def peak(missing_data):
        hm = _hm(hap, pos)
        cp.get_default_memory_pool().free_all_blocks()
        with _PeakBytes() as hook:
            windowed_statistics_fused_chunked(
                hm, bins, statistics=stats, missing_data=missing_data, **kw)
        return hook.peak

    extra = peak('exclude') - peak('include')
    # A filtered copy would add about 0.9 of the matrix; the keep index and
    # the kept positions add a few bytes per site. nSL reads views under
    # 'include' but gathers one block of kept sites at a time under
    # 'exclude', so it may add one block.
    block = small_blocks * hap.shape[0] if 'mean_nsl' in stats else 0
    assert extra < 0.25 * hap.nbytes + block


@pytest.mark.parametrize("engine", [windowed_statistics_fused,
                                    windowed_statistics_fused_chunked])
@pytest.mark.parametrize("window_type", ["bp", "snp"])
@pytest.mark.parametrize("stats, kw", [
    (('pi', 'theta_w', 'tajimas_d', 'max_daf', 'mu_sfs', 'daf_hist',
      'het_expected', 'garud_h1', 'mean_nsl', 'zns', 'snp_dist_mean'), {}),
    (('pi', 'theta_h', 'mu_sfs', 'het_expected'), {'population': 'b'}),
    (('pi', 'dxy', 'fst', 'fst_wc', 'da', 'mu_sfs'),
     {'population': 'a', 'pop1': 'a', 'pop2': 'b'}),
], ids=["all-rows", "one-pop", "two-pop"])
def test_exclude_with_allele_cap_matches_prefiltered_include(
        small_blocks, engine, window_type, stats, kw):
    # 'exclude' plus the allele cap, through the keep index, equals
    # 'include' on a matrix that holds only the kept sites. For snp windows
    # the variant-index ranges are anchored on the unfiltered sites, so the
    # reference remaps them onto its own kept sites (searchsorted) and takes
    # the same bp window bounds -- matching column for column.
    hap, pos = _data(4_000, seed=3)
    hap[5, 100] = 9             # over the kernels' allele capacity
    hap[70, 2_500] = 9
    bins = np.arange(1, 40_002, 4_000, dtype=float)
    if window_type == 'snp':
        win = snp_window_args(pos, window_size=1_000, step_size=1_000)
        var_starts_np, var_stops_np = win['var_starts'].get(), win['var_stops'].get()

    def run(matrix, statistics, missing_data, keep=None, **ref_kw):
        # bp passes edges; snp passes the variant-index ranges, remapped onto
        # the matrix's kept sites when it holds only those (the reference).
        if window_type == 'bp':
            return engine(matrix, bins, statistics=statistics,
                          missing_data=missing_data, **ref_kw)
        if keep is None:
            var_starts, var_stops = win['var_starts'], win['var_stops']
        else:
            keep_idx = np.flatnonzero(keep)
            var_starts = cp.asarray(np.searchsorted(keep_idx, var_starts_np))
            var_stops = cp.asarray(np.searchsorted(keep_idx, var_stops_np))
        return engine(matrix, statistics=statistics, missing_data=missing_data,
                      var_starts=var_starts, var_stops=var_stops,
                      _win_starts=win['_win_starts'], _win_stops=win['_win_stops'],
                      **ref_kw)

    with pytest.warns(Warning):
        got = run(_hm(hap, pos), stats, 'exclude', **kw)

    def prefiltered(statistics, rows, cap_rows, **ref_kw):
        keep = (~(hap[rows] < 0).any(axis=0)) & (hap[cap_rows].max(axis=0) < 8)
        assert 0 < keep.sum() < hap.shape[1]
        return run(_hm(hap[:, keep], pos[keep]), statistics, 'include',
                   keep=keep, **ref_kw)

    def check(ref, names):
        for name in names:
            np.testing.assert_allclose(np.asarray(got[name], dtype=float),
                                       np.asarray(ref[name], dtype=float),
                                       rtol=1e-12, equal_nan=True, err_msg=name)

    if 'pop1' not in kw:
        rows = POPS[kw['population']] if 'population' in kw else slice(None)
        ref = prefiltered(stats, rows, rows, **kw)
        check(ref, [name for name in ref if name != 'chrom'])
        return

    # A mixed request filters each group over its own rows: the
    # single-population statistics over 'a', the pair over 'a' and 'b' (its
    # cap over every row, which the pair kernels can read).
    single = tuple(s for s in stats if s not in _TWO_POP_STATS)
    pair = tuple(s for s in stats if s in _TWO_POP_STATS)
    single_ref = prefiltered(single, POPS['a'], POPS['a'], population='a')
    pair_ref = prefiltered(pair, POPS['a'] + POPS['b'], slice(None),
                           pop1='a', pop2='b')
    prefix = {'chrom', 'n_variants'}
    check(single_ref, [name for name in single_ref if name not in prefix])
    check(pair_ref, [name for name in pair_ref if name not in prefix])
    # n_variants counts the sites complete in every named population, ignoring
    # the allele cap.
    both_complete = ~(hap[POPS['a'] + POPS['b']] < 0).any(axis=0)
    if window_type == 'bp':
        expected = np.diff(np.searchsorted(pos[both_complete], bins, side='left'))
    else:
        expected = [int(both_complete[a:b].sum())
                    for a, b in zip(var_starts_np, var_stops_np)]
    np.testing.assert_array_equal(got['n_variants'], expected)



@pytest.mark.parametrize("engine", [windowed_statistics_fused,
                                    windowed_statistics_fused_chunked])
@pytest.mark.parametrize("kw", [{}, {'population': 'b'}], ids=["all-rows", "one-pop"])
def test_mean_nsl_in_small_blocks_matches_prefiltered_include(monkeypatch, engine, kw):
    # Under 'exclude' and the allele cap, mean_nsl scans the kept sites a
    # block at a time; the scores equal one scan of a matrix that holds only
    # the kept sites.
    monkeypatch.setattr("pg_gpu._memutil.estimate_nsl_block_size",
                        lambda *args, **kwargs: 37)
    hap, pos = _data(2_000, seed=5)
    hap[45, 300] = 9            # over the kernels' allele capacity
    bins = np.arange(1, 20_002, 2_000, dtype=float)
    with pytest.warns(Warning):
        got = engine(_hm(hap, pos), bins, statistics=('mean_nsl',),
                     missing_data='exclude', **kw)
    rows = POPS[kw['population']] if kw else slice(None)
    keep = (~(hap[rows] < 0).any(axis=0)) & (hap[rows].max(axis=0) < 8)
    assert 0 < keep.sum() < hap.shape[1]
    ref = engine(_hm(hap[:, keep], pos[keep]), bins, statistics=('mean_nsl',),
                 missing_data='include', **kw)
    np.testing.assert_allclose(got['mean_nsl'], ref['mean_nsl'],
                               rtol=1e-12, equal_nan=True)



@pytest.mark.parametrize("gathers", [False, True], ids=["views", "gathered"])
def test_nsl_block_fits_its_memory_budget(monkeypatch, gathers):
    # With few haplotypes the scan's per-site buffers outweigh the int8
    # block, so the block size must count them: over the full-length
    # outputs, the scan holds no more than its share of free memory.
    from functools import partial
    from pg_gpu import _memutil, selection
    free = 4_000_000
    monkeypatch.setattr(_memutil, "estimate_nsl_block_size",
                        partial(_memutil.estimate_nsl_block_size, free=free))
    n_hap, n_var, max_focal = 20, 200_000, 2
    rng = np.random.default_rng(7)
    hap = cp.asarray(rng.integers(0, max_focal + 1, (n_hap, n_var)).astype(np.int8))
    sites = cp.arange(n_var)
    if gathers:
        block = lambda lo, hi: hap[:, sites[lo:hi]].T  # noqa: E731
    else:
        block = lambda lo, hi: hap[:, lo:hi].T  # noqa: E731
    cp.get_default_memory_pool().free_all_blocks()
    with _PeakBytes() as hook:
        selection._nsl_scores(block, n_var, n_hap, max_focal, gathers)
    outputs = 8 * (1 + max_focal) * n_var
    assert hook.peak - outputs < 0.35 * free * 1.25


@pytest.mark.parametrize("engine", [windowed_statistics_fused,
                                    windowed_statistics_fused_chunked])
@pytest.mark.parametrize("missing_data", ["include", "exclude"])
def test_per_site_after_cap_in_small_blocks_matches_prefiltered(monkeypatch, engine, missing_data):
    # After an allele cap the per-site statistics run on blocks of the kept
    # sites; a multiallelic site in one block only must not shift the allele
    # columns of the others.
    monkeypatch.setattr(wa._FusedSites, "_per_site_block", lambda self: 37)
    hap, pos = _data(2_000, seed=8)
    hap[:3, 50] = 2             # a third allele, in the first block only
    hap[45, 300] = 9            # over the kernels' allele capacity
    bins = np.arange(1, 20_002, 2_000, dtype=float)
    stats = ('daf_hist', 'mu_sfs', 'het_expected')
    with pytest.warns(Warning):
        got = engine(_hm(hap, pos), bins, statistics=stats, missing_data=missing_data)
    keep = hap.max(axis=0) < 8
    if missing_data == 'exclude':
        keep &= ~(hap < 0).any(axis=0)
    ref = engine(_hm(hap[:, keep], pos[keep]), bins, statistics=stats,
                 missing_data='include')
    for name in ref:
        if name == 'chrom':
            continue
        np.testing.assert_allclose(np.asarray(got[name], dtype=float),
                                   np.asarray(ref[name], dtype=float),
                                   rtol=1e-12, equal_nan=True, err_msg=name)


def test_per_site_after_cap_holds_one_block(monkeypatch):
    # After an allele cap the per-site statistics gather one block of kept
    # sites at a time, not a filtered copy of the matrix.
    monkeypatch.setattr(wa._FusedSites, "_per_site_block", lambda self: 5_000)
    hap, pos = _data(300_000)
    bins = np.arange(1, 3_000_002, 100_000, dtype=float)
    stats = ('mu_sfs', 'daf_hist', 'het_expected')

    def peak(capped):
        h = hap.copy()
        if capped:
            h[5, 1_000] = 9
        hm = _hm(h, pos)
        cp.get_default_memory_pool().free_all_blocks()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with _PeakBytes() as hook:
                windowed_statistics_fused(hm, bins, statistics=stats, missing_data='include')
        return hook.peak

    extra = peak(True) - peak(False)
    # A filtered copy would add about the whole matrix; the keep index and
    # the kept positions add a few bytes per site, and one block its calls.
    assert extra < 0.25 * hap.nbytes + 5_000 * hap.shape[0]



@pytest.mark.parametrize("missing_data", ["include", "exclude"])
@pytest.mark.parametrize("stats", [('zns',), ('mu_ld',), ('dist_var',)],
                         ids=["zns", "mu_ld", "dist"])
def test_per_window_statistics_hold_one_window(stats, missing_data):
    # The per-window LD and distance statistics gather each window's kept
    # sites; nothing they hold scales with the whole matrix, so on a matrix
    # of 300 windows the peak stays a small part of it. ZnS's tiles cost a
    # fixed few tens of MB, so the matrix is wide enough to dwarf them.
    rng = np.random.default_rng(9)
    hap = rng.integers(0, 2, (400, 300_000)).astype(np.int8)
    hap[rng.random(hap.shape) < 1e-4] = -1
    pos = np.arange(300_000, dtype=np.int64) * 10 + 1
    bins = np.arange(1, 3_000_002, 10_000, dtype=float)
    hm = HaplotypeMatrix(cp.asarray(hap), cp.asarray(pos), 1, int(pos[-1]) + 9)
    cp.get_default_memory_pool().free_all_blocks()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with _PeakBytes() as hook:
            windowed_statistics_fused(hm, bins, statistics=stats, missing_data=missing_data)
    assert hook.peak < 0.5 * hap.nbytes


def test_site_has_missing_reads_population_rows_in_blocks(monkeypatch):
    monkeypatch.setattr("pg_gpu.haplotype_matrix._ROW_BLOCK_BYTES", 4096)
    hap, pos = _data(5_000, seed=5)
    hm = _hm(hap, pos)
    for pops, rows in ((['a'], POPS['a']), (['a', 'b'], POPS['a'] + POPS['b']),
                       ([[3, 50, 7]], [3, 50, 7])):
        np.testing.assert_array_equal(
            hm._site_has_missing(pops).get(), (hap[rows] < 0).any(axis=0))


SCATTER_CASES = [
    (['pi', 'theta_w', 'tajimas_d', 'theta_h', 'theta_l', 'max_daf',
      'singletons', 'zeng_e'], None),
    (['pi', 'theta_h', 'segregating_sites'], ['b']),
    (['dxy', 'fst', 'fst_hudson', 'fst_wc', 'da'], ['a', 'b']),
]
SCATTER_IDS = ["single", "one-pop", "two-pop"]


@pytest.mark.parametrize("stats, pops", SCATTER_CASES, ids=SCATTER_IDS)
def test_scatter_exclude_peak_is_near_include(stats, pops):
    hap, pos = _data(300_000)

    def peak(missing_data):
        hm = _hm(hap, pos)
        cp.get_default_memory_pool().free_all_blocks()
        with _PeakBytes() as hook:
            windowed_analysis(hm, 100_000, statistics=stats, populations=pops,
                              missing_data=missing_data)
        return hook.peak

    assert peak('exclude') - peak('include') < 0.25 * hap.nbytes


@pytest.mark.parametrize("stats, pops", SCATTER_CASES, ids=SCATTER_IDS)
def test_scatter_exclude_matches_prefiltered_include(stats, pops):
    hap, pos = _data(4_000, seed=3)
    # Allele 3 occurs only at sites where population b has a missing call
    # (which every case drops), so the unfiltered allele counts are wider
    # than the complete sites need.
    b_rows = np.array(POPS['b'])
    incomplete = np.flatnonzero((hap[b_rows] < 0).any(axis=0))[:20]
    called = (hap[b_rows][:, incomplete] >= 0).argmax(axis=0)
    hap[b_rows[called], incomplete] = 3
    got = windowed_analysis(_hm(hap, pos), 4_000, statistics=stats,
                            populations=pops, missing_data='exclude')

    rows = slice(None) if pops is None else sum((POPS[p] for p in pops), [])
    keep = ~(hap[rows] < 0).any(axis=0)
    assert hap[:, keep].max() < 3 <= hap.max()
    ref_hm = HaplotypeMatrix(cp.asarray(hap[:, keep]), cp.asarray(pos[keep]),
                             1, int(pos[-1]) + 9, sample_sets=POPS)
    ref = windowed_analysis(ref_hm, 4_000, statistics=stats, populations=pops,
                            missing_data='include')
    for name in stats + ['n_variants']:
        np.testing.assert_allclose(got[name].to_numpy(float),
                                   ref[name].to_numpy(float),
                                   rtol=1e-12, equal_nan=True, err_msg=name)


@pytest.mark.parametrize("stats, pops", [
    (['pi'], None), (['dxy'], ['a', 'b']),
    (['pi', 'mu_sfs'], None), (['dxy', 'mu_sfs'], ['a', 'b']),
], ids=["scatter-1pop", "scatter-2pop", "fused-1pop", "fused-2pop"])
def test_exclude_share_uses_the_grid_bounds(stats, pops):
    # No chromosome bounds, n_total_sites set, and both terminal sites
    # incomplete: the window grid is anchored on every site, so each
    # window's share of n_total_sites is taken over that same span on every
    # engine, not over the span of the complete sites.
    rng = np.random.default_rng(0)
    hap = rng.integers(0, 2, (80, 40)).astype(np.int8)
    hap[0, 0] = hap[0, 39] = hap[41, 0] = hap[41, 39] = -1
    pos = np.arange(40) * 100 + 1

    def run(**kw):
        hm = HaplotypeMatrix(hap.copy(), pos.copy(), n_total_sites=2000,
                             sample_sets=POPS)
        return windowed_analysis(hm, 2000, statistics=stats, populations=pops,
                                 missing_data='exclude', **kw)[stats[0]]

    shares = (run(span_normalize=False) / run()).to_numpy()
    lengths = np.array([2000, 3901 - 2000])
    np.testing.assert_allclose(shares, 2000 * lengths / 3901, rtol=1e-12)
