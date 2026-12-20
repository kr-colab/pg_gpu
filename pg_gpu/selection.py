"""
GPU-accelerated selection scan statistics.

This module provides efficient computation of haplotype-based selection scan
statistics including iHS, XP-EHH, nSL, XP-nSL, EHH decay, and Garud's H
statistics. All core computations are parallelized over haplotype pairs
using CuPy for GPU acceleration.
"""

import numpy as np
import cupy as cp
from typing import Union, Optional, Tuple
from .accessible import _as_accessible_mask
from .haplotype_matrix import HaplotypeMatrix
from ._utils import _eager_only, population_rows
from ._memutil import allele_counts
from ._haplotype_groups import complete_sites, frequencies
from ._haplotype_hash import garud_from_moments, garud_h_windows
from ._warnings import (_phase_dependent, _polarization_dependent, _warn_unphased,
                        _warn_unpolarized)


# ---------------------------------------------------------------------------
# Public API: Standardization utilities
# ---------------------------------------------------------------------------

def standardize(score):
    """Centre scores to zero mean and scale to unit variance.

    Parameters
    ----------
    score : array_like, float, shape (n_variants,)
        Raw scores (e.g., unstandardized IHS or nSL).

    Returns
    -------
    ndarray, float, shape (n_variants,)
        Standardized scores.
    """
    score = np.asarray(score, dtype='f8')
    return (score - np.nanmean(score)) / np.nanstd(score)


def standardize_by_allele_count(score, aac, bins=None, n_bins=None):
    """Standardize scores within allele frequency bins.

    Parameters
    ----------
    score : array_like, float, shape (n_variants,)
        Raw scores (e.g., unstandardized IHS or nSL).
    aac : array_like, int, shape (n_variants,)
        Alternate allele counts for each variant.
    bins : array_like, int, optional
        Allele count bin edges. Overrides n_bins.
    n_bins : int, optional
        Number of bins to create. Default: max(aac) // 2.

    Returns
    -------
    score_standardized : ndarray, float, shape (n_variants,)
        Standardized scores.
    bins : ndarray
        Bin edges used.
    """
    from scipy.stats import binned_statistic

    score = np.asarray(score, dtype='f8')
    aac = np.asarray(aac)

    nonan = ~np.isnan(score)
    score_nonan = score[nonan]
    aac_nonan = aac[nonan]

    if bins is None:
        if n_bins is None:
            n_bins = max(1, int(np.max(aac) // 2))
        bins = _make_similar_sized_bins(aac_nonan, n_bins)
    else:
        bins = np.asarray(bins)

    mean_score, _, _ = binned_statistic(aac_nonan, score_nonan,
                                        statistic=np.mean, bins=bins)
    std_score, _, _ = binned_statistic(aac_nonan, score_nonan,
                                       statistic=np.std, bins=bins)

    score_standardized = np.full_like(score, np.nan)
    for i in range(len(bins) - 1):
        x1 = bins[i]
        x2 = bins[i + 1]
        if i == 0:
            loc = aac < x2
        elif i == len(bins) - 2:
            loc = aac >= x1
        else:
            loc = (aac >= x1) & (aac < x2)
        m = mean_score[i]
        s = std_score[i]
        if s > 0:
            score_standardized[loc] = (score[loc] - m) / s

    return score_standardized, bins


# ---------------------------------------------------------------------------
# Public API: Garud's H statistics
# ---------------------------------------------------------------------------

@_eager_only
@_phase_dependent
def garud_h(matrix, population=None, missing_data='include'):
    """Compute Garud's H1, H12, H123, and H2/H1 statistics.

    Accepts either HaplotypeMatrix (uses haplotype frequencies) or
    GenotypeMatrix (uses diplotype frequencies) and dispatches
    automatically.

    Depends on haplotype phase on a HaplotypeMatrix (a GenotypeMatrix uses
    diplotype frequencies); see :doc:`phasing`.

    Parameters
    ----------
    matrix : HaplotypeMatrix or GenotypeMatrix
        Haplotype or diploid genotype data.
    population : str or list, optional
        Population name or list of sample indices. If None, uses all samples.
    missing_data : str
        'include' - estimate haplotype frequencies from haplotypes with
        missing calls by EM (see Notes).
        'exclude' - use only sites with no missing call.

    Returns
    -------
    h1 : float
        Sum of squared haplotype/diplotype frequencies.
    h12 : float
        H12 statistic (top two combined).
    h123 : float
        H123 statistic (top three combined).
    h2_h1 : float
        H2/H1 ratio indicating sweep softness.

    Notes
    -----
    With ``missing_data='include'``, the complete haplotypes (no missing
    call) set the distinct haplotypes. EM splits each incomplete haplotype
    across the complete haplotypes it matches at its called sites, which
    gives the maximum-likelihood frequencies when calls are missing
    completely at random. The result does not depend on row order. An
    incomplete haplotype that matches no complete haplotype counts as a
    distinct haplotype of its own. With no complete haplotype, all four
    values are NaN.

    A haplotype is complete over L sites with probability (1 - m)^L at a
    missing rate m, so data with many missing calls gives few complete
    haplotypes. For such data, use ``missing_data='exclude'``.
    """
    from .genotype_matrix import GenotypeMatrix

    if isinstance(matrix, GenotypeMatrix):
        return _garud_h_diploid(matrix, population, missing_data)

    _warn_unphased(matrix, context="garud_h",
                   alternative="use a GenotypeMatrix for the unphased "
                   "alternative (diplotype frequencies; garud_h dispatches automatically)")

    haplotype_matrix = matrix
    if population is not None:
        haplotype_matrix = population_rows(haplotype_matrix, population)

    if haplotype_matrix.device == 'CPU':
        haplotype_matrix.transfer_to_gpu()

    hap = haplotype_matrix.haplotypes
    if missing_data == 'exclude':
        hap = complete_sites(hap)

    return _garud_from_freqs(frequencies(hap).get())


@_eager_only
@_phase_dependent
def moving_garud_h(haplotype_matrix: HaplotypeMatrix,
                   size: int,
                   start: int = 0,
                   stop: Optional[int] = None,
                   step: Optional[int] = None,
                   population: Optional[Union[str, list]] = None,
                   missing_data: str = 'include'):
    """Compute Garud's H statistics in moving windows of variants.

    Depends on haplotype phase; see :doc:`phasing`.

    Parameters
    ----------
    haplotype_matrix : HaplotypeMatrix
        Haplotype data.
    size : int
        Window size (number of variants).
    start : int, optional
        Starting variant index.
    stop : int, optional
        Stopping variant index.
    step : int, optional
        Step between windows. Defaults to size (non-overlapping).
    population : str or list, optional
        Population name or list of sample indices.
    missing_data : str
        'include' - EM haplotype frequencies in windows with missing
        calls, as in ``garud_h``; NaN for a window with no complete
        haplotype.
        'exclude' - each window uses only its sites with no missing call.
        Windows are tiled over all variants, so a window keeps its
        position when some of its sites are dropped.
        Under 'include', a ``FewCompleteHaplotypesWarning`` reports when
        many windows have few haplotypes with no missing call, where H1
        and H12 come out too low.

    Returns
    -------
    h1 : ndarray, float
    h12 : ndarray, float
    h123 : ndarray, float
    h2_h1 : ndarray, float

    Raises
    ------
    ValueError
        If ``start`` is negative, ``stop`` exceeds the variant count, or
        ``size`` or ``step`` is below 1.
    """
    _warn_unphased(haplotype_matrix, context="moving_garud_h")

    if population is not None:
        matrix = population_rows(haplotype_matrix, population)
    else:
        matrix = haplotype_matrix

    if matrix.device == 'CPU':
        matrix.transfer_to_gpu()

    hap = matrix.haplotypes
    n_variants = hap.shape[1]

    if stop is None:
        stop = n_variants
    if step is None:
        step = size

    if start < 0 or stop > n_variants or size < 1 or step < 1:
        raise ValueError(
            f"moving_garud_h needs 0 <= start, stop <= n_variants "
            f"({n_variants}), size >= 1 and step >= 1; got start={start}, "
            f"stop={stop}, size={size}, step={step}")
    starts = np.arange(start, stop - size + 1, step, dtype=np.int64)
    *values, n_complete = garud_h_windows(hap, starts, starts + size,
                                          missing_data=missing_data)
    from ._warnings import _warn_few_complete_haplotypes
    _warn_few_complete_haplotypes(n_complete, hap.shape[0],
                                  context="moving_garud_h")
    return tuple(values[:4])


def _garud_from_freqs(f):
    """Compute H1/H12/H123/H2H1 from a descending-sorted frequency array.

    An empty array means the frequencies are undefined; all four are NaN.
    """
    f = np.asarray(f, dtype=np.float64)
    if f.size == 0:
        return (float('nan'),) * 4
    top = np.zeros(3)
    top[:min(3, f.size)] = f[:3]
    return tuple(float(x) for x in garud_from_moments(float(np.sum(f ** 2)), *top))


def _garud_h_diploid(genotype_matrix, population=None, missing_data='include'):
    """Garud's H from diplotype frequencies (internal)."""
    from .diversity import diplotype_frequency_spectrum
    freqs, _ = diplotype_frequency_spectrum(genotype_matrix, population,
                                            missing_data=missing_data)
    return _garud_from_freqs(freqs)


# backward compat alias
garud_h_diploid = _eager_only(_garud_h_diploid, name='garud_h_diploid')


# ---------------------------------------------------------------------------
# Public API: nSL / XP-nSL
# ---------------------------------------------------------------------------

@_polarization_dependent
@_eager_only
@_phase_dependent
def nsl(haplotype_matrix: HaplotypeMatrix,
        population: Optional[Union[str, list]] = None,
        missing_data: str = 'include'):
    """Compute the unstandardized nSL statistic for each variant.

    Compares the mean shared haplotype length around the ancestral (0) vs each
    derived allele at a site, one-vs-ancestral. On a biallelic site this is the
    classic nSL. On a multiallelic focal site each derived allele gets its own
    score.

    Depends on haplotype phase; see :doc:`phasing`.

    Parameters
    ----------
    haplotype_matrix : HaplotypeMatrix
        Haplotype data.
    population : str or list, optional
        Population name or list of sample indices.
    missing_data : str
        'include' - missing extends shared suffix length (default)
        'exclude' - filter to sites with no missing data before scan

    Returns
    -------
    score : ndarray, float
        Unstandardized nSL scores ``log(nSL_a / nSL_0)``. Shape
        ``(n_variants,)`` for biallelic data; ``(n_variants, K-1)`` when the
        matrix has ``K > 2`` alleles, where column ``j`` is the score for
        derived allele ``j+1`` (NaN where that allele or the ancestral allele
        is absent at a site). ``standardize_by_allele_count`` takes 1-D input,
        so standardize each derived-allele column separately, pairing column
        ``j`` with that allele's per-site derived count. A matrix with no
        alternate allele at all gives ``(n_variants,)``, all NaN. Under
        ``missing_data='exclude'``, one row per complete site, not
        ``n_variants``; get the matching positions from
        ``haplotype_matrix.exclude_missing_sites(populations=[population]
        if population else None).positions``. With no complete site,
        returns ``n_variants`` NaNs instead.

    Notes
    -----
    nSL scans the shared-haplotype length in both directions across the whole
    input, so scores depend on the full region. Subsetting the variants, or
    a StreamingHaplotypeMatrix, which scans each chunk on its own, truncates
    the scan and changes the scores; materialize the region eagerly for a
    chromosome-wide result. The eager windowed ``mean_nsl`` scans the whole
    region before it bins the scores.
    """
    _warn_unpolarized(haplotype_matrix, context="nsl")
    _warn_unphased(haplotype_matrix, context="nsl")

    if population is not None:
        matrix = population_rows(haplotype_matrix, population)
    else:
        matrix = haplotype_matrix

    if matrix.device == 'CPU':
        matrix.transfer_to_gpu()

    hap = matrix.haplotypes
    if missing_data == 'exclude':
        # The complete sites are gathered a block at a time, not copied.
        valid = cp.where(~matrix._site_has_missing())[0]
        if len(valid) == 0:
            return np.full(matrix.num_variants, np.nan)
        n_sites = len(valid)
        max_allele = int(hap.max(axis=0)[valid].max())
        block = lambda lo, hi: hap[:, valid[lo:hi]].T  # noqa: E731
    else:
        # pg_gpu's (n_haplotypes, n_variants) read as (n_variants,
        # n_haplotypes) views, with no copy.
        n_sites = matrix.num_variants
        max_allele = int(hap.max()) if n_sites else 0
        block = lambda lo, hi: hap[:, lo:hi].T  # noqa: E731

    # One log(nSL_a / nSL_0) column per derived allele a (one-vs-ancestral).
    # Biallelic data has a single derived allele and returns a 1-D array
    # identical to the classic nSL. One pair-walk scores every derived
    # allele at once -- the shared-suffix state never depends on the focal
    # choice, so separate per-allele passes would repeat the same
    # O(pairs x variants) traffic to change one comparison.
    scores = _nsl_scores(block, n_sites, matrix.num_haplotypes, max_allele,
                         gathers=missing_data == 'exclude')

    if max_allele <= 1:
        return scores[:, 0].get()
    return scores.get()


@_eager_only
@_phase_dependent
def xpnsl(haplotype_matrix: HaplotypeMatrix,
          pop1: Union[str, list],
          pop2: Union[str, list],
          missing_data: str = 'include'):
    """Compute the unstandardized cross-population nSL statistic.

    Depends on haplotype phase; see :doc:`phasing`.

    Parameters
    ----------
    haplotype_matrix : HaplotypeMatrix
        Haplotype data containing both populations.
    pop1 : str or list
        First population name or sample indices.
    pop2 : str or list
        Second population name or sample indices.
    missing_data : str
        'include' - missing extends shared suffix length (default)
        'exclude' - filter to sites with no missing data before scan

    Returns
    -------
    score : ndarray, float, shape (n_variants,)
        Unstandardized XP-nSL scores: log(nSL_pop1 / nSL_pop2). Under
        ``missing_data='exclude'``, one value per site complete in both
        populations, not ``n_variants``; get the matching positions from
        ``haplotype_matrix.exclude_missing_sites(populations=[pop1, pop2]).positions``.
        With no complete site, returns ``n_variants`` NaNs instead.
    """
    _warn_unphased(haplotype_matrix, context="xpnsl")

    if haplotype_matrix.device == 'CPU':
        haplotype_matrix.transfer_to_gpu()

    if missing_data == 'exclude':
        n_before = haplotype_matrix.num_variants
        haplotype_matrix = haplotype_matrix.exclude_missing_sites(
            populations=[pop1, pop2])
        if haplotype_matrix.num_variants == 0:
            return np.full(n_before, np.nan)

    m1 = population_rows(haplotype_matrix, pop1)
    m2 = population_rows(haplotype_matrix, pop2)

    if m1.device == 'CPU':
        m1.transfer_to_gpu()
    if m2.device == 'CPU':
        m2.transfer_to_gpu()

    h1 = m1.haplotypes.T  # (n_variants, n_haplotypes1)
    h2 = m2.haplotypes.T

    # forward
    nsl1_fwd = _nsl_scan_gpu(h1)
    nsl2_fwd = _nsl_scan_gpu(h2)

    # backward
    nsl1_rev = _nsl_scan_gpu(h1[::-1])[::-1]
    nsl2_rev = _nsl_scan_gpu(h2[::-1])[::-1]

    nsl1 = nsl1_fwd + nsl1_rev
    nsl2 = nsl2_fwd + nsl2_rev

    score = cp.log(nsl1 / nsl2)
    return score.get()


# ---------------------------------------------------------------------------
# Public API: IHS / XP-EHH
# ---------------------------------------------------------------------------

def _check_map_pos_length(matrix, map_pos, fn_name):
    """Raise if map_pos doesn't have one entry per variant in `matrix`."""
    if map_pos is not None and len(map_pos) != matrix.num_variants:
        raise ValueError(
            f"{fn_name}: map_pos has {len(map_pos)} entries, not one per "
            f"variant ({matrix.num_variants}).")


def _cut_to_complete_sites(matrix, populations, pos, map_pos, fn_name):
    """Subset matrix (and pos/map_pos) to sites complete in `populations`."""
    valid = cp.where(~matrix._site_has_missing(populations))[0]
    matrix = matrix.get_subset(valid)
    if pos is not None:
        pos = np.asarray(pos)[valid.get()]
    if map_pos is not None:
        map_pos = np.asarray(map_pos)[valid.get()]
    return matrix, pos, map_pos


@_polarization_dependent
@_eager_only
@_phase_dependent
def ihs(haplotype_matrix: HaplotypeMatrix,
        pos=None,
        map_pos=None,
        min_ehh: float = 0.05,
        min_maf: float = 0.05,
        include_edges: bool = False,
        gap_scale: int = 20000,
        max_gap: int = 200000,
        is_accessible=None,
        population: Optional[Union[str, list]] = None,
        missing_data: str = 'include'):
    """Compute the unstandardized integrated haplotype score (iHS).

    Compares the integrated EHH for the ancestral (0) vs each derived allele at
    a site, one-vs-ancestral. On a biallelic site this is the classic iHS. On a
    multiallelic focal site each derived allele gets its own score, and
    ``min_maf`` is applied per derived allele.

    Depends on haplotype phase; see :doc:`phasing`.

    Parameters
    ----------
    haplotype_matrix : HaplotypeMatrix
        Haplotype data.
    pos : array_like, optional
        Variant positions. If None, uses haplotype_matrix.positions.
    map_pos : array_like, optional
        Genetic map positions. If None, uses physical positions. Must have
        one entry per variant of the input, before any ``'exclude'`` cut;
        otherwise a ``ValueError`` is raised.
    min_ehh : float, optional
        Minimum EHH below which to truncate IHH computation.
    min_maf : float, optional
        Minimum minor allele frequency to compute score.
    include_edges : bool, optional
        If True, report scores even when EHH does not decay below min_ehh.
    gap_scale : int, optional
        Rescale gaps larger than this value.
    max_gap : int, optional
        Mark gaps larger than this as invalid.
    is_accessible : array_like of bool or AccessibleMask, optional
        Genome accessibility, as in scikit-allel: element 0 is position 1.
        Defaults to the matrix's accessible mask.
    population : str or list, optional
        Population name or sample indices.
    missing_data : str
        'include' - missing extends shared suffix length (default)
        'exclude' - filter to sites with no missing data before scan

    Returns
    -------
    score : ndarray, float
        Unstandardized iHS scores ``log(IHH_a / IHH_0)``. Shape
        ``(n_variants,)`` for biallelic data; ``(n_variants, K-1)`` when the
        matrix has ``K > 2`` alleles, where column ``j`` is the score for
        derived allele ``j+1`` (NaN where that allele or the ancestral allele
        is absent, or the allele is MAF-filtered). ``standardize_by_allele_count``
        takes 1-D input, so standardize each derived-allele column separately,
        pairing column ``j`` with that allele's per-site derived count. A
        matrix with no alternate allele at all gives ``(n_variants,)``,
        all NaN. Under ``missing_data='exclude'``, one row per complete
        site, not ``n_variants``; get the matching positions from
        ``haplotype_matrix.exclude_missing_sites(populations=[population]
        if population else None).positions``. With no complete site,
        returns ``n_variants`` NaNs instead.

    Notes
    -----
    iHS integrates EHH outward from each focal site across the whole input, so
    scores depend on the full region. Subsetting or chunking the variants (e.g.
    windowing, or a StreamingHaplotypeMatrix) truncates the scan and changes the
    scores; materialize the region eagerly for a chromosome-wide result.
    """
    _warn_unpolarized(haplotype_matrix, context="ihs")
    _warn_unphased(haplotype_matrix, context="ihs")

    if population is not None:
        matrix = population_rows(haplotype_matrix, population)
    else:
        matrix = haplotype_matrix

    if matrix.device == 'CPU':
        matrix.transfer_to_gpu()

    _check_map_pos_length(matrix, map_pos, "ihs")

    if missing_data == 'exclude':
        n_before = matrix.num_variants
        matrix, pos, map_pos = _cut_to_complete_sites(
            matrix, None, pos, map_pos, "ihs")
        if matrix.num_variants == 0:
            return np.full(n_before, np.nan)

    if pos is None:
        pos = matrix.positions
    if hasattr(pos, 'get'):
        pos = pos.get()
    pos = np.asarray(pos)

    hap = matrix.haplotypes.T  # (n_variants, n_haplotypes)
    n_haplotypes = hap.shape[1]

    # Fall back to matrix's accessible mask if not provided explicitly
    if is_accessible is None and haplotype_matrix.has_accessible_mask:
        is_accessible = haplotype_matrix.accessible_mask
    gaps = _compute_gaps(pos, map_pos, gap_scale, max_gap, is_accessible)
    gaps_gpu = cp.asarray(gaps)

    # Per-allele counts, computed once and reused (forward + reversed) for
    # every derived allele: column a of ac is the count of allele a, column 0
    # is the ancestral allele.
    max_allele = int(matrix.haplotypes.max()) if matrix.num_variants else 0
    if max_allele < 1:
        return np.full(matrix.num_variants, np.nan)
    ac, n_valid = allele_counts(matrix.haplotypes, n_alleles=max_allele + 1)

    # One log(IHH_a / IHH_0) column per derived allele a (one-vs-ancestral).
    # Biallelic data has a single derived allele and returns a 1-D array
    # identical to the classic iHS.
    # One pair-walk scores every derived allele at once -- the shared-suffix
    # state never depends on the focal choice, so separate per-allele passes
    # would repeat the same O(pairs x variants) traffic to change one
    # comparison.
    ihh0_fwd, ihha_fwd = _ihh01_scan_hist_gpu(
        hap, gaps_gpu, ac, min_ehh, include_edges)
    ihh0_rev, ihha_rev = _ihh01_scan_hist_gpu(
        hap[::-1], gaps_gpu[::-1], ac[::-1], min_ehh, include_edges)
    ihh0 = ihh0_fwd + ihh0_rev[::-1]
    ihha = ihha_fwd + ihha_rev[::-1, :]
    scores = cp.log(ihha / ihh0[:, None])

    # Per-allele MAF gate on the focal allele's own frequency among valid
    # haplotypes. Reduces to
    # min(n0, n1)/(n0 + n1) on biallelic sites and makes a common allele
    # with index >= 2 visible to the filter.
    nv = cp.maximum(n_valid.astype(cp.float64), 1.0)
    freq = ac[:, 1:].astype(cp.float64) / nv[:, None]
    maf = cp.minimum(freq, 1.0 - freq)
    maf_fail = (n_valid == 0)[:, None] | (maf < min_maf)
    scores[maf_fail] = cp.nan

    if max_allele == 1:
        return scores[:, 0].get()
    return scores.get()


@_eager_only
@_phase_dependent
def xpehh(haplotype_matrix: HaplotypeMatrix,
          pop1: Union[str, list],
          pop2: Union[str, list],
          pos=None,
          map_pos=None,
          min_ehh: float = 0.05,
          include_edges: bool = False,
          gap_scale: int = 20000,
          max_gap: int = 200000,
          is_accessible=None,
          missing_data: str = 'include'):
    """Compute the unstandardized cross-population EHH (XP-EHH) statistic.

    Depends on haplotype phase; see :doc:`phasing`.

    Parameters
    ----------
    haplotype_matrix : HaplotypeMatrix
        Haplotype data containing both populations.
    pop1 : str or list
        First population name or sample indices.
    pop2 : str or list
        Second population name or sample indices.
    pos : array_like, optional
        Variant positions. If None, uses haplotype_matrix.positions.
    map_pos : array_like, optional
        Genetic map positions. If None, uses physical positions. Must have
        one entry per variant of the input, before any ``'exclude'`` cut;
        otherwise a ``ValueError`` is raised.
    min_ehh : float, optional
        Minimum EHH threshold.
    include_edges : bool, optional
        Report scores even when EHH does not decay below min_ehh.
    gap_scale : int, optional
        Rescale gaps larger than this value.
    max_gap : int, optional
        Mark gaps larger than this as invalid.
    is_accessible : array_like of bool or AccessibleMask, optional
        Genome accessibility, as in scikit-allel: element 0 is position 1.
        Defaults to the matrix's accessible mask.
    missing_data : str
        'include' - missing extends shared suffix length (default)
        'exclude' - filter to sites with no missing data before scan

    Returns
    -------
    score : ndarray, float, shape (n_variants,)
        Unstandardized XP-EHH scores: log(IHH_pop1 / IHH_pop2). Under
        ``missing_data='exclude'``, one value per site complete in both
        populations, not ``n_variants``; get the matching positions from
        ``haplotype_matrix.exclude_missing_sites(populations=[pop1, pop2]).positions``.
        With no complete site, returns ``n_variants`` NaNs instead.
    """
    _warn_unphased(haplotype_matrix, context="xpehh")

    _check_map_pos_length(haplotype_matrix, map_pos, "xpehh")

    if missing_data == 'exclude':
        if haplotype_matrix.device == 'CPU':
            haplotype_matrix.transfer_to_gpu()
        n_before = haplotype_matrix.num_variants
        haplotype_matrix, pos, map_pos = _cut_to_complete_sites(
            haplotype_matrix, [pop1, pop2], pos, map_pos, "xpehh")
        if haplotype_matrix.num_variants == 0:
            return np.full(n_before, np.nan)
    m1 = population_rows(haplotype_matrix, pop1)
    m2 = population_rows(haplotype_matrix, pop2)

    if m1.device == 'CPU':
        m1.transfer_to_gpu()
    if m2.device == 'CPU':
        m2.transfer_to_gpu()

    if pos is None:
        pos = haplotype_matrix.positions
    if hasattr(pos, 'get'):
        pos = pos.get()
    pos = np.asarray(pos)

    h1 = m1.haplotypes.T
    h2 = m2.haplotypes.T

    # Fall back to matrix's accessible mask if not provided explicitly
    if is_accessible is None and haplotype_matrix.has_accessible_mask:
        is_accessible = haplotype_matrix.accessible_mask
    gaps = _compute_gaps(pos, map_pos, gap_scale, max_gap, is_accessible)
    gaps_gpu = cp.asarray(gaps)

    # forward
    ihh1_fwd = _ihh_scan_gpu(h1, gaps_gpu, min_ehh, include_edges)
    ihh2_fwd = _ihh_scan_gpu(h2, gaps_gpu, min_ehh, include_edges)

    # backward
    ihh1_rev = _ihh_scan_gpu(h1[::-1], gaps_gpu[::-1], min_ehh,
                              include_edges)[::-1]
    ihh2_rev = _ihh_scan_gpu(h2[::-1], gaps_gpu[::-1], min_ehh,
                              include_edges)[::-1]

    ihh1 = ihh1_fwd + ihh1_rev
    ihh2 = ihh2_fwd + ihh2_rev

    score = np.log(ihh1 / ihh2)
    return score


# ---------------------------------------------------------------------------
# Public API: EHH decay
# ---------------------------------------------------------------------------

@_eager_only
@_phase_dependent
def ehh_decay(haplotype_matrix: HaplotypeMatrix,
              truncate: bool = False,
              population: Optional[Union[str, list]] = None,
              missing_data: str = 'include'):
    """Compute EHH decay from the first variant.

    Depends on haplotype phase; see :doc:`phasing`.

    Parameters
    ----------
    haplotype_matrix : HaplotypeMatrix
        Haplotype data.
    truncate : bool, optional
        If True, exclude trailing zeros from the result.
    population : str or list, optional
        Population name or sample indices.
    missing_data : str
        'include' - missing sites skipped in prefix comparison (default)
        'exclude' - filter to sites with no missing data

    Returns
    -------
    ehh : ndarray, float, shape (n_variants,)
        EHH values at each variant position from the first. Under
        ``missing_data='exclude'``, one value per complete site, not
        ``n_variants``; get the matching positions from
        ``haplotype_matrix.exclude_missing_sites(populations=[population]
        if population else None).positions``. With no complete site,
        returns an empty array instead.
    """
    _warn_unphased(haplotype_matrix, context="ehh_decay")

    if population is not None:
        matrix = population_rows(haplotype_matrix, population)
    else:
        matrix = haplotype_matrix

    if matrix.device == 'CPU':
        matrix.transfer_to_gpu()

    if missing_data == 'exclude':
        valid = cp.where(~matrix._site_has_missing())[0]
        if len(valid) < matrix.num_variants:
            matrix = matrix.get_subset(valid)

    hap = matrix.haplotypes  # (n_haplotypes, n_variants)
    n_hap = hap.shape[0]
    n_variants = hap.shape[1]
    n_pairs = (n_hap * (n_hap - 1)) // 2

    # compute pairwise shared prefix lengths on GPU
    spl = _pairwise_shared_prefix_lengths_gpu(hap)

    # Bound the bincount range to the largest observed shared-prefix length.
    # Past max_spl, EHH is trivially zero; allocating + scanning + transferring
    # the (n_variants - max_spl) zero tail dominated runtime on whole-genome
    # scans (issue #94). max_spl reduction is a few microseconds.
    max_spl = int(spl.max())
    minlength = 1 if truncate else max_spl + 1
    b = cp.bincount(spl, minlength=minlength)
    c = cp.cumsum(b[::-1])[:-1]
    ehh_short = (c / n_pairs)[::-1].get()
    if truncate:
        return ehh_short
    out = np.zeros(n_variants, dtype=ehh_short.dtype)
    out[:ehh_short.shape[0]] = ehh_short
    return out


# ---------------------------------------------------------------------------
# CUDA RawKernels for SSL-based scans
# ---------------------------------------------------------------------------

_nsl01_kernel = cp.RawKernel(r'''
extern "C" __global__
void nsl01_scan_kernel(const signed char* h, int n_variants, int n_haplotypes,
                       long long stride_var, long long stride_hap,
                       const int* pair_j, const int* pair_k, int n_pairs,
                       int max_focal,
                       double* ssl_sum_00, double* ssl_sum_a,
                       int* count_00, int* count_a, int* ssl_state) {
    // Each thread handles one haplotype pair across all variants, scoring
    // EVERY derived allele in the single walk: the shared-suffix length
    // depends only on equality and missingness, never on which allele is
    // focal, so one pass produces what one pass per allele used to.
    // ssl_sum_a / count_a are (max_focal, n_variants), allele-major.
    // Warp-level reduction reduces atomic contention by 32x.
    int pid = blockDim.x * blockIdx.x + threadIdx.x;
    if (pid >= n_pairs) return;

    int j = pair_j[pid];
    int k = pair_k[pid];
    // The shared-suffix length is the scan's only state, so a scan split
    // into consecutive blocks is exact when each block starts from it.
    int ssl = ssl_state[pid];
    unsigned mask = 0xFFFFFFFF;
    int lane = threadIdx.x & 31;

    for (int i = 0; i < n_variants; i++) {
        signed char a1 = h[i * stride_var + j * stride_hap];
        signed char a2 = h[i * stride_var + k * stride_hap];

        double sv00 = 0.0;
        int c00 = 0;
        int g = 0;   // this pair's derived class at this site, 0 = none

        // One-vs-ancestral split: a homozygous ancestral pair scores class
        // 0, a homozygous derived pair scores its own allele's class. Each
        // pair lands in exactly one class per site.
        if (a1 < 0 || a2 < 0) {
            ssl += 1;
        } else if (a1 == a2) {
            ssl += 1;
            if (a1 == 0) { sv00 = (double)ssl; c00 = 1; }
            else if (a1 <= max_focal) { g = a1; }
        } else {
            ssl = 0;
        }

        for (int off = 16; off > 0; off >>= 1) {
            sv00 += __shfl_down_sync(mask, sv00, off);
            c00  += __shfl_down_sync(mask, c00, off);
        }
        if (lane == 0) {
            if (sv00 != 0.0) atomicAdd(&ssl_sum_00[i], sv00);
            if (c00 != 0)    atomicAdd(&count_00[i], c00);
        }

        for (int a = 1; a <= max_focal; a++) {
            double sva = (g == a) ? (double)ssl : 0.0;
            int ca = (g == a) ? 1 : 0;
            for (int off = 16; off > 0; off >>= 1) {
                sva += __shfl_down_sync(mask, sva, off);
                ca  += __shfl_down_sync(mask, ca, off);
            }
            if (lane == 0 && ca != 0) {
                long long slot = (long long)(a - 1) * n_variants + i;
                atomicAdd(&ssl_sum_a[slot], sva);
                atomicAdd(&count_a[slot], ca);
            }
        }
    }
    ssl_state[pid] = ssl;
}
''', 'nsl01_scan_kernel')


_nsl_kernel = cp.RawKernel(r'''
extern "C" __global__
void nsl_scan_kernel(const signed char* h, int n_variants, int n_haplotypes,
                     long long stride_var, long long stride_hap,
                     const int* pair_j, const int* pair_k, int n_pairs,
                     double* ssl_sum) {
    int pid = blockDim.x * blockIdx.x + threadIdx.x;
    if (pid >= n_pairs) return;

    int j = pair_j[pid];
    int k = pair_k[pid];
    int ssl = 0;
    unsigned mask = 0xFFFFFFFF;
    int lane = threadIdx.x & 31;

    for (int i = 0; i < n_variants; i++) {
        signed char a1 = h[i * stride_var + j * stride_hap];
        signed char a2 = h[i * stride_var + k * stride_hap];

        if ((a1 != a2) && (a1 >= 0) && (a2 >= 0)) {
            ssl = 0;
        } else {
            ssl += 1;
        }

        double val = (double)ssl;
        for (int off = 16; off > 0; off >>= 1)
            val += __shfl_down_sync(mask, val, off);
        if (lane == 0)
            atomicAdd(&ssl_sum[i], val);
    }
}
''', 'nsl_scan_kernel')


_pair_index_cache = {}


def _get_pair_indices(n_haplotypes):
    """Pre-compute pair indices as contiguous int32 arrays (cached)."""
    if n_haplotypes in _pair_index_cache:
        return _pair_index_cache[n_haplotypes]
    idx_j, idx_k = cp.triu_indices(n_haplotypes, k=1)
    result = idx_j.astype(cp.int32).copy(), idx_k.astype(cp.int32).copy()
    _pair_index_cache[n_haplotypes] = result
    return result


# ---------------------------------------------------------------------------
# Private helpers: SSL-based scans for nSL
# ---------------------------------------------------------------------------

def _nsl01_scan_gpu(h, max_focal, ssl_state):
    """Forward scan computing mean SSL for the ancestral (0) class and for
    every derived-allele class, in one walk over the pairs.

    Uses a stride-aware CUDA kernel with one thread per haplotype pair.
    Reads transposed/reversed views directly without copying.

    Parameters
    ----------
    h : cupy.ndarray, shape (n_variants, n_haplotypes)
        Can be a non-contiguous view (e.g., from .T or [::-1]).
    max_focal : int
        Highest derived allele index to score. On biallelic data this is 1
        and column 0 reproduces the classic nSL.
    ssl_state : cupy.ndarray of int32, shape (n_pairs,)
        Each pair's shared-suffix length before the first variant of ``h``;
        updated in place to its length after the last.

    Returns
    -------
    nsl0 : cupy.ndarray, float64, shape (n_variants,)
    nsl_a : cupy.ndarray, float64, shape (n_variants, max_focal)
        Column ``a - 1`` is the mean SSL of the allele-``a`` homozygous
        class; NaN where the class has no pair.
    """
    n_variants, n_haplotypes = h.shape
    n_pairs = (n_haplotypes * (n_haplotypes - 1)) // 2

    pair_j, pair_k = _get_pair_indices(n_haplotypes)

    ssl_sum_00 = cp.zeros(n_variants, dtype=cp.float64)
    ssl_sum_a = cp.zeros((max_focal, n_variants), dtype=cp.float64)
    count_00 = cp.zeros(n_variants, dtype=cp.int32)
    count_a = cp.zeros((max_focal, n_variants), dtype=cp.int32)

    # Ensure int8 dtype; keep as view (no contiguous copy needed)
    h_view = h if h.dtype == cp.int8 else h.astype(cp.int8, copy=False)
    s0, s1 = h_view.strides  # bytes per element (int8 = 1 byte)

    block = 256
    grid = (n_pairs + block - 1) // block

    _nsl01_kernel((grid,), (block,),
                  (h_view, np.int32(n_variants), np.int32(n_haplotypes),
                   np.int64(s0), np.int64(s1),
                   pair_j, pair_k, np.int32(n_pairs), np.int32(max_focal),
                   ssl_sum_00, ssl_sum_a, count_00, count_a, ssl_state))

    # In place, so a block holds no more than its sums and counts.
    nsl0 = cp.divide(ssl_sum_00, count_00, out=ssl_sum_00)
    cp.copyto(nsl0, cp.nan, where=count_00 == 0)
    nsl_a = cp.divide(ssl_sum_a, count_a, out=ssl_sum_a)
    cp.copyto(nsl_a, cp.nan, where=count_a == 0)

    return nsl0, nsl_a.T



def _nsl_scores(block, n_variants, n_haplotypes, max_focal, gathers, chunk=None):
    """Unstandardized nSL scores, ``log(nSL_a / nSL_0)``, of every site.

    ``block(lo, hi)`` gives sites ``[lo, hi)`` as an int8 array of shape
    ``(hi - lo, n_haplotypes)``: a gathered copy when ``gathers``, else a
    view. The forward scan reads the blocks in order and the reverse scan in
    reverse order, each carrying the per-pair state across blocks, so the
    scores equal one scan of the whole region. Blocks are sized to free GPU
    memory (``_memutil.estimate_nsl_block_size``) unless ``chunk`` is given,
    and one is held at a time. The last forward block is the first reverse
    one, so it is read once.

    Returns
    -------
    cupy.ndarray, float64, shape (n_variants, max(max_focal, 1))
        All NaN when ``max_focal`` is below 1 (no derived allele).
    """
    if max_focal < 1:
        return cp.full((n_variants, 1), cp.nan)
    nsl0 = cp.zeros(n_variants, dtype=cp.float64)
    nsla = cp.zeros((n_variants, max_focal), dtype=cp.float64)
    if chunk is None:
        from ._memutil import estimate_nsl_block_size
        chunk = estimate_nsl_block_size(n_haplotypes, max_focal, gathers)
    chunk = max(1, int(chunk))
    bounds = [(lo, min(lo + chunk, n_variants))
              for lo in range(0, n_variants, chunk)]
    n_pairs = n_haplotypes * (n_haplotypes - 1) // 2
    turn = None
    for order, step in ((bounds, 1), (bounds[::-1], -1)):
        state = cp.zeros(n_pairs, dtype=cp.int32)
        for lo, hi in order:
            h = turn if turn is not None else block(lo, hi)
            turn = None
            s0, sa = _nsl01_scan_gpu(h[::step], max_focal, state)
            nsl0[lo:hi] += s0[::step]
            nsla[lo:hi] += sa[::step]
            if step == 1 and hi == n_variants:
                turn = h
            del h, s0, sa
    # In place: the scores are the one full-length array left.
    cp.divide(nsla, nsl0[:, None], out=nsla)
    return cp.log(nsla, out=nsla)

def _nsl_scan_gpu(h):
    """Forward scan computing mean SSL across all pairs (for cross-pop stats).

    Parameters
    ----------
    h : cupy.ndarray, shape (n_variants, n_haplotypes)

    Returns
    -------
    vnsl : cupy.ndarray, float64, shape (n_variants,)
    """
    n_variants, n_haplotypes = h.shape
    n_pairs = (n_haplotypes * (n_haplotypes - 1)) // 2

    pair_j, pair_k = _get_pair_indices(n_haplotypes)

    ssl_sum = cp.zeros(n_variants, dtype=cp.float64)

    h_view = h if h.dtype == cp.int8 else h.astype(cp.int8, copy=False)
    s0, s1 = h_view.strides

    block = 256
    grid = (n_pairs + block - 1) // block

    _nsl_kernel((grid,), (block,),
                (h_view, np.int32(n_variants), np.int32(n_haplotypes),
                 np.int64(s0), np.int64(s1),
                 pair_j, pair_k, np.int32(n_pairs), ssl_sum))

    vnsl = ssl_sum / n_pairs

    return vnsl


# ---------------------------------------------------------------------------
# Private helpers: gap computation for IHS/XP-EHH
# ---------------------------------------------------------------------------

def _compute_gaps(pos, map_pos=None, gap_scale=20000, max_gap=200000,
                  is_accessible=None):
    """Compute gaps between variants for IHH integration.

    Parameters
    ----------
    pos : ndarray, int, shape (n_variants,)
        Physical positions.
    map_pos : ndarray, float, optional
        Genetic map positions. If None, uses physical positions.
    gap_scale : int
        Rescale gaps larger than this.
    max_gap : int
        Mark gaps larger than this as -1 (invalid).
    is_accessible : ndarray, bool, or AccessibleMask, optional
        Genome accessibility; see ``accessible._as_accessible_mask``.

    Returns
    -------
    gaps : ndarray, float64, shape (n_variants - 1,)
    """
    if hasattr(pos, 'get'):
        pos = pos.get()
    pos = np.asarray(pos)

    if map_pos is None:
        map_pos = pos
    if hasattr(map_pos, 'get'):
        map_pos = map_pos.get()
    map_pos = np.asarray(map_pos, dtype='f8')
    gaps = np.diff(map_pos)
    physical_gaps = np.diff(pos)

    if is_accessible is not None:
        is_accessible = _as_accessible_mask(is_accessible)
        # Accessible bases in [pos[i], pos[i+1]) for each gap.
        accessible_gaps = is_accessible.count_accessible_windows(pos[:-1], pos[1:])
        gaps = gaps * (accessible_gaps / physical_gaps)

    elif gap_scale is not None and gap_scale > 0:
        scaling = np.ones(gaps.shape, dtype='f8')
        loc_scale = physical_gaps > gap_scale
        scaling[loc_scale] = gap_scale / physical_gaps[loc_scale]
        gaps = gaps * scaling

    if max_gap is not None and max_gap > 0:
        gaps[physical_gaps > max_gap] = -1

    return gaps


# ---------------------------------------------------------------------------
# Histogram-based IHH (one thread per pair, chunked)
#
# Kernels:
#   _ihh01_ssl_pervar_kernel_v2 -- per-variant allele-class histograms (iHS)
#   _ihh_ssl_kernel             -- single histogram for all pairs (xpEHH)
# ---------------------------------------------------------------------------

_ihh01_ssl_pervar_kernel_v2 = cp.RawKernel(r'''
extern "C" __global__
void ihh01_ssl_pervar_kernel_v2(
    const signed char* h,     // haplotype matrix base pointer
    long long stride_var,     // byte stride between variant rows
    long long stride_hap,     // byte stride between haplotype columns
    int chunk_len,            // number of variants in this chunk
    int n_haplotypes,
    int n_pairs,
    int* hist00,              // (chunk_len, hist_size) for 0-0 pairs
    int* hist_a,              // (max_focal, hist_capacity, hist_size)
    int* ssl_state,           // (n_pairs,) persistent across chunks
    int hist_size,
    int chunk_start,          // offset into global variant index
    int max_focal,            // highest derived allele scored, all at once
    int hist_capacity         // allocated rows per allele block; the last
                              // chunk is shorter than the buffer it reuses
) {
    int pid = blockDim.x * blockIdx.x + threadIdx.x;
    if (pid >= n_pairs) return;

    // On-the-fly pair index computation from linear pid
    // Inverse of: pid = j * n - j*(j+1)/2 + (k - j - 1)
    int n = n_haplotypes;
    long long np_total = (long long)n * (n - 1) / 2;
    int j = n - 2 - (int)floor(sqrt((double)(2 * (np_total - 1 - pid)) + 0.25) - 0.5);
    int k = pid - (int)((long long)j * n - (long long)j * (j + 1) / 2) + j + 1;

    int ssl = ssl_state[pid];
    int lane = threadIdx.x & 31;

    for (int ci = 0; ci < chunk_len; ci++) {
        long long vi = chunk_start + ci;  // global variant index
        signed char h1 = h[vi * stride_var + j * stride_hap];
        signed char h2 = h[vi * stride_var + k * stride_hap];

        if ((h1 != h2) && (h1 >= 0) && (h2 >= 0)) {
            ssl = 0;
        } else {
            ssl += 1;
        }

        int bucket = ssl < hist_size ? ssl : hist_size - 1;
        int is_class00 = (h1 == 0 && h2 == 0) ? 1 : 0;
        // A homozygous derived pair belongs to its own allele's class; each
        // pair lands in exactly one class per site, so one walk scores every
        // derived allele at once.
        int g = (h1 == h2 && h1 > 0 && h1 <= max_focal) ? h1 : 0;

        // Warp-aggregated histogram deposits using __match_any_sync
        unsigned match_bucket = __match_any_sync(0xFFFFFFFF, bucket);
        unsigned c00_ballot = __ballot_sync(0xFFFFFFFF, is_class00);
        int c00_in_group = __popc(match_bucket & c00_ballot);
        int leader = (lane == (__ffs(match_bucket) - 1));

        if (leader && c00_in_group > 0)
            atomicAdd(&hist00[ci * hist_size + bucket], c00_in_group);

        for (int a = 1; a <= max_focal; a++) {
            unsigned ca_ballot = __ballot_sync(0xFFFFFFFF, g == a);
            int ca_in_group = __popc(match_bucket & ca_ballot);
            if (leader && ca_in_group > 0)
                atomicAdd(&hist_a[((long long)(a - 1) * hist_capacity + ci)
                                  * hist_size + bucket], ca_in_group);
        }
    }

    ssl_state[pid] = ssl;
}
''', 'ihh01_ssl_pervar_kernel_v2')


_ihh_ssl_kernel = cp.RawKernel(r'''
extern "C" __global__
void ihh_ssl_kernel(const signed char* h, int n_variants, int n_haplotypes,
                    const int* pair_j, const int* pair_k, int n_pairs,
                    int* hist, int* ssl_state, int hist_size) {
    int pid = blockDim.x * blockIdx.x + threadIdx.x;
    if (pid >= n_pairs) return;

    int j = pair_j[pid];
    int k = pair_k[pid];
    int ssl = ssl_state[pid];

    for (int i = 0; i < n_variants; i++) {
        signed char a1 = h[(long long)i * n_haplotypes + j];
        signed char a2 = h[(long long)i * n_haplotypes + k];

        if ((a1 != a2) && (a1 >= 0) && (a2 >= 0)) {
            ssl = 0;
        } else {
            ssl += 1;
        }
        int bucket = ssl < hist_size ? ssl : hist_size - 1;
        atomicAdd(&hist[i * hist_size + bucket], 1);
    }

    ssl_state[pid] = ssl;
}
''', 'ihh_ssl_kernel')


_ihh_integrate_kernel = cp.RawKernel(r'''
extern "C" __global__
void ihh_integrate_kernel(const int* hist,        // (chunk_len, hist_size)
                          const double* gaps,      // (total_n_variants - 1,)
                          const int* n_pairs_arr,  // (chunk_len,)
                          int chunk_len,
                          int chunk_start,         // offset into global variant index
                          int hist_size,
                          double min_ehh,
                          int include_edges,
                          double* out_ihh) {       // (chunk_len,)
    int ci = blockDim.x * blockIdx.x + threadIdx.x;
    if (ci >= chunk_len) return;

    int n_pairs = n_pairs_arr[ci];
    int variant_idx = chunk_start + ci;  // global variant index

    if (n_pairs == 0) {
        out_ihh[ci] = 0.0 / 0.0;  // NaN
        return;
    }

    double inv_n = 1.0 / (double)n_pairs;

    // pairs with ssl=0 are no longer homozygous at this site
    int n_ident = n_pairs - hist[ci * hist_size + 0];
    double ehh_prv = (double)n_ident * inv_n;

    if (ehh_prv <= min_ehh) {
        out_ihh[ci] = 0.0;
        return;
    }

    double ihh = 0.0;
    int max_steps = variant_idx < hist_size ? variant_idx : hist_size - 1;

    for (int i = 1; i <= max_steps; i++) {
        n_ident -= hist[ci * hist_size + i];
        double ehh_cur = (double)n_ident * inv_n;

        int gap_idx = variant_idx - i;
        double gap = gaps[gap_idx];

        if (gap < 0.0) {
            out_ihh[ci] = 0.0 / 0.0;  // NaN
            return;
        }

        ihh += gap * (ehh_cur + ehh_prv) * 0.5;

        if (ehh_cur <= min_ehh) {
            out_ihh[ci] = ihh;
            return;
        }
        ehh_prv = ehh_cur;
    }

    // If we exhausted the histogram but variant_idx > hist_size,
    // the remaining bins were clamped -- all those pairs have already
    // been subtracted via the last bin. Continue with ehh_prv stable
    // (no more pairs to subtract) until we either hit min_ehh via a
    // gap or run out of variants.
    for (int i = max_steps + 1; i <= variant_idx; i++) {
        // n_ident unchanged (no more histogram bins)
        double ehh_cur = (double)n_ident * inv_n;

        int gap_idx = variant_idx - i;
        double gap = gaps[gap_idx];

        if (gap < 0.0) {
            out_ihh[ci] = 0.0 / 0.0;  // NaN
            return;
        }

        ihh += gap * (ehh_cur + ehh_prv) * 0.5;

        if (ehh_cur <= min_ehh) {
            out_ihh[ci] = ihh;
            return;
        }
        ehh_prv = ehh_cur;
    }

    if (include_edges) {
        out_ihh[ci] = ihh;
    } else {
        out_ihh[ci] = 0.0 / 0.0;  // NaN
    }
}
''', 'ihh_integrate_kernel')


def _integrate_ihh_gpu(hist, gaps, n_pairs_arr, chunk_start, min_ehh,
                       include_edges):
    """Integrate SSL histograms into IHH values on GPU.

    Parameters
    ----------
    hist : cp.ndarray, int32, shape (chunk_len, hist_size)
    gaps : cp.ndarray, float64, shape (total_n_variants - 1,)
    n_pairs_arr : cp.ndarray, int32, shape (chunk_len,)
        Number of pairs per variant (allele-class-specific or total).
    chunk_start : int
        Global variant index offset for this chunk.
    min_ehh : float
    include_edges : bool

    Returns
    -------
    ihh : cp.ndarray, float64, shape (chunk_len,)
    """
    chunk_len, hist_size = hist.shape
    out_ihh = cp.empty(chunk_len, dtype=cp.float64)

    hist = cp.ascontiguousarray(hist)
    gaps = cp.ascontiguousarray(gaps)
    n_pairs_arr = cp.ascontiguousarray(n_pairs_arr)

    block = 256
    grid = (chunk_len + block - 1) // block

    _ihh_integrate_kernel((grid,), (block,),
                          (hist, gaps, n_pairs_arr,
                           np.int32(chunk_len), np.int32(chunk_start),
                           np.int32(hist_size), np.float64(min_ehh),
                           np.int32(int(include_edges)), out_ihh))

    return out_ihh


# ---------------------------------------------------------------------------
# Private helpers: SSL-based scans for IHS
# ---------------------------------------------------------------------------

def _ihh01_scan_hist_gpu(h, gaps, ac,
                         min_ehh=0.05, include_edges=False, max_ssl_cap=None):
    """Forward scan computing IHH for the ancestral (0) class and every
    derived-allele class, in one walk over the pairs.

    Uses warp-aggregated atomics, on-the-fly pair index computation, and
    stride-based access to eliminate pair arrays and contiguous copies.
    All intermediate results stay on GPU. The shared-suffix state never
    depends on the focal choice, so one walk replaces the per-allele
    passes that re-bought the same O(pairs x variants) traffic.

    Parameters
    ----------
    h : cupy.ndarray, shape (n_variants, n_haplotypes)
        Can be a non-contiguous view (e.g., from [::-1]).
    gaps : cupy.ndarray, float64, shape (n_variants - 1,)
    ac : cupy.ndarray, shape (n_variants, K)
        Per-site allele counts in the same variant order as ``h`` (reverse
        them for a reversed scan). Precomputed once via ``allele_counts``.
    min_ehh : float
    include_edges : bool
    max_ssl_cap : int or None

    Returns
    -------
    ihh0 : cp.ndarray, float64, shape (n_variants,)
    ihh_a : cp.ndarray, float64, shape (n_variants, K - 1)
        Column ``a - 1`` is the IHH of the allele-``a`` homozygous class.
    """
    n_variants, n_haplotypes = h.shape
    n_pairs = (n_haplotypes * (n_haplotypes - 1)) // 2
    max_focal = ac.shape[1] - 1

    if max_ssl_cap is None:
        max_ssl_cap = min(n_variants, 10_000)
    hist_size = min(max_ssl_cap + 1, n_variants + 1)

    # Ensure int8 dtype; keep as view (no contiguous copy needed)
    h_view = h if h.dtype == cp.int8 else h.astype(cp.int8, copy=False)
    s0, s1 = h_view.strides  # bytes per element (int8 = 1 byte)
    gaps_contig = cp.ascontiguousarray(gaps)

    # Chunk size: target ~2 GB of histograms total, however many classes.
    target_bytes = 2 * 1024**3
    bytes_per_variant = hist_size * 4 * (1 + max_focal)
    chunk_size = max(1, target_bytes // bytes_per_variant)
    chunk_size = min(chunk_size, n_variants)

    block_ssl = 256
    grid_ssl = (n_pairs + block_ssl - 1) // block_ssl

    ihh0_out = cp.empty(n_variants, dtype=cp.float64)
    ihha_out = cp.empty((n_variants, max_focal), dtype=cp.float64)
    ssl_state = cp.zeros(n_pairs, dtype=cp.int32)

    # Pre-allocate per-chunk buffers (reused across chunks; ~2 GB hists)
    hist00_buf = cp.empty((chunk_size, hist_size), dtype=cp.int32)
    hista_buf = cp.empty((max_focal, chunk_size, hist_size), dtype=cp.int32)

    for chunk_start in range(0, n_variants, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_variants)
        c_len = chunk_end - chunk_start

        hist00 = hist00_buf[:c_len]
        hist00.fill(0)
        hista_buf[:, :c_len].fill(0)

        _ihh01_ssl_pervar_kernel_v2((grid_ssl,), (block_ssl,),
            (h_view, np.int64(s0), np.int64(s1),
             np.int32(c_len), np.int32(n_haplotypes), np.int32(n_pairs),
             hist00, hista_buf, ssl_state, np.int32(hist_size),
             np.int32(chunk_start), np.int32(max_focal),
             np.int32(chunk_size)))

        n0_chunk = ac[chunk_start:chunk_end, 0]
        n00 = (n0_chunk * (n0_chunk - 1) // 2).astype(cp.int32)
        ihh0_out[chunk_start:chunk_end] = _integrate_ihh_gpu(
            hist00, gaps_contig, n00, chunk_start, min_ehh, include_edges)

        for a in range(1, max_focal + 1):
            na_chunk = ac[chunk_start:chunk_end, a]
            naa = (na_chunk * (na_chunk - 1) // 2).astype(cp.int32)
            ihha_out[chunk_start:chunk_end, a - 1] = _integrate_ihh_gpu(
                hista_buf[a - 1, :c_len], gaps_contig, naa,
                chunk_start, min_ehh, include_edges)

    return ihh0_out, ihha_out


def _ihh_scan_gpu(h, gaps, min_ehh=0.05, include_edges=False,
                  max_ssl_cap=None):
    """Forward scan computing IHH across all pairs (for cross-pop stats).

    Uses fused kernel for <= 256 haplotypes (fast), falls back to
    chunked histogram approach for larger populations.

    Parameters
    ----------
    h : cupy.ndarray, shape (n_variants, n_haplotypes)
    gaps : cupy.ndarray, float64, shape (n_variants - 1,)
    min_ehh : float
    include_edges : bool
    max_ssl_cap : int or None
        Maximum SSL tracked in histograms. If None, caps at 50K variants
        (shared haplotype segments rarely extend further in real data).

    Returns
    -------
    vihh : np.ndarray, float64, shape (n_variants,)
    """
    n_variants, n_haplotypes = h.shape
    n_pairs = (n_haplotypes * (n_haplotypes - 1)) // 2

    # Histogram-based approach for all haplotype counts
    if max_ssl_cap is None:
        max_ssl_cap = min(n_variants, 10_000)
    hist_size = min(max_ssl_cap + 1, n_variants + 1)

    pair_j, pair_k = _get_pair_indices(n_haplotypes)

    # Determine chunk size: target ~2 GB per chunk for histogram
    target_bytes = 2 * 1024**3
    bytes_per_variant = hist_size * 4  # one histogram, int32
    chunk_size = max(1, target_bytes // bytes_per_variant)
    chunk_size = min(chunk_size, n_variants)

    h_contig = cp.ascontiguousarray(h if h.dtype == cp.int8 else h.astype(cp.int8, copy=False))
    gaps_contig = cp.ascontiguousarray(gaps)

    block_ssl = 256
    grid_ssl = (n_pairs + block_ssl - 1) // block_ssl

    vihh = np.empty(n_variants, dtype=np.float64)
    ssl_state = cp.zeros(n_pairs, dtype=cp.int32)

    hist_buf = cp.empty((chunk_size, hist_size), dtype=cp.int32)
    n_pairs_arr_buf = cp.full(chunk_size, n_pairs, dtype=cp.int32)

    for chunk_start in range(0, n_variants, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_variants)
        c_len = chunk_end - chunk_start

        hist = hist_buf[:c_len]
        hist.fill(0)
        h_chunk = h_contig[chunk_start:chunk_end]

        _ihh_ssl_kernel((grid_ssl,), (block_ssl,),
                        (h_chunk, np.int32(c_len), np.int32(n_haplotypes),
                         pair_j, pair_k, np.int32(n_pairs), hist,
                         ssl_state, np.int32(hist_size)))

        ihh_chunk = _integrate_ihh_gpu(hist, gaps_contig, n_pairs_arr_buf[:c_len],
                                        chunk_start, min_ehh, include_edges)

        vihh[chunk_start:chunk_end] = ihh_chunk.get()

    return vihh


# ---------------------------------------------------------------------------
# Private helpers: pairwise shared prefix lengths (for EHH decay)
# ---------------------------------------------------------------------------

_spl_kernel = cp.RawKernel(r'''
extern "C" __global__
void shared_prefix_length_kernel(const signed char* hap,
                                  int n_haplotypes, int n_variants,
                                  const int* pair_j, const int* pair_k,
                                  int n_pairs, int* spl) {
    int pid = blockDim.x * blockIdx.x + threadIdx.x;
    if (pid >= n_pairs) return;

    int j = pair_j[pid];
    int k = pair_k[pid];

    for (int v = 0; v < n_variants; v++) {
        signed char a = hap[(long long)j * n_variants + v];
        signed char b = hap[(long long)k * n_variants + v];
        // skip missing (-1): no information, prefix continues
        if (a < 0 || b < 0) continue;
        if (a != b) {
            spl[pid] = v;
            return;
        }
    }
    spl[pid] = n_variants;
}
''', 'shared_prefix_length_kernel')


def _pairwise_shared_prefix_lengths_gpu(hap):
    """Compute shared prefix length for all haplotype pairs.

    Parameters
    ----------
    hap : cupy.ndarray, shape (n_haplotypes, n_variants)

    Returns
    -------
    spl : cupy.ndarray, int32, shape (n_pairs,)
    """
    n_hap, n_var = hap.shape
    n_pairs = (n_hap * (n_hap - 1)) // 2

    pair_j, pair_k = _get_pair_indices(n_hap)
    spl = cp.empty(n_pairs, dtype=cp.int32)

    hap_contig = cp.ascontiguousarray(hap if hap.dtype == cp.int8 else hap.astype(cp.int8, copy=False))

    block = 256
    grid = (n_pairs + block - 1) // block

    _spl_kernel((grid,), (block,),
                (hap_contig, np.int32(n_hap), np.int32(n_var),
                 pair_j, pair_k, np.int32(n_pairs), spl))

    return spl


# ---------------------------------------------------------------------------
# Private helpers: binning utility
# ---------------------------------------------------------------------------

def _make_similar_sized_bins(x, n):
    """Create bins with approximately equal numbers of values.

    Parameters
    ----------
    x : array_like
        Values to bin.
    n : int
        Target number of bins.

    Returns
    -------
    bins : ndarray
        Bin edges.
    """
    y = np.array(x).flatten()
    y.sort()

    bins = [y[0]]
    step = len(y) // n

    for i in range(step, len(y), step):
        v = y[i]
        if v > bins[-1]:
            bins.append(v)

    bins[-1] = y[-1]
    return np.array(bins)
