"""
GPU-accelerated linkage disequilibrium statistics.

This module provides an API for computing LD statistics
on GPUs with automatic missing data handling.
"""

import numpy as np
import cupy as cp
from typing import Optional, Union, Tuple, List, Dict
from ._warnings import _phase_dependent, _warn_unphased
from ._utils import _eager_only, _reject_streaming


def dd(counts: cp.ndarray,
       populations: Optional[Union[Tuple[int, int], int]] = None,
       n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """
    Compute D² statistic for any population configuration.

    Parameters
    ----------
    counts : cp.ndarray
        Haplotype counts array:
        - Single population: shape (N, 4)
        - Two populations: shape (N, 8)
        - Multi-population: shape (N, 4*P)
    populations : tuple of int, optional
        Population indices. None for single population,
        (i, j) for between populations i and j
    n_valid : cp.ndarray or tuple, optional
        Valid sample counts: a tuple with one ``(N,)`` array (or None) per
        population, an ``(N, P)`` array with one column per population, or
        one ``(N,)`` array that holds for every population. A population
        with no size given (``None``) takes it from its counts.

    Returns
    -------
    cp.ndarray
        D² values for each locus
    """
    # With no populations given, the statistic is for the first population.
    pop1, pop2 = (0, 0) if populations is None else populations
    if pop1 == pop2:
        return _dd_single(counts[:, pop1 * 4:pop1 * 4 + 4], _pop_n_valid(n_valid, pop1))
    return _dd_between(counts, pop1, pop2, n_valid)


def dz(counts: cp.ndarray,
       populations: Optional[Tuple[int, int, int]] = None,
       n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """
    Compute Dz statistic for any population configuration.

    Parameters
    ----------
    counts : cp.ndarray
        Haplotype counts array
    populations : tuple of int, optional
        Three population indices (i, j, k) for Dz(i,j,k).
        None defaults to single population (0, 0, 0)
    n_valid : cp.ndarray or tuple, optional
        Valid sample counts: a tuple with one ``(N,)`` array (or None) per
        population, an ``(N, P)`` array with one column per population, or
        one ``(N,)`` array that holds for every population. A population
        with no size given (``None``) takes it from its counts.

    Returns
    -------
    cp.ndarray
        Dz values for each locus
    """
    return _dz_multi(counts, (0, 0, 0) if populations is None else populations, n_valid)


def pi2(counts: cp.ndarray,
        populations: Optional[Tuple[int, int, int, int]] = None,
        n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """
    Compute pi2 statistic for any population configuration.

    Parameters
    ----------
    counts : cp.ndarray
        Haplotype counts array
    populations : tuple of int, optional
        Four population indices (i, j, k, l) for pi2(i,j,k,l).
        None defaults to single population (0, 0, 0, 0)
    n_valid : cp.ndarray or tuple, optional
        Valid sample counts: a tuple with one ``(N,)`` array (or None) per
        population, an ``(N, P)`` array with one column per population, or
        one ``(N,)`` array that holds for every population. A population
        with no size given (``None``) takes it from its counts.

    Returns
    -------
    cp.ndarray
        pi2 values for each locus. The statistic is symmetrized over the two
        loci and the two populations within each locus, so equivalent index
        patterns (e.g. ``(i, j, k, l)`` and ``(k, l, i, j)``) return the same
        value.
    """
    return _pi2_multi(counts, (0, 0, 0, 0) if populations is None else populations, n_valid)


def dd_within(counts: cp.ndarray, n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """
    Compute D² within a single population.

    Convenience function equivalent to dd(counts, populations=None)
    """
    return dd(counts, None, n_valid)


def dd_between(counts: cp.ndarray,
               pop1_idx: int,
               pop2_idx: int,
               n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """
    Compute D² between two populations.

    Convenience function equivalent to dd(counts, populations=(pop1_idx, pop2_idx))
    """
    return _dd_between(counts, pop1_idx, pop2_idx, n_valid)


def _hap_count_inputs(counts, n_valid):
    """Unpack a (N,4) counts array into the 5 contiguous float64 arrays
    the haplotype r/r_squared/d_prime kernels expect. These statistics are
    for one population, so n_valid is read for the first."""
    c11 = cp.ascontiguousarray(counts[:, 0].astype(cp.float64))
    c10 = cp.ascontiguousarray(counts[:, 1].astype(cp.float64))
    c01 = cp.ascontiguousarray(counts[:, 2].astype(cp.float64))
    c00 = cp.ascontiguousarray(counts[:, 3].astype(cp.float64))
    n_valid = _pop_n_valid(n_valid, 0)
    if n_valid is None:
        n = c11 + c10 + c01 + c00
    else:
        n = cp.ascontiguousarray(n_valid.astype(cp.float64))
    return c11, c10, c01, c00, n


def r(counts: cp.ndarray,
      n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """
    Compute Pearson correlation coefficient r between variant pairs
    from haplotype counts.

    Parameters
    ----------
    counts : cp.ndarray, shape (N, 4)
        Haplotype counts [n11, n10, n01, n00] for each variant pair.
    n_valid : cp.ndarray or tuple, optional
        Valid sample counts: a tuple with one ``(N,)`` array (or None) per
        population, an ``(N, P)`` array with one column per population, or
        one ``(N,)`` array that holds for every population. A population
        with no size given (``None``) takes it from its counts. This
        statistic reads the first population only.

    Returns
    -------
    cp.ndarray, float64, shape (N,)
        Pearson r values. NaN where computation is undefined
        (monomorphic at either locus).
    """
    from .haplotype_kernels import _R_KERN, _launch
    c11, c10, c01, c00, n = _hap_count_inputs(counts, n_valid)
    N = c11.shape[0]
    out = cp.empty(N, dtype=cp.float64)
    _launch(_R_KERN, (c11, c10, c01, c00, n, out, N), N)
    return out


def r_squared(counts: cp.ndarray,
              n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """
    Compute r-squared (squared Pearson correlation) between variant pairs
    from haplotype counts.

    Parameters
    ----------
    counts : cp.ndarray, shape (N, 4)
        Haplotype counts [n11, n10, n01, n00] for each variant pair.
    n_valid : cp.ndarray or tuple, optional
        Valid sample counts: a tuple with one ``(N,)`` array (or None) per
        population, an ``(N, P)`` array with one column per population, or
        one ``(N,)`` array that holds for every population. A population
        with no size given (``None``) takes it from its counts. This
        statistic reads the first population only.

    Returns
    -------
    cp.ndarray, float64, shape (N,)
        r-squared values. NaN where computation is undefined.
    """
    from .haplotype_kernels import _R_SQUARED_KERN, _launch
    c11, c10, c01, c00, n = _hap_count_inputs(counts, n_valid)
    N = c11.shape[0]
    out = cp.empty(N, dtype=cp.float64)
    _launch(_R_SQUARED_KERN, (c11, c10, c01, c00, n, out, N), N)
    return out


def d_prime(counts: cp.ndarray,
            n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Compute Lewontin's D' (normalized linkage disequilibrium).

    D' = D / D_max, where D_max depends on the sign of D:
        If D >= 0: D_max = min(p_A * q_B, q_A * p_B)
        If D <  0: D_max = min(p_A * p_B, q_A * q_B)

    Parameters
    ----------
    counts : cp.ndarray, shape (N, 4)
        Haplotype counts [n11, n10, n01, n00] for each variant pair.
    n_valid : cp.ndarray or tuple, optional
        Valid sample counts: a tuple with one ``(N,)`` array (or None) per
        population, an ``(N, P)`` array with one column per population, or
        one ``(N,)`` array that holds for every population. A population
        with no size given (``None``) takes it from its counts. This
        statistic reads the first population only.

    Returns
    -------
    cp.ndarray, float64, shape (N,)
        D' values in [-1, 1]. NaN where computation is undefined
        (monomorphic at either locus or D_max is zero).
    """
    from .haplotype_kernels import _D_PRIME_KERN, _launch
    c11, c10, c01, c00, n = _hap_count_inputs(counts, n_valid)
    N = c11.shape[0]
    out = cp.empty(N, dtype=cp.float64)
    _launch(_D_PRIME_KERN, (c11, c10, c01, c00, n, out, N), N)
    return out


def _prepare_segregating(mat, missing_data='include'):
    """Filter to segregating sites and return cleaned 0/1 arrays.

    Returns (hap_clean, valid_mask, m) or (None, None, 0) if < 2 sites.
    Operates on the biallelic 0/1 indicator, so {0,2} / reference-absent {1,2}
    codings are handled; callers restrict to biallelic first.
    """
    if hasattr(mat, 'device') and mat.device == 'CPU':
        mat.transfer_to_gpu()

    if missing_data == 'exclude':
        missing_per_var = cp.sum(mat.haplotypes < 0, axis=0)
        valid = cp.where(missing_per_var == 0)[0]
        mat = mat.get_subset(valid)

    ind = mat._biallelic_indicator()
    dac = cp.sum(ind == 1, axis=0)
    n_valid_per_site = cp.sum(ind >= 0, axis=0)
    seg = (dac > 0) & (dac < n_valid_per_site)
    seg_idx = cp.where(seg)[0]
    if len(seg_idx) < ind.shape[1]:
        ind = ind[:, seg_idx]

    m = ind.shape[1]
    if m < 2:
        return None, None, 0

    valid_mask = (ind >= 0).astype(cp.float64)
    hap_clean = cp.where(ind >= 0, ind, 0).astype(cp.float64)
    return hap_clean, valid_mask, m


def _tile_counts(hi, vi, hj, vj):
    """Compute 4-way haplotype counts for all pairs in a tile.

    Returns c1, c2, c3, c4 as (B_i, B_j) matrices where:
        c1 = n_AB (derived at both)
        c2 = n_Ab (derived at i, ancestral at j)
        c3 = n_aB (ancestral at i, derived at j)
        c4 = n_ab (ancestral at both)
        n  = c1+c2+c3+c4 (valid at both sites)
    """
    c1 = hi.T @ hj           # derived at both
    s12 = hi.T @ vj           # derived at i, valid at j  (= c1 + c2)
    s13 = vi.T @ hj           # valid at i, derived at j  (= c1 + c3)
    n = vi.T @ vj             # valid at both
    c2 = s12 - c1
    c3 = s13 - c1
    c4 = n - c1 - c2 - c3
    return c1, c2, c3, c4, n


def _tile_r2_naive(hi, vi, hj, vj):
    """Compute naive r² for a tile (the classical frequency-based estimator).

    Returns r2 and a parallel validity mask: an undefined pair (denom <= 0)
    gets 0.0 in r2, not NaN, so a caller that must exclude it from a mean
    needs the mask, not isnan.
    """
    # Built on the same pairwise-complete counts as _tile_sigma_d2, so p_i/p_j
    # come from the gametes valid at both sites rather than each site's own
    # (possibly larger) marginal valid set.
    c1, c2, c3, c4, n = _tile_counts(hi, vi, hj, vj)
    D = cp.where(n > 0, (c1 * c4 - c2 * c3) / (n * n), 0.0)
    p_i = cp.where(n > 0, (c1 + c2) / n, 0.0)
    p_j = cp.where(n > 0, (c1 + c3) / n, 0.0)
    denom = (p_i * (1 - p_i)) * (p_j * (1 - p_j))
    valid = denom > 0
    r2 = cp.where(valid, (D ** 2) / denom, 0.0)
    return r2, valid


def _tile_sigma_d2(hi, vi, hj, vj):
    """Compute unbiased D²/π² (sigma_d^2) for a tile.

    Uses multinomial projection estimators (Ragsdale & Gravel 2019):
      D² = [c1(c1-1)c4(c4-1) + c2(c2-1)c3(c3-1) - 2*c1*c2*c3*c4]
           / [n(n-1)(n-2)(n-3)]
      π² = [(c1+c2)(c1+c3)(c2+c4)(c3+c4) - c1*c4*(-1+c1+3c2+3c3+c4)
            - c2*c3*(-1+3c1+c2+c3+3c4)] / [n(n-1)(n-2)(n-3)]

    Returns sigma_d2 tile and valid mask. A pair is valid with at least
    four jointly called haplotypes and a nonzero pi2 estimate; otherwise
    D²/π² is 0/0, and the tile holds 0.0 so that sums skip it.
    """
    c1, c2, c3, c4, n = _tile_counts(hi, vi, hj, vj)

    # Unbiased D² numerator
    dd_num = (c1 * (c1 - 1) * c4 * (c4 - 1)
              + c2 * (c2 - 1) * c3 * (c3 - 1)
              - 2 * c1 * c2 * c3 * c4)

    # Unbiased π² numerator
    s12 = c1 + c2
    s13 = c1 + c3
    s24 = c2 + c4
    s34 = c3 + c4
    pi2_num = (s12 * s13 * s24 * s34
               - c1 * c4 * (-1 + c1 + 3 * c2 + 3 * c3 + c4)
               - c2 * c3 * (-1 + 3 * c1 + c2 + c3 + 3 * c4))

    valid = (n >= 4) & (pi2_num != 0)
    sigma_d2 = cp.where(valid, dd_num / pi2_num, 0.0)
    return sigma_d2, valid


_KIND_NOUN = {'haplotype': 'a HaplotypeMatrix', 'genotype': 'a GenotypeMatrix',
              'array': 'a pre-computed r² array'}
_AUTO_BY_KIND = {'haplotype': 'sigma_d2', 'genotype': 'rogers_huff',
                 'array': 'r2'}


def _resolve_ld_estimator(estimator, kind, *,
                          allowed=('r2', 'sigma_d2', 'rogers_huff'), auto=None):
    """Resolve an LD estimator string against the input ``kind``.

    ``kind`` is ``'haplotype'``, ``'genotype'``, or ``'array'`` (a
    pre-computed r² matrix). ``'auto'`` resolves to ``auto`` if the
    caller sets it, else the natural default for the kind (``sigma_d2``
    / ``rogers_huff`` / ``r2``). ``allowed`` lists the estimators the
    call site implements; a name outside it raises, as does an estimator
    the kind cannot compute (``sigma_d2`` needs haplotypes,
    ``rogers_huff`` needs genotype data).
    """
    resolved = ((auto if auto is not None else _AUTO_BY_KIND[kind])
                if estimator == 'auto' else estimator)
    if resolved not in allowed:
        names = ', '.join(repr(e) for e in ('auto', *allowed))
        raise ValueError(f"Unknown estimator: {estimator!r} "
                         f"(expected one of {names})")
    if resolved == 'sigma_d2' and kind != 'haplotype':
        raise ValueError("estimator='sigma_d2' requires a HaplotypeMatrix, "
                         f"not {_KIND_NOUN[kind]}")
    if resolved == 'rogers_huff' and kind == 'array':
        raise ValueError("estimator='rogers_huff' needs genotype data, "
                         f"not {_KIND_NOUN[kind]}")
    return resolved


def _ld_input_kind(obj, context):
    """Classify an LD input as ``'haplotype'``, ``'genotype'``, or
    ``'array'``, rejecting streaming matrices up front."""
    from .haplotype_matrix import HaplotypeMatrix
    from .genotype_matrix import GenotypeMatrix
    _reject_streaming(obj, context)
    if isinstance(obj, HaplotypeMatrix):
        return 'haplotype'
    if isinstance(obj, GenotypeMatrix):
        return 'genotype'
    return 'array'


def _dosage_from_matrix(matrix) -> "cp.ndarray":
    """Return the ``(n_samples, n_variants)`` float64 alt-dosage of a GenotypeMatrix.

    Rogers-Huff r is a diploid-dosage correlation, so it requires a
    ``GenotypeMatrix`` (0/1/2, biallelic by construction). Raises ``TypeError``
    for any other input and ``ValueError`` if missing values (-1) are present,
    matching the convention of ``scikit-allel.rogers_huff_r``.
    """
    from .genotype_matrix import GenotypeMatrix

    _reject_streaming(matrix, "rogers_huff_r")
    if not isinstance(matrix, GenotypeMatrix):
        raise TypeError(
            "rogers_huff_r is the diploid dosage correlation and requires a "
            "GenotypeMatrix; convert a HaplotypeMatrix first with "
            "GenotypeMatrix.from_haplotype_matrix.")
    if matrix.device == 'CPU':
        matrix.transfer_to_gpu()
    g = matrix.genotypes
    if (g < 0).any():
        raise ValueError(
            "rogers_huff_r: input GenotypeMatrix contains missing values (-1). "
            "Rogers-Huff r expects strict 0/1/2 dosage input; drop or impute "
            "missing sites first.")
    return g.astype(cp.float64)


def _tile_rogers_huff_r(g_i: "cp.ndarray", g_j: "cp.ndarray",
                        mu_i: "cp.ndarray", mu_j: "cp.ndarray",
                        ssd_i: "cp.ndarray", ssd_j: "cp.ndarray",
                        n_samples: int) -> "cp.ndarray":
    """Per-tile signed Rogers-Huff r block from dosage tiles.

    Parameters
    ----------
    g_i, g_j : (n_samples, B_i), (n_samples, B_j) float64
        Dosage tiles (uncentered).
    mu_i, mu_j : (B_i,), (B_j,) float64
        Per-column means (precomputed for the full matrix).
    ssd_i, ssd_j : (B_i,), (B_j,) float64
        Per-column sums of squared deviations from the column mean
        (precomputed). Equivalent to ``n_samples * variance``.
    n_samples : int
        Number of samples (rows of the dosage matrix).

    Returns
    -------
    r : (B_i, B_j) float64
        Signed Rogers-Huff r per pair. NaN where either column is
        constant (ssd == 0); matches ``allel.rogers_huff_r``.

    Notes
    -----
    Uses the rank-1 expansion
    ``(g_i - mu_i)^T (g_j - mu_j) = g_i^T g_j - n * mu_i mu_j^T``
    so the centered cross-product is one matmul plus an outer
    product, no per-tile centering of the input.
    """
    cov = g_i.T @ g_j - n_samples * cp.outer(mu_i, mu_j)
    denom = cp.sqrt(cp.outer(ssd_i, ssd_j))
    return cp.where(denom > 0, cov / denom, cp.nan)


def _rogers_huff_pairwise_r(matrix, tile_size: Optional[int] = None
                            ) -> "cp.ndarray":
    """Full ``(n_variants, n_variants)`` Rogers-Huff r matrix.

    Computed tile-by-tile so peak memory is ``O(B^2)`` rather than
    ``O(n^2)``. The diagonal is set to NaN. Sub-diagonal entries are
    filled by symmetry.

    Parameters
    ----------
    matrix : GenotypeMatrix
    tile_size : int, optional
        Block size B. Defaults to ``min(n_variants, 1024)`` which
        keeps each tile <= 8 MB at float64 for typical sample sizes.

    Returns
    -------
    r : (n_variants, n_variants) float64 cupy.ndarray
        Symmetric Rogers-Huff r matrix on GPU. NaN on the diagonal
        and for variant pairs where either column is monomorphic.
    """
    g = _dosage_from_matrix(matrix)
    n_samples, n_var = g.shape
    if tile_size is None:
        tile_size = min(n_var, 1024)

    mu = g.mean(axis=0)
    ssd = ((g - mu) ** 2).sum(axis=0)

    out = cp.empty((n_var, n_var), dtype=cp.float64)
    for i0 in range(0, n_var, tile_size):
        i1 = min(i0 + tile_size, n_var)
        for j0 in range(i0, n_var, tile_size):
            j1 = min(j0 + tile_size, n_var)
            tile = _tile_rogers_huff_r(
                g[:, i0:i1], g[:, j0:j1],
                mu[i0:i1], mu[j0:j1],
                ssd[i0:i1], ssd[j0:j1],
                n_samples)
            out[i0:i1, j0:j1] = tile
            if i0 != j0:
                out[j0:j1, i0:i1] = tile.T
    cp.fill_diagonal(out, cp.nan)
    return out


def rogers_huff_r(matrix, tile_size: Optional[int] = None) -> "cp.ndarray":
    """Pairwise Rogers-Huff (2008) r for all variant pairs.

    Returns the upper-triangle pairwise r values in condensed form,
    matching the layout of :func:`scikit-allel.rogers_huff_r`: pairs
    are ordered ``(0,1), (0,2), ..., (0,n-1), (1,2), ..., (n-2,n-1)``.

    Parameters
    ----------
    matrix : GenotypeMatrix
        Diploid 0/1/2 dosage (biallelic by construction). Must be free of
        -1 missing sentinels (raises otherwise). Convert a HaplotypeMatrix
        with ``GenotypeMatrix.from_haplotype_matrix`` first.
    tile_size : int, optional
        GPU tile size. Defaults to ``min(n_variants, 1024)``.

    Returns
    -------
    r : cupy.ndarray, shape ``(n_variants * (n_variants - 1) // 2,)``
        Signed Rogers-Huff r per pair. NaN where either variant is
        monomorphic.

    See Also
    --------
    rogers_huff_r_squared : convenience wrapper returning ``r ** 2``.
    """
    r_full = _rogers_huff_pairwise_r(matrix, tile_size=tile_size)
    n = r_full.shape[0]
    iu = cp.triu_indices(n, k=1)
    return r_full[iu]


def rogers_huff_r_squared(matrix, tile_size: Optional[int] = None
                          ) -> "cp.ndarray":
    """Pairwise Rogers-Huff r² for all variant pairs.

    Convenience wrapper around :func:`rogers_huff_r` returning the
    squared values.
    """
    return rogers_huff_r(matrix, tile_size=tile_size) ** 2


def _zns_tiled(mat, missing_data='include', tile_size=512, use_projection=False):
    """Compute ZnS without materializing the full r² matrix.

    Uses tile-based accumulation: computes r² for B×B blocks and
    sums per tile, keeping memory at O(B²) instead of O(m²).

    ``use_projection`` selects the unbiased multinomial projection
    estimator (Ragsdale & Gravel 2019, σ_D² = D²/π² per pair) over
    naive r². ``missing_data`` is applied first either way, so
    ``'exclude'`` restricts to complete sites before the estimator runs,
    as omega's projection path does.
    """
    hap_clean, valid_mask, m = _prepare_segregating(mat, missing_data)
    if m < 2:
        return float('nan')

    B = tile_size
    total = 0.0
    n_pairs = 0

    for i0 in range(0, m, B):
        i1 = min(i0 + B, m)
        hi = hap_clean[:, i0:i1]
        vi = valid_mask[:, i0:i1]

        for j0 in range(i0, m, B):
            j1 = min(j0 + B, m)
            hj = hap_clean[:, j0:j1]
            vj = valid_mask[:, j0:j1]

            if use_projection:
                tile, valid = _tile_sigma_d2(hi, vi, hj, vj)
                if i0 == j0:
                    cp.fill_diagonal(tile, 0.0)
                    cp.fill_diagonal(valid, False)
                    total += float(cp.sum(tile).get())
                    n_pairs += int(cp.sum(valid).get())
                else:
                    total += 2.0 * float(cp.sum(tile).get())
                    n_pairs += 2 * int(cp.sum(valid).get())
            else:
                r2_tile, valid_tile = _tile_r2_naive(hi, vi, hj, vj)
                if i0 == j0:
                    cp.fill_diagonal(r2_tile, 0.0)
                    cp.fill_diagonal(valid_tile, False)
                    total += float(cp.sum(r2_tile).get())
                    n_pairs += int(cp.sum(valid_tile).get())
                else:
                    total += 2.0 * float(cp.sum(r2_tile).get())
                    n_pairs += 2 * int(cp.sum(valid_tile).get())

    return total / n_pairs if n_pairs > 0 else float('nan')


def _zns_from_precomputed(hap_clean, valid_mask, col_start, col_end,
                          tile_size=512, use_projection=False):
    """Compute ZnS for a column range using precomputed arrays.

    This avoids creating a HaplotypeMatrix and recomputing valid_mask/hap_clean
    for each window in the windowed_analysis loop.

    Parameters
    ----------
    hap_clean : cupy.ndarray, shape (n_hap, n_variants)
        Haplotype data with missing values set to 0.
    valid_mask : cupy.ndarray, shape (n_hap, n_variants)
        1 where data is valid, 0 where missing.
    col_start, col_end : int
        Column range [col_start, col_end) to compute ZnS over.
    tile_size : int
        Tile size for accumulation.
    use_projection : bool
        If True, use unbiased multinomial projection estimators.

    Returns
    -------
    float
        ZnS value, or NaN if fewer than 2 segregating sites.
    """
    # A bool valid_mask silently corrupts the tiled r2/sigma_d2 math: bool
    # matmul reduces logically instead of counting jointly-valid samples. Any
    # numeric dtype (the caller supplies float64) counts correctly.
    assert valid_mask.dtype.kind != 'b', \
        "valid_mask must be a numeric (non-bool) array"
    hc = hap_clean[:, col_start:col_end]
    vm = valid_mask[:, col_start:col_end]

    # Filter to segregating sites
    n_valid = cp.sum(vm, axis=0).astype(cp.float64)
    dac = cp.sum(hc, axis=0)
    seg = (dac > 0) & (dac < n_valid)
    seg_idx = cp.where(seg)[0]
    m = len(seg_idx)
    if m < 2:
        return float('nan')

    hc = hc[:, seg_idx]
    vm = vm[:, seg_idx]

    B = tile_size
    total = 0.0
    n_pairs = 0

    for i0 in range(0, m, B):
        i1 = min(i0 + B, m)
        hi = hc[:, i0:i1]
        vi = vm[:, i0:i1]

        for j0 in range(i0, m, B):
            j1 = min(j0 + B, m)
            hj = hc[:, j0:j1]
            vj = vm[:, j0:j1]

            if use_projection:
                tile, valid = _tile_sigma_d2(hi, vi, hj, vj)
                if i0 == j0:
                    cp.fill_diagonal(tile, 0.0)
                    cp.fill_diagonal(valid, False)
                    total += float(cp.sum(tile).get())
                    n_pairs += int(cp.sum(valid).get())
                else:
                    total += 2.0 * float(cp.sum(tile).get())
                    n_pairs += 2 * int(cp.sum(valid).get())
            else:
                r2_tile, valid_tile = _tile_r2_naive(hi, vi, hj, vj)
                if i0 == j0:
                    cp.fill_diagonal(r2_tile, 0.0)
                    cp.fill_diagonal(valid_tile, False)
                    total += float(cp.sum(r2_tile).get())
                    n_pairs += int(cp.sum(valid_tile).get())
                else:
                    total += 2.0 * float(cp.sum(r2_tile).get())
                    n_pairs += 2 * int(cp.sum(valid_tile).get())

    return total / n_pairs if n_pairs > 0 else float('nan')



def _rogers_huff_genotypes(biallelic_hm):
    """The GenotypeMatrix of a biallelic HaplotypeMatrix for Rogers-Huff r,
    a diploid dosage correlation. These statistics read no populations, so
    the sample sets are dropped rather than converted with a warning."""
    from .genotype_matrix import GenotypeMatrix
    biallelic_hm._sample_sets = None
    return GenotypeMatrix.from_haplotype_matrix(biallelic_hm)

@_phase_dependent
def zns(r2_matrix_or_matrix, missing_data='include', estimator='auto'):
    """Kelly's ZnS: mean pairwise r-squared across all SNP pairs.

    Depends on haplotype phase with a haplotype estimator on a HaplotypeMatrix
    (``estimator='rogers_huff'`` and a GenotypeMatrix are the unphased alternatives); see
    :doc:`phasing`.

    Parameters
    ----------
    r2_matrix_or_matrix : ndarray, HaplotypeMatrix, or GenotypeMatrix
        Square r-squared matrix, or a matrix object (dispatches to
        haploid or diploid r-squared computation automatically).
        A matrix object is read one r² tile at a time under every
        estimator, so the full m×m r² matrix is never built; under
        'rogers_huff' a HaplotypeMatrix is first converted to a
        GenotypeMatrix. Only an r² array input holds the whole matrix.
    missing_data : str
        ``'include'`` (default) uses per-site valid data for frequency
        computation. ``'exclude'`` filters to sites with no missing data
        before the estimator runs, under every estimator.
    estimator : str
        ``'auto'`` (default): ``sigma_d2`` for a ``HaplotypeMatrix``,
        ``rogers_huff`` for a ``GenotypeMatrix``, ``r2`` for a
        pre-computed r² array.
        ``'r2'`` computes naive r-squared.
        ``'sigma_d2'`` uses the unbiased multinomial projection
        estimators (Ragsdale & Gravel 2019), computing mean
        :math:`\\sigma_D^2 = D^2/\\pi_2` per pair with falling-factorial
        corrections. Requires ``HaplotypeMatrix`` input.
        ``'rogers_huff'`` computes the diploid dosage-correlation r²
        (Rogers & Huff 2008); a ``HaplotypeMatrix`` is first paired
        into 0/1/2 dosages by adjacent rows, as ``pairwise_r2`` does.
        On a ``GenotypeMatrix`` this is the same computation as
        ``'r2'``. Raises on a pre-computed array. The pairing assumes
        rows ``2i`` and ``2i + 1`` are one individual, and unlike
        ``pairwise_r2`` this route tolerates missing calls.

    Returns
    -------
    float
        Mean r-squared (or mean sigma_D^2 when sigma_d2 is selected).
        NaN when no pair of sites has a defined value.

    Notes
    -----
    A ``HaplotypeMatrix`` is first restricted to its own biallelic sites and
    a ``BiallelicOnlyWarning`` reports how many were dropped; an input that
    is already biallelic drops nothing and stays silent. A
    ``GenotypeMatrix`` instead drops sites with no dosage variance --
    monomorphic sites, and sites where every called individual is
    heterozygous -- because r^2 is undefined there.
    """
    kind = _ld_input_kind(r2_matrix_or_matrix, "zns")
    estimator = _resolve_ld_estimator(estimator, kind)
    if kind == 'haplotype':
        biallelic = r2_matrix_or_matrix.restrict_to_biallelic(warn_context="zns")
        if estimator != 'rogers_huff':
            _warn_unphased(r2_matrix_or_matrix, context="zns",
                           alternative="use estimator='rogers_huff' or pass "
                           "a GenotypeMatrix for an unphased alternative")
            # Tiled path: O(B²) memory instead of O(m²).
            return _zns_biallelic(biallelic, missing_data, estimator)
        r2_matrix_or_matrix = _rogers_huff_genotypes(biallelic)

    # One tile at a time, never an m x m matrix for a GenotypeMatrix. Count
    # the defined pairs, not m * (m - 1): a scattered undefined pair (both
    # sites otherwise fine) must leave the denominator too.
    tile, m = _r2_tiles(r2_matrix_or_matrix, missing_data)
    if m < 2:
        return float('nan')
    row_sum, _, row_cnt, _ = _upper_tile_marginals(tile, m)
    n_pairs = int(row_cnt.sum())
    if n_pairs == 0:
        return float('nan')
    return float((row_sum.sum() / n_pairs).get())


def _zns_biallelic(hm, missing_data='include', estimator='auto'):
    """``zns`` for a HaplotypeMatrix already restricted to biallelic sites:
    no second restriction and no warning. ``divergence.zx`` restricts once
    and calls this for each of its three terms."""
    estimator = _resolve_ld_estimator(estimator, 'haplotype')
    return _zns_tiled(hm, missing_data,
                      use_projection=(estimator == 'sigma_d2'))


@_phase_dependent
def omega(r2_matrix_or_matrix, missing_data='include', estimator='auto'):
    """Kim and Nielsen's Omega: max ratio of within-partition to
    cross-partition mean LD.

    For each possible SNP partition point l, splits variants into
    [0:l) and [l:m), computes mean r-squared within each block
    and between blocks. Returns max(mean_within / mean_cross).

    Every block sum comes from per-site row and column sums over the
    upper-triangle r² tiles, so all partition points are evaluated
    without a Python loop and, except for naive 'r2' on a
    HaplotypeMatrix or an r² array input, without an m×m matrix.
    Matches diploSHIC's convention of using upper-triangle pairs only.

    Depends on haplotype phase with a haplotype estimator on a HaplotypeMatrix
    (``estimator='rogers_huff'`` and a GenotypeMatrix are the unphased alternatives); see
    :doc:`phasing`.

    Parameters
    ----------
    r2_matrix_or_matrix : ndarray, HaplotypeMatrix, or GenotypeMatrix
        Square r-squared matrix, or a matrix object (dispatches to
        haploid or diploid r-squared computation automatically).
    missing_data : str
        ``'include'`` (default) uses per-site valid data for frequency
        computation. ``'exclude'`` filters to sites with no missing data.
    estimator : str
        ``'auto'`` (default): ``sigma_d2`` for a ``HaplotypeMatrix``,
        ``rogers_huff`` for a ``GenotypeMatrix``, ``r2`` for a
        pre-computed r² array.
        ``'r2'`` computes naive r-squared.
        ``'sigma_d2'`` uses unbiased
        :math:`\\sigma_D^2 = D^2/\\pi_2` (Ragsdale & Gravel 2019).
        Requires ``HaplotypeMatrix`` input.
        ``'rogers_huff'`` computes the diploid dosage-correlation r²
        (Rogers & Huff 2008); a ``HaplotypeMatrix`` is first paired
        into 0/1/2 dosages by adjacent rows, as ``pairwise_r2`` does.
        On a ``GenotypeMatrix`` this is the same computation as
        ``'r2'``. Raises on a pre-computed array. The pairing assumes
        rows ``2i`` and ``2i + 1`` are one individual, and unlike
        ``pairwise_r2`` this route tolerates missing calls.

    Returns
    -------
    float
        Maximum omega value. NaN when fewer than 5 sites have a defined
        r-squared, or when no partition has a positive cross-partition
        LD sum. A partition whose cross sum is not positive, or is within
        the rounding bound of its sums, is undefined and is skipped.

    Notes
    -----
    A ``HaplotypeMatrix`` is first restricted to its own biallelic sites and
    a ``BiallelicOnlyWarning`` reports how many were dropped; an input that
    is already biallelic drops nothing and stays silent. A
    ``GenotypeMatrix`` instead drops sites with no dosage variance --
    monomorphic sites, and sites where every called individual is
    heterozygous -- because r^2 is undefined there.
    """
    kind = _ld_input_kind(r2_matrix_or_matrix, "omega")
    estimator = _resolve_ld_estimator(estimator, kind)

    if kind == 'haplotype':
        if estimator != 'rogers_huff':
            _warn_unphased(r2_matrix_or_matrix, context="omega",
                           alternative="use estimator='rogers_huff' or pass "
                           "a GenotypeMatrix for an unphased alternative")
        r2_matrix_or_matrix = r2_matrix_or_matrix.restrict_to_biallelic(
            warn_context="omega")
        if estimator == 'rogers_huff':
            r2_matrix_or_matrix = _rogers_huff_genotypes(r2_matrix_or_matrix)

    if estimator == 'sigma_d2':
        # Built tile by tile from the 0/1 arrays, never as an m x m matrix.
        hap_clean, valid_mask, m = _prepare_segregating(r2_matrix_or_matrix,
                                                        missing_data)

        def tile(i0, i1, j0, j1):
            return _tile_sigma_d2(hap_clean[:, i0:i1], valid_mask[:, i0:i1],
                                  hap_clean[:, j0:j1], valid_mask[:, j0:j1])
    else:
        tile, m = _r2_tiles(r2_matrix_or_matrix, missing_data)
    return _omega_from_tiles(tile, m)


# Bytes an LD tile loop holds per pair of a tile: the sigma_d2 tile's
# haplotype-pattern counts and products (the largest of the tile builders),
# its value and defined arrays, and the masked copies the sums reduce.
_LD_BYTES_PER_PAIR = 160


def _ld_tile_size(memory_fraction=0.25):
    """Sites per side of one LD tile, from free GPU memory."""
    import math
    from ._memutil import estimate_variant_chunk_size
    pairs = estimate_variant_chunk_size(1, bytes_per_element=_LD_BYTES_PER_PAIR,
                                        n_intermediates=1, memory_fraction=memory_fraction)
    return max(64, math.isqrt(pairs))


def _defined_tile(block):
    """``(values, defined)`` of an r^2 block that marks undefined pairs NaN;
    an undefined value becomes 0 so that sums skip it."""
    defined = ~cp.isnan(block)
    return cp.where(defined, block, 0.0), defined


def _r2_tiles(r2_matrix_or_matrix, missing_data='include'):
    """``(tile, m)``: the r^2 tiles of the sites and their count.

    A GenotypeMatrix gives its tiles from the dosage columns
    (``_tile_r2_diploid``), so no m x m matrix is built. A HaplotypeMatrix
    (naive r^2) and an r^2 array are read from their whole matrix.
    """
    from .genotype_matrix import GenotypeMatrix
    if isinstance(r2_matrix_or_matrix, GenotypeMatrix):
        geno = _diploid_calls(r2_matrix_or_matrix, missing_data)
        if geno is None:
            return None, 0
        dosage, valid = _dosage_valid(geno)

        def tile(i0, i1, j0, j1):
            if (i0, i1) == (j0, j1):
                return _defined_tile(_tile_r2_diploid(dosage[:, i0:i1], valid[:, i0:i1]))
            return _defined_tile(_tile_r2_diploid(
                dosage[:, i0:i1], valid[:, i0:i1], dosage[:, j0:j1], valid[:, j0:j1]))
        return tile, geno.shape[1]
    r2_matrix = _resolve_r2_matrix(r2_matrix_or_matrix, missing_data)

    def tile(i0, i1, j0, j1):
        return _defined_tile(r2_matrix[i0:i1, j0:j1])
    return tile, r2_matrix.shape[0]


def _upper_tile_marginals(tile, m, tile_size=None, magnitudes=False):
    """Per-site sums over the pairs ``i < j`` of ``m`` sites, one tile at a
    time: each site's value sum and defined-pair count against later sites
    (its row) and against earlier sites (its column).

    ``tile(i0, i1, j0, j1)`` gives the values of sites ``[i0, i1)`` against
    ``[j0, j1)`` and which pairs are defined (an undefined value is 0).
    Returns ``(row_sum, col_sum, row_cnt, col_cnt)``. With ``magnitudes``
    it also returns ``abs_sum``, each site's row and column sums of the
    absolute values together; it has no cancellation, so its prefix sums
    bound the rounding error of any prefix the value marginals give.
    """
    step = min(m, tile_size or _ld_tile_size())
    row_sum = cp.zeros(m, dtype=cp.float64)
    col_sum = cp.zeros(m, dtype=cp.float64)
    row_cnt = cp.zeros(m, dtype=cp.int64)
    col_cnt = cp.zeros(m, dtype=cp.int64)
    if magnitudes:
        abs_sum = cp.zeros(m, dtype=cp.float64)
    for i0 in range(0, m, step):
        i1 = min(i0 + step, m)
        for j0 in range(i0, m, step):
            j1 = min(j0 + step, m)
            values, defined = tile(i0, i1, j0, j1)
            if i0 == j0:
                # Only the pairs i < j of a diagonal tile.
                upper = cp.triu(cp.ones(defined.shape, dtype=bool), k=1)
                defined = defined & upper
                values = cp.where(defined, values, 0.0)
            row_sum[i0:i1] += values.sum(axis=1)
            col_sum[j0:j1] += values.sum(axis=0)
            row_cnt[i0:i1] += defined.sum(axis=1)
            col_cnt[j0:j1] += defined.sum(axis=0)
            if magnitudes:
                size = cp.abs(values)
                abs_sum[i0:i1] += size.sum(axis=1)
                abs_sum[j0:j1] += size.sum(axis=0)
                del size
            del values, defined
    if magnitudes:
        return row_sum, col_sum, row_cnt, col_cnt, abs_sum
    return row_sum, col_sum, row_cnt, col_cnt


def _omega_from_tiles(tile, m, tile_size=None):
    """Kim and Nielsen's omega from r^2 tiles of ``m`` sites.

    Every block mean the split points need comes from the per-site sums of
    ``_upper_tile_marginals``. For a split at ``l``, the left block is the
    prefix of the column sums to ``l``, left plus cross is the prefix of the
    row sums, and the right block is the rest. So no m x m array is kept,
    only one tile at a time. A site with no defined pair, which the matrix
    form drops, adds 0 to every sum, so it is dropped after the loop.
    """
    if m < 2:
        return float('nan')
    row_sum, col_sum, row_cnt, col_cnt, abs_sum = _upper_tile_marginals(
        tile, m, tile_size, magnitudes=True)

    keep = cp.where(row_cnt + col_cnt > 0)[0]
    m = int(keep.size)
    if m < 5:
        return float('nan')
    row_sum, col_sum = row_sum[keep], col_sum[keep]
    row_cnt, col_cnt = row_cnt[keep], col_cnt[keep]
    abs_sum = abs_sum[keep]

    # partition points l = 3..m-2 (matching diploSHIC)
    last = cp.arange(3, m - 1) - 1
    col_prefix = cp.cumsum(col_sum)
    row_prefix = cp.cumsum(row_sum)
    col_cnt_prefix = cp.cumsum(col_cnt)
    row_cnt_prefix = cp.cumsum(row_cnt)

    # left block: pairs i < j < l; cross block: i < l <= j
    left_sum = col_prefix[last]
    left_count = col_cnt_prefix[last]
    cross_sum = row_prefix[last] - left_sum
    cross_count = row_cnt_prefix[last] - left_count
    # The cross sum is a difference of two prefix sums, so when its true
    # value is 0 -- a block of zeros, or of sigma_d2 values that cancel,
    # which small samples' coarse values often do -- what is left is
    # rounding noise of either sign, and a positive one divides into a huge
    # omega. Each prefix sums at most m row (or column) sums of at most m
    # terms, so its error is below 2*m*eps times the same sums of |values|;
    # a cross sum inside twice that bound has no known sign and the split
    # is undefined, as it is for a true 0.
    cross_bound = 4 * m * np.finfo(np.float64).eps * cp.cumsum(abs_sum)[last]
    total_sum = col_prefix[-1]
    total_count = col_cnt_prefix[-1]
    right_sum = total_sum - left_sum - cross_sum

    n_within = total_count - cross_count
    n_cross = cross_count
    within_sum = left_sum + right_sum

    valid = (n_within > 0) & (n_cross > 0) & (cross_sum > cross_bound)

    mean_within = within_sum / n_within.astype(cp.float64)
    mean_cross = cross_sum / n_cross.astype(cp.float64)
    omega_vals = cp.where(valid, mean_within / mean_cross, -cp.inf)
    best = float(cp.max(omega_vals).get())
    # With sigma_d2, which can be negative, a low-LD window can have no
    # partition with a positive cross sum; omega is then undefined.
    return float('nan') if best == -np.inf else best


@_phase_dependent
def mu_ld(haplotype_matrix, missing_data='include'):
    """mu_LD: haplotype pattern exclusivity between left/right halves (RAiSD).

    Splits the segregating sites at the midpoint and measures how
    exclusively haplotype patterns associate across halves. Elevated at
    sweep boundaries where LD structure changes abruptly. As in RAiSD,
    which takes SNPs only, monomorphic sites are dropped first: they
    carry no pattern, and they would move the midpoint.

    Depends on haplotype phase; see :doc:`phasing`.

    Parameters
    ----------
    haplotype_matrix : HaplotypeMatrix
    missing_data : str
        'include' - a haplotype with missing calls in a half takes the most
        probable complete pattern under the EM frequencies of
        ``selection.garud_h``; one that matches no complete pattern is a
        pattern of its own. NaN when a half has no complete haplotype.
        'exclude' - filter to sites with no missing data

    Returns
    -------
    float
        NaN when there are fewer than two segregating sites or no haplotype.
    """
    _warn_unphased(haplotype_matrix, context="mu_ld")

    from ._haplotype_groups import complete_sites, window_labels
    from ._haplotype_hash import hash_weights

    _reject_streaming(haplotype_matrix, "mu_ld")

    hap = haplotype_matrix.restrict_to_segregating().haplotypes

    if missing_data == 'exclude':
        hap = complete_sites(hap)

    n_hap, n_var = hap.shape

    if n_var < 2 or n_hap == 0:
        return float('nan')

    mid = n_var // 2
    labels, n_distinct, has_complete = window_labels(
        hap, cp.array([0, mid], dtype=cp.int64),
        cp.array([mid, n_var], dtype=cp.int64), *hash_weights(n_var))
    if not has_complete.all():
        return float('nan')
    left_labels, right_labels = labels

    # Distinct (left, right) pattern pairs; a pattern is exclusive when it
    # pairs with exactly one pattern from the other half. Labels run from 0
    # to n_distinct - 1 with no gap, so every label has a pair.
    n_right_labels = int(n_distinct[1])
    pairs = cp.unique(left_labels * n_right_labels + right_labels)
    per_left = cp.bincount(pairs // n_right_labels)
    per_right = cp.bincount(pairs % n_right_labels)

    frac_left = cp.count_nonzero(per_left == 1) / per_left.size
    frac_right = cp.count_nonzero(per_right == 1) / per_right.size
    return float(((frac_left + frac_right) / 2.0).get())


def _resolve_r2_matrix(r2_matrix_or_matrix, missing_data='include'):
    """The naive r^2 matrix of a HaplotypeMatrix, or a raw r^2 array as a
    CuPy float64 array. A GenotypeMatrix takes its tiles from ``_r2_tiles``.
    Matches the diploSHIC/allel convention for ZnS/Omega.
    """
    from .haplotype_matrix import HaplotypeMatrix

    if isinstance(r2_matrix_or_matrix, HaplotypeMatrix):
        mat = r2_matrix_or_matrix
        if mat.device == 'CPU':
            mat.transfer_to_gpu()
        if missing_data == 'exclude':
            hap = mat.haplotypes
            mat = mat.get_subset(cp.where(cp.sum(hap < 0, axis=0) == 0)[0])
        # Non-segregating sites have no defined r^2, so they never reach the
        # reducers.
        return mat.restrict_to_segregating().pairwise_r2().astype(cp.float64)
    if not isinstance(r2_matrix_or_matrix, cp.ndarray):
        return cp.asarray(r2_matrix_or_matrix, dtype=cp.float64)
    return r2_matrix_or_matrix


def _r2_matrix_diploid(genotype_matrix):
    """Compute r-squared matrix from diploid genotypes (0/1/2) on GPU.

    Uses genotype correlation: treats 0/1/2 as continuous dosage values,
    computes a pairwise-complete Pearson correlation, then squares.

    Parameters
    ----------
    genotype_matrix : GenotypeMatrix or cupy.ndarray
        If GenotypeMatrix, uses .genotypes. If array, shape (n_individuals, n_variants).

    Returns
    -------
    r2 : cupy.ndarray, float64, shape (n_variants, n_variants)
        NaN wherever a pair's jointly-valid sample has no variance at one
        site (a globally invariant site, or no individuals shared with the
        other site); diagonal 0.
    """
    from .genotype_matrix import GenotypeMatrix
    geno = (_diploid_calls(genotype_matrix)
            if isinstance(genotype_matrix, GenotypeMatrix)
            else cp.asarray(genotype_matrix))
    r2 = _tile_r2_diploid(*_dosage_valid(geno))
    cp.fill_diagonal(r2, 0.0)
    return r2


def _dosage_valid(geno):
    """``(dosage, valid)``: 0/1/2 calls with missing set to 0, and the
    valid mask, both float64."""
    return (cp.where(geno >= 0, geno, 0).astype(cp.float64),
            (geno >= 0).astype(cp.float64))


def _diploid_calls(genotype_matrix, missing_data='include'):
    """The 0/1/2 calls of ``genotype_matrix`` on the GPU, the complete sites
    only under 'exclude'; None when 'exclude' leaves no site."""
    if genotype_matrix.device == 'CPU':
        genotype_matrix.transfer_to_gpu()
    geno = genotype_matrix.genotypes
    if missing_data == 'exclude':
        complete = cp.where(cp.sum(geno < 0, axis=0) == 0)[0]
        if complete.size == 0:
            return None
        geno = geno[:, complete]
    return geno


def _tile_r2_diploid(g_i, v_i, g_j=None, v_j=None):
    """Pairwise-complete dosage r^2 of sites ``i`` against sites ``j``.

    ``g`` holds 0/1/2 dosages with missing set to 0 and ``v`` the valid
    mask, both float64 of shape (n_samples, sites). Every count and sum is
    a sum of small whole numbers, exact in float64, so a tile gives the same
    values as those pairs of the whole matrix. A pair where either site has
    no dosage variance over their jointly called samples is NaN. Without
    ``g_j``/``v_j`` the sites are compared with themselves, and the ``j``
    sums are the transposes of the ``i`` sums.
    """
    same = g_j is None
    if same:
        g_j, v_j = g_i, v_i
    # Pairwise-complete correlation, as raw sums (r2 = cov^2/(var_i*var_j)
    # needs no re-normalizing, since n cancels once both are scaled by it).
    joint_n = v_i.T @ v_j
    sum_i = g_i.T @ v_j
    sum_j = sum_i.T if same else v_i.T @ g_j
    cov = g_i.T @ g_j
    var_i = (g_i ** 2).T @ v_j
    # Clamp joint_n in place before dividing: numerator is provably 0
    # wherever joint_n is 0, so the clamped divide gives exact 0 there too.
    cp.maximum(joint_n, 1.0, out=joint_n)
    cov -= (sum_i * sum_j) / joint_n
    var_i -= (sum_i * sum_i) / joint_n
    if same:
        var_j = var_i.T
    else:
        var_j = v_i.T @ (g_j ** 2)
        var_j -= (sum_j * sum_j) / joint_n
    # Variances are non-negative, so this is denom <= 0.
    undefined = (var_i <= 0) | (var_j <= 0)
    cov *= cov
    cov /= var_i
    cov /= var_j
    cov[undefined] = cp.nan
    return cov


# Keep old names as aliases for backward compat
r2_matrix_diploid = _eager_only(_r2_matrix_diploid, name='r2_matrix_diploid')
zns_diploid = zns
omega_diploid = omega


# The statistics compute_ld_statistics accepts: each name with the call that
# computes it from (counts, its population configuration, n_valid).
_LD_STATISTICS = {
    'dd': lambda counts, pops, n_valid: dd(counts, pops, n_valid),
    'dz': lambda counts, pops, n_valid: dz(counts, pops, n_valid),
    'pi2': lambda counts, pops, n_valid: pi2(counts, pops, n_valid),
    'r': lambda counts, pops, n_valid: r(counts, n_valid),
    'r_squared': lambda counts, pops, n_valid: r_squared(counts, n_valid),
}


def compute_ld_statistics(counts: cp.ndarray,
                         statistics: List[str] = ['dd', 'dz', 'pi2'],
                         populations: Optional[Dict[str, Union[Tuple, None]]] = None,
                         n_valid: Optional[cp.ndarray] = None) -> Dict[str, cp.ndarray]:
    """
    Compute multiple LD statistics in one pass.

    Parameters
    ----------
    counts : cp.ndarray
        Haplotype counts array
    statistics : list of str
        Statistics to compute ('dd', 'dz', 'pi2')
    populations : dict, optional
        Population configurations for each statistic.
        E.g., {'dd': (0, 1), 'dz': (0, 0, 1), 'pi2': (0, 0, 1, 1)}
    n_valid : cp.ndarray or tuple, optional
        Valid sample counts: a tuple with one ``(N,)`` array (or None) per
        population, an ``(N, P)`` array with one column per population, or
        one ``(N,)`` array that holds for every population. A population
        with no size given (``None``) takes it from its counts.

    Returns
    -------
    dict
        Dictionary mapping statistic names to computed values
    """
    unknown = [s for s in statistics if s not in _LD_STATISTICS]
    if unknown:
        raise ValueError(f"Unknown statistic: {', '.join(map(str, unknown))}")
    if populations is None:
        populations = {}
    return {stat: _LD_STATISTICS[stat](counts, populations.get(stat), n_valid)
            for stat in statistics}


# Internal implementation functions


def _pop_n_valid(n_valid, pop_idx):
    """Valid sample size of one population, or None when ``n_valid`` does
    not give it.

    ``n_valid`` has three forms: a tuple with one ``(N,)`` array (or None)
    per population, an ``(N, P)`` array with one column per population, and
    one ``(N,)`` array that holds for every population. Every statistic
    reads it here, so the forms give the same value. A tuple or an
    ``(N, P)`` array with no entry for ``pop_idx`` raises ``IndexError``:
    sizes given for other populations must not be dropped in silence.
    """
    if n_valid is None:
        return None
    if isinstance(n_valid, tuple):
        return n_valid[pop_idx]
    if n_valid.ndim == 2:
        return n_valid[:, pop_idx]
    return n_valid


def _get_pop_data(counts, n_valid, pop_idx):
    """Extract counts and valid sample size for one population.

    Parameters
    ----------
    counts : cp.ndarray, shape (N, 4*P)
        Concatenated haplotype counts for P populations.
    n_valid : tuple, cp.ndarray or None
        Valid sample counts, in any form that ``_pop_n_valid`` reads.
    pop_idx : int
        Population index (0-based).

    Returns
    -------
    c1, c2, c3, c4, n : cp.ndarray
        Haplotype counts and total valid samples for this population.
    """
    start = pop_idx * 4
    pop_counts = counts[:, start:start+4]
    pop_n = _pop_n_valid(n_valid, pop_idx)
    if pop_n is None:
        pop_n = cp.sum(pop_counts, axis=1)
    return pop_counts[:, 0], pop_counts[:, 1], pop_counts[:, 2], pop_counts[:, 3], pop_n


def _masked_ratio(valid_mask: cp.ndarray, numer: cp.ndarray,
                  denom: cp.ndarray) -> cp.ndarray:
    """``numer / denom`` where ``valid_mask`` (or NaN when the statistic is
    undefined)."""
    result = cp.full_like(numer, cp.nan, dtype=cp.float64)
    result[valid_mask] = numer[valid_mask] / denom[valid_mask]
    return result


def _dd_single(counts: cp.ndarray, n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Compute D² for single population."""
    c1, c2, c3, c4 = counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]
    n = n_valid if n_valid is not None else cp.sum(counts, axis=1)

    numer = c1 * (c1 - 1) * c4 * (c4 - 1) + c2 * (c2 - 1) * c3 * (c3 - 1) - 2 * c1 * c2 * c3 * c4
    denom = n * (n - 1) * (n - 2) * (n - 3)

    valid_mask = n >= 4
    result = _masked_ratio(valid_mask, numer, denom)

    return result


def _dd_between(counts: cp.ndarray,
                pop1_idx: int,
                pop2_idx: int,
                n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Compute D² between two populations."""
    c11, c12, c13, c14, n1 = _get_pop_data(counts, n_valid, pop1_idx)
    c21, c22, c23, c24, n2 = _get_pop_data(counts, n_valid, pop2_idx)

    D1 = c12 * c13 - c11 * c14
    D2 = c22 * c23 - c21 * c24

    numer = D1 * D2
    denom = n1 * (n1 - 1) * n2 * (n2 - 1)

    valid_mask = (n1 >= 2) & (n2 >= 2)
    result = _masked_ratio(valid_mask, numer, denom)

    return result


def _dz_single(counts: cp.ndarray, n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Compute Dz for single population."""
    c1, c2, c3, c4 = counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]
    n = n_valid if n_valid is not None else cp.sum(counts, axis=1)

    diff = c1 * c4 - c2 * c3
    sum_34_12 = (c3 + c4) - (c1 + c2)
    sum_24_13 = (c2 + c4) - (c1 + c3)
    sum_23_14 = (c2 + c3) - (c1 + c4)

    numer = diff * sum_34_12 * sum_24_13 + diff * sum_23_14 + 2 * (c2 * c3 + c1 * c4)
    denom = n * (n - 1) * (n - 2) * (n - 3)

    valid_mask = n >= 4
    result = _masked_ratio(valid_mask, numer, denom)

    return result


def _dz_multi(counts: cp.ndarray,
              populations: Tuple[int, int, int],
              n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Compute Dz for multiple populations."""
    pop1, pop2, pop3 = populations

    def get_pop_data(pop_idx):
        return _get_pop_data(counts, n_valid, pop_idx)

    if pop1 == pop2 == pop3:
        # Single population
        return _dz_single(counts[:, pop1*4:(pop1+1)*4], _pop_n_valid(n_valid, pop1))

    elif pop1 == pop2:  # Dz(i,i,j)
        c11, c12, c13, c14, n1 = get_pop_data(pop1)
        c21, c22, c23, c24, n2 = get_pop_data(pop3)

        numer = (
            (-c11 - c12 + c13 + c14)
            * (-(c12 * c13) + c11 * c14)
            * (-c21 + c22 - c23 + c24)
        )
        denom = n2 * n1 * (n1 - 1) * (n1 - 2)

        valid_mask = (n1 >= 3) & (n2 >= 1)
        result = _masked_ratio(valid_mask, numer, denom)

    elif pop1 == pop3:  # Dz(i,j,i)
        c11, c12, c13, c14, n1 = get_pop_data(pop1)
        c21, c22, c23, c24, n2 = get_pop_data(pop2)

        numer = (
            (-c11 + c12 - c13 + c14)
            * (-(c12 * c13) + c11 * c14)
            * (-c21 - c22 + c23 + c24)
        )
        denom = n2 * n1 * (n1 - 1) * (n1 - 2)

        valid_mask = (n1 >= 3) & (n2 >= 1)
        result = _masked_ratio(valid_mask, numer, denom)

    elif pop2 == pop3:  # Dz(i,j,j)
        c11, c12, c13, c14, n1 = get_pop_data(pop1)
        c21, c22, c23, c24, n2 = get_pop_data(pop2)

        numer = (-(c12 * c13) + c11 * c14) * (-c21 + c22 + c23 - c24) + (
            -(c12 * c13) + c11 * c14
        ) * (-c21 + c22 - c23 + c24) * (-c21 - c22 + c23 + c24)
        denom = n1 * (n1 - 1) * n2 * (n2 - 1)

        valid_mask = (n1 >= 2) & (n2 >= 2)
        result = _masked_ratio(valid_mask, numer, denom)

    else:
        # Dz(i,j,k) all different populations
        c11, c12, c13, c14, n1 = get_pop_data(pop1)
        c21, c22, c23, c24, n2 = get_pop_data(pop2)
        c31, c32, c33, c34, n3 = get_pop_data(pop3)

        numer = -(
            (c12 * c13 - c11 * c14)
            * (c21 + c22 - c23 - c24)
            * (c31 - c32 + c33 - c34)
        )
        denom = n1 * (n1 - 1) * n2 * n3

        valid_mask = (n1 >= 2) & (n2 >= 1) & (n3 >= 1)
        result = _masked_ratio(valid_mask, numer, denom)

    return result


def _pi2_single(counts: cp.ndarray, n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Compute π₂ for single population."""
    c1, c2, c3, c4 = counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]
    n = n_valid if n_valid is not None else cp.sum(counts, axis=1)

    s12 = c1 + c2
    s13 = c1 + c3
    s24 = c2 + c4
    s34 = c3 + c4

    term_a = s12 * s13 * s24 * s34
    term_b = c1 * c4 * (-1 + c1 + 3 * c2 + 3 * c3 + c4)
    term_c = c2 * c3 * (-1 + 3 * c1 + c2 + c3 + 3 * c4)

    numer = term_a - term_b - term_c
    denom = n * (n - 1) * (n - 2) * (n - 3)

    valid_mask = n >= 4
    result = _masked_ratio(valid_mask, numer, denom)

    return result


def _pi2_multi(counts: cp.ndarray,
               populations: Tuple[int, int, int, int],
               n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Compute the symmetrized pi2 for a population index pattern.

    pi2 is invariant under swapping its two loci and under swapping the two
    populations within a locus, so the named statistic is the raw
    per-arrangement term averaged over that symmetry orbit (or NaN when the
    whole orbit is undefined). Matches the fused pipeline, which sums the
    same orbit one layer up in ``generate_stat_specs``.
    """
    from .ld_pipeline import weighted_nanmean
    i, j, k, l = populations
    orbit = {(i, j, k, l), (i, j, l, k), (j, i, k, l), (j, i, l, k),
             (k, l, i, j), (l, k, i, j), (k, l, j, i), (l, k, j, i)}
    terms = [_pi2_single_term(counts, cfg, n_valid) for cfg in orbit]
    return weighted_nanmean([1.0 / len(orbit)] * len(orbit), terms)


def _pi2_single_term(counts: cp.ndarray,
                     populations: Tuple[int, int, int, int],
                     n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Raw (un-symmetrized) pi2 term for one population arrangement.

    Returns the single index term for ``(i, j, k, l)`` -- locus A between
    pops i, j and locus B between pops k, l. ``_pi2_multi`` averages this
    over the arrangement's symmetry orbit to form the named statistic.
    """
    i, j, k, l = populations

    def get_pop_data(pop_idx):
        return _get_pop_data(counts, n_valid, pop_idx)

    # Count how many times each population index appears
    pop_list = [i, j, k, l]
    pop_counts = {}
    for p in pop_list:
        pop_counts[p] = pop_counts.get(p, 0) + 1
    n_unique = len(pop_counts)
    max_count = max(pop_counts.values())

    if n_unique == 1:
        # All same population
        return _pi2_single(counts[:, i*4:(i+1)*4], _pop_n_valid(n_valid, i))

    elif max_count == 3:
        # Three same, one different -- normalize to (single, triple, triple, triple)
        triple_pop = [p for p, c in pop_counts.items() if c == 3][0]
        single_pop = [p for p, c in pop_counts.items() if c == 1][0]
        result = _pi2_iiij(counts, (single_pop, triple_pop, triple_pop, triple_pop), n_valid)

    elif i == j and k == l:
        # pi2(i,i,k,k): the raw term, locus A drawn from pop i and locus B
        # from pop k. _pi2_multi averages it with the locus-swapped term.
        c11, c12, c13, c14, n1 = get_pop_data(i)
        c21, c22, c23, c24, n2 = get_pop_data(k)

        numer = (c11 + c12) * (c13 + c14) * (c21 + c23) * (c22 + c24)

        denom = n1 * (n1 - 1) * n2 * (n2 - 1)

        valid_mask = (n1 >= 2) & (n2 >= 2)
        result = _masked_ratio(valid_mask, numer, denom)

    elif i == j and k != l:
        # pi2(i,i,k,l) type -- handles both 2 and 3 distinct populations
        result = _pi2_iikl(counts, populations, n_valid)

    elif i != j and k == l:
        # pi2(i,j,k,k) type
        result = _pi2_ijkk(counts, populations, n_valid)

    elif (i == k and j == l) or (i == l and j == k):
        # pi2(i,j,i,j) or pi2(i,j,j,i) type
        c11, c12, c13, c14, n1 = get_pop_data(i)
        c21, c22, c23, c24, n2 = get_pop_data(j)

        numer = (
            ((c12 + c14) * (c13 + c14) * (c21 + c22) * (c21 + c23)) / 4.0
            + ((c11 + c13) * (c13 + c14) * (c21 + c22) * (c22 + c24)) / 4.0
            + ((c11 + c12) * (c12 + c14) * (c21 + c23) * (c23 + c24)) / 4.0
            + ((c11 + c12) * (c11 + c13) * (c22 + c24) * (c23 + c24)) / 4.0
            + (
                -(c12 * c13 * c21)
                + c14 * c21
                - c12 * c14 * c21
                - c13 * c14 * c21
                - c14 ** 2 * c21
                - c14 * c21 ** 2
                + c13 * c22
                - c11 * c13 * c22
                - c13 ** 2 * c22
                - c11 * c14 * c22
                - c13 * c14 * c22
                - c13 * c21 * c22
                - c14 * c21 * c22
                - c13 * c22 ** 2
                + c12 * c23
                - c11 * c12 * c23
                - c12 ** 2 * c23
                - c11 * c14 * c23
                - c12 * c14 * c23
                - c12 * c21 * c23
                - c14 * c21 * c23
                - c11 * c22 * c23
                - c14 * c22 * c23
                - c12 * c23 ** 2
                + c11 * c24
                - c11 ** 2 * c24
                - c11 * c12 * c24
                - c11 * c13 * c24
                - c12 * c13 * c24
                - c12 * c21 * c24
                - c13 * c21 * c24
                - c11 * c22 * c24
                - c13 * c22 * c24
                - c11 * c23 * c24
                - c12 * c23 * c24
                - c11 * c24 ** 2
            ) / 4.0
        )

        denom = n1 * (n1 - 1) * n2 * (n2 - 1)
        valid_mask = (n1 >= 2) & (n2 >= 2)
        result = _masked_ratio(valid_mask, numer, denom)

    else:
        if n_unique == 4:
            result = _pi2_all_different(counts, populations, n_valid)
        elif n_unique == 3:
            result = _pi2_shared_pop(counts, populations, n_valid)
        else:
            # Unreachable: n_unique in {1, 2} is always caught by an
            # earlier branch above, given 4 population slots.
            result = cp.full_like(get_pop_data(0)[4], cp.nan, dtype=cp.float64)

    return result


def _pi2_iiij(counts: cp.ndarray,
              populations: Tuple[int, int, int, int],
              n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Helper for pi2(i,j,j,j) configurations."""
    i, j, k, l = populations

    def get_pop_data(pop_idx):
        return _get_pop_data(counts, n_valid, pop_idx)

    # For pi2(i,j,j,j) where j==k==l and i!=j
    c11, c12, c13, c14, n1 = get_pop_data(j)  # The population that appears 3 times
    c21, c22, c23, c24, n2 = get_pop_data(i)  # The population that appears once

    # From moments _pi2_iiij formula
    numer = (
        -((c11 + c12) * c14 * (c21 + c23))
        - (c12 * (c13 + c14) * (c21 + c23))
        + ((c11 + c12) * (c12 + c14) * (c13 + c14) * (c21 + c23))
        + ((c11 + c12) * (c13 + c14) * (-2 * c22 - 2 * c24))
        + ((c11 + c12) * c14 * (c22 + c24))
        + (c12 * (c13 + c14) * (c22 + c24))
        + ((c11 + c12) * (c11 + c13) * (c13 + c14) * (c22 + c24))
    ) / 2.0

    denom = n2 * n1 * (n1 - 1) * (n1 - 2)
    valid_mask = (n1 >= 3) & (n2 >= 1)

    result = _masked_ratio(valid_mask, numer, denom)

    return result


def _pi2_iikl(counts: cp.ndarray,
              populations: Tuple[int, int, int, int],
              n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Helper for pi2(i,i,k,l) configurations."""
    i, j, k, l = populations

    def get_pop_data(pop_idx):
        return _get_pop_data(counts, n_valid, pop_idx)

    # Get all unique populations involved
    unique_pops = list(set([i, k, l]))

    if len(unique_pops) == 2:  # Cases like (0,0,0,1) -- delegate to _pi2_iiij
        pop_minor = k if k != i else l
        result = _pi2_iiij(counts, (pop_minor, i, i, i), n_valid)
    else:
        # 3 distinct populations: pi2(i,i,j,k) where i,j,k all different
        # cs1 = counts[i], cs2 = counts[k], cs3 = counts[l]
        c11, c12, c13, c14, n1 = get_pop_data(i)
        c21, c22, c23, c24, n2 = get_pop_data(k)
        c31, c32, c33, c34, n3 = get_pop_data(l)

        numer = (
            (c11 + c12)
            * (c13 + c14)
            * (c22 * (c31 + c33) + c24 * (c31 + c33) + (c21 + c23) * (c32 + c34))
        ) / 2.0

        denom = n1 * (n1 - 1) * n2 * n3
        valid_mask = (n1 >= 2) & (n2 >= 1) & (n3 >= 1)
        result = _masked_ratio(valid_mask, numer, denom)

    return result


def _pi2_ijkk(counts: cp.ndarray,
              populations: Tuple[int, int, int, int],
              n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Helper for pi2(i,j,k,k) configurations."""
    i, j, k, l = populations

    def get_pop_data(pop_idx):
        return _get_pop_data(counts, n_valid, pop_idx)

    # From moments: pi2(i,j,k,k) where pop3 == pop4
    c11, c12, c13, c14, n1 = get_pop_data(k)  # pop3/pop4 (k)
    c21, c22, c23, c24, n2 = get_pop_data(i)  # pop1 (i)

    # Special case: if j == k, cs3 is the same as cs1
    if j == k:
        c31, c32, c33, c34, n3 = c11, c12, c13, c14, n1
    else:
        c31, c32, c33, c34, n3 = get_pop_data(j)  # pop2 (j)

    # From moments formula
    numer = (
        (c11 + c13)
        * (c12 + c14)
        * (c23 * (c31 + c32) + c24 * (c31 + c32) + (c21 + c22) * (c33 + c34))
    ) / 2.0

    denom = n1 * (n1 - 1) * n2 * n3
    valid_mask = (n1 >= 2) & (n2 >= 1) & (n3 >= 1)

    result = _masked_ratio(valid_mask, numer, denom)

    return result


def _pi2_shared_pop(counts: cp.ndarray,
                    populations: Tuple[int, int, int, int],
                    n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Helper for pi2 with one population shared between pairs.

    Handles pi2(i,j,i,k), pi2(i,j,k,i), pi2(i,j,j,k), pi2(i,j,k,j)
    where exactly one population appears in both the first and second pair.
    """
    i, j, k, l = populations

    def get_pop_data(pop_idx):
        return _get_pop_data(counts, n_valid, pop_idx)

    # Map to canonical form: cs1 = shared pop, cs2 = other from first pair,
    # cs3 = other from second pair
    if i == k:      # pi2(i,j;i,l)
        shared, other1, other2 = i, j, l
    elif i == l:    # pi2(i,j;k,i)
        shared, other1, other2 = i, j, k
    elif j == k:    # pi2(i,j;j,l)
        shared, other1, other2 = j, i, l
    elif j == l:    # pi2(i,j;k,j)
        shared, other1, other2 = j, i, k
    else:
        # Unreachable: callers only reach _pi2_shared_pop for a population
        # pattern with exactly one shared index between the two pairs.
        n1 = get_pop_data(0)[4]
        return cp.full_like(n1, cp.nan, dtype=cp.float64)

    c11, c12, c13, c14, n1 = get_pop_data(shared)
    c21, c22, c23, c24, n2 = get_pop_data(other1)
    c31, c32, c33, c34, n3 = get_pop_data(other2)

    numer = (
        c14 ** 2 * (c21 + c22) * (c31 + c33)
        + c12 ** 2 * (c23 + c24) * (c31 + c33)
        + (-1 + c11 + c13) * (c13 * (c21 + c22) + c11 * (c23 + c24)) * (c32 + c34)
        + c14
        * (
            c11 * (c23 + c24) * (c31 + c33)
            + c21
            * (
                (-1 + c13) * c31
                + c13 * c32
                - c33
                + c13 * c33
                + c13 * c34
                + c11 * (c32 + c34)
            )
            + c22
            * (
                (-1 + c13) * c31
                + c13 * c32
                - c33
                + c13 * c33
                + c13 * c34
                + c11 * (c32 + c34)
            )
        )
        + c12
        * (
            c14 * (c21 + c22 + c23 + c24) * (c31 + c33)
            + c13
            * (c21 * (c31 + c33) + c22 * (c31 + c33) + (c23 + c24) * (c32 + c34))
            + (c23 + c24) * ((-1 + c11) * c31 - c33 + c11 * (c32 + c33 + c34))
        )
    ) / 4.0

    denom = n1 * (n1 - 1) * n2 * n3
    valid_mask = (n1 >= 2) & (n2 >= 1) & (n3 >= 1)
    result = _masked_ratio(valid_mask, numer, denom)
    return result


def _pi2_all_different(counts: cp.ndarray,
                       populations: Tuple[int, int, int, int],
                       n_valid: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Helper for pi2(i,j,k,l) where all 4 populations are different."""
    i, j, k, l = populations

    def get_pop_data(pop_idx):
        return _get_pop_data(counts, n_valid, pop_idx)

    c11, c12, c13, c14, n1 = get_pop_data(i)
    c21, c22, c23, c24, n2 = get_pop_data(j)
    c31, c32, c33, c34, n3 = get_pop_data(k)
    c41, c42, c43, c44, n4 = get_pop_data(l)

    numer = (
        ((c13 + c14) * (c21 + c22) * (c32 + c34) * (c41 + c43)) / 4.0
        + ((c11 + c12) * (c23 + c24) * (c32 + c34) * (c41 + c43)) / 4.0
        + ((c13 + c14) * (c21 + c22) * (c31 + c33) * (c42 + c44)) / 4.0
        + ((c11 + c12) * (c23 + c24) * (c31 + c33) * (c42 + c44)) / 4.0
    )

    denom = n1 * n2 * n3 * n4
    valid_mask = (n1 >= 1) & (n2 >= 1) & (n3 >= 1) & (n4 >= 1)
    result = _masked_ratio(valid_mask, numer, denom)
    return result
