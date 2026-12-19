import copy

import cupy as cp
import numpy as np
import allel
import tskit
import warnings
from collections import Counter, OrderedDict

from .accessible import (AccessibleMask, _called_sites_mask, _data_contig, resolve_accessible_mask,
                         slice_fields)
from .zarr_io import _distinct_contigs, parse_region, stored_phase, stored_polarized
from ._warnings import _phase_dependent, _warn_unphased


def _classify_vcf_qc_tags(path, tags):
    """Decide INFO vs FORMAT for each bare tag using the VCF header.

    ``allel.read_vcf`` will happily materialize a ``variants/<tag>``
    placeholder of object dtype when no INFO declaration exists, which
    silently shadows the real FORMAT array. Inspecting the header up
    front lets us request the right path the first time.

    Returns ``(known, unknown)`` where ``known`` maps tag ->
    ``'variants/<tag>'`` or ``'calldata/<tag>'`` for tags declared in
    the header, and ``unknown`` is the list of tags absent from both
    INFO and FORMAT sections.
    """
    headers = allel.read_vcf_headers(path)
    info_keys = set(getattr(headers, 'infos', {}) or {})
    format_keys = set(getattr(headers, 'formats', {}) or {})
    known = {}
    unknown = []
    for tag in tags:
        if tag in info_keys:
            known[tag] = f'variants/{tag}'
        elif tag in format_keys:
            known[tag] = f'calldata/{tag}'
        else:
            unknown.append(tag)
    return known, unknown


def _build_read_vcf_fields(known_paths):
    """Build the explicit field list for ``allel.read_vcf``.

    ``known_paths`` is the iterable of ``variants/<tag>`` /
    ``calldata/<tag>`` strings returned by ``_classify_vcf_qc_tags``;
    only paths actually declared in the VCF header are passed through
    so we don't end up with ghost object-dtype arrays.
    """
    out = ['samples', 'variants/POS', 'variants/CHROM', 'calldata/GT']
    out.extend(known_paths)
    return out


def _resolve_qc_fields_vcf(callset, tag_to_path, unknown):
    """Pull QC fields out of a scikit-allel callset using known paths.

    ``tag_to_path`` is the mapping from ``_classify_vcf_qc_tags``;
    ``unknown`` is its sibling list of tags missing from both INFO and
    FORMAT sections. Tags whose value array is empty (e.g. the read
    skipped the FORMAT due to an unsupported dtype) are demoted to
    ``unknown`` so the warning is honest about what was lost.
    """
    out = {}
    missing = list(unknown)
    for tag, path in tag_to_path.items():
        if path not in callset:
            missing.append(tag)
            continue
        arr = np.asarray(callset[path])
        if arr.size == 0:
            # scikit-allel sometimes emits an empty array when it
            # decides the declared type isn't decodable; treat that
            # the same as "field missing".
            missing.append(tag)
            continue
        out[tag] = arr
    if missing:
        warnings.warn(
            f"VCF quality fields not found and dropped: {missing}",
            stacklevel=3,
        )
    return out


#: Fraction of free GPU memory the eager matrix is allowed to consume
#: before ``streaming='auto'`` falls back to streaming. 0.5 leaves room
#: for the haplotype matrix plus the working memory each statistic kernel
#: needs (windowed scatter buffers, pairwise outputs, etc.).
STREAMING_AUTO_EAGER_FRACTION = 0.5


# Largest coordinate tabix accepts; stands in for an open end.
_TABIX_MAX_POS = 2**31 - 1


def _tabix_region(chrom, start, stop):
    """Render parsed bounds as the ``'chrom'`` or ``'chrom:start-end'``
    string tabix and scikit-allel accept: no thousands separators and no
    open bounds. ``stop`` is half-open, as ``parse_region`` returns it."""
    if chrom is None:
        raise ValueError(
            "a VCF region needs a chromosome, e.g. 'chr1:1000-2000'")
    if start is None and stop is None:
        return chrom
    end = _TABIX_MAX_POS if stop is None else stop - 1
    return f"{chrom}:{1 if start is None else start}-{end}"


_TS_LAYOUT_HINT = ("Simplify to the sample nodes you want, or build the "
                   "matrix by hand.")


def _ts_row_order(ts):
    """``(order, paired)``: the sample-node row order ``from_ts`` uses, and
    whether adjacent rows pair into individuals.

    tskit does not promise that an individual's nodes sit together in
    ``ts.samples()`` (``simplify`` renumbers freely), and the statistics
    that rebuild individuals from adjacent rows have no other way to know.
    ``order`` is ``None`` whenever the default decode order already serves:
    nothing in the input defines a pairing (no individuals, or one sample
    node each; ``paired`` is False), or the grouped order equals
    ``ts.samples()`` anyway. Individuals with no sample nodes own no rows;
    non-sample nodes inside an individual are ignored.
    """
    samples = ts.samples()
    owner = ts.nodes_individual[samples]
    per_individual = np.bincount(owner[owner != tskit.NULL],
                                 minlength=ts.num_individuals)
    if (per_individual <= 1).all():
        return None, False
    if (owner == tskit.NULL).any():
        raise ValueError(
            "from_ts cannot lay out rows by individual: sample node "
            f"{samples[owner == tskit.NULL][0]} belongs to no individual while "
            f"others do. {_TS_LAYOUT_HINT}")
    bad = np.flatnonzero((per_individual > 0) & (per_individual != 2))
    if bad.size:
        from ._warnings import ISSUE_URL
        raise ValueError(
            "from_ts needs the same number of sample nodes, one or two, for "
            f"every individual; individual {bad[0]} has {per_individual[bad[0]]}. "
            f"{_TS_LAYOUT_HINT} A tree sequence must be all haploid or all "
            f"diploid; mixed and polyploid input is not yet supported (see "
            f"{ISSUE_URL}).")
    # Node id order within an individual is the order individual.nodes reports
    # and the order write_vcf emits alleles in, so from_ts and from_vcf of the
    # VCF written from the same tree sequence produce identical rows.
    order = samples[np.lexsort((samples, owner))]
    if np.array_equal(order, samples):
        return None, True
    return order, True


def _decide_streaming_mode(zarr_path, region, streaming, pop_assignment,
                           free_gpu_bytes=None,
                           fraction=STREAMING_AUTO_EAGER_FRACTION):
    """Pick ``'eager'`` vs ``'streaming'`` based on the projected matrix size.

    Returns ``(mode, source)``. ``source`` is a
    ``ZarrGenotypeSource`` already opened for the size probe and
    handed off to the streaming reader; ``None`` means the caller
    should open its own store. Three cases produce
    ``(mode='eager', source=None)``:

    * the matrix fits in free GPU memory at the requested
      ``fraction`` budget,
    * the store is a scikit-allel layout (the streaming reader is
      VCZ-only, so there's no source to hand off),
    * the store path / layout couldn't be opened at all and the
      caller's eager path will surface a more actionable error.

    ``free_gpu_bytes`` is exposed for tests; typical invocation will leave
    it None to let ``cp.cuda.Device().mem_info`` provide it.
    """
    import zarr
    from .zarr_io import detect_zarr_layout
    try:
        store = zarr.open_group(zarr_path, mode="r")
        layout = detect_zarr_layout(store)
    except (FileNotFoundError, KeyError, ValueError):
        # Store path is missing, missing required arrays, or has an
        # unrecognized layout. Don't raise here -- return 'eager' so the
        # caller proceeds into ``read_genotypes`` and its layout-specific
        # checks emit a more actionable error for the user.
        return "eager", None
    if layout != "vcz":
        return "eager", None

    from .zarr_source import ZarrGenotypeSource
    source = ZarrGenotypeSource(zarr_path, region=region,
                                pop_assignment=False)
    eager_bytes = int(source.num_variants) * int(source.num_haplotypes)

    if free_gpu_bytes is None:
        import cupy as _cp
        free_gpu_bytes = int(_cp.cuda.Device().mem_info[0])

    if eager_bytes <= fraction * free_gpu_bytes:
        return "eager", None
    if streaming == "never":
        raise MemoryError(
            f"streaming='never' but the full matrix would be "
            f"{eager_bytes / 1e9:.1f} GB on a device with "
            f"{free_gpu_bytes / 1e9:.1f} GB free (limit: "
            f"{fraction:.0%}). Use streaming='auto' or 'always' to "
            f"return a StreamingHaplotypeMatrix instead."
        )
    return "streaming", source


# Bytes of haplotype rows that a blockwise read copies at one time.
_ROW_BLOCK_BYTES = 256 * 1024 ** 2


def _bp_grid_bounds(matrix, positions=None):
    """Bounds of the bp window grid.

    The matrix's chromosome coordinates win when set; the first and last
    variant are the fallback. Every windowed engine anchors with this one
    rule, so they all tile the same grid for the same matrix -- anchoring
    at the first variant instead would shift every window of a region- or
    subset-derived matrix whose chrom_start sits before its first variant.
    ``positions`` defaults to ``matrix.positions``, read only when a
    bound is unset.
    """
    if positions is None and (matrix.chrom_start is None or matrix.chrom_end is None):
        positions = matrix.positions
    chrom_start = (int(matrix.chrom_start) if matrix.chrom_start is not None
                   else int(positions[0]))
    chrom_end = (int(matrix.chrom_end) if matrix.chrom_end is not None
                 else int(positions[-1]))
    return chrom_start, chrom_end


def _total_sites_share(matrix, starts, stops):
    """Each range's share of ``matrix.n_total_sites``.

    With no mask, ``n_total_sites`` is a count for the whole region with
    no positions, so each range gets it in proportion to the bases it
    covers inside ``[chrom_start, chrom_end]`` (both inclusive). Shares
    of ranges that tile the region add up to ``n_total_sites``.
    """
    lo, hi = _bp_grid_bounds(matrix)
    starts = np.clip(np.asarray(starts, dtype=np.float64), lo, hi + 1)
    stops = np.clip(np.asarray(stops, dtype=np.float64), lo, hi + 1)
    return np.maximum(stops - starts, 0) * (matrix.n_total_sites / (hi - lo + 1))


def _as_allele_codes(values):
    """``values`` as the int8 allele codes a HaplotypeMatrix stores.

    The kernels and every loader work on int8 codes (0 is the reference or
    ancestral allele, 1, 2, ... the others, negative values missing). A
    wider integer array, such as tskit's int32 genotype matrix, would hold
    the same codes in four or eight times the memory, so it is cast after
    a check that every code fits. int8 input is returned unchanged.
    """
    if values.dtype == np.int8:
        return values
    if values.dtype.kind not in "biu":
        raise TypeError(
            f"haplotypes must be an integer array of allele codes; got {values.dtype}")
    if values.size and (int(values.min()) < -128 or int(values.max()) > 127):
        raise ValueError(
            "haplotypes hold an allele code outside the int8 range [-128, 127]")
    return values.astype(np.int8)


class HaplotypeMatrix:
    """Haplotype matrix for population genetics analysis.

    Stores haplotype data with variant positions and population labels.
    Supports GPU-accelerated computation of diversity, divergence,
    selection, and LD statistics.

    Phasing
    -------
    The ``phased`` flag records whether the haplotype rows represent true
    phased haplotypes or not.  It defaults to ``False`` on the raw
    constructor and on ``from_vcf``, and to ``True`` on ``from_ts``
    (tree-sequence haplotypes are phased by definition). ``to_zarr``
    saves it in the store, and ``from_zarr`` gives it back (``False``
    for a store with no record). No loader inspects the input's phase. Use ``set_phased()`` or
    ``set_unphased()`` to change it after construction. Phase-dependent statistics emit
    ``UnphasedDataWarning`` on an unphased matrix; see the "Phasing" page
    of the documentation.

    Row order
    ---------
    Rows are gametes, and for diploid data the two gametes of one sample are
    adjacent: sample ``i`` owns rows ``2i`` and ``2i + 1``. Every loader
    produces this order and every consumer that reconstructs individuals --
    ``GenotypeMatrix.from_haplotype_matrix``,
    ``divergence.fst_weir_cockerham`` (scalar and windowed),
    ``diversity.heterozygosity_observed``,
    ``diversity.inbreeding_coefficient`` and genotype-mode LD -- assumes
    it. ``sample_sets`` therefore lists both gametes of each member, e.g.
    sample 3 contributes ``[6, 7]``.

    Polarization
    ------------
    The statistics of a derived state (the unfolded SFS, ``theta_h``,
    Fay and Wu's H, ``ihs``, ...) read allele code 0 as the ancestral
    allele. The ``polarized`` flag records whether that is true of the
    matrix. It defaults to ``False`` on the raw constructor and on
    ``from_vcf``, where code 0 is REF, and is ``True`` from ``from_ts`` and
    after a recode by ``ancestral=`` or ``polarize``. ``to_zarr`` saves it,
    and ``from_zarr`` gives it back. Use ``set_polarized()`` to declare
    that code 0 already is ancestral. Those statistics emit
    ``UnpolarizedDataWarning`` on a matrix that is not marked.

    Ploidy
    ------
    ``ploidy`` is the number of rows per sample: 2 for the layout above, or
    1 when each row is one sample (haploid data). It defaults to 2. A
    haploid store loads with ``ploidy=1`` through ``from_zarr``, and
    ``from_ts`` gives ``ploidy=1`` for a tree sequence with no individuals
    or with one sample node per individual, whose rows keep
    ``ts.samples()`` order. ``samples`` and the sample axis of per-genotype
    ``fields`` have one entry per sample, so ``num_haplotypes / ploidy``
    entries. The consumers above raise on a ``ploidy=1`` matrix, which
    always counts as phased; ``to_zarr`` writes the store with the
    matrix's ploidy. Assign ``matrix.ploidy`` to declare a different
    layout.

    Statistics that treat rows as independent gametes are unaffected by the
    order; only the ones above pair rows.

    Parameters
    ----------
    genotypes : ndarray, shape (n_haplotypes, n_variants)
        Allele codes: 0 for the reference (or ancestral) allele, 1, 2, ...
        for the others, -1 for a missing call. Stored as int8; any other
        integer or boolean array is cast after a check that every code is
        in [-128, 127], and a float array raises ``TypeError``.
    positions : ndarray, shape (n_variants,)
        Variant positions.
    chrom_start, chrom_end : int, optional
        Chromosome boundaries for span normalization.
    sample_sets : dict, optional
        Maps population names to lists of haplotype indices.
    n_total_sites : int, optional
        Total callable sites for span normalization.
    samples : list, optional
        Sample names, one for each ``ploidy`` rows.
    accessible_mask : AccessibleMask, optional
        Genome accessibility mask.
    ploidy : int
        Haplotype rows per sample, 1 or 2 (default 2). See "Ploidy" above.
    polarized : bool
        Whether allele code 0 is the ancestral allele (default False). See
        "Polarization" above.
    """
    def __init__(self,
                 genotypes,
                 positions,
                 chrom_start: int = None,
                 chrom_end: int = None,
                 sample_sets: dict = None,
                 n_total_sites: int = None,
                 samples: list = None,
                 accessible_mask=None,
                 fields: dict = None,
                 allow_empty: bool = False,
                 phased: bool = False,
                 ploidy: int = 2,
                 polarized: bool = False,
                ):
        # ``allow_empty`` is set only by the streaming chunk builder, which
        # yields zero-variant chunks over empty regions (e.g. an acrocentric
        # arm) so windowed analysis can emit their windows. Eager callers keep
        # the non-empty invariant every eager kernel relies on.
        if not allow_empty:
            if genotypes.size == 0:
                raise ValueError("genotypes cannot be empty")
            if positions.size == 0:
                raise ValueError("positions cannot be empty")
        if not isinstance(genotypes, (np.ndarray, cp.ndarray)):
            raise ValueError("genotypes must be a numpy or cupy array")
        if not isinstance(positions, (np.ndarray, cp.ndarray)):
            raise ValueError("positions must be a numpy or cupy array")

        if isinstance(genotypes, cp.ndarray):
            self._device = 'GPU'
            if isinstance(positions, np.ndarray):
                positions = cp.array(positions)
        else:
            self._device = 'CPU'
            if isinstance(positions, cp.ndarray):
                positions = positions.get()

        self._haplotypes = _as_allele_codes(genotypes)
        self._positions = positions
        self._accessible_idx = None
        self._hap_filtered = None
        self._pos_filtered = None
        self._accessible_mask = None
        self.chrom_start = chrom_start
        self.chrom_end = chrom_end
        self.sample_sets = sample_sets   # property setter validates
        self.n_total_sites = n_total_sites
        # One name for each ``ploidy`` rows; copied so a derived matrix
        # never shares the caller's list.
        self.samples = copy.copy(samples)
        # Optional per-variant (n_var,) and per-genotype (n_var, n_samples)
        # VCF FORMAT/INFO arrays. Empty dict when no quality fields were
        # requested at load time. Shape disambiguates per-variant vs
        # per-genotype.
        self.fields = dict(fields) if fields else {}
        self._phased = bool(phased)
        self.ploidy = ploidy   # property setter validates
        self._polarized = bool(polarized)

        if accessible_mask is not None and not isinstance(accessible_mask, AccessibleMask):
            accessible_mask = resolve_accessible_mask(
                accessible_mask, chrom_start, chrom_end)
        self.accessible_mask = accessible_mask
        if self._accessible_mask is not None and self.n_total_sites is None:
            self.n_total_sites = self._accessible_bases_in_range()

    def _accessible_bases_in_range(self):
        """Count the accessible bases inside [chrom_start, chrom_end].

        ``chrom_end`` is inclusive, so the half-open count needs one more
        base. A matrix without bounds counts the whole mask.
        """
        if self.chrom_start is not None and self.chrom_end is not None:
            return self._accessible_mask.count_accessible(
                self.chrom_start, self.chrom_end + 1)
        return self._accessible_mask.total_accessible

    @property
    def haplotypes(self):
        if self._accessible_idx is None:
            return self._haplotypes
        if self._hap_filtered is None:
            self._hap_filtered = self._haplotypes[:, self._accessible_idx]
        return self._hap_filtered

    @haplotypes.setter
    def haplotypes(self, value):
        self._haplotypes = _as_allele_codes(value)
        self._hap_filtered = None

    @property
    def positions(self):
        if self._accessible_idx is None:
            return self._positions
        if self._pos_filtered is None:
            self._pos_filtered = self._positions[self._accessible_idx]
        return self._pos_filtered

    @positions.setter
    def positions(self, value):
        self._positions = value
        self._pos_filtered = None

    @property
    def accessible_mask(self):
        return self._accessible_mask

    @accessible_mask.setter
    def accessible_mask(self, mask):
        self._accessible_mask = mask
        if mask is not None:
            pos = self._positions.get() if isinstance(self._positions, cp.ndarray) \
                else np.asarray(self._positions)
            keep = mask.is_accessible_at(pos.astype(int))
            if keep.all():
                self._accessible_idx = None
            else:
                xp = cp if self._device == 'GPU' else np
                self._accessible_idx = xp.asarray(np.where(keep)[0])
        else:
            self._accessible_idx = None
        self._hap_filtered = None
        self._pos_filtered = None

    @property
    def device(self):
        """Returns the current device (CPU or GPU)."""
        return self._device

    @property
    def sample_sets(self):
        """
        Defines groups of haplotypes that belong to populations.

        Returns:
            dict: A dictionary mapping population names to lists of haplotype indices.
                  If _sample_sets was not specified at construction, returns a default
                  dictionary with a single key 'all' containing all haplotype indices.
        """
        if self._sample_sets is None:
            # All haplotypes belong to a single population labeled "all"
            return {"all": list(range(self.haplotypes.shape[0]))}
        return self._sample_sets

    @sample_sets.setter
    def sample_sets(self, sample_sets: dict):
        """
        Set the sample sets.

        Each value must be a list, tuple, or one-dimensional integer
        array of haplotype row numbers within the
        matrix, without duplicates. Lists that do not pair rows into
        individuals are accepted here -- gamete statistics take any list --
        and the statistics that reconstruct individuals warn when they
        meet one. The dict is stored as given, not copied; mutating it
        afterwards is not re-validated.
        """
        if sample_sets is None:
            self._sample_sets = None
            return
        if not isinstance(sample_sets, dict):
            raise ValueError("sample_sets must be a dictionary")
        from ._warnings import check_sample_set_rows
        n_rows = self._haplotypes.shape[0]
        for key, value in sample_sets.items():
            check_sample_set_rows(f"sample_sets[{key!r}]", value, n_rows)
        self._sample_sets = sample_sets

    @property
    def has_accessible_mask(self):
        """Whether an accessible site mask is attached."""
        return self.accessible_mask is not None

    @property
    def ploidy(self):
        """Haplotype rows per sample: 2 (rows ``2i`` and ``2i + 1`` are the
        two copies of sample ``i``) or 1 (each row is one sample)."""
        return self._ploidy

    @ploidy.setter
    def ploidy(self, ploidy):
        if isinstance(ploidy, bool) or ploidy not in (1, 2):
            raise ValueError(f"ploidy must be 1 or 2; got {ploidy!r}")
        self._ploidy = int(ploidy)

    @property
    def phased(self):
        """Whether the haplotype rows represent true phased haplotypes.

        Always True at ``ploidy=1``: a row with one copy per sample is one
        chromosome, so there is no phase to be wrong about.
        """
        return self._phased or self._ploidy == 1

    def set_phased(self):
        """Mark this matrix as phased.  Returns ``self``."""
        self._phased = True
        return self

    def set_unphased(self):
        """Mark this matrix as unphased.  Returns ``self``."""
        self._phased = False
        return self

    @property
    def polarized(self):
        """Whether allele code 0 is the ancestral allele at every site."""
        return self._polarized

    def set_polarized(self):
        """Mark this matrix as polarized: code 0 already is the ancestral
        allele. Changes no allele code; ``polarize`` recodes. Returns
        ``self``."""
        self._polarized = True
        return self

    def set_unpolarized(self):
        """Mark this matrix as not polarized.  Returns ``self``."""
        self._polarized = False
        return self

    def set_accessible_mask(self, mask_or_path, chrom=None):
        """Attach an accessible site mask (non-destructive).

        The mask filters which variants are visible through the haplotypes
        and positions properties. Original data is preserved and a different
        mask can be applied later. Returns self for chaining.

        Parameters
        ----------
        mask_or_path : str, path-like, numpy.ndarray, or AccessibleMask
            If a string/path, treated as a BED file path defining accessible
            regions. If an ndarray, wrapped as an AccessibleMask with offset
            equal to chrom_start: element 0 is chrom_start, unlike the
            ``is_accessible`` argument of statistics, whose element 0 is
            position 1. If already an AccessibleMask, assigned
            directly.
        chrom : str, optional
            Chromosome name to extract from the BED file. Required when the
            BED file has more than one contig (otherwise ValueError); a
            one-contig BED needs none.

        Returns
        -------
        self
            For method chaining.
        """
        # The property setter handles _accessible_idx and cache invalidation
        self.accessible_mask = resolve_accessible_mask(
            mask_or_path, self.chrom_start, self.chrom_end, chrom)
        # n_total_sites is the BED-accessible-base count within the
        # analysis range [chrom_start, chrom_end]. The mask itself may
        # span more (we widen it to avoid losing bases inside the range
        # when chrom_end < BED max), but only in-range bases count toward
        # the per-base normalization denominator.
        self.n_total_sites = self._accessible_bases_in_range()
        return self

    def remove_accessible_mask(self):
        """Remove the accessible mask, restoring all original variants.

        Returns self for chaining.
        """
        self.accessible_mask = None  # setter clears _accessible_idx and caches
        self.n_total_sites = None
        return self

    @property
    def has_invariant_info(self):
        """Whether invariant site information is available for span normalization."""
        return self.n_total_sites is not None

    @property
    def n_callable_sites(self):
        """Total callable sites in the analysis universe.

        Alias for ``n_total_sites``. When an accessible mask is set, this is
        the accessible bases in [chrom_start, chrom_end]; a VCF loaded with
        ``include_invariant=True`` gets a mask of its record positions, so
        this is its count of called bases. Without a mask, it is the value
        given at construction (``from_ts(include_invariant=True)`` gives the
        sequence length), else None.

        This is the denominator for per-base span normalization, and
        ``n_callable_sites = n_segregating_sites + n_invariant_sites``.
        """
        return self.n_total_sites

    @property
    def n_segregating_sites(self):
        """Number of polymorphic sites in the matrix.

        Counts sites with at least two distinct alleles present among the
        non-missing haplotypes.
        """
        from ._memutil import allele_counts
        ac, _ = allele_counts(cp.asarray(self.haplotypes))
        is_variant = (ac > 0).sum(axis=1) >= 2
        return int(cp.sum(is_variant))

    @property
    def n_invariant_sites(self):
        """Number of invariant sites in the callable span, or None if unknown.

        Computed as ``n_callable_sites - n_segregating_sites``. The matrix may
        physically contain fewer than ``n_callable_sites`` rows (e.g. for a
        variants-only VCF the matrix has only the polymorphic rows and the
        rest are implied invariants from the accessible-mask span); in that
        case the returned count includes those implied invariants.

        Note that ``num_variants`` (matrix row count) is generally not equal
        to ``n_segregating_sites`` and not equal to ``n_callable_sites`` --
        it is just the physical matrix length.
        """
        if self.n_total_sites is None:
            return None
        return self.n_total_sites - self.n_segregating_sites

    def transfer_to_gpu(self):
        """Transfer data from CPU to GPU."""
        if self.device == 'CPU':
            self._haplotypes = cp.asarray(self._haplotypes)
            self._positions = cp.asarray(self._positions)
            if self._accessible_idx is not None:
                self._accessible_idx = cp.asarray(self._accessible_idx)
            self._hap_filtered = None
            self._pos_filtered = None
            self._device = 'GPU'

    def transfer_to_cpu(self):
        """Transfer data from GPU to CPU."""
        if self.device == 'GPU':
            self._haplotypes = np.asarray(self._haplotypes.get())
            self._positions = np.asarray(self._positions.get())
            if self._accessible_idx is not None:
                self._accessible_idx = np.asarray(self._accessible_idx.get())
            self._hap_filtered = None
            self._pos_filtered = None
            self._device = 'CPU'

    @classmethod
    def from_vcf(cls, path: str, region: str = None,
                 samples: list = None, include_invariant: bool = False,
                 accessible_bed: str = None, fields: list = None,
                 phased: bool = False, ancestral: str = None,
                 ancestral_lowercase_known: bool = True,
                 polarized: bool = False):
        """Construct a HaplotypeMatrix from a VCF file.

        Parameters
        ----------
        path : str
            Path to VCF/BCF file (optionally gzipped + tabix-indexed).
        region : str, optional
            Genomic region to load: 'chrom', 'chrom:start', or
            'chrom:start-end', e.g. 'chr1:1000000-2000000'. Both ends
            are inclusive, as in samtools. Requires the VCF to be
            bgzipped and tabix-indexed. A VCF with more than one contig
            raises ``ValueError`` unless this narrows it to one.
        samples : list of str, optional
            Subset of samples to load. If None, loads all samples. Kept in
            VCF header order, not the order of this list; a name absent
            from the header only warns (from scikit-allel) and is dropped.
        include_invariant : bool
            If True, the VCF has a record for each called base, invariant
            sites included. The positions of the records become the
            accessible mask, so per-base statistics divide by the called
            bases of each window and of the whole region
            (``n_total_sites``). With ``accessible_bed`` too, only records
            in the BED count.
        accessible_bed : str, optional
            Path to a BED file defining accessible/callable regions.
        fields : list of str, optional
            VCF FORMAT/INFO tags to load alongside GT (e.g. ``['GQ', 'DP', 'MQ']``).
            Each tag is auto-resolved: INFO matches land in
            ``hm.fields[tag]`` as a ``(n_var,)`` array, FORMAT matches as a
            ``(n_var, n_samples)`` array. Tags missing from the VCF are
            warned and dropped silently.

        phased : bool
            Whether the data are phased haplotypes.  Default ``False``:
            the loader does not inspect the VCF phase bit.
        ancestral : str, optional
            INFO tag that holds the ancestral allele of each site, for
            example ``'AA'``. The allele codes are then recoded so that code
            0 is the ancestral allele: at a site where it is an ALT allele,
            that allele's code and code 0 change places. Sites with no known
            ancestral allele (an empty value, or one that is none of the
            site's alleles, such as ``.`` or ``N``) are dropped with an
            ``UnknownAncestralWarning``. Without it, code 0 is the REF
            allele, and the statistics that read a derived state (the
            unfolded SFS, ``theta_h``, Fay and Wu's H, ``ihs``, ...) take
            REF as ancestral.
            The reader takes at most three ALT alleles per site, so a
            later ALT allele as the ancestral state counts as unknown.
        ancestral_lowercase_known : bool
            Many files write a low-confidence ancestral call in lower
            case. True (default) reads it as known, False as unknown.
        polarized : bool
            Whether allele code 0 (REF) already is the ancestral allele at
            every site. Default ``False``. ``ancestral=`` makes it true by
            a recode; this argument only declares it.

        Returns
        -------
        HaplotypeMatrix
            Haplotype data with sample names stored.

        Raises
        ------
        ValueError
            If ``path`` has variants on more than one contig and
            ``region`` does not narrow it to one.
        """
        from ._warnings import _maybe_memory_warn
        _maybe_memory_warn(path, region=region)
        # scikit-allel accepts 'chrom' and 'chrom:start-end' but not an
        # open end or thousands separators, so the samtools forms are
        # parsed once here and re-rendered.
        chrom, start, stop = parse_region(region)
        if region is not None:
            region = _tabix_region(chrom, start, stop)
        if fields:
            tag_to_path, unknown_tags = _classify_vcf_qc_tags(path, fields)
            read_fields = _build_read_vcf_fields(tag_to_path.values())
        else:
            tag_to_path, unknown_tags = {}, []
            read_fields = None
        if ancestral is not None:
            if _classify_vcf_qc_tags(path, [ancestral])[0].get(ancestral) \
                    != f'variants/{ancestral}':
                raise ValueError(
                    f"ancestral={ancestral!r}: the header of {path} has no "
                    f"such INFO tag.")
            # The tag is in no default field list of the reader, and an
            # explicit list must then name each array this loader reads.
            read_fields = list({*(read_fields or _build_read_vcf_fields(())),
                                f'variants/{ancestral}', 'variants/REF',
                                'variants/ALT'})
        vcf = allel.read_vcf(path, region=region, samples=samples,
                             fields=read_fields)
        if vcf is None:
            raise ValueError(f"No variants found in {path}"
                             + (f" for region {region}" if region else ""))

        if region is None and 'variants/CHROM' in vcf:
            chrom = _data_contig(_distinct_contigs(vcf['variants/CHROM']),
                                 f"VCF {path}", "load one contig with region=")

        genotypes = allel.GenotypeArray(vcf['calldata/GT'])
        from ._warnings import check_diploid_encoding
        check_diploid_encoding(genotypes, sample_names=list(vcf['samples']),
                               source=f"VCF '{path}'")
        num_variants, num_samples, _ = genotypes.shape

        # Ploidy is the fastest-varying axis of (n_var, n_samples, 2), so
        # merging the trailing axes interleaves each sample's two gametes and
        # lands directly on the canonical row order.
        haplotypes = np.asarray(genotypes).reshape(
            num_variants, 2 * num_samples).T

        positions = np.array(vcf['variants/POS'])
        sample_names = list(vcf['samples'])

        # When a region is given, use its bounds (1-based inclusive) so the
        # analysis range matches what the user asked for, not just the
        # span between the first and last observed variants. This matters
        # for span normalization with an accessible mask: the denominator
        # is BED accessible bases within [chrom_start, chrom_end].
        chrom_start = int(positions[0])
        chrom_end = int(positions[-1])
        if region is not None:
            if start is not None:
                chrom_start = start
            if stop is not None:
                chrom_end = stop - 1

        qc_fields = (_resolve_qc_fields_vcf(vcf, tag_to_path, unknown_tags)
                     if fields else {})

        hm = cls(haplotypes, positions, chrom_start, chrom_end,
                 samples=sample_names, fields=qc_fields, phased=phased,
                 polarized=polarized)
        if ancestral is not None:
            from .zarr_io import ancestral_codes
            alleles = np.column_stack([vcf['variants/REF'], vcf['variants/ALT']])
            hm = hm._polarize_by_codes(
                ancestral_codes(vcf[f'variants/{ancestral}'], alleles,
                                ancestral_lowercase_known),
                context=f"from_vcf(ancestral={ancestral!r})")
        if include_invariant:
            # The mask keeps every record position, so a record with no
            # known ancestral allele stays a called base.
            hm.set_accessible_mask(_called_sites_mask(
                positions, chrom_start, chrom_end, accessible_bed, chrom))
        elif accessible_bed is not None:
            hm.set_accessible_mask(accessible_bed, chrom=chrom)
        return hm

    @classmethod
    def from_zarr(cls, path: str, region: str = None,
                  accessible_bed: str = None,
                  pop_assignment=None,
                  streaming: str = "auto",
                  chunk_bp: int = 1_500_000,
                  prefetch: int = 1,
                  backend: str = "auto",
                  fields: list = None,
                  phased: bool = None, ancestral: str = None,
                  ancestral_lowercase_known: bool = True,
                  polarized: bool = None):
        """Construct a HaplotypeMatrix from a Zarr store.

        Supports both VCZ (bio2zarr) and scikit-allel zarr layouts.
        Layout is auto-detected. For multi-chromosome stores, region
        must be specified.

        Parameters
        ----------
        path : str
            Path to Zarr store directory.
        region : str, optional
            Genomic region to load: 'chrom' for a whole chromosome,
            'chrom:start' from a position to the chromosome end, or
            'chrom:start-end'. Both ends are inclusive, as in samtools.
            A store with variants on more than one contig raises
            ``ValueError`` unless this narrows it to one.
        accessible_bed : str, optional
            Path to a BED file defining accessible/callable regions.
        pop_assignment : str, numpy.ndarray, list, dict, or False, optional
            Sample-to-population assignments. Accepted forms:

            * ``str`` -- path to a tab-delimited file with a header
              row and ``sample\tpop`` columns, in the format that
              ``HaplotypeMatrix.load_pop_file`` expects.
            * ``numpy.ndarray`` or ``list`` of length ``n_samples``
              -- one population label per sample, in the same order
              as the store's sample axis.
            * ``dict`` mapping sample id to population label. Any
              sample not in the dict is left unassigned.
            * ``False`` -- skip the auto-load.

            Default (``None``) looks for ``<path>.pops.tsv`` next to
            the store and loads it if present, announcing the
            auto-load to stderr.
        streaming : {'auto', 'always', 'never'}, optional
            Whether to return a ``StreamingHaplotypeMatrix`` that
            iterates the store chunk-by-chunk through the GPU
            (suitable for large-scale stores that do not fit
            entirely in GPU memory). ``'always'`` forces streaming;
            ``'never'`` forces a single-shot load (and raises
            ``MemoryError`` when the matrix would exceed half the
            free GPU memory -- the same check ``'auto'`` uses). ``'auto'`` (default) checks the projected
            footprint of the haplotype matrix against free GPU
            memory and picks streaming when the full matrix would
            consume more than half the device. Scikit-allel-formatted
            zarr always routes to the single-shot path because the
            only allowed format for ``'streaming'`` is VCZ. On the
            streaming path, a mixed-ploidy pad value is only checked
            chunk by chunk as the scan reaches it, so that error can
            surface partway through a long scan rather than at
            construction.
        chunk_bp : int, optional
            Genomic chunk size in bp for the streaming path. Ignored
            when the data are loaded into GPU memory in one shot.
        prefetch : int, optional
            Number of chunks to read ahead on a background thread
            while the current chunk is being processed -- 0 disables
            read-ahead; 1 (default) overlaps one chunk's disk read
            with the previous chunk's GPU work. Ignored when the
            data are loaded into GPU memory in one shot.
        backend : {'auto', 'host', 'kvikio'}, optional
            Streaming chunk-fetch backend. ``'kvikio'`` decodes the
            store's codec on the GPU via ``kvikio + nvCOMP``; only
            works on a zarr v3 store whose ``call_genotype`` codec is
            in the nvCOMP-supported list (zstd, blosc, lz4, deflate)
            and whose sample-axis chunking is bio2zarr-shaped (sample
            chunk smaller than the full sample axis). On a zarr v2
            store or an unsupported codec, ``'kvikio'`` raises
            ``ValueError``. ``'host'`` is the host-buffer fallback.
            ``'auto'`` (default) picks ``'kvikio'`` when all these
            conditions hold. Otherwise it uses ``'host'``: with a
            ``KvikioUnavailableWarning`` for a large zarr v2 store,
            and with a ``BadlyChunkedWarning`` for a large store whose
            chunks are whole-sample-axis (the kvikio path gives no
            speedup at that chunking).
        fields : list of str, optional
            VCF FORMAT/INFO tags to load alongside genotypes (e.g.
            ``['GQ', 'DP', 'MQ']``). Each tag is auto-resolved from the
            store: ``variant_<tag>`` lands in ``hm.fields[tag]`` as a
            ``(n_var,)`` array, ``call_<tag>`` as ``(n_var, n_samples)``.
            Tags missing from the store are warned and dropped silently.
            Not supported on the streaming path.
        phased : bool, optional
            Whether the data are phased haplotypes. The default, ``None``,
            takes the flag that ``to_zarr`` recorded in the store, so a
            matrix keeps its ``phased`` value through a save and a load.
            A store with no such record, for example one from bio2zarr,
            loads as unphased: the loader does not infer phase from the
            calls. Pass ``True`` or ``False`` to set it yourself.
        ancestral : str, optional
            INFO tag that holds the ancestral allele of each site, for
            example ``'AA'``. The allele codes are then recoded so that code
            0 is the ancestral allele: at a site where it is an ALT allele,
            that allele's code and code 0 change places. Sites with no known
            ancestral allele (an empty value, or one that is none of the
            site's alleles, such as ``.`` or ``N``) are dropped with an
            ``UnknownAncestralWarning``. Without it, code 0 is the REF
            allele, and the statistics that read a derived state (the
            unfolded SFS, ``theta_h``, Fay and Wu's H, ``ihs``, ...) take
            REF as ancestral.
            Needs a VCZ store with ``variant_<tag>`` and
            ``variant_allele``, as ``vcf_to_zarr`` writes; works on the
            eager and the streaming path.
        ancestral_lowercase_known : bool
            Many files write a low-confidence ancestral call in lower
            case. True (default) reads it as known, False as unknown.
        polarized : bool, optional
            Whether allele code 0 already is the ancestral allele at every
            site. The default, ``None``, takes the flag that ``to_zarr``
            recorded in the store (``False`` for a store with no record).
            ``ancestral=`` makes it true by a recode; this argument only
            declares it.

        Returns
        -------
        HaplotypeMatrix or StreamingHaplotypeMatrix

        Raises
        ------
        ValueError
            If the store has variants on more than one contig and
            ``region`` does not narrow it to one, or if ``region`` names a
            contig that the store does not have.
        """
        if streaming not in ("auto", "always", "never"):
            raise ValueError(
                f"streaming must be 'auto', 'always', or 'never'; "
                f"got {streaming!r}"
            )
        if backend not in ("auto", "host", "kvikio"):
            raise ValueError(
                f"backend must be 'auto', 'host', or 'kvikio'; "
                f"got {backend!r}"
            )

        if streaming == "always":
            if fields:
                raise NotImplementedError(
                    "fields= is not supported on the streaming "
                    "(streaming='always') path yet. Load eagerly to "
                    "access VCF FORMAT/INFO arrays.")
            return cls._build_streaming(
                path, region=region, pop_assignment=pop_assignment,
                chunk_bp=chunk_bp, prefetch=prefetch,
                backend=backend, accessible_bed=accessible_bed,
                phased=phased, ancestral=ancestral,
                ancestral_lowercase_known=ancestral_lowercase_known,
                polarized=polarized,
            )

        # 'auto' and 'never' both want eager when the matrix fits; 'auto'
        # falls back to streaming when it doesn't, 'never' raises. The
        # decision needs the matrix's projected size, which is only
        # available via ZarrGenotypeSource (VCZ-only). Scikit-allel
        # stores always route to eager because there is no streaming
        # source for that layout.
        choice, source = _decide_streaming_mode(path, region=region,
                                                streaming=streaming,
                                                pop_assignment=pop_assignment)
        if choice == "streaming":
            if fields:
                raise NotImplementedError(
                    "fields= is not supported on the streaming path; "
                    "matrix would not fit at streaming='auto'. Pass "
                    "streaming='never' to force eager (and fit-check), "
                    "or load without fields= and apply filters via "
                    "the streaming kernels directly.")
            return cls._build_streaming(
                path, region=region, pop_assignment=pop_assignment,
                chunk_bp=chunk_bp, prefetch=prefetch,
                source=source, backend=backend, accessible_bed=accessible_bed,
                phased=phased, ancestral=ancestral,
                ancestral_lowercase_known=ancestral_lowercase_known,
                polarized=polarized,
            )
        return cls._build_eager(path, region=region,
                                accessible_bed=accessible_bed,
                                pop_assignment=pop_assignment,
                                fields=fields, phased=phased,
                                ancestral=ancestral,
                                ancestral_lowercase_known=ancestral_lowercase_known,
                                polarized=polarized)

    @classmethod
    def _build_eager(cls, path, *, region, accessible_bed, pop_assignment,
                     fields=None, phased=None, ancestral=None,
                     ancestral_lowercase_known=True, polarized=None):
        from .zarr_io import read_genotypes, read_qc_fields
        from ._gpu_genotype_prep import build_haplotype_matrix

        data = read_genotypes(path, region)
        # Each reader raises for variants on several contigs.
        chrom = data['contigs'][0] if data['contigs'] else None
        gt = data['gt']
        positions = data['positions']
        sample_names = data['samples']

        # A store with a ploidy axis of 1 is haploid and loads as it is. On
        # a ploidy axis of 2, reject haploid calls padded to diploid, and
        # warn when the data are polymorphic yet hold no heterozygote (a
        # hemizygous tell).
        from ._warnings import check_diploid_encoding
        check_diploid_encoding(gt, sample_names=sample_names,
                               source=f"zarr store '{path}'",
                               allow_haploid=True)

        _, start, stop = parse_region(region)
        start = start if start is not None else int(positions[0])
        stop = stop - 1 if stop is not None else int(positions[-1])
        hm = build_haplotype_matrix(
            gt, positions,
            chrom_start=start,
            chrom_end=stop,
            samples=list(sample_names) if sample_names is not None else None,
            # None takes the store's record, read below from the handle
            # that the population step opens.
            phased=bool(phased),
        )

        if fields:
            # ``data['variant_indices']`` is the int index array each
            # genotype reader used to slice its region; reusing it keeps
            # QC arrays aligned with the haplotype matrix one-to-one.
            # ``None`` means the read covered the whole store.
            hm.fields = read_qc_fields(
                path, fields,
                variant_indices=data.get('variant_indices'),
                region=region,
            )

        # One handle serves the polarization record, the ancestral strings,
        # the population lookup and the phase record.
        try:
            import zarr
            store = zarr.open_group(path, mode="r")
        except Exception:
            store = None
        if polarized is None:
            polarized = store is not None and stored_polarized(store)
        if polarized:
            hm.set_polarized()

        if ancestral is not None:
            if store is None:
                # The other two readers of the handle have a fallback; the
                # ancestral strings have none.
                raise ValueError(
                    f"ancestral={ancestral!r}: could not open '{path}' as a "
                    f"zarr group to read the ancestral alleles.")
            # After the fields, so they are cut to the kept sites with the
            # matrix; before the mask, which then sees the final sites.
            from .zarr_io import read_ancestral_codes
            hm = hm._polarize_by_codes(
                read_ancestral_codes(store, ancestral,
                                     data.get('variant_indices'),
                                     ancestral_lowercase_known),
                context=f"from_zarr(ancestral={ancestral!r})")

        if accessible_bed is not None:
            hm.set_accessible_mask(accessible_bed, chrom=chrom)

        from .zarr_io import normalize_pop_input
        pop_map = normalize_pop_input(
            pop_assignment, zarr_path=path,
            sample_names=hm.samples or [],
            zarr_store=store,
            announce_prefix="HaplotypeMatrix.from_zarr",
        )
        if pop_map is not None:
            hm.load_pop_file(pop_map)
        if phased is None and store is not None and stored_phase(store):
            hm.set_phased()

        return hm

    @classmethod
    def _build_streaming(cls, path, *, region, pop_assignment, chunk_bp,
                         prefetch, source=None, backend="auto",
                         accessible_bed=None, phased=None, ancestral=None,
                         ancestral_lowercase_known=True, polarized=None):
        from .streaming_matrix import (
            HostChunkFetcher, KvikioChunkFetcher, StreamingHaplotypeMatrix,
            _pick_chunk_fetcher,
        )
        from .zarr_source import ZarrGenotypeSource

        if source is None:
            source = ZarrGenotypeSource(path, region=region,
                                        pop_assignment=pop_assignment)
        else:
            # _decide_streaming_mode opens the source with
            # pop_assignment=False to keep its size probe cheap; resolve
            # the caller's pop_assignment now without re-opening the
            # zarr store.
            source.pop_cols = source._resolve_pop_assignment(pop_assignment)
        fetcher = _pick_chunk_fetcher(source, backend=backend)
        if phased is None:
            phased = stored_phase(source._store)
        if polarized is None:
            polarized = stored_polarized(source._store)
        if ancestral is not None:
            # Here and not in the constructor: the size probe of the eager
            # path builds a source too, and must not read the strings.
            source.set_ancestral(ancestral, ancestral_lowercase_known,
                                 already_polarized=polarized)
            polarized = True

        # Resolve an accessible BED once over the source's variant-position
        # bounds and hand it to the streaming matrix, so span-normalized
        # reductions (genetic_relatedness) divide by accessible bases the same
        # way the eager path does, and every chunk is filtered to accessible
        # variants.
        from .accessible import resolve_streaming_accessible_mask
        accessible_mask = resolve_streaming_accessible_mask(
            accessible_bed, source, region)

        return StreamingHaplotypeMatrix(
            source, fetcher,
            chunk_bp=chunk_bp, prefetch=prefetch,
            accessible_mask=accessible_mask,
            phased=phased, polarized=polarized,
        )

    def to_zarr(self, zarr_path: str, format: str = 'vcz',
                contig_name: str = None):
        """Save haplotype data to Zarr format.

        Parameters
        ----------
        zarr_path : str
            Output Zarr store path.
        format : str
            ``'vcz'`` (default) for bio2zarr-compatible VCZ layout,
            ``'scikit-allel'`` for legacy layout.
        contig_name : str, optional
            Chromosome/contig name to store in VCZ format.

        Notes
        -----
        The store records the matrix's ``phased`` flag, and ``from_zarr``
        gives it back to the loaded matrix.
        """
        from .zarr_io import write_vcz, write_allel

        hap = self.haplotypes if isinstance(self.haplotypes, np.ndarray) \
            else self.haplotypes.get()
        pos = self.positions if isinstance(self.positions, np.ndarray) \
            else self.positions.get()
        gt = self._haplotypes_to_gt(hap, self.ploidy)

        if format == 'vcz':
            write_vcz(zarr_path, gt, pos, self.samples,
                      contig_name=contig_name, fields=self.fields,
                      phased=self.phased, polarized=self.polarized)
        elif format == 'scikit-allel':
            if self.fields:
                raise NotImplementedError(
                    "Writing fields= round-trip is only supported for "
                    "format='vcz'; the scikit-allel writer has not been "
                    "extended yet.")
            write_allel(zarr_path, gt, pos, self.samples, phased=self.phased,
                        polarized=self.polarized)
        else:
            raise ValueError(
                f"Unknown format: {format!r}. Use 'vcz' or 'scikit-allel'."
            )

    @staticmethod
    def vcf_to_zarr(vcf_paths, zarr_path, worker_processes=None,
                    icf_path=None, max_memory='4GB', show_progress=True,
                    zarr_format=None):
        """Convert VCF file(s) to VCZ-format Zarr store using bio2zarr.

        Parameters
        ----------
        vcf_paths : str or list of str
            Path(s) to VCF/BCF files (bgzipped + indexed).
        zarr_path : str
            Output Zarr store path.
        worker_processes : int, optional
            Number of worker processes. Defaults to os.cpu_count().
        icf_path : str, optional
            Directory for intermediate columnar format files.
            Defaults to ``<zarr_path>.icf_tmp`` (same filesystem as output).
            ICF files can be 1-3x the VCF size.
        max_memory : str
            Maximum memory for encoding step. Default '4GB'.
        show_progress : bool
            Show progress bars. Default True.
        zarr_format : int, optional
            Zarr metadata version to write (2 or 3). ``None`` (default)
            uses bio2zarr's own default (v2). Pass ``3`` for a store the
            kvikio GPU-decode backend can read.
        """
        from .zarr_io import vcf_to_zarr
        vcf_to_zarr(vcf_paths, zarr_path,
                     worker_processes=worker_processes,
                     icf_path=icf_path, max_memory=max_memory,
                     show_progress=show_progress, zarr_format=zarr_format)

    @staticmethod
    def _haplotypes_to_gt(hap, ploidy=2):
        """Convert an (n_hap, n_var) haplotype matrix to an
        (n_var, n_samples, ploidy) GT array; raises when the rows do not
        make whole samples."""
        from ._warnings import require_whole_samples
        n_hap, n_var = hap.shape
        require_whole_samples(
            n_hap, ploidy, "to_zarr",
            hint=" If each row is one sample, set matrix.ploidy = 1.")
        n_samples = n_hap // ploidy
        # Sample i owns rows ploidy * i onward, so the transpose already has
        # the gametes of a sample side by side.
        return np.ascontiguousarray(hap.T).reshape(n_var, n_samples, ploidy)

    def load_pop_file(self, pop_assignment, pops: list = None):
        """Load population assignments from a tab-delimited file or
        an already-resolved sample->population mapping.

        Sets sample_sets from a file (or dict) mapping sample names to
        populations. Requires that sample names were stored during
        ``from_vcf`` / ``from_zarr``.

        Parameters
        ----------
        pop_assignment : str or dict
            Either a path to a tab-delimited file with columns
            ``sample\tpop`` (header line starting with ``sample`` is
            skipped), or a dict mapping sample names to population
            labels.
        pops : list of str, optional
            Populations to include. If None, includes all found populations.

        Notes
        -----
        Each population's entry lists haplotype rows, not samples, so a member
        contributes each of its gametes (sample ``i`` of a diploid matrix
        gives ``2i`` and ``2i + 1``; at ``ploidy=1``, row ``i``).
        """
        if self.samples is None:
            raise ValueError("No sample names stored. Use from_vcf() to load data.")
        if len(self.samples) * self.ploidy != self.num_haplotypes:
            # Names that do not fit the rows would map each sample to rows
            # of another one.
            raise ValueError(
                f"load_pop_file maps each sample name to {self.ploidy} "
                f"haplotype row(s) (matrix.ploidy), but the matrix has "
                f"{len(self.samples)} names for {self.num_haplotypes} rows.")

        if isinstance(pop_assignment, dict):
            pop_map = {str(k): str(v) for k, v in pop_assignment.items() if v}
        else:
            pop_map = {}
            with open(pop_assignment) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2 and parts[0] != 'sample':
                        pop_map[parts[0]] = parts[1]

        # Build sample_sets
        found_pops = set(pop_map.values())
        if pops is None:
            pops = sorted(found_pops)

        # Canonical row order: sample i owns the ``ploidy`` rows from
        # ploidy * i (2i and 2i+1 for a diploid), so a population's index
        # list holds every gamete of each of its samples.
        pop_dips = {p: [] for p in pops}
        for i, name in enumerate(self.samples):
            pop = pop_map.get(name)
            if pop in pop_dips:
                pop_dips[pop].append(i)
        k = self.ploidy
        pop_sets = {
            p: [k * d + c for d in dips for c in range(k)]
            for p, dips in pop_dips.items()
        }

        # A population with no member in this matrix resolves empty --
        # routine when the matrix holds a sample subset of the pop file's
        # cohort. Drop it rather than fail the whole load, but say so: a
        # silently vanishing population sends the user's next error to the
        # statistic call instead of here.
        dropped = sorted(p for p, rows in pop_sets.items() if not rows)
        if dropped:
            import warnings
            warnings.warn(
                f"pop file populations with no member in this matrix "
                f"dropped: {', '.join(dropped)}", stacklevel=2)
        self.sample_sets = {p: rows for p, rows in pop_sets.items() if rows}

    @classmethod
    def from_ts(cls, ts: tskit.TreeSequence, device: str = 'CPU',
                include_invariant: bool = False,
                accessible_bed: str = None,
                chrom: str = None,
                phased: bool = True,
                ploidy: int = None) -> 'HaplotypeMatrix':
        """
        Create a HaplotypeMatrix from a tskit.TreeSequence.

        Args:
            ts: A tskit.TreeSequence object
            device: 'CPU' or 'GPU'
            include_invariant: If True, set n_total_sites from the sequence
                length so that calculations can account for
                invariant sites analytically (no extra rows stored).
            accessible_bed: Path to a BED file defining accessible regions.
            chrom: Chromosome name for BED file filtering.
            phased: Whether the data are phased.  Default ``True``
                (tree-sequence haplotypes are phased by definition).
            ploidy: Rows per sample, 1 or 2. Default ``None``: 2 when
                individuals own two sample nodes each, else 1 (see Notes).
                Pass 2 to declare that adjacent rows of a tree sequence
                with no individuals are the two copies of one sample.

        Returns:
            HaplotypeMatrix: A new HaplotypeMatrix instance

        Notes:
            Rows are grouped by individual: when every sample node belongs
            to an individual with two sample nodes, individual ``i`` owns
            rows ``2i`` and ``2i + 1`` regardless of the order of
            ``ts.samples()``, which ``simplify`` is free to change. A tree
            sequence with no individuals, or with one sample node per
            individual, keeps ``ts.samples()`` order and gives a matrix
            with ``ploidy=1``; the statistics that pair adjacent rows into
            individuals raise on it. Any other layout raises.

            Populations declared in the tree sequence (with a name in
            metadata) are automatically registered in ``sample_sets``:
            each pop name maps to the haplotype row indices of its
            samples. The no-demography case (``sim_ancestry(samples=N)``
            with a single unnamed population) leaves ``sample_sets``
            unset. An individual whose two sample nodes belong to
            different populations raises, because a population subset
            cannot pair it; assign ``sample_sets`` by hand for such data.
            Users who need custom groupings can overwrite
            ``hm.sample_sets`` after construction.
        """
        row_nodes, paired = _ts_row_order(ts)
        # Passing samples= makes tskit decode node by node, 1.3-1.8x slower
        # than the default order, so only pay it when the rows really move.
        haplotypes = (ts.genotype_matrix() if row_nodes is None
                      else ts.genotype_matrix(samples=row_nodes)).T
        if row_nodes is None:
            row_nodes = ts.samples()
        positions = ts.tables.sites.position
        # tskit uses 0-based exclusive ends (positions in [0, sequence_length))
        # while pg_gpu treats chrom_end as 1-based inclusive. Subtract 1 so
        # span = chrom_end - chrom_start + 1 == sequence_length.
        chrom_start = 0
        chrom_end = int(ts.sequence_length) - 1
        # tskit returns int32 codes from -1 up to the site's number of
        # mutations, so with fewer than 127 mutations at every site they fit
        # int8 without a pass over the matrix. Cast here, on the host, so a
        # GPU matrix is uploaded as int8 and never as int32.
        mutation_sites = ts.tables.mutations.site
        if mutation_sites.size == 0 or np.bincount(mutation_sites).max() < 127:
            haplotypes = haplotypes.astype(np.int8)
        else:
            haplotypes = _as_allele_codes(haplotypes)
        if device == 'GPU':
            haplotypes = cp.array(haplotypes)
            positions = cp.array(positions)

        n_total_sites = int(ts.sequence_length) if include_invariant else None
        if ploidy is None:
            ploidy = 2 if paired else 1
        hm = cls(haplotypes, positions, chrom_start, chrom_end,
                 n_total_sites=n_total_sites, phased=phased, ploidy=ploidy,
                 polarized=True)
        if accessible_bed is not None:
            hm.set_accessible_mask(accessible_bed, chrom=chrom)

        sample_sets = {}
        row_of = {s: i for i, s in enumerate(row_nodes.tolist())}
        for pop in ts.populations():
            name = pop.metadata.get("name") if pop.metadata else None
            if name is None:
                continue
            nodes = ts.samples(population=pop.id)
            if len(nodes):
                # Ascending, so each list reads as whole individuals: the
                # pairing consumers take consecutive entries as one sample,
                # while ts.samples(population=) returns node order.
                rows = sorted(row_of[s] for s in nodes.tolist())
                if paired:
                    # A row whose partner row (2i <-> 2i + 1) is missing means
                    # this individual's gametes sit in different populations,
                    # which a paired row list cannot represent.
                    rowset = set(rows)
                    lone = [r for r in rows if (r ^ 1) not in rowset]
                    if lone:
                        ind = int(ts.nodes_individual[row_nodes[lone[0]]])
                        raise ValueError(
                            f"population {name!r} holds one gamete of "
                            f"individual {ind} but not the other: its sample "
                            f"nodes belong to different populations. "
                            f"sample_sets pair consecutive rows into "
                            f"individuals, so this layout cannot be "
                            f"auto-registered. Assign sample_sets by hand.")
                sample_sets[name] = rows
        if sample_sets:
            hm.sample_sets = sample_sets

        return hm

    def get_matrix(self) -> cp.ndarray:
        """
        Returns the haplotype matrix.

        Returns:
            cp.ndarray: The array representing the haplotype/genotype matrix.
        """
        return self.haplotypes

    def get_positions(self) -> cp.ndarray:
        """
        Returns the variant positions.

        Returns:
            cp.ndarray: The array of positions.
        """
        return self.positions

    @property
    def shape(self):
        """
        Returns the shape of the haplotype matrix.

        Returns:
            tuple: A tuple representing the dimensions (variants, samples)
                   of the haplotype matrix.
        """
        return self.haplotypes.shape

    @property
    def num_variants(self):
        """
        Returns the number of variants in the haplotype matrix.
        """
        return self.haplotypes.shape[1]

    @property
    def num_haplotypes(self):
        """
        Returns the number of haplotypes in the haplotype matrix.
        """
        return self.haplotypes.shape[0]

    def __repr__(self):
        first_pos = self.positions[0] if self.positions.size > 0 else None
        last_pos = self.positions[-1] if self.positions.size > 0 else None
        return (f"HaplotypeMatrix(shape={self.shape}, "
                f"first_position={first_pos}, last_position={last_pos}, "
                f"phased={self.phased}, ploidy={self._ploidy}, "
                f"polarized={self._polarized})")

    def _empty_subset(self) -> "HaplotypeMatrix":
        """Build a copy of this matrix that holds no variants.

        The constructor rejects zero-size arrays, so a subset that keeps no
        variant must be assembled attribute by attribute. The caller narrows
        the coordinates and the callable-site count afterwards if the subset
        covers less than the parent.
        """
        xp = cp if self._device == 'GPU' else np
        result = object.__new__(HaplotypeMatrix)
        result._haplotypes = xp.empty((self.haplotypes.shape[0], 0),
                                      dtype=self.haplotypes.dtype)
        result._positions = xp.array([], dtype=self.positions.dtype)
        result._accessible_idx = None
        result._hap_filtered = None
        result._pos_filtered = None
        result._device = self._device
        result._phased = self._phased
        result._ploidy = self._ploidy
        result._polarized = self._polarized
        result._sample_sets = self._sample_sets
        result.chrom_start = self.chrom_start
        result.chrom_end = self.chrom_end
        result.n_total_sites = self.n_total_sites
        result.samples = copy.copy(self.samples)
        result.fields = {tag: arr[:0] for tag, arr in self.fields.items()}
        result.accessible_mask = None
        return result

    def get_subset(self, positions) -> "HaplotypeMatrix":
        """
        Get a subset of the haplotype matrix based on the provided positions.

        Parameters:
            positions: A one-dimensional array of indices to select from the haplotype matrix.
                       This can be either a NumPy array or a CuPy array.

        Returns:
            HaplotypeMatrix: A new instance containing the subset of the haplotype matrix.
        """
        # Ensure positions is one-dimensional
        if positions.ndim != 1:
            raise ValueError("Positions must be a one-dimensional array.")

        # Convert positions to match the device of the haplotype matrix.
        if self.device == 'CPU' and isinstance(positions, cp.ndarray):
            positions = cp.asnumpy(positions)
        elif self.device == 'GPU' and isinstance(positions, np.ndarray):
            positions = cp.array(positions)

        # Validate that positions are valid indices.
        # Ensure positions are valid indices and convert to integer type
        positions = cp.asarray(positions, dtype=np.int64) if self.device == 'GPU' else np.asarray(positions, dtype=np.int64)

        # Handle empty positions array
        if len(positions) == 0:
            return self._empty_subset()

        if not (positions >= 0).all() or not (positions < self.haplotypes.shape[1]).all():
            raise ValueError("Positions must be valid indices within the haplotype matrix.")

        subset_haplotypes = self.haplotypes[:, positions]
        subset_positions = self.positions[positions]

        # Create and return a new instance, maintaining the device state and sample sets.
        # Don't propagate accessible_mask -- child data is already filtered.
        return HaplotypeMatrix(
            subset_haplotypes,
            subset_positions,
            sample_sets=self._sample_sets,
            n_total_sites=self.n_total_sites,
            samples=self.samples,
            fields=slice_fields(self.fields, positions, self._accessible_idx),
            phased=self._phased,
            ploidy=self._ploidy,
            polarized=self._polarized,
        )

    def get_subset_from_range(self, low: int, high: int) -> "HaplotypeMatrix":
        """
        Get a subset of the haplotype matrix over a range of genomic coordinates.

        Parameters:
            low (int): Start of the range in base pairs (inclusive).
            high (int): End of the range in base pairs (exclusive).

        Returns:
            HaplotypeMatrix: A new instance holding the variants inside the
                range. The result holds no variants when the range covers none.
        """
        # low and high are genomic coordinates, not variant indices, so the
        # only bounds that mean anything are that the range starts at or after
        # zero and is not empty. A range that reaches past the last variant is
        # a valid query: it returns the variants that do fall inside it.
        if low < 0 or low >= high:
            raise ValueError("Invalid range specified")

        xp = cp if self.device == 'GPU' else np
        positions = xp.asarray(self.positions)
        indices = xp.where((positions >= low) & (positions < high))[0]

        sliced_mask = None
        if self.accessible_mask is not None:
            sliced_mask = self.accessible_mask.slice(low, high)

        # The parent count covers the whole parent range, not this one: a
        # mask is recounted over the range, else the range gets its share.
        n_total_sites = None
        if sliced_mask is None and self.n_total_sites is not None:
            n_total_sites = float(_total_sites_share(self, [low], [high])[0])

        # chrom_end is inclusive, so the last base of [low, high) is high - 1.
        if len(indices) == 0:
            result = self._empty_subset()
            result.chrom_start = low
            result.chrom_end = high - 1
            result.accessible_mask = sliced_mask
            result.n_total_sites = (result._accessible_bases_in_range()
                                    if sliced_mask is not None else n_total_sites)
            return result

        return HaplotypeMatrix(
            self.haplotypes[:, indices],
            self.positions[indices],
            chrom_start=low,
            chrom_end=high - 1,
            sample_sets=self._sample_sets,
            n_total_sites=n_total_sites,
            samples=self.samples,
            accessible_mask=sliced_mask,
            fields=slice_fields(self.fields, indices, self._accessible_idx),
            phased=self._phased,
            ploidy=self._ploidy,
            polarized=self._polarized,
        )

    def _keep_sites(self, keep) -> "HaplotypeMatrix":
        """Subset to the given site indices, keeping the parent context.

        Dropping sites changes neither the chromosome extent nor which
        bases are accessible, so the child carries the parent's bounds,
        accessibility mask, sample sets, n_total_sites, and samples, and
        slices fields to the kept sites -- the rule every same-region site
        filter follows. An empty selection routes through get_subset, which
        builds a valid 0-variant matrix (the constructor rejects empty
        arrays).
        """
        if len(keep) == 0:
            return self.get_subset(keep)
        return HaplotypeMatrix(
            self.haplotypes[:, keep], self.positions[keep],
            chrom_start=self.chrom_start,
            chrom_end=self.chrom_end,
            sample_sets=self._sample_sets,
            n_total_sites=self.n_total_sites,
            accessible_mask=self.accessible_mask,
            samples=self.samples,
            fields=slice_fields(self.fields, keep, self._accessible_idx),
            phased=self._phased,
            ploidy=self._ploidy,
            polarized=self._polarized,
        )

    def restrict_to_biallelic(self, *, warn_context=None) -> "HaplotypeMatrix":
        """Restrict to biallelic sites (drop >=3-allele), preserving allele codes.

        Keeps sites with at most two distinct present alleles, allele codes
        unchanged, so {0,1}, {0,2}, and reference-absent {1,2} are all retained;
        sites with three or more distinct present alleles are dropped.

        ``warn_context`` names a biallelic-only operation; when given, a
        ``BiallelicOnlyWarning`` reports how many sites that operation dropped.
        Left as ``None`` the filter is silent, which is what a direct call and
        the chunk loops that tally their own drops want.
        """
        if self.device == 'CPU':
            self.transfer_to_gpu()
        from ._memutil import allele_counts
        from .genotype_matrix import _biallelic_and_alt

        ac, _ = allele_counts(self.haplotypes)
        biallelic, _ = _biallelic_and_alt(ac)
        out = self._keep_sites(cp.where(biallelic)[0])
        if warn_context is not None:
            from ._warnings import _warn_biallelic_only
            _warn_biallelic_only(self.num_variants - out.num_variants,
                                 context=warn_context)
        return out

    def restrict_to_segregating(self) -> "HaplotypeMatrix":
        """Drop non-segregating (monomorphic) sites.

        Keeps sites with at least two distinct alleles present among the
        non-missing haplotypes (any coding).
        """
        if self.device == 'CPU':
            self.transfer_to_gpu()
        from ._memutil import allele_counts

        ac, _ = allele_counts(self.haplotypes)
        return self._keep_sites(cp.where((ac > 0).sum(axis=1) >= 2)[0])

    def _biallelic_indicator(self) -> cp.ndarray:
        """0/1 alt-indicator array for the current sites; -1 for missing.

        ``1`` where a haplotype carries the alt allele (highest present allele),
        ``0`` for the other allele. On {0,1} data this is the identity.
        """
        if self.device == 'CPU':
            self.transfer_to_gpu()
        from ._memutil import allele_counts
        from .genotype_matrix import _biallelic_and_alt

        hap = self.haplotypes
        ac, _ = allele_counts(hap)
        _, alt = _biallelic_and_alt(ac)
        ind = (hap == alt[None, :]).astype(cp.int8)
        ind[hap < 0] = -1
        return ind

    def _biallelic_mask(self) -> cp.ndarray:
        """Boolean ``(n_variants,)`` mask, True where <=2 distinct alleles present."""
        if self.device == 'CPU':
            self.transfer_to_gpu()
        from ._memutil import allele_counts
        ac, _ = allele_counts(self.haplotypes)
        return (ac > 0).sum(axis=1) <= 2

    ####### Missing data methods #######
    def is_missing(self, axis=None):
        """
        Detect missing calls (-1 values).

        Parameters
        ----------
        axis : int, optional
            Axis along which to compute. If None, returns boolean array same shape as haplotypes.
            If 0, returns missing per variant. If 1, returns missing per sample.

        Returns
        -------
        missing : array
            Boolean array indicating missing data
        """
        if self.device == 'GPU':
            missing = self.haplotypes < 0
            if axis is not None:
                return cp.any(missing, axis=axis)
            return missing
        else:
            missing = self.haplotypes < 0
            if axis is not None:
                return np.any(missing, axis=axis)
            return missing

    def is_called(self, axis=None):
        """
        Detect valid (non-missing) calls.

        Parameters
        ----------
        axis : int, optional
            Axis along which to compute. If None, returns boolean array same shape as haplotypes.
            If 0, returns called per variant. If 1, returns called per sample.

        Returns
        -------
        called : array
            Boolean array indicating valid data
        """
        return ~self.is_missing(axis=axis)

    def count_missing(self, axis=None):
        """
        Count missing calls per variant or sample.

        Parameters
        ----------
        axis : int, optional
            Axis along which to count. If None, returns total count.
            If 0, returns count per variant. If 1, returns count per sample.

        Returns
        -------
        count : int or array
            Count of missing calls
        """
        missing = self.is_missing()
        if self.device == 'GPU':
            return cp.sum(missing, axis=axis)
        else:
            return np.sum(missing, axis=axis)

    def count_called(self, axis=None):
        """
        Count valid calls per variant or sample.

        Parameters
        ----------
        axis : int, optional
            Axis along which to count. If None, returns total count.
            If 0, returns count per variant. If 1, returns count per sample.

        Returns
        -------
        count : int or array
            Count of valid calls
        """
        called = self.is_called()
        if self.device == 'GPU':
            return cp.sum(called, axis=axis)
        else:
            return np.sum(called, axis=axis)

    def get_span(self, mode='auto'):
        """
        Get the genomic span for normalization calculations.

        Parameters
        ----------
        mode : str
            'auto' - Use best available: accessible mask > n_total_sites
            > total genomic span > callable span
            'accessible' - Use accessible base count from mask (error if
            no mask set)
            'per_base' - Use total genomic span (chrom_end - chrom_start + 1)
            'per_variant' - Use number of variant sites
            'callable' - Use span from first to last variant position
            'total' - Alias for 'per_base' (backward compatibility)
            'sites' - Alias for 'per_variant' (backward compatibility)

        Returns
        -------
        span : int
            The span to use for normalization
        """
        # chrom_start and chrom_end are 1-based inclusive throughout pg_gpu;
        # count_accessible() is half-open, so pass end + 1 to include
        # chrom_end itself, and the inclusive count is end - start + 1.
        # The denominator is BED accessible bases within the analysis range
        # [chrom_start, chrom_end], matching scikit-allel's
        # sequence_diversity(is_accessible=..., start=..., stop=...).
        if mode == 'auto':
            if self.accessible_mask is not None:
                start = self.chrom_start if self.chrom_start is not None else 0
                end = self.chrom_end if self.chrom_end is not None else start
                return self.accessible_mask.count_accessible(start, end + 1)
            if self.n_total_sites is not None:
                return self.n_total_sites
            if self.chrom_start is not None and self.chrom_end is not None:
                return self.chrom_end - self.chrom_start + 1
            mode = 'callable'

        if mode == 'accessible':
            if self.accessible_mask is not None:
                start = self.chrom_start if self.chrom_start is not None else 0
                end = self.chrom_end if self.chrom_end is not None else start
                return self.accessible_mask.count_accessible(start, end + 1)
            raise ValueError(
                "mode='accessible' requires an accessible mask. "
                "Use set_accessible_mask() first.")

        if mode in ('per_base', 'total'):
            if self.chrom_start is not None and self.chrom_end is not None:
                return self.chrom_end - self.chrom_start + 1
            mode = 'callable'

        if mode in ('per_variant', 'sites'):
            return self.num_variants

        if mode == 'callable':
            if self.device == 'GPU':
                if len(self.positions) > 0:
                    return int((cp.max(self.positions) - cp.min(self.positions)).get()) + 1
                else:
                    return 0
            else:
                if len(self.positions) > 0:
                    return int(np.max(self.positions) - np.min(self.positions)) + 1
                else:
                    return 0

        raise ValueError(f"Invalid span mode: {mode}")

    def exclude_missing_sites(self, populations=None):
        """Return a new matrix with only sites that have no missing data.

        Parameters
        ----------
        populations : list of (str or list), optional
            If given, only require completeness within these populations.
            Each element is a population name (looked up in sample_sets)
            or a list of sample indices.

        Returns
        -------
        HaplotypeMatrix
            Filtered matrix. Returns self if no missing data, and a
            matrix with zero variants when no site is complete.
        """
        valid = cp.where(~self._site_has_missing(populations))[0]
        if len(valid) == self.num_variants:
            return self
        return self._keep_sites(valid)

    def _site_has_missing(self, populations=None):
        """Boolean per site: True where a row has a missing call.

        Parameters
        ----------
        populations : list of (str or list), optional
            If given, only these populations' rows are read. Each element
            is a population name (looked up in sample_sets) or a list of
            sample indices.

        Returns
        -------
        cupy.ndarray, bool, shape (n_variants,)
        """
        if self.device == 'CPU':
            self.transfer_to_gpu()

        from ._haplotype_groups import column_has_missing

        hap = self.haplotypes
        if populations is None:
            # One pass and one byte per site, with no matrix-sized boolean.
            return column_has_missing(hap)
        idx = []
        for pop in populations:
            if isinstance(pop, str):
                idx.extend(self.sample_sets[pop])
            else:
                idx.extend(list(pop))
        # Selecting rows copies them, so read the populations' rows a block
        # of sites at a time: the copy stays small however large the matrix.
        rows = cp.asarray(idx, dtype=cp.int64)
        n_var = hap.shape[1]
        step = max(1, _ROW_BLOCK_BYTES // max(1, len(idx)))
        out = cp.empty(n_var, dtype=cp.bool_)
        for lo in range(0, n_var, step):
            out[lo:lo + step] = column_has_missing(hap[rows, lo:lo + step])
        return out

    def polarize(self, ancestral, alleles=None, lowercase_known=True):
        """Recode the alleles so that code 0 is the ancestral allele.

        Parameters
        ----------
        ancestral : array-like, shape (n_variants,)
            The ancestral allele of each site: either integer allele codes
            (-1 for unknown), or allele strings as a VCF ``AA`` tag gives
            them, which need ``alleles``. Its length must be the number of
            variants that the matrix holds, not the number in the view
            (subset) of variants that an accessible mask leaves.
        alleles : array-like of str, shape (n_variants, n_alleles), optional
            The allele strings of each site, REF first, to match string
            values of ``ancestral`` against. Default: ``fields['allele']``.
        lowercase_known : bool
            Whether a lower-case (low-confidence) ancestral string counts
            as known (default) or as unknown.

        Returns
        -------
        HaplotypeMatrix
            A new matrix on the same device. At a site whose ancestral
            allele has code ``a > 0``, codes 0 and ``a`` change places;
            missing calls stay. Sites with no known ancestral allele are
            dropped with an ``UnknownAncestralWarning``. The bounds, the
            accessible mask and ``n_total_sites`` are those of this matrix.
            If ``fields`` has ``'allele'``, its columns change places with
            the codes, so a second call with the same strings changes
            nothing.

        Raises
        ------
        ValueError
            If the matrix is marked polarized and the ancestral allele has
            a code other than 0 at some site: the recode would undo an
            earlier one.

        Notes
        -----
        The result is marked polarized. Per-allele fields other than
        ``'allele'`` (``AC``, ``AF``) keep their column order.
        """
        codes = np.asarray(ancestral)
        if not np.issubdtype(codes.dtype, np.integer):
            from .zarr_io import ancestral_codes
            if alleles is None:
                alleles = self.fields.get('allele')
            if alleles is None:
                raise ValueError(
                    "polarize needs the allele strings of each site to "
                    "match ancestral strings against: pass alleles=, or "
                    "load the matrix with fields=['allele'].")
            codes = ancestral_codes(codes, alleles, lowercase_known)
        return self._polarize_by_codes(codes, context="polarize")

    def _polarize_by_codes(self, codes, *, context):
        """``polarize`` for integer ancestral codes; ``context`` names the
        caller in the warning for dropped sites."""
        from ._gpu_genotype_prep import swap_ancestral
        from ._warnings import _check_unknown_ancestral
        from .zarr_io import check_not_polarized_twice, swap_allele_columns

        n_var = self._haplotypes.shape[1]
        codes = np.asarray(codes)
        if codes.shape != (n_var,):
            raise ValueError(
                f"one ancestral allele per variant is needed: the matrix has "
                f"{n_var} variants, ancestral has shape {codes.shape}")
        if codes.size and int(codes.max()) > 127:
            raise ValueError("ancestral allele codes above 127 do not fit int8")
        codes = np.where(codes < 0, -1, codes).astype(np.int8)
        check_not_polarized_twice(self._polarized, codes, context)
        known = np.flatnonzero(codes >= 0)
        _check_unknown_ancestral(n_var - known.size, n_var, context)

        # Take the kept sites first: the gather is the one copy, and the
        # swap then runs in place on it. The swap runs on the device; a
        # host matrix gets a host result.
        keep = cp.asarray(known)
        haps = cp.ascontiguousarray(
            cp.asarray(self._haplotypes)[:, keep])
        swap_ancestral(haps, codes[known])
        positions = cp.asarray(self._positions)[keep]
        if self._device == 'CPU':
            haps, positions = haps.get(), positions.get()

        fields = dict(self.fields)
        if 'allele' in fields:
            fields['allele'] = swap_allele_columns(fields['allele'], codes)
        return HaplotypeMatrix(
            haps, positions,
            chrom_start=self.chrom_start, chrom_end=self.chrom_end,
            sample_sets=self._sample_sets,
            n_total_sites=self.n_total_sites,
            accessible_mask=self._accessible_mask,
            samples=self.samples,
            fields=slice_fields(fields, known),
            phased=self._phased, ploidy=self._ploidy, polarized=True,
        )

    def filter_variants_by_missing(self, max_missing_freq=0.1):
        """
        Return a new HaplotypeMatrix with variants filtered by missing data frequency.

        Parameters
        ----------
        max_missing_freq : float
            Maximum allowed frequency of missing data per variant

        Returns
        -------
        filtered : HaplotypeMatrix
            New HaplotypeMatrix with filtered variants
        """
        if self.device == 'CPU':
            self.transfer_to_gpu()
        missing_freq = self.count_missing(axis=0) / self.num_haplotypes
        return self._keep_sites(cp.where(missing_freq <= max_missing_freq)[0])

    def filter(self, variants=None, genotypes=None,
               drop_all_missing: bool = True) -> "HaplotypeMatrix":
        """Return a new HaplotypeMatrix with quality filters applied.

        Parameters
        ----------
        variants : array-like of bool, shape (n_variants,), optional
            Per-variant keep mask. Variants where ``False`` are dropped
            from every array on the returned matrix (haplotypes,
            positions, all per-variant and per-genotype ``fields``).
        genotypes : array-like of bool, shape (n_variants, n_samples), optional
            Per-genotype keep mask. Genotypes where ``False`` are set to
            ``-1`` (missing) on both haplotype rows of the affected
            sample. ``fields`` arrays are not zeroed out -- the
            per-genotype QC values remain available for downstream
            inspection.
        drop_all_missing : bool, default True
            After applying both masks, drop variants whose every
            haplotype call is ``-1``. Default keeps the output free of
            rows where the genotype mask blanked every call.

        Returns
        -------
        HaplotypeMatrix
            Fresh matrix; the underlying haplotype + position arrays
            are new allocations (not views of ``self``). Sample names,
            ``sample_sets``, and ``chrom_start`` / ``chrom_end`` are
            propagated. ``n_total_sites`` is dropped because the
            variant axis has changed; if the caller wants span
            normalization on the result they should re-attach an
            accessibility mask explicitly. Any accessibility mask
            previously attached to ``self`` is not inherited for the
            same reason.

        Notes
        -----
        ``filter`` operates on the underlying haplotype matrix
        (``self._haplotypes``), not the view exposed when an
        accessibility mask is attached. The QC ``fields`` arrays this
        method reads from were loaded against the underlying axis, so
        masks built from them stay aligned automatically.
        """
        xp = cp if self._device == 'GPU' else np
        haps_src = self._haplotypes
        pos_src = self._positions
        n_haps, n_var = haps_src.shape
        n_samples = n_haps // self.ploidy

        if variants is not None:
            variants_arr = xp.asarray(variants).astype(bool, copy=False)
            if variants_arr.shape != (n_var,):
                raise ValueError(
                    f"variants mask shape mismatch: expected ({n_var},), "
                    f"got {tuple(variants_arr.shape)}")
        else:
            variants_arr = None

        if genotypes is not None:
            genotypes_arr = xp.asarray(genotypes).astype(bool, copy=False)
            if genotypes_arr.shape != (n_var, n_samples):
                raise ValueError(
                    f"genotypes mask shape mismatch: expected "
                    f"({n_var}, {n_samples}), got "
                    f"{tuple(genotypes_arr.shape)}")
        else:
            genotypes_arr = None

        # Stamp genotype-level rejections into a working copy of the
        # haplotype matrix so the original is untouched.
        if genotypes_arr is not None:
            # (n_var, n_samples) -> (ploidy * n_samples, n_var): every
            # haplotype row of a sample shares its genotype mask, and under
            # the canonical row order those rows are adjacent.
            per_sample_keep = genotypes_arr.T  # (n_samples, n_var)
            hap_keep = xp.repeat(per_sample_keep, self.ploidy, axis=0)
            haps = xp.where(hap_keep, haps_src, np.int8(-1))
        else:
            haps = haps_src

        keep_v = xp.ones(n_var, dtype=bool)
        if variants_arr is not None:
            keep_v &= variants_arr
        if drop_all_missing:
            keep_v &= ~(haps == -1).all(axis=0)
        keep_idx = xp.where(keep_v)[0]

        if int(keep_idx.size) == 0:
            # The variant axis changed, unlike _empty_subset()'s default.
            result = self._empty_subset()
            result.n_total_sites = None
            return result

        new_haps = haps[:, keep_idx]
        new_pos = pos_src[keep_idx]
        # keep_idx already indexes the underlying array (haps_src), not the
        # (possibly masked) view.
        new_fields = slice_fields(self.fields, keep_idx)

        return HaplotypeMatrix(
            new_haps, new_pos,
            chrom_start=self.chrom_start, chrom_end=self.chrom_end,
            sample_sets=self._sample_sets,
            samples=self.samples,
            fields=new_fields,
            phased=self._phased,
            ploidy=self._ploidy,
            polarized=self._polarized,
        )

    def summarize_missing_data(self):
        """
        Get summary statistics about missing data patterns.

        Returns
        -------
        summary : dict
            Dictionary with missing data statistics
        """
        total_missing = self.count_missing()
        total_calls = self.num_haplotypes * self.num_variants
        missing_per_variant = self.count_missing(axis=0)
        missing_per_sample = self.count_missing(axis=1)

        if self.device == 'GPU':
            return {
                'total_missing_calls': int(total_missing.get()),
                'total_calls': total_calls,
                'missing_freq_overall': float((total_missing / total_calls).get()),
                'variants_with_no_missing': int(cp.sum(missing_per_variant == 0).get()),
                'samples_with_no_missing': int(cp.sum(missing_per_sample == 0).get()),
                'max_missing_per_variant': int(cp.max(missing_per_variant).get()),
                'max_missing_per_sample': int(cp.max(missing_per_sample).get())
            }
        else:
            return {
                'total_missing_calls': int(total_missing),
                'total_calls': total_calls,
                'missing_freq_overall': float(total_missing / total_calls),
                'variants_with_no_missing': int(np.sum(missing_per_variant == 0)),
                'samples_with_no_missing': int(np.sum(missing_per_sample == 0)),
                'max_missing_per_variant': int(np.max(missing_per_variant)),
                'max_missing_per_sample': int(np.max(missing_per_sample))
            }

    ####### some polymorphism statistics #######
    def diversity(self, span_normalize=True) -> float:
        """
        Calculate the nucleotide diversity (π) for the haplotype matrix.

        Note: This method is deprecated. Use diversity.pi() instead.

        Parameters:
            span_normalize (bool, optional): If True, the result is normalized by the span of the haplotype matrix. Defaults to True.

        Returns:
            float: The nucleotide diversity (π) for the haplotype matrix.
        """
        from . import diversity
        return diversity.pi(self, span_normalize=span_normalize)

    def watersons_theta(self, span_normalize=True) -> float:
        """
        Calculate Waterson's theta for the haplotype matrix.

        Note: This method is deprecated. Use diversity.theta_w() instead.
        """
        from . import diversity
        return diversity.theta_w(self, span_normalize=span_normalize)

    def Tajimas_D(self) -> float:
        """
        Calculate Tajima's D for the haplotype matrix.

        Note: This method is deprecated. Use diversity.tajimas_d() instead.
        """
        from . import diversity
        return diversity.tajimas_d(self)


    def _pairwise_ld_core(self, hap_clean=None, valid_mask=None):
        """Shared computation for pairwise LD methods.

        Computes pairwise-complete allele frequencies, joint frequencies, and
        D matrix from haplotype data, handling missing values.

        Parameters
        ----------
        hap_clean : cupy.ndarray, optional
            Pre-cleaned haplotype submatrix (missing set to 0). If None,
            derived from this matrix's 0/1 biallelic indicator.
        valid_mask : cupy.ndarray, optional
            Validity mask (1 where not missing). Must be provided iff
            hap_clean is provided.

        Returns
        -------
        D : cupy.ndarray, shape (m, m)
            Pairwise D = p_AB - p_i*p_j.
        p_i, p_j : cupy.ndarray, shape (m, m)
            Allele frequency at site i (resp. j) restricted to the gametes
            valid at both sites of the pair (m, m), not a per-site (m,)
            vector.
        """
        if self.device == 'CPU':
            self.transfer_to_gpu()

        if hap_clean is None:
            ind = self._biallelic_indicator()
            valid_mask = (ind >= 0).astype(cp.float64)
            hap_clean = cp.where(ind >= 0, ind, 0).astype(cp.float64)

        joint_n = valid_mask.T @ valid_mask
        joint_11 = hap_clean.T @ hap_clean
        # p_i/p_j use the pair's joint-valid sample, not each site's own marginal one.
        sum_i = hap_clean.T @ valid_mask

        # Clamp joint_n in place before dividing: numerator is provably 0
        # wherever joint_n is 0, so the clamped divide gives exact 0 there too.
        cp.maximum(joint_n, 1.0, out=joint_n)
        sum_i /= joint_n
        joint_11 /= joint_n
        p_i, p_AB = sum_i, joint_11  # aliases, not copies
        p_j = p_i.T  # joint_n is symmetric, so this is exact, not a tile approximation

        D = p_AB - p_i * p_j
        return D, p_i, p_j

    @_phase_dependent
    def pairwise_LD_v(self) -> cp.ndarray:
        """Pairwise linkage disequilibrium (D statistic) via matrix multiply.

        Depends on haplotype phase; see :doc:`phasing`.

        NaN for any pair involving a multiallelic (>2 distinct present alleles)
        site; D is computed on biallelic sites only.
        """
        _warn_unphased(self, context="pairwise_LD_v")
        from ._warnings import _warn_biallelic_only
        bmask = self._biallelic_mask()
        _warn_biallelic_only(int((~bmask).sum()), context="pairwise_LD_v")
        D, _, _ = self._pairwise_ld_core()
        bad = ~bmask
        D[bad, :] = cp.nan
        D[:, bad] = cp.nan
        cp.fill_diagonal(D, 0)
        return D

    @_phase_dependent
    def pairwise_r2(self, estimator: str = 'r2') -> cp.ndarray:
        """Pairwise r-squared for all variant pairs.

        Depends on haplotype phase with ``estimator='r2'``
        (``'rogers_huff'`` is the unphased alternative); see :doc:`phasing`.

        Parameters
        ----------
        estimator : str
            ``'auto'`` and ``'r2'`` (the default) both give naive
            haplotype r² from the frequency-based formula.
            ``'rogers_huff'`` gives Rogers-Huff r² on diploid 0/1/2
            dosages obtained by pairing adjacent haplotypes (sample 0 =
            haplotypes 0,1; sample 1 = haplotypes 2,3; ...), matching
            :func:`scikit-allel.rogers_huff_r` ** 2.

        Returns
        -------
        cupy.ndarray, float64, shape (n_variants, n_variants)
            NaN for any pair involving a monomorphic or multiallelic
            (>2 distinct present alleles) site; r-squared is computed on
            biallelic sites only.
        """
        from .ld_statistics import _resolve_ld_estimator
        estimator = _resolve_ld_estimator(estimator, 'haplotype',
                                          allowed=('r2', 'rogers_huff'),
                                          auto='r2')
        if estimator == 'rogers_huff':
            from .genotype_matrix import GenotypeMatrix
            from .ld_statistics import _rogers_huff_pairwise_r

            # Rogers-Huff r is a diploid-dosage correlation: pair adjacent
            # haplotypes into 0/1/2 dosages. The conversion keeps sites with
            # at most two distinct present alleles (the _biallelic_mask
            # criterion) and drops the rest with a warning; dropped sites
            # come back as NaN rows/columns, like the 'r2' branch.
            keep = self._biallelic_mask()
            gm = GenotypeMatrix.from_haplotype_matrix(self)
            r2_kept = _rogers_huff_pairwise_r(gm) ** 2
            if gm.num_variants == self.num_variants:
                r2 = r2_kept
            else:
                idx = cp.where(keep)[0]
                r2 = cp.full((self.num_variants, self.num_variants), cp.nan)
                r2[cp.ix_(idx, idx)] = r2_kept
            cp.fill_diagonal(r2, 0)
            return r2
        _warn_unphased(self, context="pairwise_r2",
                       alternative="use estimator='rogers_huff' for the unphased "
                       "alternative (dosage r squared, requires no missing calls)")
        from ._warnings import _warn_biallelic_only
        bmask = self._biallelic_mask()
        _warn_biallelic_only(int((~bmask).sum()), context="pairwise_r2")
        D, p_i, p_j = self._pairwise_ld_core()
        p_i *= (1 - p_i)  # now var_i; p_j (a transpose view of p_i) becomes var_j for free
        var_i, var_j = p_i, p_j
        undefined = (var_i <= 0) | (var_j <= 0)
        D *= D
        D /= var_i
        D /= var_j  # D now holds r2, in place
        D[undefined] = cp.nan
        r2 = D
        bad = ~bmask
        r2[bad, :] = cp.nan
        r2[:, bad] = cp.nan
        cp.fill_diagonal(r2, 0)
        return r2

    @_phase_dependent
    def locate_unlinked(self, size=100, step=20, threshold=0.1):
        """Locate variants in approximate linkage equilibrium.

        Uses a sliding window approach to identify variants whose r-squared
        with all other variants in the window is below the threshold.

        Depends on haplotype phase; see :doc:`phasing`.

        Parameters
        ----------
        size : int
            Window size (number of variants).
        step : int
            Number of variants to advance between windows.
        threshold : float
            Maximum r-squared value to consider variants unlinked.

        Returns
        -------
        ndarray, bool, shape (n_variants,)
            True for variants in approximate linkage equilibrium. Multiallelic
            (>2 distinct present alleles) sites are returned False and excluded
            from the r^2 computation, which is restricted to biallelic sites.
        """
        _warn_unphased(self, context="locate_unlinked")
        if self.device == 'CPU':
            self.transfer_to_gpu()

        from ._warnings import _warn_biallelic_only
        m = self.num_variants
        bmask = self._biallelic_mask().get()
        _warn_biallelic_only(int((~bmask).sum()), context="locate_unlinked")
        ind = self._biallelic_indicator()
        valid_mask = (ind >= 0).astype(cp.float64)
        hap_clean = cp.where(ind >= 0, ind, 0).astype(cp.float64)

        # pruning state kept on CPU to avoid per-scalar GPU transfers.
        # Multiallelic sites start False: excluded from every active window
        # (so they never contaminate r^2) and returned as not-unlinked.
        loc = bmask.copy()

        for w_start in range(0, m, step):
            w_end = min(w_start + size, m)

            active = loc[w_start:w_end]
            if np.sum(active) <= 1:
                continue

            active_idx = np.where(active)[0] + w_start
            active_idx_gpu = cp.asarray(active_idx)

            D, p_i, p_j = self._pairwise_ld_core(
                hap_clean[:, active_idx_gpu],
                valid_mask[:, active_idx_gpu],
            )
            denom = (p_i * (1 - p_i)) * (p_j * (1 - p_j))
            r2_mat = cp.where(denom > 0, (D ** 2) / denom, 0.0)
            cp.fill_diagonal(r2_mat, 0.0)

            # prune on CPU to avoid per-scalar GPU transfers
            r2_mat_cpu = r2_mat.get()
            n_active = len(active_idx)
            for i in range(n_active):
                if not loc[active_idx[i]]:
                    continue
                for j in range(i + 1, n_active):
                    if not loc[active_idx[j]]:
                        continue
                    if r2_mat_cpu[i, j] > threshold:
                        loc[active_idx[j]] = False

        return loc

    @_phase_dependent
    def windowed_r_squared(self, bp_bins, percentile=50, pop=None,
                           estimator: str = 'r2'):
        """Compute percentiles of r-squared in genomic distance bins.

        Depends on haplotype phase with ``estimator='r2'``
        (``'rogers_huff'`` is the unphased alternative); see :doc:`phasing`.

        Parameters
        ----------
        bp_bins : array_like
            Bin edges for genomic distances in base pairs.
        percentile : float or array_like
            Percentile(s) to compute within each bin.
        pop : str, optional
            Population key to use.
        estimator : str
            ``'auto'`` and ``'r2'`` (the default) both give naive
            haplotype r² from frequency counts. ``'rogers_huff'`` gives
            Rogers-Huff r² on diploid 0/1/2 dosages obtained by pairing
            adjacent haplotypes; sites with three or more present
            alleles are dropped before binning. Matches
            :func:`scikit-allel.rogers_huff_r` ** 2.

        Returns
        -------
        result : ndarray, shape (n_bins,) or (n_bins, n_percentiles)
            Percentile(s) of r-squared per bin.
        counts : ndarray, int, shape (n_bins,)
            Number of variant pairs per bin.
        """
        if self.device == 'CPU':
            self.transfer_to_gpu()

        from .ld_statistics import _resolve_ld_estimator
        estimator = _resolve_ld_estimator(estimator, 'haplotype',
                                          allowed=('r2', 'rogers_huff'),
                                          auto='r2')
        if estimator == 'rogers_huff':
            if pop is not None:
                raise NotImplementedError(
                    "windowed_r_squared(estimator='rogers_huff', pop=...) "
                    "is not yet implemented; pass the full matrix or "
                    "subset to the desired haplotypes first.")
            from .genotype_matrix import GenotypeMatrix
            from pg_gpu.ld_statistics import _rogers_huff_pairwise_r

            # Pair adjacent haplotypes into 0/1/2 dosages; sites with three
            # or more present alleles are dropped with a warning and vanish
            # from the bins, like the 'r2' branch's biallelic restriction.
            gm = GenotypeMatrix.from_haplotype_matrix(self)
            m = gm.num_variants
            pos = gm.positions
            r_full = _rogers_huff_pairwise_r(gm)
            iu = cp.triu_indices(m, k=1)
            r2_vals = (r_full[iu]) ** 2
        elif estimator == 'r2':
            _warn_unphased(self, context="windowed_r_squared",
                           alternative="use estimator='rogers_huff' for the unphased "
                           "alternative (dosage r squared, requires no missing calls)")
            # Biallelic-restrict (drop >=3-allele, warn once) and tally on the
            # 0/1 indicator so {0,2}/{1,2} codings are handled; per-bin output
            # makes the site drop invisible.
            from pg_gpu import ld_statistics
            biallelic = self.restrict_to_biallelic(warn_context="windowed_r_squared")
            m = biallelic.num_variants
            pos = biallelic.positions
            ind = biallelic._biallelic_indicator()
            if pop is not None:
                ind = ind[biallelic.sample_sets[pop], :]
            counts_arr, n_valid = biallelic._tally_pairs_impl(ind)
            r2_vals = ld_statistics.r_squared(counts_arr, n_valid=n_valid)

        if not isinstance(pos, cp.ndarray):
            pos = cp.array(pos)

        # pair distances
        idx_i, idx_j = cp.triu_indices(m, k=1)
        distances = pos[idx_j] - pos[idx_i]

        bp_bins_cp = cp.array(bp_bins)
        n_bins = len(bp_bins) - 1
        bin_inds = cp.digitize(distances, bp_bins_cp) - 1

        valid_mask = (bin_inds >= 0) & (bin_inds < n_bins) & ~cp.isnan(r2_vals)

        # transfer to CPU for percentile computation
        r2_cpu = r2_vals[valid_mask].get()
        bins_cpu = bin_inds[valid_mask].get()

        percentile = np.atleast_1d(percentile)
        result = np.full((n_bins, len(percentile)), np.nan)
        pair_counts = np.zeros(n_bins, dtype=int)

        for i in range(n_bins):
            mask = bins_cpu == i
            pair_counts[i] = int(np.sum(mask))
            if pair_counts[i] > 0:
                for p_idx, pct in enumerate(percentile):
                    result[i, p_idx] = np.percentile(r2_cpu[mask], pct)

        if result.shape[1] == 1:
            result = result[:, 0]

        return result, pair_counts


    def _tally_indicator(self, context):
        """0/1/-1 alt-indicator for the public tally methods.

        Sites are kept, not dropped, so pair indices line up with the input
        variants. At a site with three or more alleles the highest allele
        counts as 1 and every other allele as 0; a ``BiallelicOnlyWarning``
        reports how many such sites were tallied this way.
        """
        from ._warnings import _warn_biallelic_only
        _warn_biallelic_only(int((~self._biallelic_mask()).sum()), context=context,
                             action="tallied as highest allele vs. the rest")
        return self._biallelic_indicator()

    def _pop_indices(self, *pops):
        """Validated row lists for ``pops``. A row list may be a tuple, so
        callers index with ``X[rows, :]``: ``X[rows]`` would read a tuple as
        one index per axis."""
        if self._sample_sets is None:
            raise ValueError("sample_sets must be defined to use this function")
        missing = [p for p in pops if p not in self._sample_sets]
        if missing:
            raise KeyError(f"Population key(s) {missing} must exist in sample_sets")
        return [self._sample_sets[p] for p in pops]

    @_phase_dependent
    def tally_gpu_haplotypes(self, pop=None):
        """
        GPU implementation of computing pairwise haplotype tallies.
        Automatically detects and handles missing data if present.

        Alleles are recoded to a 0/1 indicator first, so {0,1}, {0,2} and
        {1,2} codings give the same counts. At a site with three or more
        alleles the highest allele counts as 1 and all others as 0.

        Depends on haplotype phase; see :doc:`phasing`.

        Parameters:
            pop (str, optional): Population key from sample_sets to use. If None, uses all samples.

        Returns:
            tuple: (counts, n_valid) where:
                - counts: int32 array of shape (#pairs, 4) containing [n11, n10, n01, n00] for each variant pair
                - n_valid: int32 array of shape (#pairs,) containing the number of valid haplotypes for each pair
                          or None if no missing data is present
        """
        _warn_unphased(self, context="tally_gpu_haplotypes",
                       alternative="use moments_ld.compute_ld_statistics"
                       "(use_genotypes=True) for the unphased alternative (the genotype estimator)")
        rows = slice(None) if pop is None else self._pop_indices(pop)[0]
        return self._tally_pairs_impl(self._tally_indicator("tally_gpu_haplotypes")[rows, :])

    @staticmethod
    def _tally_pairs_impl(X, missing=None, out=None):
        """Pairwise ``[n11, n10, n01, n00]`` tallies over all upper-triangle
        pairs of a 0/1 array (negative = missing).

        Each count comes from a matmul that contracts the sample axis, so there
        is no per-pair loop. The matmuls run in floating point: an int8 matmul
        returns int8 and wraps once a pair has more than 127 carriers, and
        integer matmul is also slower on the GPU. Every count is an integer no
        larger than n, and float32 holds every integer up to 2**24 exactly, so
        float32 is exact for n <= 2**24; above that the tally uses float64.
        TF32 matmul (``CUPY_TF32=1``) keeps this exact, because 0/1 inputs
        survive TF32 rounding unchanged and cuBLAS accumulates in FP32.

        Peak memory is the float copy of ``X`` (4 bytes per element, 8 above
        2**24 haplotypes; two copies with missing data) plus O(m^2) for the
        pair matrices.

        With no missing data ``n11 = H.T @ H`` is the only matmul and its
        diagonal gives each site's carrier count. With missing data, only
        haplotypes valid at both sites count: ``S = H.T @ V`` gives carriers
        at ``i`` that are valid at ``j``, so ``n10 = S[i, j] - n11`` and
        ``n01 = S[j, i] - n11``, and ``n_valid = V.T @ V``.

        ``missing`` forces the path (None detects it from ``X``); ``out`` is
        an optional ``(#pairs, 4)`` int32 view to fill. Returns
        ``(counts, n_valid)``, with ``n_valid`` None on the complete path.
        """
        if missing is None:
            missing = bool(cp.any(X < 0))
        m = X.shape[1]
        idx_i, idx_j = cp.triu_indices(m, k=1)
        if out is None:
            out = cp.empty((idx_i.size, 4), dtype=cp.int32)

        dt = cp.float32 if X.shape[0] <= 2**24 else cp.float64
        H = (X == 1).astype(dt)
        HH = H.T @ H
        n11 = HH[idx_i, idx_j]
        if missing:
            del HH
            V = (X >= 0).astype(dt)
            S = H.T @ V
            del H
            n_valid = (V.T @ V)[idx_i, idx_j]
            del V
            n10 = S[idx_i, idx_j] - n11
            n01 = S[idx_j, idx_i] - n11
            del S
        else:
            del H
            ones = HH.diagonal()
            n10 = ones[idx_i] - n11
            n01 = ones[idx_j] - n11
            del HH, ones
            n_valid = X.shape[0]
        out[:, 0] = n11
        out[:, 1] = n10
        out[:, 2] = n01
        out[:, 3] = n_valid - (n11 + n10 + n01)
        return out, (n_valid.astype(cp.int32) if missing else None)

    @staticmethod
    def _tally_two_pops_impl(X1, X2, missing=None):
        """``(#pairs, 8)`` tallies for two populations' 0/1 arrays. One
        missing-data decision covers both, so n_valid is both arrays or both None."""
        if missing is None:
            missing = bool(cp.any(X1 < 0) | cp.any(X2 < 0))
        m = X1.shape[1]
        out = cp.empty((m * (m - 1) // 2, 8), dtype=cp.int32)
        _, v1 = HaplotypeMatrix._tally_pairs_impl(X1, missing, out[:, :4])
        _, v2 = HaplotypeMatrix._tally_pairs_impl(X2, missing, out[:, 4:])
        return out, v1, v2

    @_phase_dependent
    def tally_gpu_haplotypes_two_pops_with_missing(self, pop1: str, pop2: str):
        """
        GPU implementation of computing pairwise haplotype tallies for two populations with missing data support.

        For each variant pair and population, only haplotypes non-missing at both variants are counted.
        Missing data is encoded as -1 in the haplotype matrix. Alleles are recoded as in
        :meth:`tally_gpu_haplotypes`.

        Depends on haplotype phase; see :doc:`phasing`.

        Parameters:
            pop1 (str): First population key from sample_sets
            pop2 (str): Second population key from sample_sets

        Returns:
            tuple: (counts, n_valid1, n_valid2) where:
                - counts: int32 array of shape (#pairs, 8) containing counts for both populations
                  [n11_1, n10_1, n01_1, n00_1, n11_2, n10_2, n01_2, n00_2]
                - n_valid1: int32 array of shape (#pairs,) with valid haplotypes for pop1
                - n_valid2: int32 array of shape (#pairs,) with valid haplotypes for pop2
        """
        _warn_unphased(self, context="tally_gpu_haplotypes_two_pops_with_missing",
                       alternative="use moments_ld.compute_ld_statistics"
                       "(use_genotypes=True) for the unphased alternative (the genotype estimator)")
        idx1, idx2 = self._pop_indices(pop1, pop2)
        ind = self._tally_indicator("tally_gpu_haplotypes_two_pops_with_missing")
        return self._tally_two_pops_impl(ind[idx1, :], ind[idx2, :], missing=True)

    @_phase_dependent
    def tally_gpu_haplotypes_two_pops(self, pop1: str, pop2: str):
        """
        GPU version of tallying haplotype counts between all pairs of variants for two populations.
        Automatically detects and handles missing data if present. Alleles are recoded as in
        :meth:`tally_gpu_haplotypes`.

        Depends on haplotype phase; see :doc:`phasing`.

        Returns:
            tuple: (counts, n_valid1, n_valid2) where:
                - counts: int32 array of shape (#pairs, 8) containing counts for both populations
                - n_valid1: Array of shape (#pairs,) with valid haplotypes for pop1 (or None if no missing data)
                - n_valid2: Array of shape (#pairs,) with valid haplotypes for pop2 (or None if no missing data)
        """
        _warn_unphased(self, context="tally_gpu_haplotypes_two_pops",
                       alternative="use moments_ld.compute_ld_statistics"
                       "(use_genotypes=True) for the unphased alternative (the genotype estimator)")
        idx1, idx2 = self._pop_indices(pop1, pop2)
        ind = self._tally_indicator("tally_gpu_haplotypes_two_pops")
        return self._tally_two_pops_impl(ind[idx1, :], ind[idx2, :])

    # TODO: this is not correct
    @_phase_dependent
    def compute_ld_statistics_gpu_single_pop(
        self,
        bp_bins,
        raw=False,
        chunk_size='auto'
    ):
        """
        GPU-based LD statistics computation for a single population.

        Computes DD, Dz, and pi2 statistics for variant pairs binned by distance.
        Only processes pairs within max(bp_bins) distance for memory efficiency.

        Depends on haplotype phase; see :doc:`phasing`.

        Parameters
        ----------
        bp_bins : array-like
            Array of bin boundaries in base pairs. Pairs are binned by distance
            into intervals [bp_bins[i], bp_bins[i+1]).
        raw : bool, optional
            If True, return raw sums of statistics across pairs in each bin.
            If False (default), return means (or NaN when the statistic is
            undefined for every pair in the bin).
        chunk_size : int or 'auto', optional
            Number of pairs to process per chunk. If 'auto' (default),
            automatically estimates optimal size based on available GPU memory.
            Can specify an integer for manual control.

        Returns
        -------
        dict
            Dictionary mapping (bin_start, bin_end) tuples to tuples of statistics.
            Each bin contains (DD, Dz, pi2) values.

        Examples
        --------
        >>> bp_bins = [0, 10000, 50000, 100000]
        >>> stats = hm.compute_ld_statistics_gpu_single_pop(bp_bins)
        >>> stats[(0.0, 10000.0)]  # (DD, Dz, pi2) for first bin
        """
        _warn_unphased(self, context="compute_ld_statistics_gpu_single_pop",
                       alternative="use moments_ld.compute_ld_statistics"
                       "(use_genotypes=True) for the unphased alternative (the genotype estimator)")
        if self.device == 'CPU':
            self.transfer_to_gpu()
        biallelic = self.restrict_to_biallelic(
            warn_context="compute_ld_statistics_gpu_single_pop")
        seg = biallelic.restrict_to_segregating()

        bp_bins_arr = np.array(bp_bins)
        max_dist = float(bp_bins_arr[-1])
        n_bins = len(bp_bins_arr) - 1
        bp_bins_cp = cp.array(bp_bins_arr)
        if chunk_size == 'auto':
            num_stats = 3  # single-pop DD/Dz/pi2
            chunk_size = _estimate_ld_chunk_size(seg.num_haplotypes, num_stats)

        pos = seg.positions
        if not isinstance(pos, cp.ndarray):
            pos = cp.array(pos)
        bin_sums = cp.zeros((n_bins, 3), dtype=cp.float64)
        bin_counts = cp.zeros((n_bins, 3), dtype=cp.float64)
        _accumulate_pair_bins(
            seg._biallelic_indicator(), pos, bp_bins_cp, n_bins,
            max_dist, int(chunk_size), n_tail=0,
            bin_sums=bin_sums, bin_counts=bin_counts,
            pop1_indices=None, pop2_indices=None,
        )
        return _format_ld_single_pop(bp_bins_arr, bin_sums, bin_counts, raw)


    @_phase_dependent
    def compute_ld_statistics_gpu_two_pops(
        self,
        bp_bins,
        pop1: str,
        pop2: str,
        raw=False,
        chunk_size='auto'
    ):
        """
        GPU-based LD statistics computation for two populations.

        Computes DD, Dz, and pi2 statistics for variant pairs binned by distance.
        Only processes pairs within max(bp_bins) distance for memory efficiency.

        Depends on haplotype phase; see :doc:`phasing`.

        Parameters
        ----------
        bp_bins : array-like
            Array of bin boundaries in base pairs. Pairs are binned by distance
            into intervals [bp_bins[i], bp_bins[i+1]).
        pop1 : str
            Name of first population (must exist in sample_sets)
        pop2 : str
            Name of second population (must exist in sample_sets)
        raw : bool, optional
            If True, return raw sums of statistics across pairs in each bin.
            If False (default), return means (or NaN when the statistic is
            undefined for every pair in the bin).
        chunk_size : int or 'auto', optional
            Number of pairs to process per chunk. If 'auto' (default),
            automatically estimates optimal size based on available GPU memory.
            Can specify an integer for manual control.

        Returns
        -------
        dict
            Dictionary mapping (bin_start, bin_end) tuples to OrderedDict of statistics.
            Each bin contains 15 statistics:
            - DD_0_0, DD_0_1, DD_1_1 (D squared)
            - Dz_0_0_0, Dz_0_0_1, Dz_0_1_1, Dz_1_0_0, Dz_1_0_1, Dz_1_1_1
            - pi2_0_0_0_0, pi2_0_0_0_1, pi2_0_0_1_1, pi2_0_1_0_1, pi2_0_1_1_1, pi2_1_1_1_1

        Examples
        --------
        >>> bp_bins = [0, 10000, 50000, 100000]
        >>> stats = hm.compute_ld_statistics_gpu_two_pops(bp_bins, 'pop1', 'pop2')
        >>> stats[(0.0, 10000.0)]['DD_0_0']  # D^2 for pop1 in first bin
        """
        _warn_unphased(self, context="compute_ld_statistics_gpu_two_pops",
                       alternative="use moments_ld.compute_ld_statistics"
                       "(use_genotypes=True) for the unphased alternative (the genotype estimator)")
        if self.device == 'CPU':
            self.transfer_to_gpu()
        biallelic = self.restrict_to_biallelic(
            warn_context="compute_ld_statistics_gpu_two_pops")
        seg = biallelic.restrict_to_segregating()

        bp_bins_arr = np.array(bp_bins)
        max_dist = float(bp_bins_arr[-1])
        n_bins = len(bp_bins_arr) - 1
        bp_bins_cp = cp.array(bp_bins_arr)
        pop1_indices = seg._sample_sets[pop1]
        pop2_indices = seg._sample_sets[pop2]
        if chunk_size == 'auto':
            num_stats = 15  # two-pop DD/Dz/pi2
            num_haplos = max(len(pop1_indices), len(pop2_indices))
            chunk_size = _estimate_ld_chunk_size(num_haplos * 2, num_stats)

        pos = seg.positions
        if not isinstance(pos, cp.ndarray):
            pos = cp.array(pos)
        bin_sums = cp.zeros((n_bins, 15), dtype=cp.float64)
        bin_counts = cp.zeros((n_bins, 15), dtype=cp.float64)
        _accumulate_pair_bins(
            seg._biallelic_indicator(), pos, bp_bins_cp, n_bins,
            max_dist, int(chunk_size), n_tail=0,
            bin_sums=bin_sums, bin_counts=bin_counts,
            pop1_indices=pop1_indices, pop2_indices=pop2_indices,
        )
        return _format_ld_two_pops(bp_bins_arr, bin_sums, bin_counts, raw)


# =============================================================================
# LD pair-bin accumulator: shared by eager and streaming paths
# =============================================================================
#
# Per-chunk bin sums are sum-reducible: pair counts (n11/n10/n01/n00) at
# a variant pair are independent of every other pair, and the per-bin
# DD / Dz / pi2 numerators are polynomials in those counts, so totals
# decompose by pair set. The streaming path takes advantage of this by
# carrying a tail of the last ``max_bp_dist`` of variants from the
# previous chunk; pairs whose both endpoints fall inside that tail are
# masked out, since they were summed on the previous chunk's pass.

def _new_tail(stitched_haps, stitched_pos, max_bp_dist):
    """Carry forward variants within ``max_bp_dist`` of the right edge
    for the next chunk's stitch. Tail size is bounded by
    ``max_bp_dist`` worth of variants regardless of chunk width."""
    if stitched_pos.size == 0:
        return None, None
    cutoff = stitched_pos[-1] - max_bp_dist
    keep = stitched_pos > cutoff
    return stitched_haps[:, keep], stitched_pos[keep]


def _stitch_with_tail(chunk_haps, chunk_pos, tail_haps, tail_pos):
    """Return ``(stitched_haps, stitched_pos, n_tail)`` for the pair
    iteration. ``n_tail`` is the number of leading variants drawn from
    the previous chunk's tail; the pair mask keys off this offset."""
    if tail_haps is None or tail_haps.shape[1] == 0:
        return chunk_haps, chunk_pos, 0
    stitched_haps = cp.concatenate([tail_haps, chunk_haps], axis=1)
    stitched_pos = cp.concatenate([tail_pos, chunk_pos])
    return stitched_haps, stitched_pos, tail_haps.shape[1]


def _missing_flag(haps, pop_indices):
    """Whether the (optionally pop-subset) haplotype matrix contains any
    missing data. Cached once per chunk so ``compute_counts_for_pairs``
    can skip its per-batch full-matrix reduction."""
    if pop_indices is None:
        return bool(cp.any(haps == -1))
    if isinstance(pop_indices, list):
        pop_indices = cp.array(pop_indices, dtype=cp.int32)
    return bool(cp.any(haps[pop_indices] == -1))


def _accumulate_pair_bins(
    haps, pos, bp_bins_cp, n_bins, max_dist, chunk_size, n_tail,
    bin_sums, bin_counts, *, pop1_indices, pop2_indices,
):
    """Walk pair batches on ``haps`` / ``pos``, drop already-counted
    (tail, tail) pairs, and scatter-add per-pair statistics into
    ``bin_sums`` / ``bin_counts``, excluding NaN pairs (undefined
    statistics) rather than scattering the NaN itself. ``bin_counts`` is
    shaped like ``bin_sums``, one defined-pair count per statistic.
    ``pop2_indices=None`` selects the single-population path; otherwise
    both pops feed the two-population batch kernel."""
    from pg_gpu import ld_statistics
    two_pop = pop2_indices is not None
    has_miss_p1 = _missing_flag(haps, pop1_indices)
    has_miss_p2 = _missing_flag(haps, pop2_indices) if two_pop else False
    for chunk_idx_i, chunk_idx_j in _iter_pairs_within_distance(
            pos, max_dist, chunk_size):
        if n_tail > 0:
            keep = ~((chunk_idx_i < n_tail) & (chunk_idx_j < n_tail))
            chunk_idx_i = chunk_idx_i[keep]
            chunk_idx_j = chunk_idx_j[keep]
            if chunk_idx_i.size == 0:
                continue
        distances = pos[chunk_idx_j] - pos[chunk_idx_i]
        chunk_bin_inds = cp.digitize(distances, bp_bins_cp) - 1
        del distances

        if two_pop:
            counts1, n_valid1 = _compute_counts_for_pairs(
                haps, chunk_idx_i, chunk_idx_j, pop1_indices,
                has_missing=has_miss_p1,
            )
            counts2, n_valid2 = _compute_counts_for_pairs(
                haps, chunk_idx_i, chunk_idx_j, pop2_indices,
                has_missing=has_miss_p2,
            )
            chunk_stats = _compute_two_pop_statistics_batch(
                counts1, counts2, n_valid1, n_valid2, ld_statistics
            )
        else:
            counts, n_valid = _compute_counts_for_pairs(
                haps, chunk_idx_i, chunk_idx_j, pop1_indices,
                has_missing=has_miss_p1,
            )
            chunk_stats = _compute_single_pop_statistics_batch(
                counts, n_valid, ld_statistics
            )

        valid_mask = (chunk_bin_inds >= 0) & (chunk_bin_inds < n_bins)
        valid_bin_inds = chunk_bin_inds[valid_mask]
        valid_stats = chunk_stats[valid_mask]
        defined = ~cp.isnan(valid_stats)
        for s in range(chunk_stats.shape[1]):
            cp.add.at(
                bin_sums[:, s], valid_bin_inds,
                cp.where(defined[:, s], valid_stats[:, s], 0.0),
            )
            cp.add.at(
                bin_counts[:, s], valid_bin_inds,
                defined[:, s].astype(cp.float64),
            )


def _stream_ld_single_pop(streaming_hm, *, bp_bins, raw, chunk_size):
    """Chunk-streamed dispatch for ``compute_ld_statistics_gpu_single_pop``."""
    bp_bins_arr = np.array(bp_bins)
    max_dist = float(bp_bins_arr[-1])
    n_bins = len(bp_bins_arr) - 1
    bp_bins_cp = cp.array(bp_bins_arr)
    if chunk_size == 'auto':
        num_stats = 3  # single-pop DD/Dz/pi2
        chunk_size_int = _estimate_ld_chunk_size(
            streaming_hm.num_haplotypes, num_stats)
    else:
        chunk_size_int = int(chunk_size)
    bin_sums = cp.zeros((n_bins, 3), dtype=cp.float64)
    bin_counts = cp.zeros((n_bins, 3), dtype=cp.float64)

    n_dropped = 0
    tail_haps, tail_pos = None, None
    for _, _, chunk_hm in streaming_hm.iter_gpu_chunks():
        biallelic = chunk_hm.restrict_to_biallelic()
        n_dropped += chunk_hm.num_variants - biallelic.num_variants
        chunk_hm = biallelic.restrict_to_segregating()
        chunk_haps = chunk_hm._biallelic_indicator()
        chunk_pos = chunk_hm.positions
        if not isinstance(chunk_pos, cp.ndarray):
            chunk_pos = cp.array(chunk_pos)
        if chunk_haps.shape[1] == 0:
            continue
        stitched_haps, stitched_pos, n_tail = _stitch_with_tail(
            chunk_haps, chunk_pos, tail_haps, tail_pos
        )
        _accumulate_pair_bins(
            stitched_haps, stitched_pos, bp_bins_cp, n_bins,
            max_dist, chunk_size_int, n_tail,
            bin_sums=bin_sums, bin_counts=bin_counts,
            pop1_indices=None, pop2_indices=None,
        )
        tail_haps, tail_pos = _new_tail(stitched_haps, stitched_pos, max_dist)
        del stitched_haps, stitched_pos, chunk_haps, chunk_pos

    from ._warnings import _warn_biallelic_only
    _warn_biallelic_only(
        n_dropped, context="compute_ld_statistics_gpu_single_pop")
    return _format_ld_single_pop(bp_bins_arr, bin_sums, bin_counts, raw)


def _stream_ld_two_pops(streaming_hm, *, bp_bins, pop1, pop2, raw,
                        chunk_size):
    """Chunk-streamed dispatch for ``compute_ld_statistics_gpu_two_pops``."""
    bp_bins_arr = np.array(bp_bins)
    max_dist = float(bp_bins_arr[-1])
    n_bins = len(bp_bins_arr) - 1
    bp_bins_cp = cp.array(bp_bins_arr)
    pop1_indices = streaming_hm.sample_sets[pop1]
    pop2_indices = streaming_hm.sample_sets[pop2]
    if chunk_size == 'auto':
        num_stats = 15  # two-pop DD/Dz/pi2
        num_haplos = max(len(pop1_indices), len(pop2_indices))
        chunk_size_int = _estimate_ld_chunk_size(num_haplos * 2, num_stats)
    else:
        chunk_size_int = int(chunk_size)
    bin_sums = cp.zeros((n_bins, 15), dtype=cp.float64)
    bin_counts = cp.zeros((n_bins, 15), dtype=cp.float64)

    n_dropped = 0
    tail_haps, tail_pos = None, None
    for _, _, chunk_hm in streaming_hm.iter_gpu_chunks():
        biallelic = chunk_hm.restrict_to_biallelic()
        n_dropped += chunk_hm.num_variants - biallelic.num_variants
        chunk_hm = biallelic.restrict_to_segregating()
        chunk_haps = chunk_hm._biallelic_indicator()
        chunk_pos = chunk_hm.positions
        if not isinstance(chunk_pos, cp.ndarray):
            chunk_pos = cp.array(chunk_pos)
        if chunk_haps.shape[1] == 0:
            continue
        stitched_haps, stitched_pos, n_tail = _stitch_with_tail(
            chunk_haps, chunk_pos, tail_haps, tail_pos
        )
        _accumulate_pair_bins(
            stitched_haps, stitched_pos, bp_bins_cp, n_bins,
            max_dist, chunk_size_int, n_tail,
            bin_sums=bin_sums, bin_counts=bin_counts,
            pop1_indices=pop1_indices, pop2_indices=pop2_indices,
        )
        tail_haps, tail_pos = _new_tail(stitched_haps, stitched_pos, max_dist)
        del stitched_haps, stitched_pos, chunk_haps, chunk_pos

    from ._warnings import _warn_biallelic_only
    _warn_biallelic_only(
        n_dropped, context="compute_ld_statistics_gpu_two_pops")
    return _format_ld_two_pops(bp_bins_arr, bin_sums, bin_counts, raw)


def _mean_row(sums_row, counts_row):
    """Elementwise ``sums_row / counts_row``, NaN where a statistic had no
    defined pair in this bin."""
    row = np.full(sums_row.shape, np.nan)
    defined = counts_row > 0
    row[defined] = sums_row[defined] / counts_row[defined]
    return row


def _format_ld_single_pop(bp_bins_arr, bin_sums, bin_counts, raw):
    # One device->host transfer for each accumulator; per-bin format
    # then reads from host memory rather than syncing per element.
    sums = cp.asnumpy(bin_sums)
    counts = cp.asnumpy(bin_counts)
    out = {}
    for i in range(len(bp_bins_arr) - 1):
        key = (float(bp_bins_arr[i]), float(bp_bins_arr[i + 1]))
        if raw:
            out[key] = (float(sums[i, 0]), float(sums[i, 1]), float(sums[i, 2]))
        else:
            row = _mean_row(sums[i], counts[i])
            out[key] = (float(row[0]), float(row[1]), float(row[2]))
    return out


def _format_ld_two_pops(bp_bins_arr, bin_sums, bin_counts, raw):
    sums = cp.asnumpy(bin_sums)
    counts = cp.asnumpy(bin_counts)
    names = _ld_names(2)
    out = {}
    for i in range(len(bp_bins_arr) - 1):
        key = (float(bp_bins_arr[i]), float(bp_bins_arr[i + 1]))
        row = sums[i] if raw else _mean_row(sums[i], counts[i])
        out[key] = OrderedDict(
            (name, float(row[j])) for j, name in enumerate(names)
        )
    return out


# =============================================================================
# Re-exports from ld_pipeline for backward compatibility
# =============================================================================
from .ld_pipeline import (  # noqa: E402, F401
    estimate_ld_chunk_size as _estimate_ld_chunk_size,
    iter_pairs_within_distance as _iter_pairs_within_distance,
    compute_counts_for_pairs as _compute_counts_for_pairs,
    compute_genotype_counts_for_pairs as _compute_genotype_counts_for_pairs,
    compute_two_pop_statistics_batch as _compute_two_pop_statistics_batch,
    compute_single_pop_statistics_batch as _compute_single_pop_statistics_batch,
    ld_names as _ld_names,
    het_names as _het_names,
    generate_stat_specs as _generate_stat_specs,
    PopData as _PopData,
)

