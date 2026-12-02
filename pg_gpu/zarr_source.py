"""Lazy view over a VCZ zarr store for chunked / subset reads.

``ZarrGenotypeSource`` opens a VCZ store and exposes the read patterns the
streaming HaplotypeMatrix path needs: ``slice_region`` for the full-haplotype
windowed-scan chunks, ``slice_subsample`` for the sample-subset reads (LD
probes, joint SFS subsamples), and ``iter_chunks`` for generating the
genomic intervals a streaming loop walks. No genotype data is materialized
at construction -- each slice call reads exactly the variants and samples
the caller asked for.

Currently supports VCZ (bio2zarr) layout only. Flat / grouped scikit-allel
layouts are detected and rejected with a clear conversion hint; callers
that want streaming on those layouts should re-encode via
``HaplotypeMatrix.vcf_to_zarr`` or ``HaplotypeMatrix.to_zarr(format='vcz')``.
"""

import warnings

import cupy as cp
import numpy as np
import zarr

from .zarr_io import (_region_mask, _vcz_contig_index, detect_zarr_layout,
                      parse_region)


#: Maximum contiguous-run count before ``slice_subsample_gpu`` falls
#: back to the host-staged path. Each run reads one zarr slab, so a
#: subset scattered across many runs spends more time on kvikio
#: dispatch than the host oindex path would.
_SLICE_SUBSAMPLE_GPU_MAX_RUNS = 64


def _codec_name_from_metadata(meta):
    """Return the compression codec name from ``call_genotype`` array
    metadata (zarr's ``metadata.to_dict()``), or None when the array is
    uncompressed.

    Reads either the zarr v3 codec pipeline or the single zarr v2
    compressor, so the caller never parses the on-disk metadata layout
    itself. Descends into a v3 sharding codec, whose compressor sits one
    level down in the shard's own pipeline. The v3 ``bytes`` codec is a
    transparent reinterpretation, not a compressor, so it is skipped.
    """
    codecs = meta.get("codecs")
    if codecs is not None:  # zarr v3 codec pipeline
        for entry in codecs:
            name = entry.get("name") if isinstance(entry, dict) else None
            if name == "sharding_indexed":
                # The shard frames an inner pipeline that holds the real
                # compressor; recurse on its configuration (also a dict
                # with a "codecs" list).
                nested = _codec_name_from_metadata(entry.get("configuration", {}))
                if nested is not None:
                    return nested
            elif name and name != "bytes":
                return name
        return None
    compressor = meta.get("compressor")  # zarr v2 single compressor
    if isinstance(compressor, dict):
        return compressor.get("id")
    return None


class ZarrGenotypeSource:
    """Open a VCZ store and expose chunked + subset read primitives.

    Parameters
    ----------
    path : str
        Filesystem path to a VCZ zarr store.
    region : str, optional
        Genomic region string; see ``pg_gpu.zarr_io.parse_region`` for
        the accepted forms (``'chrom'`` alone picks a contig). The
        source is single-contig regardless: a multi-contig store
        without ``region`` raises.
    pop_assignment : str, optional
        Tab-delimited file mapping ``sample`` -> ``pop`` (same format as
        ``HaplotypeMatrix.load_pop_file``). Default ``None`` looks for
        ``<path>.pops.tsv`` next to the store and uses it if present;
        emits a one-line stderr note so the auto-load isn't invisible.
        Pass ``pop_assignment=False`` to disable the auto-load entirely.
    contig_id : str, optional
        Pick a contig by name when ``region`` does not name one; an
        alias for ``region='chrom'``.

    Attributes
    ----------
    num_variants : int
        Variants inside ``region`` (or the whole store), after contig
        selection.
    ploidy : int
        Length of the store's ploidy axis, 1 or 2.
    num_diploids : int
        Sample-axis length: the samples of the store, at either ploidy.
    num_haplotypes : int
        ``ploidy * num_diploids``.
    site_pos : ndarray
        Variant positions (host), length ``num_variants``.
    chrom : str
        Selected contig name.
    chunks : tuple
        ``call_genotype`` chunk shape.
    zarr_format : int
        Zarr metadata version of the store (2 or 3). kvikio's nvCOMP GPU
        decoder needs a v3 store; a v2 store decodes through the CPU
        numcodecs path.
    codec : str or None
        ``call_genotype`` compression codec name (e.g. ``'zstd'``,
        ``'blosc'``), or None when the array is uncompressed.
    pop_cols : dict or None
        ``{pop_name: ndarray[hap_axis_indices]}`` when a pop file was
        resolved, else None.
    ancestral_codes : ndarray or None
        After ``set_ancestral``: the allele code of the ancestral allele of
        each variant of the source, int8, length ``num_variants``.
    """

    def __init__(self, path, *, region=None, pop_assignment=None,
                 contig_id=None):
        self.path = str(path)
        self._store = zarr.open_group(self.path, mode="r")

        layout = detect_zarr_layout(self._store)
        if layout != "vcz":
            raise ValueError(
                f"ZarrGenotypeSource currently supports VCZ layout only; "
                f"got {layout!r}. Re-encode via HaplotypeMatrix.vcf_to_zarr "
                f"or HaplotypeMatrix.to_zarr(format='vcz')."
            )

        all_contigs = np.array(self._store["variant_contig"])
        all_pos = np.array(self._store["variant_position"])

        chrom, start, stop = parse_region(region)
        self._region_start = start
        self._region_stop = stop - 1 if stop is not None else None
        contig_idx, self.chrom = _vcz_contig_index(
            self._store, all_contigs, contig_id if chrom is None else chrom)
        mask = (all_contigs == contig_idx) & _region_mask(all_pos, start, stop)

        self._zarr_var_indices = np.where(mask)[0]
        self.site_pos = all_pos[mask]

        cg = self._store["call_genotype"]
        # The ploidy comes from the store metadata alone (no genotype read);
        # a haploid call padded to a ploidy-2 axis is a per-chunk check, in
        # _raise_if_ploidy_pad.
        from ._warnings import _require_supported_ploidy
        self.ploidy = int(cg.shape[2])
        _require_supported_ploidy(self.ploidy, f"zarr store '{self.path}'")
        self.chunks = tuple(cg.chunks)
        # Read the codec and zarr format off the handle already in hand,
        # so the fetcher-selection layer can tell a GPU-decodable v3
        # store from a v2 store (which decodes on the CPU) without
        # reopening or parsing the on-disk metadata itself.
        meta = cg.metadata.to_dict()
        self.zarr_format = int(meta.get("zarr_format", 3))
        self.codec = _codec_name_from_metadata(meta)
        # The store's sample axis; each sample has ``ploidy`` haplotypes.
        self.num_diploids = int(cg.shape[1])
        self.num_haplotypes = self.ploidy * self.num_diploids
        self.num_variants = int(self.site_pos.size)

        self.pop_cols = self._resolve_pop_assignment(pop_assignment)
        self.ancestral_codes = None
        # The positions of the first and last variant. set_ancestral drops
        # variants, and a drop must not move the bounds of the source.
        self._mappable = ((int(self.site_pos[0]), int(self.site_pos[-1]))
                          if self.num_variants else (0, 0))

    def _raise_if_ploidy_pad(self, block, dip_indices=None):
        """Raise if ``block`` holds bio2zarr's ploidy-pad sentinel (-2): a
        call padded out to this store's ploidy axis because the sample's
        own ploidy there is shorter. One ``min()`` covers the common case
        where nothing is wrong; only a hit pays for finding which
        sample(s) -- named from this one chunk only, since streaming reads
        one chunk at a time and a later one could hold more.
        """
        if self.ploidy != 2 or int(block.min()) > -2:
            return
        mask = (block == -2).any(axis=(0, 2))
        mask = mask.get() if hasattr(mask, 'get') else mask
        dips = np.where(mask)[0]
        if dip_indices is not None:
            dips = np.asarray(dip_indices)[dips]
        names = (list(np.array(self._store["sample_id"]))
                 if "sample_id" in self._store
                 else [f"diploid index {i}" for i in range(self.num_diploids)])
        from ._warnings import ISSUE_URL, _format_sample_list
        listed = _format_sample_list(names, dips)
        raise ValueError(
            f"zarr store '{self.path}' contains a mixed-ploidy pad value "
            f"(-2) for sample(s) {listed} (at least -- a later chunk "
            f"could hold more). pg_gpu loads these as diploid, so each "
            f"haploid call becomes a half-missing diploid -- doubling the "
            f"haplotype count and biasing every statistic. Haploid calls "
            f"load only from a store with a ploidy axis of 1 (see "
            f"{ISSUE_URL}).")

    def set_ancestral(self, tag, lowercase_known=True, already_polarized=False):
        """Polarize the source by the INFO tag ``tag``.

        Reads the ancestral allele and the allele strings of the source's
        variants once, keeps their codes in ``ancestral_codes`` for the
        chunk builder to recode with, and drops the variants with no known
        ancestral allele from the source, so ``site_pos``,
        ``num_variants`` and every slice hold the kept variants only. The
        bounds (``mappable_lo``, ``mappable_hi`` and the chunk grid) stay
        those of all the variants, as on the eager path. Raises when the
        store is ``already_polarized`` and the tag would move code 0.
        """
        from ._warnings import _check_unknown_ancestral
        from .zarr_io import check_not_polarized_twice, read_ancestral_codes
        whole = self._zarr_var_indices.size == self._store["variant_position"].shape[0]
        codes = read_ancestral_codes(
            self._store, tag, None if whole else self._zarr_var_indices,
            lowercase_known)
        check_not_polarized_twice(already_polarized, codes,
                                  f"from_zarr(ancestral={tag!r})")
        known = codes >= 0
        _check_unknown_ancestral(codes.size - int(known.sum()), codes.size,
                                 f"from_zarr(ancestral={tag!r})")
        self._zarr_var_indices = self._zarr_var_indices[known]
        self.site_pos = self.site_pos[known]
        self.num_variants = int(self.site_pos.size)
        self.ancestral_codes = codes[known]

    @property
    def region_start(self):
        """Lower edge of requested region"""
        return self._region_start

    @property
    def region_stop(self):
        """Upper edge of requested region"""
        return self._region_stop

    @property
    def mappable_lo(self):
        """Position of the first variant in the source (or 0 if empty)."""
        return self._mappable[0]

    @property
    def mappable_hi(self):
        """Position of the last variant in the source."""
        return self._mappable[1]

    @property
    def grid_start(self):
        """Absolute inclusive lower edge the chunk grid tiles to"""
        return self.region_start if self.region_start is not None else self.mappable_lo

    @property
    def grid_end(self):
        """Absolute inclusive upper edge the chunk grid tiles to"""
        return self.region_stop if self.region_stop is not None else self.mappable_hi



    def slice_region(self, left, right):
        """Read every haplotype for variants in the closed ``[left, right]`` interval.

        Both bounds are inclusive, matching ``iter_chunks``' inclusive chunk
        edges and ``materialize``'s inclusive region bounds. Adjacent chunk
        edges do not overlap (one chunk's ``right`` is one bp below the next
        chunk's ``left``), so a variant lands in exactly one chunk.

        Parameters
        ----------
        left, right : int
            Inclusive genomic bp bounds.

        Returns
        -------
        gt : ndarray, shape (n_var, num_diploids, ploidy), dtype int8
            Raw call_genotype block, ``-1`` for multiallelic rows.
        pos : ndarray, shape (n_var,), dtype int64
            Variant positions.
        """
        lo, hi = self._site_index_range(left, right)
        if hi <= lo:
            return (np.empty((0, self.num_diploids, self.ploidy), np.int8),
                    np.empty(0, np.int64))
        zlo, zhi, rows = self._zarr_row_range(lo, hi)
        gt = np.asarray(self._store["call_genotype"][zlo:zhi])
        if rows is not None:
            gt = gt[rows]
        self._raise_if_ploidy_pad(gt)
        pos = self.site_pos[lo:hi].copy()
        return gt, pos

    def slice_region_gpu(self, left, right, *, cg):
        """Like ``slice_region`` but reads through a caller-provided
        ``cg`` -- the ``call_genotype`` zarr array on a group opened
        from a ``kvikio.zarr.GDSStore`` with the GPU buffer prototype
        active. The chunk lands on the GPU via the active buffer
        prototype.

        ``cg`` is passed in (not opened here) because zarr caches the
        codec pipeline on the group at open time; the caller opens
        the group once after toggling ``zarr.config.enable_gpu()``
        and reuses the resulting array across every chunk in the
        iteration. Per-call opens would cost ~ms per chunk and add
        nothing.
        """
        lo, hi = self._site_index_range(left, right)
        if hi <= lo:
            return (cp.empty((0, self.num_diploids, self.ploidy), cp.int8),
                    np.empty(0, np.int64))
        zlo, zhi, rows = self._zarr_row_range(lo, hi)
        gt = cg[zlo:zhi]
        if rows is not None:
            gt = gt[cp.asarray(rows)]
        self._raise_if_ploidy_pad(gt)
        pos = self.site_pos[lo:hi].copy()
        return gt, pos

    def _zarr_row_range(self, lo, hi):
        """Map an in-source row range ``[lo, hi)`` to the row range
        ``[zlo, zhi)`` of the store's ``call_genotype``, and the rows of
        that block that are the source's own.

        The region filter leaves one run of rows, so the block is the
        variants and ``rows`` is None. After ``set_ancestral`` drops
        variants the run has other rows between them, and ``rows`` indexes
        the kept ones within the block.
        """
        zlo = int(self._zarr_var_indices[lo])
        zhi = int(self._zarr_var_indices[hi - 1]) + 1
        rows = (None if zhi - zlo == hi - lo
                else self._zarr_var_indices[lo:hi] - zlo)
        return zlo, zhi, rows

    def slice_subsample_gpu(self, left, right, hap_cols, *, cg):
        """Like ``slice_subsample(to_gpu=True)`` but reads chunks
        through the caller-provided ``cg`` -- a ``call_genotype``
        zarr array on a group opened from a ``kvikio.zarr.GDSStore``
        with the GPU buffer prototype active. Decompression happens
        on the GPU (nvCOMP) rather than via the synchronous host-side
        ``oindex`` codec pipeline, which at biobank-scale sample
        subsets is minutes per call.

        Sample-axis subsetting works by grouping the requested
        diploids into contiguous runs (typically one or two for a
        population-subset read), reading each run as a contiguous
        ``cg[zlo:zhi, rlo:rhi, :]`` slab that kvikio decompresses
        directly to GPU memory, then doing one GPU fancy-index to
        assemble the ``(n_var, len(hap_cols))`` result. Pathologically
        scattered subsets (every dip its own run) fall back to
        ``slice_subsample(to_gpu=True)``.

        ``right`` is inclusive, matching ``slice_subsample`` and its sole
        caller ``materialize``.

        Returns
        -------
        gm : cupy.ndarray, shape (n_var, len(hap_cols)), dtype int8
        pos : ndarray, shape (n_var,), dtype int64
        """
        lo, hi = self._site_index_range(left, right)
        hap_cols = np.asarray(hap_cols, dtype=np.int64)
        if hi <= lo:
            return (cp.empty((0, len(hap_cols)), cp.int8),
                    np.empty(0, np.int64))
        zlo, zhi, rows = self._zarr_row_range(lo, hi)

        dip_idx = hap_cols // self.ploidy
        copy_idx = hap_cols % self.ploidy
        unique_dips, inv = np.unique(dip_idx, return_inverse=True)

        # Group sorted unique_dips into contiguous diploid-axis runs.
        # Two for a typical two-population subset, one for single-pop.
        breaks = np.where(np.diff(unique_dips) != 1)[0]
        run_lo = np.concatenate([unique_dips[:1], unique_dips[breaks + 1]])
        run_hi = np.concatenate([unique_dips[breaks] + 1, unique_dips[-1:] + 1])

        # Fall back if the subset is so scattered that per-run slab
        # reads would no longer amortize. The pair of contiguous runs
        # typical of LD probes has len(run_lo) == 2.
        if len(run_lo) > _SLICE_SUBSAMPLE_GPU_MAX_RUNS:
            return self.slice_subsample(left, right, hap_cols, to_gpu=True)

        # One contiguous slab per run via kvikio's GPU-buffer codec
        # pipeline, then concatenate. ``slab_offset`` maps each entry
        # in ``unique_dips`` to its position in the concatenated block.
        slabs = []
        slab_offset = np.zeros(unique_dips.size, dtype=np.int64)
        cum = 0
        for rlo, rhi in zip(run_lo, run_hi):
            slabs.append(cg[zlo:zhi, int(rlo):int(rhi), :])
            in_run = (unique_dips >= rlo) & (unique_dips < rhi)
            slab_offset[in_run] = unique_dips[in_run] - rlo + cum
            cum += int(rhi - rlo)
        block_gpu = (slabs[0] if len(slabs) == 1
                     else cp.concatenate(slabs, axis=1))
        del slabs
        # block_gpu's diploid axis is each run's full [rlo, rhi) span, in
        # run order -- not unique_dips, which can skip diploids a run read
        # but nothing requested.
        self._raise_if_ploidy_pad(block_gpu, dip_indices=np.concatenate(
            [np.arange(int(rlo), int(rhi)) for rlo, rhi in zip(run_lo, run_hi)]))
        if rows is not None:
            block_gpu = block_gpu[cp.asarray(rows)]

        # Final GPU fancy-index: for each requested hap_col, pick the
        # right (sample, copy) cell.
        gm_gpu = block_gpu[:,
                            cp.asarray(slab_offset[inv], dtype=cp.int64),
                            cp.asarray(copy_idx, dtype=cp.int64)]
        del block_gpu
        pos = self.site_pos[lo:hi].copy()
        return gm_gpu, pos

    def slice_subsample(self, left, right, hap_cols, *, to_gpu=False):
        """Read variants in the closed ``[left, right]`` restricted to ``hap_cols``.

        ``right`` is inclusive (``materialize`` is the only caller and its
        region bounds are inclusive).

        ``hap_cols`` is an iterable of haplotype-axis indices in
        ``[0, ploidy * num_diploids)``. Uses zarr's ``oindex`` for the
        sample-axis subset; with bio2zarr-style sample chunking only
        the chunks containing the requested diploids are decompressed.

        Parameters
        ----------
        to_gpu : bool
            When ``True`` the returned ``gm`` is a cupy array on the
            GPU. The ploidy gather is done on the GPU regardless --
            this kwarg only controls whether ``gm`` gets downloaded
            back to host before returning. Callers that immediately
            upload the result (e.g. ``materialize``) should pass
            ``to_gpu=True`` to avoid the round-trip.

        Returns
        -------
        gm : ndarray (host) or cupy.ndarray (device), shape
             ``(n_var, len(hap_cols))``, dtype ``int8``
            ``-1`` for multiallelic rows.
        pos : ndarray, shape (n_var,), dtype int64
            Variant positions.
        """
        lo, hi = self._site_index_range(left, right)
        hap_cols = np.asarray(hap_cols, dtype=np.int64)
        if hi <= lo:
            empty = (cp.empty((0, len(hap_cols)), cp.int8) if to_gpu
                     else np.empty((0, len(hap_cols)), np.int8))
            return empty, np.empty(0, np.int64)
        zlo, zhi, rows = self._zarr_row_range(lo, hi)

        # Haplotype rows follow the canonical order, so hap j belongs to
        # sample j // ploidy at copy j % ploidy (dip j // 2, copy j % 2 for
        # a diploid). VCZ stores (n_var, n_samples, ploidy) so we have
        # to translate each requested hap index into (sample, copy)
        # and feed unique dips through oindex (zarr's oindex on a 3-D axis
        # does not de-duplicate, and requesting the same dip twice would
        # double-decompress its sample chunk).
        dip_idx = hap_cols // self.ploidy
        copy_idx = hap_cols % self.ploidy
        unique_dips, inv = np.unique(dip_idx, return_inverse=True)

        block_host = np.asarray(
            self._store["call_genotype"].oindex[zlo:zhi, unique_dips, :]
        )
        self._raise_if_ploidy_pad(block_host, dip_indices=unique_dips)
        # Ploidy gather on the GPU: at biobank-scale sample subsets
        # (~10 k samples in ``inv`` over hundreds of thousands of
        # variants) the equivalent ``block[:, inv, copy_idx]`` host
        # fancy-index is single-threaded numpy and takes tens of
        # seconds per Mb of variants; the parallel cupy gather is
        # sub-second.
        block_gpu = cp.asarray(block_host)
        del block_host
        if rows is not None:
            block_gpu = block_gpu[cp.asarray(rows)]
        gm_gpu = block_gpu[:, cp.asarray(inv, dtype=cp.int64),
                            cp.asarray(copy_idx, dtype=cp.int64)]
        del block_gpu
        pos = self.site_pos[lo:hi].copy()
        if to_gpu:
            return gm_gpu, pos
        return cp.asnumpy(gm_gpu), pos

    def iter_chunks(self, chunk_bp):
        """Yield closed ``[left, right]`` genomic intervals tiling the source.

        Right edges are inclusive and non-overlapping (``right`` of one chunk is one bp below the next ``left``); the final chunk's ``right`` is ``grid_end``.
        """
        start = self.grid_start
        end = self.grid_end
        s = start
        if end == 0:
            return
        while s <= end:
            yield s, min(s + chunk_bp - 1, end)
            s += chunk_bp

    def _site_index_range(self, left, right):
        """Return ``(lo, hi)`` selecting every variant in the closed genomic
        interval ``[left, right]`` -- both bounds inclusive. The pair is a
        slice range (``site_pos[lo:hi]``), so ``side="right"`` maps the
        inclusive ``right`` bound onto the exclusive slice end ``hi``."""
        lo = int(np.searchsorted(self.site_pos, left, side="left"))
        hi = int(np.searchsorted(self.site_pos, right, side="right"))
        return lo, hi

    def _resolve_pop_assignment(self, pop_assignment):
        from .zarr_io import normalize_pop_input

        # Defer the sample_id lookup until we actually need it -- some
        # test fixtures write minimal VCZ stores without a sample_id
        # array, and a missing companion .pops.tsv should not need it.
        if "sample_id" in self._store:
            sample_ids = list(np.array(self._store["sample_id"]))
        else:
            sample_ids = []
        pop_map = normalize_pop_input(
            pop_assignment, zarr_path=self.path,
            sample_names=sample_ids,
            zarr_store=self._store,
            announce_prefix="ZarrGenotypeSource",
        )
        if pop_map is None:
            return None

        idx_by_name = {str(s): i for i, s in enumerate(sample_ids)}
        pop_to_dips = {}
        for sample, pop in pop_map.items():
            i = idx_by_name.get(str(sample))
            if i is None:
                warnings.warn(
                    f"pop_assignment sample {sample!r} not in store; "
                    f"skipping",
                    stacklevel=2,
                )
                continue
            pop_to_dips.setdefault(pop, []).append(i)

        # Map sample indices to haplotype-axis indices: under the canonical
        # row order sample i lives at the ``ploidy`` haps from ploidy * i
        # (2i and 2i+1 for a diploid), which is what build_haplotype_matrix
        # produces and load_pop_file expects.
        copies = np.arange(self.ploidy, dtype=np.int64)
        pop_cols = {}
        for pop, dips in pop_to_dips.items():
            dips = np.asarray(sorted(dips), dtype=np.int64)
            pop_cols[pop] = (self.ploidy * dips[:, None] + copies).ravel()
        return pop_cols
