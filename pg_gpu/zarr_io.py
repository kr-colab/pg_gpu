"""Zarr I/O utilities for VCZ (bio2zarr) and scikit-allel formats."""

import os
import shutil
import re
import sys

import numpy as np


# A colon-less string is a bare span ('1000-2000') only if it looks like
# one; anything else is a chromosome name.
_BARE_SPAN = re.compile(r'^[\d,_]+-[\d,_]*$')


def parse_region(region):
    """Parse a samtools-style region string into ``(chrom, start, stop)``.

    Accepts the forms samtools, tabix, and bcftools do: ``'chrom'``,
    ``'chrom:start'``, ``'chrom:start-'``, and ``'chrom:start-end'``, with
    optional thousands separators, comma or underscore
    (``'chr1:1,000-2,000'``, ``'chr1:1_000-2_000'``). Both ends are
    inclusive, so ``'X:500-500'`` names one position. A bare
    ``'start-end'`` span with no chromosome is also accepted and returns
    ``chrom=None``.

    The returned ``stop`` is ``end + 1``, so ``(start, stop)`` is the
    half-open interval the rest of pg_gpu works in (``slice_region``,
    ``materialize``, windows) and ``positions < stop`` is the right test.
    A bound the string leaves open is ``None``, and ``None`` itself
    parses to ``(None, None, None)``.
    """
    if region is None:
        return None, None, None
    chrom, sep, coords = region.rpartition(':')
    if not sep:
        chrom, coords = ((None, region) if _BARE_SPAN.match(region)
                         else (region, ''))
    start_s, _, end_s = coords.partition('-')
    try:
        start = int(start_s.replace(',', '')) if start_s else None
        end = int(end_s.replace(',', '')) if end_s else None
    except ValueError:
        raise ValueError(
            f"bad region string {region!r}: expected 'chrom', 'chrom:start', "
            f"or 'chrom:start-end'") from None
    return chrom or None, start, None if end is None else end + 1


def _region_mask(positions, start, stop):
    """Boolean mask of ``positions`` inside the half-open ``[start, stop)``;
    a ``None`` bound is open on that side."""
    if start is None and stop is None:
        return np.ones(len(positions), dtype=bool)
    if start is None:
        return positions < stop
    if stop is None:
        return positions >= start
    return (positions >= start) & (positions < stop)


def _distinct_contigs(names):
    """The distinct contig names in a per-variant CHROM column, in order."""
    names = np.asarray(names)
    if not len(names):
        return []
    # One contig is the usual case; the elementwise test avoids a Python
    # pass over every variant.
    if (names == names[0]).all():
        return [str(names[0])]
    return list(dict.fromkeys(str(c) for c in names))


def _vcz_contig_index(store, contig_arr, chrom):
    """``(index, name)`` of ``chrom`` in a VCZ store's contig table, or of
    the only contig with variants when ``chrom`` is ``None``.

    Raises ``ValueError`` for an unknown name, or for ``None`` on a store
    whose variants span more than one contig.
    """
    contig_ids = list(np.array(store['contig_id']))
    if chrom is not None:
        if chrom not in contig_ids:
            raise ValueError(f"Contig {chrom!r} not found. Available: {contig_ids}")
        idx = contig_ids.index(chrom)
    elif contig_arr.size == 0:
        idx = 0
    else:
        # min and max settle the single-contig case without sorting a
        # copy of the whole variant axis.
        idx = int(contig_arr.min())
        if int(contig_arr.max()) != idx:
            names = [contig_ids[i] for i in np.unique(contig_arr)]
            raise ValueError(
                f"Store contains {len(names)} contigs: {names}. "
                "Pass region='chrom' or region='chrom:start-end' to select one."
            )
    return idx, (contig_ids[idx] if idx < len(contig_ids) else None)


def _allel_group(store, chrom):
    """The chromosome group ``chrom`` of a grouped scikit-allel store."""
    if chrom is None or chrom not in store:
        available = [k for k in store if hasattr(store[k], 'keys')]
        raise ValueError(f"Chromosome {chrom!r} not found. Available: {available}")
    return store[chrom]


def normalize_pop_input(pop_assignment, *, zarr_path, sample_names,
                         zarr_store=None, announce_prefix=""):
    """Normalize the flexible ``pop_assignment`` kwarg into a
    ``{sample_id -> pop_label}`` dict (or ``None`` to mean "no
    assignments").

    Accepted forms:

    * ``False`` -- disable both the companion ``.pops.tsv`` auto-load
      and any other source. Returns ``None``.
    * ``None`` -- auto-load ``<zarr_path>.pops.tsv`` if it exists.
      Returns the parsed mapping (or ``None`` if no companion is
      present). Announces the auto-load to stderr.
    * ``dict`` -- returned as-is.
    * ``numpy.ndarray`` / ``list`` of length ``len(sample_names)`` --
      one population label per sample, in the same order as
      ``sample_names``. Empty / ``""`` / ``None`` entries are skipped.
    * ``str`` -- first checked against ``zarr_store`` if provided: a
      key that resolves to a 1-D string array of the right length is
      read out of the store. Otherwise interpreted as a filesystem
      path to a tab-delimited ``sample\\tpop`` file with a header
      row.

    ``sample_names`` must be the store's sample axis (used both for
    array-shaped inputs and for path-shaped inputs to filter sample
    membership). ``zarr_store`` is optional; pass it when the caller
    has the open store handy so a zarr-key string is preferred over
    a same-named file on disk.
    """
    import numpy as np

    if pop_assignment is False:
        return None

    if pop_assignment is None:
        companion = str(zarr_path).rstrip("/") + ".pops.tsv"
        if not os.path.exists(companion):
            return None
        print(f"{announce_prefix}: auto-loaded pop file {companion}",
              file=sys.stderr, flush=True)
        pop_assignment = companion

    if isinstance(pop_assignment, dict):
        return {str(k): str(v) for k, v in pop_assignment.items() if v}

    if isinstance(pop_assignment, (list, tuple, np.ndarray)):
        labels = np.asarray(pop_assignment)
        if labels.ndim != 1:
            raise ValueError(
                f"pop_assignment array must be 1-D; got shape {labels.shape}")
        if len(labels) != len(sample_names):
            raise ValueError(
                f"pop_assignment array length {len(labels)} does not "
                f"match sample axis length {len(sample_names)}")
        return _pop_array_to_map(labels, sample_names)

    if isinstance(pop_assignment, str):
        if zarr_store is not None and pop_assignment in zarr_store:
            labels = np.asarray(zarr_store[pop_assignment][:])
            if labels.ndim != 1 or len(labels) != len(sample_names):
                raise ValueError(
                    f"zarr key {pop_assignment!r} has shape {labels.shape}; "
                    f"expected 1-D of length {len(sample_names)} to "
                    f"line up with the sample axis")
            return _pop_array_to_map(labels, sample_names)
        return _read_pop_tsv(pop_assignment)

    raise TypeError(
        f"pop_assignment must be a path, dict, array, zarr key, False, "
        f"or None; got {type(pop_assignment).__name__}")


def _pop_array_to_map(labels, sample_names):
    out = {}
    for sample, label in zip(sample_names, labels):
        if label is None:
            continue
        label = str(label)
        if not label or label.lower() == "nan":
            continue
        out[str(sample)] = label
    return out


def _read_pop_tsv(path):
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] != "sample":
                out[parts[0]] = parts[1]
    return out


def detect_zarr_layout(store):
    """Detect whether a zarr store uses VCZ or scikit-allel layout.

    Parameters
    ----------
    store : zarr.Group
        Opened zarr store.

    Returns
    -------
    str
        One of 'vcz', 'scikit-allel', or 'scikit-allel-grouped'.
    """
    if 'call_genotype' in store:
        return 'vcz'
    if 'calldata' in store:
        return 'scikit-allel'
    # Check for chromosome-group layout (e.g., Ag1000G: store['3L']['calldata/GT'])
    for key in store:
        item = store[key]
        if hasattr(item, 'keys') and 'calldata' in item:
            return 'scikit-allel-grouped'
    raise ValueError(
        "Unrecognized zarr layout. Expected VCZ (call_genotype) or "
        "scikit-allel (calldata/GT) fields."
    )


def read_genotypes_vcz(store, region=None):
    """Read genotype data from a VCZ-format zarr store.

    Parameters
    ----------
    store : zarr.Group
        Opened VCZ zarr store.
    region : str, optional
        Genomic region string; see ``parse_region`` for the accepted
        forms.

    Returns
    -------
    dict
        Keys: 'gt' (n_var, n_samples, ploidy), 'positions', 'samples',
        and 'variant_indices' -- the index array used to slice the
        store when ``region`` is given (``None`` for a whole-store
        read). Auxiliary callers (e.g. QC field readers) can reuse the
        same indices to keep their slices aligned with the genotype
        matrix. Also 'contigs', the list holding the contig read.
    """
    contig_arr = np.asarray(store['variant_contig'])
    chrom, start, stop = parse_region(region)
    # On a whole-store read this call is the multi-contig guard: a store
    # spanning several contigs needs a region to name one.
    contig_idx, contig = _vcz_contig_index(store, contig_arr, chrom)
    if region is not None:
        pos_arr = np.asarray(store['variant_position'])
        mask = (contig_arr == contig_idx) & _region_mask(pos_arr, start, stop)
        indices = np.where(mask)[0]
        if len(indices) == 0:
            raise ValueError(f"No variants in region {region}")
        gt = np.asarray(store['call_genotype'][indices])
        positions = pos_arr[indices]
        variant_indices = indices
    else:
        gt = np.asarray(store['call_genotype'])
        positions = np.asarray(store['variant_position'])
        variant_indices = None

    samples = list(np.array(store['sample_id'])) if 'sample_id' in store else None
    return {'gt': gt, 'positions': positions, 'samples': samples,
            'variant_indices': variant_indices,
            'contigs': [] if contig is None else [contig]}


def read_qc_fields(zarr_path, fields, variant_indices=None, region=None):
    """Pull requested VCF FORMAT/INFO arrays from any supported zarr layout.

    Dispatches on the store layout (VCZ vs scikit-allel flat vs scikit-allel
    grouped). For each bare tag, look up the per-variant key first and fall
    back to the per-genotype key; the lookup names depend on the layout:

    * **VCZ** (``bio2zarr`` output): ``variant_<tag>`` (INFO) then
      ``call_<tag>`` (FORMAT).
    * **scikit-allel** (flat or grouped): ``variants/<tag>`` (INFO) then
      ``calldata/<tag>`` (FORMAT). For a grouped layout (chromosome-keyed
      subgroups), the chrom in ``region`` selects which subgroup to read
      from.

    Tags matching neither are warned and dropped silently. ``variant_indices``,
    when provided, slices the variant axis to keep the returned arrays
    aligned with a windowed genotype matrix.
    """
    import zarr
    store = zarr.open_group(zarr_path, mode='r')
    layout = detect_zarr_layout(store)
    if layout == 'vcz':
        return _read_qc_fields_vcz(store, fields, variant_indices)
    if layout == 'scikit-allel-grouped':
        if region is None:
            # The genotype reader for this layout requires region= and would
            # have already raised; return empty rather than introducing a
            # second error message.
            return {}
        return _read_qc_fields_allel(_allel_group(store, parse_region(region)[0]),
                                     fields, variant_indices)
    return _read_qc_fields_allel(store, fields, variant_indices)


def _read_qc_fields_vcz(store, fields, variant_indices):
    """VCZ-style lookup: ``variant_<tag>`` / ``call_<tag>``."""
    return _pull_qc_fields(
        store, fields, variant_indices,
        var_key=lambda tag: f'variant_{tag}',
        call_key=lambda tag: f'call_{tag}',
        layout_label='VCZ',
    )


def _read_qc_fields_allel(group, fields, variant_indices):
    """scikit-allel-style lookup: ``variants/<tag>`` / ``calldata/<tag>``."""
    return _pull_qc_fields(
        group, fields, variant_indices,
        var_key=lambda tag: f'variants/{tag}',
        call_key=lambda tag: f'calldata/{tag}',
        layout_label='scikit-allel',
    )


def _pull_qc_fields(group, fields, variant_indices, *, var_key, call_key,
                     layout_label):
    """Layout-agnostic core: probe ``var_key(tag)`` then ``call_key(tag)``."""
    import warnings
    out = {}
    missing = []
    for tag in fields:
        vk = var_key(tag)
        ck = call_key(tag)
        if vk in group:
            arr = group[vk]
        elif ck in group:
            arr = group[ck]
        else:
            missing.append(tag)
            continue
        out[tag] = (np.asarray(arr[variant_indices])
                    if variant_indices is not None else np.asarray(arr))
    if missing:
        warnings.warn(
            f"{layout_label} quality fields not found and dropped: {missing}",
            stacklevel=4,
        )
    return out


def read_genotypes_allel(store, region=None, source="zarr store"):
    """Read genotype data from a scikit-allel format zarr store.

    Parameters
    ----------
    store : zarr.Group
        Opened scikit-allel zarr store.
    region : str, optional
        Genomic region string; see ``parse_region`` for the accepted
        forms. A region that names a contig selects by CHROM as well as
        by position, and raises ``ValueError`` when the store has a CHROM
        column without that contig.
    source : str
        Names the store in the error for variants on several contigs.

    Returns
    -------
    dict
        Keys: 'gt' (n_var, n_samples, ploidy), 'positions', 'samples',
        'contigs' (the one contig of the variants read, or empty when
        the store names none), and 'variant_indices' -- the int index array used to slice the
        store when ``region`` is given (``None`` for a whole-store
        read). Auxiliary callers (e.g. QC field readers) reuse the same
        indices to stay aligned with the genotype matrix.
    """
    from .accessible import _data_contig
    positions = np.asarray(store['variants/POS'])
    samples = list(np.array(store['samples'])) if 'samples' in store else None
    chrom_col = (np.asarray(store['variants/CHROM']).astype(str, copy=False)
                 if 'variants/CHROM' in store else None)
    chrom, start, stop = parse_region(region)
    variant_indices = None

    if region is not None:
        mask = _region_mask(positions, start, stop)
        # Positions repeat across contigs, so a named contig must also
        # select by CHROM; a bare 'start-end' span has no contig to match.
        if chrom is not None and chrom_col is not None:
            on_chrom = chrom_col == chrom
            if not on_chrom.any():
                raise ValueError(f"Contig {chrom!r} not found. "
                                 f"Available: {_distinct_contigs(chrom_col)}")
            mask &= on_chrom
        variant_indices = np.where(mask)[0]
        if len(variant_indices) == 0:
            raise ValueError(f"No variants in region {region}")
        positions = positions[variant_indices]
        if chrom_col is not None:
            chrom_col = chrom_col[variant_indices]

    # chrom_start/chrom_end are scalars, so a matrix holds one contig. The
    # contig comes from the CHROM values of the variants selected, else
    # from the region; data on several raise before the genotype read.
    if chrom_col is not None:
        contigs = _distinct_contigs(chrom_col)
    else:
        contigs = [] if chrom is None else [chrom]
    _data_contig(contigs, source, "load one contig with region=")

    # Read only the span of the selected variants, not the whole store.
    gt_arr = store['calldata/GT']
    if variant_indices is None:
        gt = np.asarray(gt_arr)
    else:
        lo, hi = int(variant_indices[0]), int(variant_indices[-1]) + 1
        gt = np.asarray(gt_arr[lo:hi])[variant_indices - lo]
    return {'gt': gt, 'positions': positions, 'samples': samples,
            'variant_indices': variant_indices, 'contigs': contigs}


def read_genotypes_allel_grouped(store, region):
    """Read genotype data from a chromosome-grouped scikit-allel store.

    Parameters
    ----------
    store : zarr.Group
        Opened zarr store with chromosome-level groups.
    region : str
        Genomic region string; see ``parse_region`` for the accepted
        forms.
        Required for grouped stores.

    Returns
    -------
    dict
        Keys: 'gt' (n_var, n_samples, ploidy), 'positions', 'samples'.
    """
    chrom, start, stop = parse_region(region)
    if chrom is None:
        available = [k for k in store if hasattr(store[k], 'keys')]
        raise ValueError(
            f"Grouped zarr store requires region='chrom' or "
            f"'chrom:start-end'. Available groups: {available}"
        )
    grp = _allel_group(store, chrom)
    positions = np.asarray(grp['variants/POS'])
    gt = np.asarray(grp['calldata/GT'])
    samples = list(np.array(grp['samples'])) if 'samples' in grp else None

    mask = _region_mask(positions, start, stop)
    variant_indices = np.where(mask)[0]
    positions = positions[mask]
    gt = gt[mask]
    if len(positions) == 0:
        raise ValueError(f"No variants in region {region}")

    return {'gt': gt, 'positions': positions, 'samples': samples,
            'variant_indices': variant_indices, 'contigs': [chrom]}


def ancestral_codes(ancestral, alleles, lowercase_known=True):
    """The allele code of the ancestral allele at each site.

    Parameters
    ----------
    ancestral : array-like of str, shape (n_variants,)
        The ancestral allele of each site, as a VCF ``AA`` tag gives it.
        Of a value with ``|`` (the Ensembl form, ``A|||``) the part before
        the first ``|`` counts; spaces around it do not.
    alleles : array-like of str, shape (n_variants, n_alleles)
        The allele strings of each site: column 0 is REF, the next columns
        are the ALT alleles, padded with ``''``.
    lowercase_known : bool
        Many files write a low-confidence ancestral call in lower case.
        True (default) reads it as known; False reads it as unknown.

    Returns
    -------
    ndarray, int8, shape (n_variants,)
        The column of ``alleles`` that equals the ancestral allele, without
        regard to case, or -1 where the state is unknown: an empty value,
        or one that is none of the site's alleles, which is what the usual
        placeholders (``.``, ``N``, ``-``) are.
    """
    # StringDType keeps one long indel allele from widening every element,
    # which a fixed-width unicode array would do.
    text = np.dtypes.StringDType()
    anc = np.asarray(ancestral).astype(text)
    alleles = np.asarray(alleles).astype(text)
    if alleles.ndim != 2 or anc.shape != alleles.shape[:1]:
        raise ValueError(
            f"ancestral must have one value per variant and alleles one row "
            f"per variant; got shapes {anc.shape} and {alleles.shape}")
    if alleles.shape[1] > 127:
        raise ValueError(
            f"{alleles.shape[1]} allele columns; allele codes are int8")
    anc = np.strings.strip(np.strings.partition(anc, np.array("|", dtype=text))[0])
    upper = np.strings.upper(anc)
    match = np.strings.upper(alleles) == upper[:, None]
    # '' pads the allele columns and stands for a missing AA, so an empty
    # value would match the padding of a site with fewer alleles.
    known = match.any(axis=1) & (anc != "")
    if not lowercase_known:
        known &= anc == upper
    return np.where(known, match.argmax(axis=1), -1).astype(np.int8)


def read_ancestral_codes(store, tag, variant_indices=None,
                         lowercase_known=True):
    """``ancestral_codes`` for the variants of an open VCZ store, from its
    ``variant_<tag>`` and ``variant_allele`` arrays.

    Raises when the store has no such arrays: the ancestral state then
    cannot be matched to allele codes, and a load that went on would give
    statistics polarized by REF with no sign of it.
    """
    absent = [k for k in (f'variant_{tag}', 'variant_allele') if k not in store]
    if absent:
        raise ValueError(
            f"ancestral={tag!r} needs the arrays {absent} that the store "
            f"does not have. A VCZ store from HaplotypeMatrix.vcf_to_zarr "
            f"(bio2zarr) has variant_allele, and variant_{tag} when the VCF "
            f"has that INFO tag; a store from to_zarr or a scikit-allel "
            f"store does not.")

    strings = _read_qc_fields_vcz(store, [tag, 'allele'], variant_indices)
    return ancestral_codes(strings[tag], strings['allele'], lowercase_known)


def check_not_polarized_twice(polarized, codes, context):
    """Raise when a recode would move code 0 of data that are marked
    polarized: the swap would put a derived allele at code 0 again."""
    n_moved = int((np.asarray(codes) > 0).sum()) if polarized else 0
    if n_moved:
        raise ValueError(
            f"{context}: the data are marked polarized (code 0 is the "
            f"ancestral allele), but the ancestral allele given here has "
            f"another code at {n_moved} sites, so a recode would move the "
            f"allele that the mark calls ancestral. If the mark is wrong, "
            f"call .set_unpolarized() first, or load with polarized=False.")


def swap_allele_columns(alleles, codes):
    """Allele strings with column 0 exchanged for the ancestral column at
    each site, so the strings keep naming the codes after a recode."""
    out = np.array(alleles, copy=True)
    rows = np.flatnonzero(np.asarray(codes) > 0)
    cols = np.asarray(codes)[rows].astype(np.int64)
    out[rows, 0], out[rows, cols] = alleles[rows, cols], alleles[rows, 0]
    return out


# Store attribute that holds the ``phased`` flag of the HaplotypeMatrix that
# wrote the store.
PHASED_ATTR = 'pg_gpu_phased'


# Store attribute that holds the ``polarized`` flag of the HaplotypeMatrix
# that wrote the store: whether allele code 0 is the ancestral allele.
POLARIZED_ATTR = 'pg_gpu_polarized'


def stored_polarized(store):
    """The ``polarized`` flag that ``HaplotypeMatrix.to_zarr`` recorded in an
    open store; False for a store with no record."""
    return bool(store.attrs.get(POLARIZED_ATTR, False))


def stored_phase(store):
    """The ``phased`` flag that ``HaplotypeMatrix.to_zarr`` recorded in an
    open store; False for a store with no record, such as one from another
    tool. It takes the group, not the path, so a loader reads the flag from
    the handle it has and opens the store no extra time."""
    return bool(store.attrs.get(PHASED_ATTR, False))


def _record_phase(store, phased, shape, chunks=None):
    """Record a matrix's ``phased`` flag in a store it is written to.

    The attribute is what ``from_zarr`` reads. A phased matrix also gets
    ``call_genotype_phased``, the VCZ field for phase; every call has the
    same value, so it is the fill value of an array with no stored chunk.
    An unphased matrix gets no such field: its flag says that phase was not
    declared, not that each call is known to be unphased. A store that has
    the field already (from the matrix's own ``fields``) keeps it.
    """
    store.attrs[PHASED_ATTR] = bool(phased)
    if phased and 'call_genotype_phased' not in store:
        store.create_array('call_genotype_phased', shape=shape, dtype='bool',
                           fill_value=True,
                           chunks='auto' if chunks is None else chunks[:2])


def _check_sample_names(samples, n_samples):
    """Raise when the sample names do not name each sample of a genotype
    array: the store's sample axis and its names would disagree."""
    if samples is not None and len(samples) != n_samples:
        raise ValueError(
            f"the store would have {n_samples} samples on its sample axis, "
            f"but samples has {len(samples)} names. For a HaplotypeMatrix, "
            f"set matrix.ploidy to the rows per sample, or correct "
            f"matrix.samples (None writes no names).")


def write_vcz(zarr_path, gt, positions, samples=None, contig_name=None,
              chunks=None, fields=None, phased=None, polarized=None):
    """Write genotype data in VCZ format.

    Parameters
    ----------
    zarr_path : str
        Output zarr store path.
    gt : ndarray, shape (n_variants, n_samples, ploidy)
        Genotype array.
    positions : ndarray, shape (n_variants,)
        Variant positions.
    samples : list of str, optional
        Sample names.
    contig_name : str, optional
        Chromosome/contig name.
    chunks : tuple of int, optional
        Chunk shape for ``call_genotype`` and ``call_genotype_mask``,
        e.g. ``(10000, 1000, 2)`` to mirror bio2zarr's defaults. When
        ``None`` (default) zarr picks the chunking, which on a small
        array is the whole array as a single chunk.
    fields : dict, optional
        Optional VCF FORMAT/INFO arrays to round-trip alongside the
        genotype matrix. Keys are bare VCF tags (``'GQ'``, ``'DP'``,
        ``'MQ'``, ...); values are arrays whose first axis is the
        variant axis. Shape disambiguates INFO vs FORMAT:

        * ``(n_variants,)`` writes to ``variant_<tag>`` (INFO).
        * ``(n_variants, n_samples)`` writes to ``call_<tag>`` (FORMAT).

        Anything else raises ``ValueError``. The dtype written matches
        the input array so the round-trip is byte-exact.
    phased : bool, optional
        The ``phased`` flag of a HaplotypeMatrix. When given, it is
        written as the ``pg_gpu_phased`` store attribute, which
        ``HaplotypeMatrix.from_zarr`` reads; ``True`` also writes
        ``call_genotype_phased``, the VCZ field for phase.
    polarized : bool, optional
        The ``polarized`` flag of a HaplotypeMatrix. When given, it is
        written as the ``pg_gpu_polarized`` store attribute, which
        ``HaplotypeMatrix.from_zarr`` reads.
    """
    import zarr
    n_var = len(positions)
    n_samples = gt.shape[1]
    _check_sample_names(samples, n_samples)
    store = zarr.open(zarr_path, mode='w')
    if chunks is None:
        store.create_array('call_genotype', data=gt.astype(np.int8))
        store.create_array('call_genotype_mask', data=(gt < 0))
    else:
        # create_array with explicit chunks needs shape + dtype rather
        # than `data=`, so the chunks=... kwarg is honored before any
        # write resizes the array.
        cg = store.create_array('call_genotype',
                                shape=gt.shape, chunks=chunks,
                                dtype='int8')
        cg[:] = gt.astype(np.int8)
        cm = store.create_array('call_genotype_mask',
                                shape=gt.shape, chunks=chunks,
                                dtype='bool')
        cm[:] = (gt < 0)
    store.create_array('variant_position', data=positions.astype(np.int32))
    if samples is not None:
        store.create_array('sample_id', data=np.array(samples, dtype='U'))
    if contig_name is not None:
        store.create_array('contig_id',
                           data=np.array([contig_name], dtype='U'))
        store.create_array('variant_contig',
                           data=np.zeros(len(positions), dtype=np.int8))
    if fields:
        for tag, arr in fields.items():
            arr = np.asarray(arr)
            if arr.ndim == 0 or arr.shape[0] != n_var:
                raise ValueError(
                    f"field {tag!r} must have a leading axis of length "
                    f"{n_var} (the variant axis); got shape "
                    f"{tuple(arr.shape)}")
            # FORMAT is exactly (n_var, n_samples); anything else with
            # the right leading axis is treated as INFO. Multi-dim INFO
            # (e.g. ``variant_AF`` arrives as ``(n_var, n_alt)`` from
            # bio2zarr) round-trips into ``variant_<tag>`` with its
            # full shape preserved.
            if arr.ndim == 2 and arr.shape == (n_var, n_samples):
                store.create_array(f'call_{tag}', data=arr)
            else:
                store.create_array(f'variant_{tag}', data=arr)
    # After the fields: a matrix can carry call_genotype_phased among them.
    if phased is not None:
        _record_phase(store, phased, (n_var, n_samples), chunks)
    if polarized is not None:
        store.attrs[POLARIZED_ATTR] = bool(polarized)


def allel_zarr_to_vcz(allel_path, vcz_path, *, contig=None, region=None,
                      variant_chunk=10_000, sample_chunk=1_000,
                      progress=False):
    """Convert a scikit-allel zarr store to vcz (bio2zarr) layout.

    Streams ``calldata/GT`` in variant blocks so chromosome-scale allel
    stores -- which the eager ``read_genotypes_allel`` would OOM on --
    can be converted without materializing the full genotype matrix.
    Writes ``call_genotype`` with bio2zarr-style sample-axis chunking so
    the pg_gpu streaming reader's kvikio backend can decode chunks on
    the GPU.

    Parameters
    ----------
    allel_path : str
        Source allel store. Either a flat layout with ``calldata/GT`` at
        the root, or a chromosome-grouped layout where each
        ``<contig>/calldata/GT`` is one chromosome. Both are accepted.
    vcz_path : str
        Destination vcz store path. Overwritten if it exists.
    contig : str, optional
        For grouped stores, the chromosome key to read. Required when
        the source is grouped and ``region`` does not name a contig.
        For flat stores, used as the ``contig_id`` label in the output.
    region : str, optional
        Region string restricting the conversion to a position range;
        see ``parse_region`` for the accepted forms, including a bare
        ``"start-end"`` on a flat store.
    variant_chunk : int
        Source variants read per streaming pass. Larger amortizes zarr
        read overhead; smaller bounds host RAM at biobank sample counts.
    sample_chunk : int
        Sample-axis chunk size in the output ``call_genotype``. Smaller
        chunks let the streaming reader's kvikio + nvCOMP decode overlap
        with compute on biobank-scale stores.
    progress : bool
        Print a one-line status per variant chunk to stderr.

    Notes
    -----
    Only the fields pg_gpu's streaming reader requires are written:
    ``call_genotype``, ``call_genotype_mask``, ``variant_position``,
    ``sample_id``, ``contig_id``, ``variant_contig``. Other allel
    columns (REF, ALT, FILTER, etc.) are not preserved.
    """
    import sys
    import zarr

    src = zarr.open_group(allel_path, mode='r')
    layout = detect_zarr_layout(src)
    if layout == 'vcz':
        raise ValueError(
            f"{allel_path} is already vcz; nothing to convert"
        )
    if layout not in ('scikit-allel', 'scikit-allel-grouped'):
        raise ValueError(
            f"Expected scikit-allel layout at {allel_path}, got {layout}"
        )

    chrom_from_region, lo, stop = parse_region(region)

    # Resolve which chromosome group to read (grouped) or use the root
    # (flat); derive the contig label that goes into the output.
    if layout == 'scikit-allel-grouped':
        contig = contig or chrom_from_region
        if contig is None:
            available = [k for k in src if hasattr(src[k], 'keys')]
            raise ValueError(
                f"Grouped allel store requires contig=... "
                f"Available: {available}"
            )
        src_grp = _allel_group(src, contig)
    else:
        src_grp = src
        if contig is None:
            contig = 'unknown'

    gt_arr = src_grp['calldata/GT']
    pos_arr = src_grp['variants/POS']
    n_var, n_samp, ploidy = gt_arr.shape

    if region:
        # Loading positions in full is fine -- they're int32, so even a
        # human-genome-scale chromosome (~10 M sites) is ~40 MB.
        pos_host = np.asarray(pos_arr[:])
        lo_idx = (0 if lo is None
                  else int(np.searchsorted(pos_host, lo, side='left')))
        hi_idx = (n_var if stop is None
                  else int(np.searchsorted(pos_host, stop, side='left')))
        if lo_idx == hi_idx:
            raise ValueError(f"No variants in region {region}")
        pos_out = pos_host[lo_idx:hi_idx]
    else:
        lo_idx, hi_idx = 0, n_var
        pos_out = np.asarray(pos_arr[:])

    n_out = hi_idx - lo_idx
    samples = (np.asarray(src_grp['samples'][:])
               if 'samples' in src_grp else None)

    dst = zarr.open_group(vcz_path, mode='w')
    cg = dst.create_array(
        'call_genotype',
        shape=(n_out, n_samp, ploidy),
        chunks=(variant_chunk, sample_chunk, ploidy),
        dtype='int8',
    )
    cm = dst.create_array(
        'call_genotype_mask',
        shape=(n_out, n_samp, ploidy),
        chunks=(variant_chunk, sample_chunk, ploidy),
        dtype='bool',
    )
    for s in range(lo_idx, hi_idx, variant_chunk):
        e = min(s + variant_chunk, hi_idx)
        block = np.asarray(gt_arr[s:e])
        dst_s, dst_e = s - lo_idx, e - lo_idx
        cg[dst_s:dst_e] = block.astype(np.int8)
        cm[dst_s:dst_e] = (block < 0)
        if progress:
            done = dst_e
            print(f"[allel_zarr_to_vcz] {done}/{n_out} variants",
                  file=sys.stderr, flush=True)

    dst.create_array('variant_position', data=pos_out.astype(np.int32))
    if samples is not None:
        # Route through plain Python strings: zarr-backed sample arrays
        # arrive as numpy.StringDType (variable-length) which can't be
        # cast to fixed-width 'U<n>' without specifying the size; the
        # list detour lets numpy pick the width itself.
        dst.create_array(
            'sample_id',
            data=np.array([str(s) for s in samples], dtype='U'),
        )
    dst.create_array('contig_id', data=np.array([contig], dtype='U'))
    dst.create_array('variant_contig', data=np.zeros(n_out, dtype=np.int8))
    # A store that HaplotypeMatrix.to_zarr wrote keeps its phase record.
    if PHASED_ATTR in src.attrs:
        _record_phase(dst, src.attrs[PHASED_ATTR], (n_out, n_samp),
                      (variant_chunk, sample_chunk))
    if POLARIZED_ATTR in src.attrs:
        dst.attrs[POLARIZED_ATTR] = bool(src.attrs[POLARIZED_ATTR])


def write_allel(zarr_path, gt, positions, samples=None, phased=None,
                polarized=None):
    """Write genotype data in scikit-allel format.

    Parameters
    ----------
    zarr_path : str
        Output zarr store path.
    gt : ndarray, shape (n_variants, n_samples, ploidy)
        Genotype array.
    positions : ndarray, shape (n_variants,)
        Variant positions.
    samples : list of str, optional
        Sample names.
    phased : bool, optional
        The ``phased`` flag of a HaplotypeMatrix. When given, it is
        written as the ``pg_gpu_phased`` store attribute, which
        ``HaplotypeMatrix.from_zarr`` reads.
    polarized : bool, optional
        The ``polarized`` flag of a HaplotypeMatrix, written as the
        ``pg_gpu_polarized`` store attribute.
    """
    import zarr
    _check_sample_names(samples, np.shape(gt)[1])
    store = zarr.open(zarr_path, mode='w')
    if phased is not None:
        store.attrs[PHASED_ATTR] = bool(phased)   # this layout has no phase field
    if polarized is not None:
        store.attrs[POLARIZED_ATTR] = bool(polarized)
    store.create_array('calldata/GT', data=np.asarray(gt))
    store.create_array('variants/POS', data=np.asarray(positions))
    if samples is not None:
        store.create_array('samples', data=np.array(samples, dtype='U'))


def read_genotypes(path, region=None):
    """Auto-detect zarr layout and read genotype data.

    Parameters
    ----------
    path : str
        Path to zarr store directory.
    region : str, optional
        Genomic region string; see ``parse_region`` for the accepted
        forms.

    Returns
    -------
    dict
        Keys: 'gt' (n_var, n_samples, ploidy), 'positions', 'samples',
        'variant_indices', and 'contigs' (the distinct contigs of the variants
        read; empty when the store names none).
    """
    import zarr
    store = zarr.open(path, mode='r')
    layout = detect_zarr_layout(store)
    if layout == 'vcz':
        return read_genotypes_vcz(store, region)
    elif layout == 'scikit-allel-grouped':
        return read_genotypes_allel_grouped(store, region)
    else:
        return read_genotypes_allel(store, region, source=f"zarr store {path}")


def vcf_to_zarr(vcf_paths, zarr_path, worker_processes=None,
                icf_path=None, max_memory='4GB', show_progress=True,
                zarr_format=None):
    """Convert VCF file(s) to VCZ-format zarr store using bio2zarr.

    Uses the two-step explode + encode pipeline for control over
    intermediate file placement.

    Parameters
    ----------
    vcf_paths : str or list of str
        Path(s) to VCF/BCF files (bgzipped + indexed).
    zarr_path : str
        Output zarr store path.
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
        uses bio2zarr's own default (v2). Pass ``3`` to write a v3
        store, which the kvikio GPU-decode backend can read; a v2
        store decodes on the CPU.
    """
    from bio2zarr.vcf import explode, encode

    if isinstance(vcf_paths, str):
        vcf_paths = [vcf_paths]
    if worker_processes is None:
        worker_processes = os.cpu_count() or 1

    if icf_path is None:
        icf_path = zarr_path + '.icf_tmp'

    try:
        explode(icf_path, vcf_paths,
                worker_processes=worker_processes,
                show_progress=show_progress)
        encode(icf_path, zarr_path,
               worker_processes=worker_processes,
               max_memory=max_memory,
               show_progress=show_progress,
               zarr_format=zarr_format)
    finally:
        try:
            if os.path.exists(icf_path):
                shutil.rmtree(icf_path)
        except OSError:
            pass
