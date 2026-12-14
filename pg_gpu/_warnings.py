"""pg_gpu's warning categories and the load-time checks that emit them.

All of pg_gpu's user-facing ``UserWarning`` subclasses live here so they can be
imported and silenced from one place, e.g.::

    import warnings
    from pg_gpu import MemoryLimitedWarning
    warnings.filterwarnings("ignore", category=MemoryLimitedWarning)

The module also holds the load-time helpers that raise these warnings (the VCF
size heuristic and the diploid-encoding check), since they exist only to emit
them. ``BadlyChunkedWarning`` is raised from ``streaming_matrix`` where the
chunk geometry is known, but its class is defined here with the others.
"""

import collections
import contextvars
import functools
import gzip
import os
import warnings

import numpy as np

ISSUE_URL = "https://github.com/kr-colab/pg_gpu/issues/121"

# Passed as ``skip_file_prefixes`` so a warning is attributed to the first
# frame outside the pg_gpu package (the user's call), however many internal
# frames (helpers, ``_phase_dependent`` wrappers, closures) sit between.
_PKG_PREFIXES = (os.path.dirname(os.path.abspath(__file__)) + os.sep,)


# ── Warning categories ──────────────────────────────────────────────────────


class MemoryLimitedWarning(UserWarning):
    """A load that is at risk of exhausting memory or taking far longer
    than the VCZ path would.

    Emitted before parsing by ``HaplotypeMatrix.from_vcf`` and
    ``GenotypeMatrix.from_vcf`` when the VCF on disk is large enough,
    or has enough samples, that VCF text parsing will be slow and the
    full-matrix host load may not even fit. The warning text includes
    a copy-pastable recipe for converting the VCF to VCZ via
    ``HaplotypeMatrix.vcf_to_zarr``. Silence with::

        import warnings
        from pg_gpu import MemoryLimitedWarning
        warnings.filterwarnings("ignore", category=MemoryLimitedWarning)
    """


class HaploidDataWarning(UserWarning):
    """A loaded dataset is polymorphic yet contains no heterozygous calls.

    Emitted by the ``from_vcf`` / ``from_zarr`` loaders when not a single
    genotype is heterozygous even though alternate alleles are present. This is
    what a hemizygous sample set (e.g. males on the X chromosome) looks like
    when its calls are encoded as pseudo-diploid homozygotes -- but it is also
    what a fully inbred panel looks like, so it cannot be diagnosed from the
    data alone. If the samples really are hemizygous, treating them as diploid
    doubles their haplotype count and biases every statistic. Silence with::

        import warnings
        from pg_gpu import HaploidDataWarning
        warnings.filterwarnings("ignore", category=HaploidDataWarning)
    """


class BadlyChunkedWarning(UserWarning):
    """Emitted when ``backend='auto'`` picks ``host`` on a store whose
    call_genotype chunking would have defeated the kvikio fetcher's
    win. The store is functional but re-encoding as zarr v3 with
    bio2zarr-style sample chunking
    (``HaplotypeMatrix.vcf_to_zarr(..., zarr_format=3)``) would unlock
    the GPU-decode fast path."""


class KvikioUnavailableWarning(UserWarning):
    """Emitted when ``backend='auto'`` picks ``host`` because the store
    cannot be GPU-decoded -- most often a zarr v2 store, whose numcodecs
    compressor decodes on the CPU. The store is functional; re-encoding
    it as zarr v3 unlocks the kvikio GPU-decode fast path. Silence with::

        import warnings
        from pg_gpu import KvikioUnavailableWarning
        warnings.filterwarnings("ignore", category=KvikioUnavailableWarning)
    """


class MultiallelicCapWarning(UserWarning):
    """Emitted when a fused windowed kernel drops sites with more alleles
    than the kernel's fixed per-allele capacity.

    The fused windowed-statistics CUDA kernels count alleles into a fixed-size
    per-variant array (``MAX_ALLELES``), so any site with more alleles than that
    cap is excluded from the windowed scalar statistics and a count is reported.
    The cap is generous (nucleotide data has at most 4 alleles); this only fires
    on unusually multiallelic input. The (non-windowed) scalar functions in
    ``diversity`` / ``divergence`` handle arbitrary allele counts. Silence with::

        import warnings
        from pg_gpu import MultiallelicCapWarning
        warnings.filterwarnings("ignore", category=MultiallelicCapWarning)
    """


class UnpairedRowsWarning(UserWarning):
    """Emitted when a diploid statistic pairs a row list that does not pair.

    Statistics that reconstruct individuals pair consecutive entries of a
    population's row list, and every loader writes sample ``i`` to rows
    ``2i`` and ``2i + 1``. A list whose length is odd, or whose consecutive
    entries span two individuals -- one gamete per individual
    (``[0, 2, 4, ...]``) is the classic case -- is silently mis-paired, so
    those statistics compute something other than what the set describes.
    Gamete statistics accept any list, which is why this fires from the
    pairing consumers rather than from the ``sample_sets`` setter. Silence
    with::

        import warnings
        from pg_gpu import UnpairedRowsWarning
        warnings.filterwarnings("ignore", category=UnpairedRowsWarning)
    """


class UnknownAncestralWarning(UserWarning):
    """Emitted when a polarized load drops sites with no known ancestral allele.

    A site whose ancestral state is empty or none of the site's alleles
    (a placeholder such as ``.`` or ``N``) cannot be polarized, so the load
    leaves it out. The accessible mask and the span do not change, so a
    per-base statistic still divides by bases that include the dropped
    sites and comes out lower by about their share. Silence with::

        import warnings
        from pg_gpu import UnknownAncestralWarning
        warnings.filterwarnings("ignore", category=UnknownAncestralWarning)
    """


def _check_unknown_ancestral(n_unknown, n_sites, context):
    """Emit ``UnknownAncestralWarning`` for ``n_unknown`` of ``n_sites``
    dropped by ``context``; a no-op for 0. All sites unknown raises: that
    is a wrong tag or wrong alleles, not a property of the data."""
    n_unknown, n_sites = int(n_unknown), int(n_sites)
    if n_unknown <= 0:
        return
    if n_unknown == n_sites:
        raise ValueError(
            f"{context}: none of the {n_sites} sites has an ancestral allele "
            f"that is one of the site's alleles. Check the tag, the form of "
            f"its values, and that the alleles are those of this data.")
    warnings.warn(
        f"{context}: {n_unknown} of {n_sites} sites have no known ancestral "
        f"allele and were dropped. Per-base statistics still divide by "
        f"bases that include them. To silence:\n"
        "    import warnings\n"
        "    from pg_gpu import UnknownAncestralWarning\n"
        "    warnings.filterwarnings('ignore', category=UnknownAncestralWarning)",
        UnknownAncestralWarning, skip_file_prefixes=_PKG_PREFIXES,
    )


def _rows_as_numpy(rows):
    """Row numbers as a host numpy array.

    Accepts lists, tuples, numpy arrays, cupy arrays, and sequences of
    numpy or cupy integer scalars (``list(cp.arange(4))`` produces the
    last kind).
    """
    if hasattr(rows, '__cuda_array_interface__'):
        rows = rows.get()
    try:
        return np.asarray(rows)
    except (TypeError, ValueError):
        return np.asarray([int(r) for r in rows])


def check_sample_set_rows(label, rows, n_rows):
    """Reject a row list no matrix can serve.

    CuPy fancy indexing does not bounds-check, so an out-of-range row
    silently reads whatever memory it lands on, and a duplicated row counts
    one gamete twice in every statistic. Neither has a valid meaning, so
    both raise, and so does an empty set -- a population must name at
    least one row, which is also the reference tskit behavior.

    A set is a list, a tuple, or a one-dimensional integer array (numpy or
    cupy; the streaming loaders build arrays). ``label`` is interpolated
    verbatim into the messages, e.g. ``"sample_sets['p1']"`` or
    ``"population row list"``.
    """
    if (isinstance(rows, (list, tuple, np.ndarray))
            or hasattr(rows, '__cuda_array_interface__')):
        try:
            arr = _rows_as_numpy(rows)
        except (TypeError, ValueError):
            raise ValueError(
                f"{label} must hold integer row numbers") from None
    else:
        raise ValueError(
            f"{label} must be a list, tuple, or 1-D integer array; "
            f"got {type(rows).__name__}")
    if arr.ndim != 1:
        raise ValueError(
            f"{label} must be one-dimensional; got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{label} holds no rows; at least one is required")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"{label} must hold integer row numbers; got dtype {arr.dtype}")
    lo, hi = int(arr.min()), int(arr.max())
    if lo < 0 or hi >= n_rows:
        offender = lo if lo < 0 else hi
        raise ValueError(
            f"{label} holds row {offender}, but the matrix has rows "
            f"0..{n_rows - 1}")
    if np.unique(arr).size != arr.size:
        raise ValueError(
            f"{label} holds duplicate rows, which would count the same "
            f"gamete more than once")


def paired_rows_problem(rows):
    """Why a row list cannot pair into diploid individuals, or None.

    Pairing takes consecutive entries, so the list must have even length
    and each consecutive pair must come from one individual (``row // 2``
    equal). Order inside a pair and the order of pairs are both free.
    Malformed input returns None: it has no pairing to speak about, and the
    validating chokepoints raise the proper error for it.
    """
    n = len(rows)
    if n % 2:
        return f"has {n} rows, so pairing drops the last one"
    try:
        arr = _rows_as_numpy(rows)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        return None
    bad = np.nonzero(arr[0::2] // 2 != arr[1::2] // 2)[0]
    if bad.size:
        k = int(bad[0])
        a, b = int(arr[2 * k]), int(arr[2 * k + 1])
        return (f"pairs rows {a} and {b}, which belong to "
                f"individuals {a // 2} and {b // 2}")
    return None


def check_paired_rows(rows, context):
    """Warn when a population row list cannot pair into diploid individuals.

    See ``paired_rows_problem`` for the rule. The warning points at the
    first frame outside pg_gpu.
    """
    problem = paired_rows_problem(rows)
    if problem is not None:
        warnings.warn(
            f"{context}: the population row list {problem}. Statistics "
            f"that reconstruct individuals pair consecutive list entries, "
            f"and every loader writes sample i to rows 2i and 2i + 1, so "
            f"this set gives them something other than the individuals it "
            f"describes.",
            UnpairedRowsWarning, skip_file_prefixes=_PKG_PREFIXES)


def check_paired_rows_for_populations(sample_sets, pop1, pop2, context):
    """Warn if either of two populations' row lists cannot pair into individuals."""
    for pop in (pop1, pop2):
        rows = sample_sets.get(pop) if isinstance(pop, str) else list(pop)
        if rows is None:
            continue
        label = pop if isinstance(pop, str) else "row list"
        check_paired_rows(rows, f"{context}({label})")


class BiallelicOnlyWarning(UserWarning):
    """Emitted when a biallelic-only statistic or loader drops multiallelic sites.

    Some pg_gpu statistics and loaders are computed on biallelic sites only and
    otherwise exclude multiallelic ones silently. This warning reports how many
    sites were dropped, so a partial result is not mistaken for a whole-data one.
    It marks an implementation-scope restriction, distinct from ``MultiallelicCapWarning``,
    which caps a multiallelic-capable windowed kernel at its fixed per-allele
    capacity. Silence with::

        import warnings
        from pg_gpu import BiallelicOnlyWarning
        warnings.filterwarnings("ignore", category=BiallelicOnlyWarning)
    """


def _warn_biallelic_only(n_dropped, *, context, action="dropped", phrase=None):
    """Emit ``BiallelicOnlyWarning`` that ``context`` handled ``n_dropped`` sites.

    A no-op when ``n_dropped`` is 0, so callers can pass a raw count
    unconditionally. ``context`` names the operation that restricted to biallelic
    (e.g. ``"GenotypeMatrix.from_vcf"``, ``"patterson_d"``) and leads the
    message. ``action`` says what happened to the sites: the default
    ``"dropped"`` fits filtering paths; the zarr loaders pass
    ``"recoded to all-missing rows"`` because they keep every row. ``phrase``
    replaces the default ``"{n_dropped} multiallelic site(s) {action}"``
    segment outright (it must include the count itself), for a caller whose
    dropped sites are not all literally multiallelic, e.g. ``FrequencySpectrum``
    also drops a two-allele, reference-absent site.
    """
    n_dropped = int(n_dropped)
    if n_dropped <= 0:
        return
    if phrase is None:
        phrase = f"{n_dropped} multiallelic site(s) {action}"
    warnings.warn(
        # "is defined on biallelic sites" is the phrase the test suite's
        # warning filter keys on (pyproject.toml); a test pins it.
        f"{context} is defined on biallelic sites; {phrase}. To silence:\n"
        "    import warnings\n"
        "    from pg_gpu import BiallelicOnlyWarning\n"
        "    warnings.filterwarnings('ignore', category=BiallelicOnlyWarning)",
        BiallelicOnlyWarning, skip_file_prefixes=_PKG_PREFIXES,
    )


class UnphasedDataWarning(UserWarning):
    """Warn when a phase-dependent statistic uses data not marked phased.

    Results may depend on arbitrary haplotype assignments. Mark phased data
    with ``set_phased()`` or use a phase-independent alternative.
    """


def _depth_guard(name):
    """A nesting counter and the decorator that keeps it.

    A statistic that warns about its input is decorated, and its warning
    stays silent at a depth above 1: a decorated function that another one
    calls is not the user's call, so one user call warns once. Each kind
    of warning has its own counter.

    Decorated functions must not be generators; wrap lazy work separately.
    """
    depth = contextvars.ContextVar(name, default=0)

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            token = depth.set(depth.get() + 1)
            try:
                return func(*args, **kwargs)
            finally:
                depth.reset(token)
        return wrapper
    return depth, decorator


_phase_depth, _phase_dependent = _depth_guard('_phase_depth')
_polar_depth, _polarization_dependent = _depth_guard('_polar_depth')


def _scan_entry(func):
    """Decorator for an entry point that may reach both kinds of
    statistic: phase-dependent ones and ones of a derived state."""
    return _phase_dependent(_polarization_dependent(func))


def _outside_guards(func, *args, **kwargs):
    """Run a user callable at depth zero of every guard, so a statistic
    that it calls warns as it does for a direct call."""
    tokens = [(depth, depth.set(0)) for depth in (_phase_depth, _polar_depth)]
    try:
        return func(*args, **kwargs)
    finally:
        for depth, token in reversed(tokens):
            depth.reset(token)


def _warn_unphased(matrix, *, context, alternative=None):
    """Warn when an unphased matrix reaches a phase-dependent entry point."""
    if _phase_depth.get() > 1 or getattr(matrix, 'phased', True) is not False:
        return
    route = f"{alternative[0].upper()}{alternative[1:]}. " if alternative else ""
    warnings.warn(
        # "depends on haplotype phase" is the phrase the test suite's
        # warning filter keys on (pyproject.toml); a test pins it.
        f"{context} depends on haplotype phase, but this "
        f"{type(matrix).__name__} is not marked phased, so the result treats "
        f"its rows as true haplotypes. {route}"
        "If the data are phased or haploid, call .set_phased() (or load with "
        "phased=True). To silence:\n"
        "    import warnings\n"
        "    from pg_gpu import UnphasedDataWarning\n"
        "    warnings.filterwarnings('ignore', category=UnphasedDataWarning)",
        UnphasedDataWarning, skip_file_prefixes=_PKG_PREFIXES,
    )


class UnpolarizedDataWarning(UserWarning):
    """Warn when a statistic of a derived state uses data not marked polarized.

    pg_gpu reads allele code 0 as the ancestral allele. On a matrix that is
    not marked polarized, code 0 is whatever the input gave it, which for a
    VCF is REF. Load with ``ancestral=`` or call ``polarize`` to recode by
    an ancestral-allele tag, or call ``set_polarized()`` when code 0
    already is the ancestral allele.
    """


def _warn_unpolarized(matrix, *, context):
    """Warn when an unpolarized matrix reaches a statistic of a derived
    state. Silent for an object with no ``polarized`` flag."""
    if _polar_depth.get() > 1 or getattr(matrix, 'polarized', True) is not False:
        return
    # A stream has no polarize method; its recode is a matter of the load.
    recode = "Load with ancestral='AA' (an INFO tag)" + (
        " or call .polarize()" if hasattr(matrix, 'polarize') else "")
    warnings.warn(
        # "reads allele code 0 as the ancestral allele" is the phrase the
        # test suite's warning filter keys on (pyproject.toml); a test pins it.
        f"{context} reads allele code 0 as the ancestral allele, but this "
        f"{type(matrix).__name__} is not marked polarized, so the result "
        f"takes the allele that the input gave code 0 (REF, for a VCF) as "
        f"ancestral. {recode} to recode by an ancestral-allele tag; if code "
        "0 already is the ancestral allele, call .set_polarized(). To "
        "silence:\n"
        "    import warnings\n"
        "    from pg_gpu import UnpolarizedDataWarning\n"
        "    warnings.filterwarnings('ignore', category=UnpolarizedDataWarning)",
        UnpolarizedDataWarning, skip_file_prefixes=_PKG_PREFIXES,
    )


def _splits_individual(rows):
    """Return whether any individual has only one of its two rows selected."""
    s = set(_rows_as_numpy(rows).tolist())
    return any((r ^ 1) not in s for r in s)


class ContigNameWarning(UserWarning):
    """Emitted when a BED contig is matched to the data's contig by name.

    BED files from UCSC name contigs ``chr1``, ``chr2``, ..., while many VCFs
    and stores name them ``1``, ``2``, .... When the data's contig is not in
    the BED, pg_gpu compares the names without a leading ``chr`` and without
    case; if exactly one BED contig matches, it uses that contig and emits
    this warning. Silence with::

        import warnings
        from pg_gpu import ContigNameWarning
        warnings.filterwarnings("ignore", category=ContigNameWarning)
    """


class FewCompleteHaplotypesWarning(UserWarning):
    """Emitted when many windows have few haplotypes with no missing call.

    Haplotype-identity statistics (Garud's H, ``haplotype_count``) take their
    groups from the complete haplotypes of each window. An incomplete
    haplotype whose true group has no complete copy counts as a distinct
    haplotype, so with few complete haplotypes H1 and H12 come out too low.
    Filter high-missingness sites first with
    ``HaplotypeMatrix.filter_variants_by_missing``. Silence with::

        import warnings
        from pg_gpu import FewCompleteHaplotypesWarning
        warnings.filterwarnings("ignore", category=FewCompleteHaplotypesWarning)
    """


# A window is thin when it has fewer than this many complete haplotypes, or
# fewer than half the haplotypes when the sample is smaller than twice this.
# Below about 25 the downward bias of H12 grows several-fold in simulation.
THIN_WINDOW_COMPLETE = 25
# Warn when at least this fraction of windows is thin.
THIN_WINDOW_FRACTION = 0.10


def _warn_few_complete_haplotypes(n_complete, n_rows, *, context):
    """Emit ``FewCompleteHaplotypesWarning`` when many windows are thin.

    ``n_complete`` holds the complete-haplotype count of each window and
    ``n_rows`` the number of haplotypes the statistic read.
    """
    n_complete = np.asarray(n_complete, dtype=np.float64)
    if n_complete.size == 0:
        return
    bound = min(THIN_WINDOW_COMPLETE, n_rows // 2)
    n_thin = int((n_complete < bound).sum())
    if n_thin < THIN_WINDOW_FRACTION * n_complete.size:
        return
    warnings.warn(
        f"{context}: {n_thin} of {n_complete.size} windows "
        f"({n_thin / n_complete.size:.0%}) have fewer than {bound} of "
        f"{n_rows} haplotypes with no missing call. Garud's H and "
        "haplotype_count come out too low in such windows. Filter "
        "high-missingness sites first with "
        "HaplotypeMatrix.filter_variants_by_missing, or pass "
        "min_complete_haplotypes to windowed_analysis to set those windows "
        "to NaN. To silence:\n"
        "    import warnings\n"
        "    from pg_gpu import FewCompleteHaplotypesWarning\n"
        "    warnings.filterwarnings('ignore', "
        "category=FewCompleteHaplotypesWarning)",
        FewCompleteHaplotypesWarning, skip_file_prefixes=_PKG_PREFIXES,
    )


# ── VCF size heuristic ──────────────────────────────────────────────────────
#
# VCF text parsing is single-threaded in htslib and the whole genotype matrix
# gets pulled into host memory at once, so a very large VCF either takes hours
# to load or exhausts RAM. ``from_vcf`` calls ``_maybe_memory_warn`` before
# parsing to point users at the one-time VCZ conversion, whose re-reads are
# seconds to minutes and can stream a chromosome that doesn't fit in memory.


#: Trigger thresholds. Above these sizes / sample counts a VCF load is
#: slow enough that converting to VCZ once pays for itself within a
#: single re-read. The constants are kwargs on ``_maybe_memory_warn``
#: so tests can lower them without a global monkeypatch.
VCF_WARN_BYTES = 10 * 1024 ** 3      # 10 GiB on disk
VCF_WARN_SAMPLES = 5_000
VCF_WARN_REGION_BP = 5_000_000       # 5 Mb


#: Maximum number of distinct VCF paths the in-process warn cache will
#: track before it starts evicting the oldest entries. Caps memory in
#: long-running processes (Jupyter, servers) that hit many unique VCFs.
_WARN_CACHE_MAX = 1000

#: Cache of already-warned paths -- keys are canonicalized via
#: ``os.path.realpath`` so ``./foo.vcf`` and ``/abs/foo.vcf`` collapse.
#: Insertion-ordered: when full, the oldest entry is popped first.
_warned_paths = collections.OrderedDict()


def _vcf_header_sample_count(path):
    """Return the number of samples in a VCF's ``#CHROM`` header line,
    or ``None`` if the file cannot be opened or has no header.

    Reads the header only -- stops at the first non-``##`` line. On a
    very large VCF this finishes in milliseconds even when the file
    is hundreds of GB."""
    opener = (gzip.open if path.endswith(".gz") or path.endswith(".bgz")
              else open)
    try:
        with opener(path, "rt") as f:
            for line in f:
                if line.startswith("#CHROM"):
                    parts = line.rstrip("\n").rstrip("\r").split("\t")
                    # columns 0-8 are CHROM, POS, ..., FORMAT; samples
                    # start at column 9.
                    return max(0, len(parts) - 9)
                if not line.startswith("##"):
                    return None
    except OSError:
        return None
    return None


def _region_span_bp(region):
    """Width of a region string in bp: 0 when there is no region or it
    does not parse, ``inf`` when it leaves a bound open (a whole
    chromosome is not a small read). Used to decide whether a region
    argument is small enough that VCF loading is the right tool even on
    a large file."""
    if region is None:
        return 0
    from .zarr_io import parse_region
    try:
        _, start, stop = parse_region(region)
    except (ValueError, AttributeError, TypeError):
        return 0
    if start is None or stop is None:
        return float('inf')
    return max(0, stop - start)


def _format_warning_text(path, size_bytes, n_samples):
    return (
        f"{path} is {size_bytes / 1e9:.1f} GB"
        f"{f' with {n_samples:,} samples' if n_samples is not None else ''}. "
        "Loading this VCF will be slow because VCF text parsing is "
        "single-threaded in htslib, and the full genotype matrix "
        "must fit in host memory. Convert once to VCZ and use "
        "HaplotypeMatrix.from_zarr() instead -- subsequent reads finish "
        "in seconds rather than hours, and the streaming path can "
        "walk a chromosome larger than memory chunk by chunk.\n\n"
        "One-time conversion:\n"
        "    from pg_gpu import HaplotypeMatrix\n"
        f"    HaplotypeMatrix.vcf_to_zarr({path!r},\n"
        f"                                {(path.rsplit('.', 1)[0] + '.vcz')!r})\n\n"
        "Then in pg_gpu:\n"
        f"    hm = HaplotypeMatrix.from_zarr({(path.rsplit('.', 1)[0] + '.vcz')!r})\n\n"
        "To silence:\n"
        "    import warnings\n"
        "    from pg_gpu import MemoryLimitedWarning\n"
        "    warnings.filterwarnings('ignore', category=MemoryLimitedWarning)\n"
    )


def _maybe_memory_warn(path, *, region=None,
                       warn_bytes=VCF_WARN_BYTES,
                       warn_samples=VCF_WARN_SAMPLES,
                       warn_region_bp=VCF_WARN_REGION_BP):
    """Emit ``MemoryLimitedWarning`` if loading ``path`` will be slow.

    Triggers when either:

    * The on-disk file size exceeds ``warn_bytes`` AND either no
      ``region`` was passed or the region's span exceeds
      ``warn_region_bp``. A tabix-region read of a few Mb from a 50 GB
      VCF is fine and does not warn.
    * The ``#CHROM`` header lists more than ``warn_samples`` samples.

    Cached per path within a process so repeat loads of the same file
    only warn once. Used by both ``HaplotypeMatrix.from_vcf`` and
    ``GenotypeMatrix.from_vcf``.
    """
    # Symlinks and relative paths to the same inode should only warn
    # once; canonicalize before consulting the cache. Stat is cheap and
    # only runs on a path we have not warned on yet.
    try:
        canonical = os.path.realpath(path)
    except OSError:
        canonical = path
    if canonical in _warned_paths:
        return
    try:
        size = os.path.getsize(canonical)
    except OSError:
        return

    big_file = size > warn_bytes
    region_big = (region is None
                  or _region_span_bp(region) > warn_region_bp)

    # The sample-count check requires opening the VCF header, which on a
    # gzipped multi-GB file decompresses several KB of metadata
    # lines. Skip it when the size check already cannot trigger -- a
    # below-threshold file with a too-small region cannot warn on
    # sample count alone either, so the read is pure waste.
    if not big_file and (region is not None and not region_big):
        return

    n_samples = _vcf_header_sample_count(canonical)
    too_many_samples = (n_samples is not None and n_samples > warn_samples)

    if (big_file and region_big) or too_many_samples:
        warnings.warn(
            _format_warning_text(canonical, size, n_samples),
            MemoryLimitedWarning,
            skip_file_prefixes=_PKG_PREFIXES,
        )
        _warned_paths[canonical] = None
        while len(_warned_paths) > _WARN_CACHE_MAX:
            _warned_paths.popitem(last=False)


# ── Diploid-encoding check ──────────────────────────────────────────────────
#
# On a ploidy axis of 2, pg_gpu's loaders read diploid genotypes: every
# genotype call is split into two haplotype rows (or summed into a 0/1/2
# dosage). Haploid data on such an axis violates that in two ways that
# otherwise pass silently:
#
# * True haploid calls (GT=1) are padded by scikit-allel to a second -1 allele,
#   so the second haplotype row of every sample is spurious missing data and
#   the haplotype count is doubled.
# * Pseudo-diploid homozygous calls (GT=1/1, the convention many callers emit
#   for haploid regions such as the male X) load as two identical haplotypes
#   per sample, inflating homozygosity and biasing the SFS, pi, and Tajima's D.
#
# Neither is distinguishable from valid diploid data by array shape alone --
# read_vcf returns a ploidy-2 layout in both cases -- so the check inspects the
# allele values: a genuine haploid call raises, an all-homozygous polymorphic
# dataset (equally what an inbred panel looks like) warns.


def _format_sample_list(names, idx, limit=6):
    """Render up to ``limit`` flagged samples as a readable string."""
    flagged = [str(names[i]) for i in idx]
    head = ", ".join(flagged[:limit])
    if len(flagged) > limit:
        head += f", ... (+{len(flagged) - limit} more)"
    return head


def _raise_mixed_ploidy_pad(names, idx, source, *, partial=False):
    """Raise for bio2zarr's ploidy-pad sentinel (-2): a haploid call padded
    out to a ploidy-2 axis. ``partial`` notes that only the chunk read so
    far has been checked, when the caller sees the store one chunk at a
    time rather than the whole requested read at once."""
    listed = _format_sample_list(names, idx)
    later = " (at least -- a later chunk could hold more)" if partial else ""
    raise ValueError(
        f"{source} contains a mixed-ploidy pad value (-2) for sample(s) "
        f"{listed}{later}. pg_gpu loads these as diploid, so each haploid "
        f"call becomes a half-missing diploid -- doubling the haplotype "
        f"count and biasing every statistic. Haploid calls load only from "
        f"a store with a ploidy axis of 1 (see {ISSUE_URL}).")


def _require_supported_ploidy(ploidy, source):
    """Raise unless the ploidy axis is 1 or 2, the layouts a
    HaplotypeMatrix can hold."""
    if ploidy not in (1, 2):
        raise ValueError(
            f"{source} has ploidy {ploidy}; pg_gpu supports ploidy 1 and 2 "
            f"only (see {ISSUE_URL}).")


def _require_diploid_ploidy(ploidy, source):
    """Raise unless the ploidy axis is 2, for a reader whose result holds
    diploid genotypes."""
    _require_supported_ploidy(ploidy, source)
    if ploidy != 2:
        raise ValueError(
            f"{source} has ploidy 1 (haploid), and this loader gives diploid "
            f"data only. Read a haploid store with HaplotypeMatrix.from_zarr "
            f"(see {ISSUE_URL}).")


def require_whole_samples(n_rows, ploidy, context, hint=""):
    """Raise when ``n_rows`` haplotype rows do not make whole samples of
    ``ploidy`` rows each, with one message for every consumer."""
    if n_rows % ploidy:
        raise ValueError(
            f"{context} needs whole samples of {ploidy} haplotype rows each, "
            f"but there are {n_rows} rows.{hint}")


def require_diploid_rows(matrix, context):
    """Raise when ``context`` pairs haplotype rows into individuals but the
    matrix has one row per sample.

    Rows ``2i`` and ``2i + 1`` of a haploid matrix are two samples, so a
    genotype, a heterozygosity or an inbreeding term from them has no
    meaning.
    """
    if matrix.ploidy != 2:
        raise ValueError(
            f"{context} groups adjacent haplotype rows into individuals, but "
            f"this matrix has ploidy {matrix.ploidy} (one row per sample). "
            f"A population subset has ploidy 1 when its row list does not "
            f"make whole individuals. If rows 2i and 2i + 1 are the two "
            f"copies of one individual, set matrix.ploidy = 2.")


def check_diploid_encoding(gt, sample_names=None, source="input",
                           allow_haploid=False):
    """Validate that ``gt`` is genuinely diploid before it is loaded.

    With ``allow_haploid``, an array with a ploidy axis of 1 is valid too
    and passes with no further check: each call is one allele of one
    sample, so there is no second allele to misread.

    Parameters
    ----------
    gt : array-like
        Genotype calls, shape ``(n_variants, n_samples, ploidy)``, alleles
        encoded as non-negative ints with ``-1`` for missing or for the
        padding scikit-allel adds to haploid calls.
    sample_names : sequence of str, optional
        Sample ids, used to name flagged samples in messages. Falls back to
        positional indices when not given or the wrong length.
    source : str
        Loader label woven into error/warning text (e.g. ``"VCF 'x.vcf'"``).

    Raises
    ------
    ValueError
        If the array has a ploidy other than 2 (1 passes with
        ``allow_haploid``), contains bio2zarr's ``-2`` ploidy-pad value for
        any sample, or contains a sample whose calls are all haploid (a
        called first allele with a padded second allele, and never any
        diploid call). These are encodings the diploid loaders handle
        incorrectly with no valid interpretation.

    Warns
    -----
    HaploidDataWarning
        If the dataset is polymorphic but contains no heterozygous genotype,
        which is what a pseudo-diploid hemizygous sample set looks like.
    """
    gt = np.asarray(gt)
    if gt.ndim != 3:
        raise ValueError(
            f"Expected a 3-D genotype array (n_variants, n_samples, ploidy) "
            f"from {source}; got shape {gt.shape}.")

    _, n_samples, ploidy = gt.shape
    if sample_names is None or len(sample_names) != n_samples:
        sample_names = [f"sample_{i}" for i in range(n_samples)]

    if allow_haploid and ploidy == 1:
        return
    _require_diploid_ploidy(ploidy, source)

    # -2 is bio2zarr's ploidy-pad sentinel and never a scikit-allel value,
    # so it is unambiguous evidence of padding even for a sample that is
    # otherwise genuinely diploid elsewhere (e.g. a male's PAR calls). A
    # plain min() first lets clean data -- the common case -- skip the
    # full mask and reduction below.
    if gt.size and int(gt.min()) <= -2:
        has_pad = (gt == -2).any(axis=(0, 2))
        if has_pad.any():
            _raise_mixed_ploidy_pad(sample_names, np.nonzero(has_pad)[0], source)

    a0 = gt[:, :, 0]
    a1 = gt[:, :, 1]
    called0 = a0 >= 0
    called1 = a1 >= 0

    # scikit-allel pads a haploid call (GT=1) as [allele, -1], but a half-missing
    # diploid (GT=1/.) looks identical. So a sample is haploid only if its second
    # allele is missing at every site; one full or [-1, allele] call rules it out.
    haploid_sample = called0.any(axis=0) & ~called1.any(axis=0)
    if haploid_sample.any():
        idx = np.nonzero(haploid_sample)[0]
        listed = _format_sample_list(sample_names, idx)
        raise ValueError(
            f"{source} contains haploid genotype calls for {len(idx)} "
            f"sample(s): {listed}. pg_gpu loads these as diploid, so each "
            f"haploid call becomes a half-missing diploid -- doubling the "
            f"haplotype count and biasing every statistic. Haploid calls "
            f"load only from a store with a ploidy axis of 1, through "
            f"HaplotypeMatrix.from_zarr (see {ISSUE_URL}).")

    # Polymorphic but not one heterozygote anywhere: looks like hemizygous
    # samples encoded as homozygous diploids (or a fully inbred panel), so warn
    # rather than raise. Checked dataset-wide -- a single real het rules it out,
    # so ordinary diploid data with a few all-homozygous samples stays quiet.
    carries_alt = (a0 > 0) | (a1 > 0)
    has_heterozygote = bool((called0 & called1 & (a0 != a1)).any())
    if carries_alt.any() and not has_heterozygote:
        carriers = np.nonzero(carries_alt.any(axis=0))[0]
        listed = _format_sample_list(sample_names, carriers)
        warnings.warn(
            f"{source} is polymorphic but contains no heterozygous genotype "
            f"across {n_samples} sample(s); samples carrying alternate alleles "
            f"include {listed}. If these are hemizygous (e.g. males on a sex "
            f"chromosome) encoded as homozygous diploids, treating them as "
            f"diploid doubles their haplotype count and biases pi, the SFS, "
            f"and Tajima's D; if they are an inbred panel this is expected "
            f"(see {ISSUE_URL}).",
            HaploidDataWarning, skip_file_prefixes=_PKG_PREFIXES,
        )
