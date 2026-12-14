"""
Shared pytest fixtures and configuration for pg_gpu tests.
"""

import pytest
import numpy as np
import tempfile
import os


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", default=False,
                     help="run slow tests")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        return  # run everything
    skip_slow = pytest.mark.skip(reason="needs --slow option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def simple_vcf_file():
    """Create a simple VCF file for testing."""
    vcf_content = """##fileformat=VCFv4.2
##contig=<ID=1>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tind0\tind1
1\t100\t.\tA\tT\t.\tPASS\t.\tGT\t1|1\t0|1
1\t200\t.\tA\tT\t.\tPASS\t.\tGT\t1|0\t1|0"""

    with tempfile.NamedTemporaryFile(mode='w', suffix='.vcf', delete=False) as f:
        f.write(vcf_content)
        vcf_path = f.name

    yield vcf_path

    # Cleanup
    if os.path.exists(vcf_path):
        os.unlink(vcf_path)


@pytest.fixture
def two_population_vcf():
    """Create a VCF file with samples from two populations."""
    vcf_content = """##fileformat=VCFv4.2
##contig=<ID=1>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tind0\tind1\tind2\tind3
1\t100\t.\tA\tT\t.\tPASS\t.\tGT\t1|1\t0|1\t1|0\t0|0
1\t200\t.\tA\tT\t.\tPASS\t.\tGT\t1|0\t1|0\t1|1\t0|0
1\t500\t.\tA\tT\t.\tPASS\t.\tGT\t0|1\t1|1\t0|1\t1|0"""

    pop_content = """sample\tpop
ind0\tpop0
ind1\tpop0
ind2\tpop1
ind3\tpop1"""

    with tempfile.NamedTemporaryFile(mode='w', suffix='.vcf', delete=False) as f:
        f.write(vcf_content)
        vcf_path = f.name

    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(pop_content)
        pop_file = f.name

    yield vcf_path, pop_file

    # Cleanup
    for path in [vcf_path, pop_file]:
        if os.path.exists(path):
            os.unlink(path)


@pytest.fixture
def sample_haplotype_counts():
    """Sample haplotype counts for testing statistics calculations."""
    # Single population counts
    single_pop = np.array([
        [10, 5, 3, 2],   # variant pair 1
        [8, 6, 4, 2],    # variant pair 2
        [12, 3, 3, 2],   # variant pair 3
    ])

    # Two population counts
    pop1_counts = np.array([
        [5, 3, 1, 1],
        [4, 3, 2, 1],
        [6, 2, 1, 1],
    ])

    pop2_counts = np.array([
        [5, 2, 2, 1],
        [4, 3, 2, 1],
        [6, 1, 2, 1],
    ])

    return {
        'single': single_pop,
        'pop1': pop1_counts,
        'pop2': pop2_counts
    }


def bgzip_index(vcf_path):
    """bgzip ``vcf_path`` in place and tabix-index it; returns the ``.gz``
    path. Skips the calling test when the htslib tools are not on PATH."""
    import shutil
    import subprocess
    if shutil.which("bgzip") is None or shutil.which("tabix") is None:
        pytest.skip("bgzip/tabix not on PATH")
    subprocess.run(["bgzip", "-f", vcf_path], check=True)
    subprocess.run(["tabix", "-f", "-p", "vcf", vcf_path + ".gz"], check=True)
    return vcf_path + ".gz"


@pytest.fixture
def sample_vcf(tmp_path):
    """A small simulated VCF on disk: 10 diploid samples, 1 kb, seed 42.

    Plain text, so ``from_vcf`` reads it directly; run it through
    ``bgzip_index`` for loaders that need a tabix index.
    """
    import msprime
    ts = msprime.sim_ancestry(
        samples=10, sequence_length=1000, recombination_rate=0.01,
        random_seed=42, ploidy=2)
    ts = msprime.sim_mutations(ts, rate=0.01, random_seed=42)
    path = tmp_path / "sample.vcf"
    with open(path, "w") as f:
        ts.write_vcf(f, allow_position_zero=True)
    return str(path)


def simulate_hm(n_samples=20, seq_length=100_000, seed=42,
                mutation_model=None):
    """Build a small msprime-derived HaplotypeMatrix for tests.

    Centralizes what would otherwise be repeated per-test simulation
    boilerplate. ``mutation_model=None`` lets msprime pick its default
    (Jukes-Cantor, which can produce triallelic sites);
    ``mutation_model='binary'`` forces biallelic sites. The scikit-allel
    parity tests want that because allel counts a multiallelic site once
    where pg_gpu counts each allele, so the two only agree on biallelic
    data; the streaming-versus-eager suite wants it so a biallelic-only
    drop (an error under the test configuration) cannot fail a comparison
    that is not about it.
    """
    import msprime
    from pg_gpu import HaplotypeMatrix

    ts = msprime.sim_ancestry(
        samples=n_samples, sequence_length=seq_length,
        recombination_rate=1e-4, random_seed=seed, ploidy=2,
    )
    kw = {}
    if mutation_model is not None:
        kw["model"] = mutation_model
    ts = msprime.sim_mutations(ts, rate=1e-3, random_seed=seed, **kw)
    return HaplotypeMatrix.from_ts(ts)


@pytest.fixture(scope="session")
def multiallelic_ts():
    """JC69 tree sequence with genuine multiallelic sites (issue #100).

    Recurrent Jukes-Cantor mutation produces tri/tetra-allelic and
    reference-absent sites, which is what the tskit-oracle multiallelic tests
    need. Deterministic (fixed seeds). No missing data, so per-site n_valid
    equals the full sample size.
    """
    import msprime
    ts = msprime.sim_ancestry(
        samples=25, population_size=2e4, sequence_length=1e5,
        recombination_rate=1e-8, random_seed=42, ploidy=2,
    )
    ts = msprime.sim_mutations(
        ts, rate=1e-6, model=msprime.JC69(state_independent=True),
        random_seed=43,
    )
    return ts


@pytest.fixture
def multiallelic_hm(multiallelic_ts):
    """(ts, hm) pair for the multiallelic tree sequence; hm on GPU."""
    from pg_gpu import HaplotypeMatrix
    return multiallelic_ts, HaplotypeMatrix.from_ts(multiallelic_ts, device="GPU")


def canonical_hap_rows(call_genotype):
    """Reference (n_hap, n_var) rows for a ``(n_var, n_dip, 2)`` block.

    Spelled as explicit per-ploidy column slices rather than a reshape so it
    stays an independent statement of the canonical row order -- sample i at
    rows 2i and 2i+1 -- rather than a mirror of the loader implementation.
    """
    import numpy as np

    n_var, n_dip, _ = call_genotype.shape
    haps = np.empty((n_var, 2 * n_dip), dtype=call_genotype.dtype)
    haps[:, 0::2] = call_genotype[:, :, 0]
    haps[:, 1::2] = call_genotype[:, :, 1]
    return haps.T


def founder_haplotypes(rng, n_hap, n_var, n_founders):
    """``(n_hap, n_var)`` int8 rows drawn with replacement from random founders.

    Founder alleles come from raw random bytes: ``Generator.integers`` slows
    to microseconds per value on arrays this large.
    """
    raw = np.frombuffer(rng.bytes(n_founders * n_var), dtype=np.uint8)
    founders = (raw & 1).astype(np.int8).reshape(n_founders, n_var)
    return founders[rng.integers(0, n_founders, size=n_hap)]


def snp_window_args(positions, window_size, step_size):
    """Direct-engine keyword arguments for an ``snp`` window grid, exactly as
    the ``windowed_analysis`` dispatch builds them.

    ``var_starts``/``var_stops`` are contiguous variant-index ranges over the
    unfiltered sites (so an ``exclude`` request remaps them onto its kept
    sites). ``_win_starts``/``_win_stops`` are the bp window bounds the result
    frame and span normalization read, a window's end being its last variant's
    position, inclusive -- so index ``var_stops - 1``, never ``var_stops``,
    which can be ``len(positions)`` and run off the end.
    """
    import cupy as cp
    pos_np = cp.asnumpy(positions)
    n = len(pos_np)
    var_starts = cp.arange(0, n - window_size + 1, step_size)
    var_stops = var_starts + window_size
    return dict(var_starts=var_starts, var_stops=var_stops,
                _win_starts=pos_np[var_starts.get()],
                _win_stops=pos_np[var_stops.get() - 1])


def garud_reference(hap):
    """Garud H1, H12, H123, H2/H1 and the distinct count from exact unique rows."""
    _, counts = np.unique(hap, axis=0, return_counts=True)
    f = np.sort(counts)[::-1] / hap.shape[0]
    h1 = np.sum(f ** 2)
    return (h1, np.sum(f[:2]) ** 2 + np.sum(f[2:] ** 2),
            np.sum(f[:3]) ** 2 + np.sum(f[3:] ** 2), (h1 - f[0] ** 2) / h1,
            len(counts))


def force_chunked_engine(monkeypatch, chunk):
    """Make ``windowed_analysis`` use the chunked fused engine, with chunks of
    ``chunk`` variants, for every request that reaches the fused engine.

    The dispatcher takes the chunked engine only for a matrix that does not
    fit on the GPU. The chunked engine hands some statistics back to the
    single-shot one, with its site set; those calls go through.
    """
    import importlib
    # pg_gpu.windowed_analysis names the function, so the module needs its path.
    wa = importlib.import_module("pg_gpu.windowed_analysis")
    monkeypatch.setattr("pg_gpu._memutil.estimate_fused_chunk_size",
                        lambda n, memory_fraction=0.35: chunk)
    single_shot = wa.windowed_statistics_fused

    def fused(*args, **kwargs):
        engine = single_shot if "_sites" in kwargs else wa.windowed_statistics_fused_chunked
        return engine(*args, **kwargs)

    monkeypatch.setattr(wa, "windowed_statistics_fused", fused)


class PeakBytes:
    """Context manager: the peak of the bytes the CuPy pool hands out while
    it is active, in ``.peak``."""

    def __init__(self):
        from cupy.cuda import memory_hook

        class _Hook(memory_hook.MemoryHook):
            name = "peak-bytes"

            def __init__(hook):
                hook.current = hook.peak = 0
                hook._sizes = {}

            def malloc_postprocess(hook, **kw):
                hook._sizes[kw["mem_ptr"]] = kw["mem_size"]
                hook.current += kw["mem_size"]
                hook.peak = max(hook.peak, hook.current)

            def free_postprocess(hook, **kw):
                hook.current -= hook._sizes.pop(kw["mem_ptr"], 0)

        self._hook = _Hook()

    @property
    def peak(self):
        return self._hook.peak

    def __enter__(self):
        self._hook.__enter__()
        return self

    def __exit__(self, *exc):
        return self._hook.__exit__(*exc)
