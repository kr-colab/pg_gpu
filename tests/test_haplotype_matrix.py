import pytest
import msprime
import tskit
import allel
import cupy as cp
import numpy as np

from pg_gpu.haplotype_matrix import HaplotypeMatrix
from pg_gpu.accessible import AccessibleMask

@pytest.fixture
def sample_ts():
    """Create a sample tskit.TreeSequence for testing."""
    ts = msprime.sim_ancestry(
        samples=10,
        sequence_length=1000,
        recombination_rate=0.01,
        ploidy=2,
        discrete_genome=False,
    )
    ts = msprime.sim_mutations(ts, rate=0.01, model="binary")
    return ts

def test_from_vcf(sample_vcf):
    """Test creating HaplotypeMatrix from VCF file."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    assert isinstance(hap_matrix, HaplotypeMatrix)
    # by default the arrays are on the CPU
    assert hap_matrix.device == 'CPU'
    assert isinstance(hap_matrix.get_matrix(), np.ndarray)  # Now expecting CuPy array
    assert isinstance(hap_matrix.get_positions(), np.ndarray)  # Now expecting CuPy array
    assert len(hap_matrix.get_positions()) > 0

def test_from_ts(sample_ts):
    """Test creating HaplotypeMatrix from tskit.TreeSequence."""
    hap_matrix = HaplotypeMatrix.from_ts(sample_ts)
    assert isinstance(hap_matrix, HaplotypeMatrix)
    # by default the arrays are on the CPU
    assert hap_matrix.device == 'CPU'
    assert isinstance(hap_matrix.get_matrix(), np.ndarray)  # Now expecting CuPy array
    assert isinstance(hap_matrix.get_positions(), np.ndarray)  # Now expecting CuPy array

    # make a GPU version
    hap_matrix_gpu = HaplotypeMatrix.from_ts(sample_ts, device='GPU')
    assert hap_matrix_gpu.device == 'GPU'
    assert isinstance(hap_matrix_gpu.get_matrix(), cp.ndarray)
    assert isinstance(hap_matrix_gpu.get_positions(), cp.ndarray)

    # Add test for pairwise_LD
    D = hap_matrix.pairwise_LD_v()
    assert isinstance(D, cp.ndarray)
    assert D.shape == (hap_matrix.num_variants, hap_matrix.num_variants)
    assert cp.allclose(D, D.T)  # Check symmetry
    assert cp.all(cp.abs(D) <= 0.25)  # D is bounded by ±0.25


def test_from_ts_default_population(sample_ts):
    """sim_ancestry(samples=N) with no explicit Demography -> msprime
    still names a default 'pop_0' population; hm.sample_sets exposes it."""
    hm = HaplotypeMatrix.from_ts(sample_ts)
    assert list(hm.sample_sets.keys()) == ["pop_0"]
    assert len(hm.sample_sets["pop_0"]) == hm.num_haplotypes


def _two_pop_ts(samples, seq_length, seed, mutation_rate=1e-8, model=None):
    """Two named populations A and B that split from AB 5,000 generations ago."""
    demography = msprime.Demography()
    for name in ("A", "B", "AB"):
        demography.add_population(name=name, initial_size=10_000)
    demography.add_population_split(time=5_000, derived=["A", "B"],
                                    ancestral="AB")
    ts = msprime.sim_ancestry(samples=samples, sequence_length=seq_length,
                              recombination_rate=1e-8, demography=demography,
                              random_seed=seed, ploidy=2)
    return msprime.sim_mutations(ts, rate=mutation_rate, random_seed=seed,
                                 model=model)


def _scrambled(ts):
    """The same tree sequence with one gamete of every individual listed
    first, then the others: a legal sample order in which no individual's
    nodes sit together."""
    n = ts.num_individuals
    return ts.simplify(samples=[2 * i for i in range(n)] + [2 * i + 1 for i in range(n)])


def test_from_ts_populates_sample_sets_from_demography():
    """Named populations in the tree sequence auto-register as sample_sets."""
    ts = _two_pop_ts({"A": 12, "B": 8}, seq_length=100_000, seed=42)

    hm = HaplotypeMatrix.from_ts(ts)

    # Extant pops A and B should be present; the ancestral AB has no living
    # samples and should NOT appear.
    assert set(hm.sample_sets.keys()) == {"A", "B"}
    assert len(hm.sample_sets["A"]) == 2 * 12
    assert len(hm.sample_sets["B"]) == 2 * 8

    # Row indices must actually refer to samples drawn from that population
    # in the tree sequence, not just any rows.
    all_samples = list(ts.samples())
    a_nodes = set(int(s) for s in ts.samples(population=0))
    b_nodes = set(int(s) for s in ts.samples(population=1))
    assert set(all_samples[i] for i in hm.sample_sets["A"]) == a_nodes
    assert set(all_samples[i] for i in hm.sample_sets["B"]) == b_nodes


def test_from_ts_user_can_overwrite_sample_sets():
    """Callers who want custom groupings can still reassign the dict."""
    demography = msprime.Demography()
    demography.add_population(name="P", initial_size=10_000)
    ts = msprime.sim_ancestry(samples={"P": 20},
                              sequence_length=50_000,
                              demography=demography,
                              random_seed=7, ploidy=2)
    ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=7)
    hm = HaplotypeMatrix.from_ts(ts)
    assert list(hm.sample_sets.keys()) == ["P"]

    n = hm.num_haplotypes
    hm.sample_sets = {"left": list(range(n // 2)),
                      "right": list(range(n // 2, n))}
    assert set(hm.sample_sets.keys()) == {"left", "right"}


def test_shape(sample_vcf):
    """Test the shape property."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    shape = hap_matrix.shape
    print(shape)
    assert len(shape) == 2  # (n_variants, n_haplotypes)
    assert shape[0] == 20  # We simulated 10 samples * 2 haplotypes per sample

def test_repr(sample_vcf):
    """Test string representation."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    repr_str = repr(hap_matrix)
    assert "HaplotypeMatrix" in repr_str
    assert "shape=" in repr_str
    assert "first_position=" in repr_str
    assert "last_position=" in repr_str

def test_get_matrix(sample_vcf):
    """Test get_matrix method."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    matrix = hap_matrix.get_matrix()
    assert isinstance(matrix, np.ndarray)
    assert matrix.ndim == 2  # (n_variants, n_haplotypes)
    # move to GPU
    hap_matrix.transfer_to_gpu()
    matrix = hap_matrix.get_matrix()
    assert isinstance(matrix, cp.ndarray)

def test_get_positions(sample_vcf):
    """Test get_positions method."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    positions = hap_matrix.get_positions()
    assert isinstance(positions, np.ndarray)
    assert positions.ndim == 1
    assert np.all(np.diff(positions) >= 0)  # Positions should be sorted
    # move to GPU
    hap_matrix.transfer_to_gpu()
    positions = hap_matrix.get_positions()
    assert isinstance(positions, cp.ndarray)

def test_empty_haplotype_matrix():
    """Test handling of empty data."""
    with pytest.raises(Exception):
        # Create HaplotypeMatrix with empty arrays
        HaplotypeMatrix(cp.array([]), cp.array([]))

def test_bad_genotypes_bad_positions():
    """Test handling of bad genotypes."""
    with pytest.raises(Exception):
        HaplotypeMatrix([[0, 1, 0, 1],
                          [1, 0, 1, 0]],
                          cp.array([100, 200]))
    with pytest.raises(Exception):
        HaplotypeMatrix(
            cp.array([[0, 1, 0, 1],
                      [1, 0, 1, 0]]),
            (100, 200) #tuple input
        )

def test_mixed_device_genotypes_positions():
    """Test handling of mixed device genotypes and positions."""
    hap_matrix = HaplotypeMatrix(
        cp.array([[0, 1, 0, 1],
                  [1, 0, 1, 0]]),
        np.array([100, 200])
    )
    # this will transfer the positions to the GPU
    assert hap_matrix.device == 'GPU'
    assert isinstance(hap_matrix.haplotypes, cp.ndarray)
    assert isinstance(hap_matrix.positions, cp.ndarray)
    # try reversing the order of devices which will end up on the CPU
    hap_matrix = HaplotypeMatrix(
        np.array([[0, 1, 0, 1],
                  [1, 0, 1, 0]]),
        cp.array([100, 200])
    )
    assert hap_matrix.device == 'CPU'
    assert isinstance(hap_matrix.positions, np.ndarray)
    # for fun transfer the positions to the GPU
    hap_matrix.transfer_to_gpu()
    assert hap_matrix.device == 'GPU'
    assert isinstance(hap_matrix.positions, cp.ndarray)

def test_get_subset_from_range(sample_vcf):
    """Test get_subset_from_range method."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    positions = hap_matrix.positions
    low = 0
    high = int(positions[10])
    count = int(cp.sum((positions >= low) & (positions < high)))
    subset = hap_matrix.get_subset_from_range(low, high)
    assert isinstance(subset, HaplotypeMatrix)
    assert subset.shape == (20, count)

def _sparse_matrix(n_var=100, span=1_000_000, seed=0):
    """A matrix whose coordinates are far larger than its variant count.

    Real data always looks like this, and it is the case that separates a
    coordinate range from a range of variant indices.
    """
    rng = np.random.RandomState(seed)
    pos = np.sort(rng.choice(np.arange(1, span), n_var, replace=False))
    hap = rng.randint(0, 2, size=(20, n_var)).astype(np.int8)
    return HaplotypeMatrix(hap, pos, chrom_start=1, chrom_end=span - 1)


def test_get_subset_from_range_accepts_real_coordinates():
    """The range is in base pairs, so it may run far past the variant count."""
    hm = _sparse_matrix()
    pos = np.asarray(hm.positions)
    low, high = 200_000, 300_000
    expected = int(((pos >= low) & (pos < high)).sum())
    assert expected > 0

    subset = hm.get_subset_from_range(low, high)
    assert subset.shape == (20, expected)
    np.testing.assert_array_equal(
        np.asarray(subset.positions), pos[(pos >= low) & (pos < high)])


def test_get_subset_from_range_sets_inclusive_chrom_end():
    """high is exclusive, but chrom_end is inclusive."""
    hm = _sparse_matrix()
    subset = hm.get_subset_from_range(200_000, 300_000)
    assert subset.chrom_start == 200_000
    assert subset.chrom_end == 299_999


def test_get_subset_from_range_keeps_sample_names():
    hm = _sparse_matrix()
    hm.samples = [f"s{i}" for i in range(10)]
    subset = hm.get_subset_from_range(200_000, 300_000)
    assert subset.samples == hm.samples


def test_get_subset_from_range_empty_window():
    """A valid range that covers no variant gives an empty matrix."""
    hm = _sparse_matrix()
    pos = np.asarray(hm.positions)
    gap_low = int(pos[0]) + 1
    gap_high = int(pos[1])
    assert gap_low < gap_high  # the two first variants are not adjacent

    subset = hm.get_subset_from_range(gap_low, gap_high)
    assert subset.shape[1] == 0
    assert subset.positions.size == 0
    assert subset.chrom_start == gap_low
    assert subset.chrom_end == gap_high - 1
    assert subset.fields == {}


def test_get_subset_from_range_beyond_last_variant():
    """A range past the data returns nothing rather than an error."""
    hm = _sparse_matrix()
    subset = hm.get_subset_from_range(2_000_000, 3_000_000)
    assert subset.shape[1] == 0


def test_get_subset_from_range_rejects_malformed_range():
    hm = _sparse_matrix()
    with pytest.raises(ValueError, match="Invalid range"):
        hm.get_subset_from_range(-1, 100)
    with pytest.raises(ValueError, match="Invalid range"):
        hm.get_subset_from_range(500, 500)
    with pytest.raises(ValueError, match="Invalid range"):
        hm.get_subset_from_range(500, 100)


def test_empty_subset_exposes_fields(sample_vcf):
    """An empty subset is a usable matrix, not a half-built one."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    empty = hap_matrix.get_subset(np.array([], dtype=np.int64))
    assert empty.fields == {}
    assert empty.shape[1] == 0
    assert empty.samples == hap_matrix.samples


def test_get_subset(sample_vcf):
    """Test get_subset method."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    subset = hap_matrix.get_subset(cp.array([0, 1, 2, 3, 4]))
    assert isinstance(subset, HaplotypeMatrix)
    assert subset.shape == (20, 5)
    subset2 = hap_matrix.get_subset(np.array([0, 1, 2, 3, 4]))
    assert isinstance(subset2, HaplotypeMatrix)
    assert subset2.shape == (20, 5)


def _matrix_with_fields(n_var=30, n_hap=10, seed=0):
    """A matrix with samples and a per-variant/per-genotype field each."""
    rng = np.random.RandomState(seed)
    hap = rng.randint(0, 2, size=(n_hap, n_var)).astype(np.int8)
    pos = np.sort(rng.choice(np.arange(1, 10_000), n_var, replace=False))
    fields = {
        'MQ': rng.random(n_var).astype(np.float32),
        'GQ': rng.randint(0, 100, size=(n_var, n_hap // 2)).astype(np.int32),
    }
    samples = [f's{i}' for i in range(n_hap // 2)]
    return HaplotypeMatrix(hap, pos, 0, 10_000, samples=samples,
                           fields=fields)


def _host(arr):
    return cp.asnumpy(arr) if isinstance(arr, cp.ndarray) else np.asarray(arr)


def _assert_fields_match_keep(original, result):
    """result's fields equal original's fields sliced to result's positions."""
    orig_pos = _host(original.positions)
    keep = np.searchsorted(orig_pos, _host(result.positions))
    for tag, arr in original.fields.items():
        np.testing.assert_array_equal(result.fields[tag], arr[keep])


@pytest.mark.parametrize("subset_fn", [
    lambda m: m.get_subset(np.array([1, 3, 5, 7], dtype=np.int64)),
    lambda m: m.get_subset_from_range(int(m.positions[2]), int(m.positions[8])),
    lambda m: m.restrict_to_biallelic(),
    lambda m: m.restrict_to_segregating(),
    lambda m: m.exclude_missing_sites(),
    lambda m: m.filter_variants_by_missing(1.0),
])
def test_variant_subset_methods_preserve_samples_and_fields(subset_fn):
    m = _matrix_with_fields()
    result = subset_fn(m)
    assert result.samples == m.samples
    assert set(result.fields.keys()) == set(m.fields.keys())
    _assert_fields_match_keep(m, result)


def _matrix_with_fields_and_mask(n_var=30, n_hap=10, seed=0):
    """_matrix_with_fields with an accessible mask hiding a third of the
    variants, so _accessible_idx is a real, non-trivial subset -- unlike
    _matrix_with_fields, where the view and the underlying storage
    coincide and view-vs-underlying indexing bugs can't show up.

    Returns (matrix, positions, fields): the position/field arrays as they
    stood before the mask was attached, for an alignment check that
    doesn't reuse the matrix's own (possibly buggy) view indexing.
    """
    m = _matrix_with_fields(n_var=n_var, n_hap=n_hap, seed=seed)
    pos = _host(m.positions)
    fields = {tag: _host(arr).copy() for tag, arr in m.fields.items()}
    mask = np.ones(m.chrom_end - m.chrom_start + 1, dtype=bool)
    mask[pos[::3]] = False
    m.set_accessible_mask(AccessibleMask(mask, offset=m.chrom_start))
    assert 0 < len(m.positions) < n_var
    return m, pos, fields


def _assert_fields_match_positions(raw_pos, raw_fields, result):
    """result's fields equal raw_fields looked up by position in raw_pos."""
    result_pos = _host(result.positions)
    keep = np.searchsorted(raw_pos, result_pos)
    assert np.array_equal(raw_pos[keep], result_pos)
    for tag, arr in raw_fields.items():
        np.testing.assert_array_equal(result.fields[tag], arr[keep])


@pytest.mark.parametrize("subset_fn", [
    lambda m: m.get_subset(np.array([1, 3, 5, 7], dtype=np.int64)),
    lambda m: m.get_subset_from_range(int(m.positions[2]), int(m.positions[8])),
    lambda m: m.restrict_to_biallelic(),
    lambda m: m.restrict_to_segregating(),
    lambda m: m.filter_variants_by_missing(1.0),
    lambda m: m.filter(),
])
def test_variant_subset_methods_preserve_fields_under_accessible_mask(subset_fn):
    m, raw_pos, raw_fields = _matrix_with_fields_and_mask()
    result = subset_fn(m)
    assert result.samples == m.samples
    assert set(result.fields.keys()) == set(raw_fields.keys())
    _assert_fields_match_positions(raw_pos, raw_fields, result)


def test_exclude_missing_sites_no_missing_returns_self_with_fields_unchanged():
    """With nothing to exclude, exclude_missing_sites returns the matrix
    itself, mask and all -- fields legitimately stays at its full,
    underlying length rather than the (smaller) view's, matching every
    masked matrix's fields contract."""
    m, raw_pos, raw_fields = _matrix_with_fields_and_mask()
    result = m.exclude_missing_sites()
    assert result is m
    for tag, arr in raw_fields.items():
        np.testing.assert_array_equal(result.fields[tag], arr)


def test_exclude_missing_sites_preserves_fields_under_accessible_mask():
    """With something to exclude, exclude_missing_sites takes the general
    _keep_sites path, which drops the mask like every other subset method
    -- fields must then align with the (unmasked) result one-to-one."""
    rng = np.random.RandomState(0)
    n_var, n_hap = 30, 10
    hap = rng.randint(0, 2, size=(n_hap, n_var)).astype(np.int8)
    pos = np.sort(rng.choice(np.arange(1, 10_000), n_var, replace=False))
    fields = {
        'MQ': rng.random(n_var).astype(np.float32),
        'GQ': rng.randint(0, 100, size=(n_var, n_hap // 2)).astype(np.int32),
    }
    samples = [f's{i}' for i in range(n_hap // 2)]
    hap[0, 1] = -1  # a missing call at a site that stays visible below
    m = HaplotypeMatrix(hap, pos, 0, 10_000, samples=samples, fields=fields)
    mask = np.ones(10_001, dtype=bool)
    mask[pos[::3]] = False
    m.set_accessible_mask(AccessibleMask(mask, offset=0))
    assert 0 < len(m.positions) < n_var

    result = m.exclude_missing_sites()
    assert result is not m
    assert result.samples == m.samples
    assert set(result.fields.keys()) == set(fields.keys())
    _assert_fields_match_positions(pos, fields, result)


def test_variant_subset_methods_empty_result_keeps_field_keys():
    m = _matrix_with_fields()
    empty = m.get_subset(np.array([], dtype=np.int64))
    assert empty.samples == m.samples
    assert set(empty.fields.keys()) == set(m.fields.keys())
    assert empty.fields['MQ'].shape == (0,)
    assert empty.fields['GQ'].shape == (0, m.fields['GQ'].shape[1])

def test_transfer_to_gpu():
    """Test transferring data from CPU to GPU."""
    # Create a small dummy haplotype matrix (using NumPy)
    genotypes = np.array([[0, 1, 0, 1],
                          [1, 0, 1, 0]], dtype=np.int32)
    positions = np.array([100, 200], dtype=np.int32)
    hm = HaplotypeMatrix(genotypes.copy(), positions.copy())

    # Verify initial device is CPU and arrays are NumPy arrays.
    assert hm.device == 'CPU'
    assert isinstance(hm.haplotypes, np.ndarray)
    assert isinstance(hm.positions, np.ndarray)

    # Transfer to GPU
    hm.transfer_to_gpu()

    # Verify that the device updates and the underlying arrays are now CuPy arrays.
    assert hm.device == 'GPU'
    assert isinstance(hm.haplotypes, cp.ndarray)
    assert isinstance(hm.positions, cp.ndarray)

    # Verify that the content remains identical (using cp.asnumpy for comparison)
    np.testing.assert_array_equal(cp.asnumpy(hm.haplotypes), genotypes)
    np.testing.assert_array_equal(cp.asnumpy(hm.positions), positions)

def test_transfer_to_cpu():
    """Test transferring data back from GPU to CPU."""
    # Create a small dummy haplotype matrix (using NumPy)
    genotypes = np.array([[0, 1, 0, 1],
                          [1, 0, 1, 0]], dtype=np.int32)
    positions = np.array([100, 200], dtype=np.int32)
    hm = HaplotypeMatrix(genotypes.copy(), positions.copy())

    # Move to GPU first.
    hm.transfer_to_gpu()
    assert hm.device == 'GPU'

    # Transfer back to CPU
    hm.transfer_to_cpu()

    # Verify that the device is back to CPU and arrays are NumPy arrays.
    assert hm.device == 'CPU'
    assert isinstance(hm.haplotypes, np.ndarray)
    assert isinstance(hm.positions, np.ndarray)

    # Ensure that the data is identical to the original.
    np.testing.assert_array_equal(hm.haplotypes, genotypes)
    np.testing.assert_array_equal(hm.positions, positions)


def test_allele_frequency_spectrum(sample_vcf):
    """Test calculation of the SFS (formerly HaplotypeMatrix.allele_frequency_spectrum,
    removed in the issue #100 consolidation; the SFS now lives in the sfs module)."""
    from pg_gpu import sfs as sfs_mod
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    afs = sfs_mod.sfs(hap_matrix)
    assert isinstance(afs, np.ndarray)
    assert afs.ndim == 1
    # SFS has n+1 bins for frequencies 0 to n
    assert afs.size == hap_matrix.num_haplotypes + 1

def test_diversity(sample_vcf):
    """Test calculation of pi."""
    hap_matrix = HaplotypeMatrix.from_vcf(sample_vcf)
    pi = hap_matrix.diversity()
    assert isinstance(pi, float)
    pi_span = hap_matrix.diversity(span_normalize=True)
    assert isinstance(pi_span, float)
    assert pi_span <= pi

def test_diversity_tskit(sample_ts):
    """Test calculation of pi from tskit.TreeSequence."""
    hap_matrix = HaplotypeMatrix.from_ts(sample_ts)
    pi = hap_matrix.diversity(span_normalize=True)
    pi_tskit = sample_ts.diversity(mode="site")
    assert isinstance(pi, float)
    assert cp.allclose(pi, pi_tskit)

def test_pairwise_LD_v_transfers():
    """
    Test that calling pairwise_LD_v on a CPU-based HaplotypeMatrix
    automatically transfers the data to the GPU and computes the LD matrix.
    """
    # Create a dummy haplotype matrix with at least 2 variants.
    # Here rows represent variants and columns represent haplotypes.
    genotypes = np.array([[0, 1, 1, 0],
                          [1, 0, 1, 0],
                          [0, 1, 0, 1],
                          [1, 0, 0, 1],
                          [0, 1, 1, 0],
                          [1, 0, 1, 0],
                          [0, 0, 0, 1],
                          [0, 0, 0, 1],
                          ], dtype=np.int32)
    positions = np.array([50, 150, 250, 350, 450, 550, 650, 750], dtype=np.int32)
    hm = HaplotypeMatrix(genotypes.copy(), positions.copy())

    # Initially, data should be on the CPU.
    assert hm.device == 'CPU'

    # Call the pairwise LD function. It should check and transfer data to the GPU.
    D = hm.pairwise_LD_v()

    # Verify that the device is now GPU.
    assert hm.device == 'GPU'
    # Verify that D is a CuPy array.
    assert isinstance(D, cp.ndarray)
    # Check that D is symmetric (D should equal its transpose).
    assert cp.allclose(D, D.T)


class TestSampleSetsValidation:
    """sample_sets rejects lists no matrix can serve (#201)."""

    def _hm(self, n_hap=8, n_var=10):
        hap = np.zeros((n_hap, n_var), dtype=np.int8)
        return HaplotypeMatrix(hap, np.arange(1, n_var + 1), 0, n_var + 1)

    def test_out_of_range_raises(self):
        hm = self._hm()
        with pytest.raises(ValueError, match="rows 0..7"):
            hm.sample_sets = {'p': [0, 1, 999]}
        with pytest.raises(ValueError, match="row -1"):
            hm.sample_sets = {'p': [-1, 0]}

    def test_duplicates_raise(self):
        hm = self._hm()
        with pytest.raises(ValueError, match="duplicate"):
            hm.sample_sets = {'p': [0, 0, 1, 2]}

    def test_non_integer_raises(self):
        hm = self._hm()
        with pytest.raises(ValueError, match="integer"):
            hm.sample_sets = {'p': [0.5, 1.5]}

    def test_constructor_validates_too(self):
        hap = np.zeros((4, 5), dtype=np.int8)
        with pytest.raises(ValueError, match="rows 0..3"):
            HaplotypeMatrix(hap, np.arange(1, 6), 0, 6,
                            sample_sets={'p': [99]})

    def test_legitimate_assignments_pass(self):
        hm = self._hm()
        # Overlap across keys is allowed; only within-set duplication is not.
        hm.sample_sets = {'p1': [0, 1, 2, 3], 'p2': [2, 3, 4, 5]}
        hm.sample_sets = None
        assert list(hm.sample_sets) == ['all']

    def test_empty_set_raises(self):
        hm = self._hm()
        with pytest.raises(ValueError, match="at least one"):
            hm.sample_sets = {'p': []}

    def test_dict_value_gets_clean_error(self):
        hm = self._hm()
        with pytest.raises(ValueError, match="list, tuple, or 1-D"):
            hm.sample_sets = {'p': {'a': 1}}
        with pytest.raises(ValueError, match="integer row numbers"):
            hm.sample_sets = {'p': [[0, 1], [2]]}

    def test_genotype_matrix_validates_individual_rows(self):
        from pg_gpu.genotype_matrix import GenotypeMatrix
        gm = GenotypeMatrix(np.zeros((4, 5), dtype=np.int8),
                            np.arange(1, 6), 0, 6)
        with pytest.raises(ValueError, match="rows 0..3"):
            gm.sample_sets = {'p': [0, 7]}
        gm.sample_sets = {'p': [0, 3]}


class TestUnpairedRowsWarning:
    """Pairing consumers warn on lists that do not pair into individuals."""

    def _hm(self, n_hap=12, n_var=60, seed=3):
        rng = np.random.RandomState(seed)
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        hm = HaplotypeMatrix(hap, np.arange(1, n_var + 1) * 10, 0,
                             (n_var + 1) * 10)
        return hm

    def _assert_quiet(self, fn):
        import warnings as w
        from pg_gpu._warnings import UnpairedRowsWarning
        with w.catch_warnings(record=True) as rec:
            w.simplefilter("always")
            fn()
        assert not [r for r in rec if issubclass(r.category,
                                                 UnpairedRowsWarning)]

    def test_scalar_wc_warns_on_gamete_stride(self):
        from pg_gpu import divergence
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 4, 6], 'p2': [8, 9, 10, 11]}
        with pytest.warns(UnpairedRowsWarning, match="individuals 0 and 1"):
            divergence.fst_weir_cockerham(hm, 'p1', 'p2')

    def test_scalar_wc_warns_on_odd_list(self):
        from pg_gpu import divergence
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 1, 2], 'p2': [8, 9, 10, 11]}
        with pytest.warns(UnpairedRowsWarning, match="drops the last one"):
            divergence.fst_weir_cockerham(hm, 'p1', 'p2')

    def test_scalar_wc_warns_on_cross_pairing(self):
        # Sorted parity would pass this list; consumer-order pairing must not.
        from pg_gpu import divergence
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 1, 3], 'p2': [8, 9, 10, 11]}
        with pytest.warns(UnpairedRowsWarning):
            divergence.fst_weir_cockerham(hm, 'p1', 'p2')

    def test_scalar_wc_quiet_on_correct_pairings(self):
        from pg_gpu import divergence
        hm = self._hm()
        # Adjacent pairs in any pair order, and swapped within a pair, are
        # all the same partition.
        for p1 in ([0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2]):
            hm.sample_sets = {'p1': p1, 'p2': [8, 9, 10, 11]}
            self._assert_quiet(
                lambda: divergence.fst_weir_cockerham(hm, 'p1', 'p2'))

    def test_gamete_statistics_stay_quiet(self):
        from pg_gpu import divergence
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 4, 6], 'p2': [8, 9, 10, 11]}
        self._assert_quiet(lambda: divergence.fst_hudson(hm, 'p1', 'p2'))
        self._assert_quiet(lambda: divergence.dxy(hm, 'p1', 'p2'))

    def test_het_observed_warns_on_gamete_stride(self):
        from pg_gpu import diversity
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 4, 6]}
        with pytest.warns(UnpairedRowsWarning):
            diversity.heterozygosity_observed(hm, population='p1')

    def test_windowed_fst_wc_warns_and_fst_alone_does_not(self):
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 4, 6], 'p2': [8, 9, 10, 11]}
        hm.transfer_to_gpu()
        bp = np.array([0.0, 700.0])
        with pytest.warns(UnpairedRowsWarning):
            windowed_statistics_fused(hm, bp_bins=bp, statistics=('fst_wc',),
                                      pop1='p1', pop2='p2')
        self._assert_quiet(
            lambda: windowed_statistics_fused(hm, bp_bins=bp,
                                              statistics=('fst',),
                                              pop1='p1', pop2='p2'))

    def test_scatter_windowed_fst_wc_warns_and_fst_alone_does_not(self):
        from pg_gpu.windowed_analysis import windowed_analysis
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 4, 6], 'p2': [8, 9, 10, 11]}
        with pytest.warns(UnpairedRowsWarning):
            windowed_analysis(hm, window_size=700, statistics=['fst_wc'],
                              populations=['p1', 'p2'])
        self._assert_quiet(
            lambda: windowed_analysis(hm, window_size=700, statistics=['fst'],
                                      populations=['p1', 'p2']))

    def test_load_pop_file_output_is_quiet(self):
        from pg_gpu import divergence
        hm = self._hm()
        hm.samples = [f's{i}' for i in range(6)]
        hm.load_pop_file({f's{i}': ('p1' if i < 3 else 'p2')
                          for i in range(6)})
        self._assert_quiet(
            lambda: divergence.fst_weir_cockerham(hm, 'p1', 'p2'))


class TestDirectListValidation:
    """Row lists passed as population arguments are validated at resolution,
    not only at sample_sets assignment."""

    def _hm(self, n_hap=12, n_var=60, seed=3):
        rng = np.random.RandomState(seed)
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        return HaplotypeMatrix(hap, np.arange(1, n_var + 1) * 10, 0,
                               (n_var + 1) * 10)

    def test_out_of_range_direct_lists_raise(self):
        from pg_gpu import diversity, divergence
        hm = self._hm()
        with pytest.raises(ValueError, match="rows 0"):
            diversity.pi(hm, population=[0, 1, 999999])
        with pytest.raises(ValueError, match="rows 0"):
            divergence.fst_hudson(hm, [0, 1], [2, 999999])

    def test_duplicate_direct_list_raises(self):
        from pg_gpu import divergence
        hm = self._hm()
        with pytest.raises(ValueError, match="duplicate"):
            divergence.fst_weir_cockerham(hm, [0, 0, 1, 1], [8, 9, 10, 11])

    def test_cupy_array_populations_work(self):
        from pg_gpu import divergence
        hm = self._hm()
        hm.transfer_to_gpu()
        v = divergence.fst_weir_cockerham(hm, cp.arange(4), cp.arange(8, 12))
        ref = divergence.fst_weir_cockerham(hm, [0, 1, 2, 3], [8, 9, 10, 11])
        assert np.isclose(v, ref)

    def test_generator_population_works(self):
        from pg_gpu import diversity
        hm = self._hm()
        v = diversity.heterozygosity_observed(hm,
                                              population=(i for i in range(4)))
        ref = diversity.heterozygosity_observed(hm, population=[0, 1, 2, 3])
        assert cp.allclose(cp.asarray(v), cp.asarray(ref))

    def test_chunked_windowed_fst_wc_warns_on_stride(self):
        from pg_gpu.windowed_analysis import windowed_statistics_fused_chunked
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 4, 6], 'p2': [8, 9, 10, 11]}
        hm.transfer_to_gpu()
        bp = np.array([0.0, 700.0])
        with pytest.warns(UnpairedRowsWarning):
            windowed_statistics_fused_chunked(hm, bp_bins=bp,
                                              statistics=('fst_wc',),
                                              pop1='p1', pop2='p2')

    def test_from_haplotype_matrix_warns_on_gamete_set(self):
        from pg_gpu.genotype_matrix import GenotypeMatrix
        from pg_gpu._warnings import UnpairedRowsWarning
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 2, 4, 6]}
        hm.transfer_to_gpu()
        with pytest.warns(UnpairedRowsWarning):
            GenotypeMatrix.from_haplotype_matrix(hm)

    def test_genetic_relatedness_list_of_lists_validated(self):
        from pg_gpu import relatedness
        hm = self._hm()
        hm.transfer_to_gpu()
        with pytest.raises(ValueError, match="rows 0"):
            relatedness.genetic_relatedness(
                hm, sample_sets=[[0, 1], [2, 999999]])

    def test_unknown_population_name_gives_value_error(self):
        """Every engine agrees on the unknown-name error, not KeyError."""
        from pg_gpu import diversity
        from pg_gpu.windowed_analysis import (
            windowed_statistics_fused,
            windowed_statistics_fused_chunked,
        )
        hm = self._hm()
        hm.sample_sets = {'p1': [0, 1, 2, 3], 'p2': [8, 9, 10, 11]}
        hm.transfer_to_gpu()
        with pytest.raises(ValueError, match="not found"):
            diversity.heterozygosity_observed(hm, population='nope')
        bp = np.array([0.0, 700.0])
        for fn in (windowed_statistics_fused, windowed_statistics_fused_chunked):
            with pytest.raises(ValueError, match="not found"):
                fn(hm, bp_bins=bp, statistics=('fst_wc',),
                   pop1='p1', pop2='nope')

    def test_genetic_relatedness_wrong_type_gives_type_error(self):
        """Validation must not shadow the dispatch TypeError."""
        from pg_gpu import relatedness
        from pg_gpu.genotype_matrix import GenotypeMatrix
        gm = GenotypeMatrix(np.zeros((4, 5), dtype=np.int8),
                            np.arange(1, 6), 0, 6)
        with pytest.raises(TypeError, match="requires a HaplotypeMatrix"):
            relatedness.genetic_relatedness(gm, sample_sets=[[0, 1], [2, 3]])

    def test_genetic_relatedness_empty_set_gives_value_error(self):
        from pg_gpu import relatedness
        hm = self._hm()
        hm.transfer_to_gpu()
        with pytest.raises(ValueError, match="at least one"):
            relatedness.genetic_relatedness(hm, sample_sets=[[0, 1], []])

    def test_load_pop_file_drops_absent_population_with_warning(self):
        hm = self._hm()
        hm.samples = [f's{i}' for i in range(6)]
        with pytest.warns(UserWarning, match="dropped: ghost"):
            hm.load_pop_file({'s0': 'p1', 's1': 'p1', 's2': 'p2',
                              's3': 'p2', 'zz': 'ghost'})
        assert 'ghost' not in hm.sample_sets
        assert sorted(hm.sample_sets) == ['p1', 'p2']

    def test_nested_list_population_gets_clean_error(self):
        """The pairing check stays silent on malformed input so the
        validating chokepoint raises the proper error, at every site."""
        from pg_gpu import diversity
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        hm = self._hm()
        hm.sample_sets = {'p2': [8, 9, 10, 11]}
        hm.transfer_to_gpu()
        with pytest.raises(ValueError, match="one-dimensional"):
            diversity.heterozygosity_observed(hm, population=[[0, 1], [2, 3]])
        with pytest.raises(ValueError, match="one-dimensional"):
            windowed_statistics_fused(hm, bp_bins=np.array([0.0, 700.0]),
                                      statistics=('fst_wc',),
                                      pop1=[[0, 1], [2, 3]], pop2='p2')


@pytest.fixture
def indexed_vcf(tmp_path):
    """A bgzipped, tabix-indexed VCF with the loaded positions as truth."""
    from .conftest import bgzip_index
    ts = msprime.sim_ancestry(samples=10, sequence_length=20_000,
                              recombination_rate=1e-4, random_seed=7, ploidy=2)
    ts = msprime.sim_mutations(ts, rate=1e-3, random_seed=7)
    vcf = str(tmp_path / "r.vcf")
    with open(vcf, "w") as f:
        ts.write_vcf(f, contig_id="1")
    path = bgzip_index(vcf)
    pos = cp.asnumpy(HaplotypeMatrix.from_vcf(path).positions)
    return path, pos


def test_from_vcf_region_forms(indexed_vcf):
    """Region strings follow samtools on the VCF path: inclusive ends, a
    single position, a bare chromosome, an open end, and separators."""
    path, pos = indexed_vcf
    first, mid, one = int(pos[0]), int(pos[len(pos) // 2]), int(pos[3])

    def positions(region):
        return cp.asnumpy(HaplotypeMatrix.from_vcf(path, region=region).positions)

    hm = HaplotypeMatrix.from_vcf(path, region=f"1:{first}-{mid}")
    got = cp.asnumpy(hm.positions)
    assert int(got[-1]) == mid
    assert len(got) == int(np.sum(pos <= mid))
    assert (hm.chrom_start, hm.chrom_end) == (first, mid)
    assert positions(f"1:{one}-{one}").tolist() == [one]
    np.testing.assert_array_equal(positions("1"), pos)
    np.testing.assert_array_equal(positions(f"1:{mid}"), pos[pos >= mid])
    np.testing.assert_array_equal(positions(f"1:{first:,}-{mid:,}"), got)


def test_from_vcf_samples_subsets_loaded_samples(indexed_vcf):
    path, _ = indexed_vcf
    full = HaplotypeMatrix.from_vcf(path)
    subset = HaplotypeMatrix.from_vcf(path, samples=full.samples[:3])
    assert subset.samples == full.samples[:3]
    assert subset.num_haplotypes == 6


def test_from_vcf_empty_region_raises(indexed_vcf):
    path, pos = indexed_vcf
    past_the_end = int(pos[-1]) + 10_000
    with pytest.raises(ValueError, match="No variants found"):
        HaplotypeMatrix.from_vcf(path, region=f"1:{past_the_end}-{past_the_end + 10}")


class TestFromTsRowOrder:
    """from_ts lays out rows by individual, not by ts.samples() order."""

    @staticmethod
    def _ts():
        return _two_pop_ts({"A": 4, "B": 4}, seq_length=5e4, seed=7,
                           mutation_rate=1e-7, model="binary")

    def test_ordinary_msprime_output_is_unchanged(self):
        ts = self._ts()
        np.testing.assert_array_equal(HaplotypeMatrix.from_ts(ts).haplotypes,
                                      ts.genotype_matrix().T)

    def test_rows_follow_individuals_after_simplify(self):
        ts = self._ts()
        ts2 = _scrambled(ts)
        assert list(ts2.individual(0).nodes) != [0, 1]  # the order really moved
        hm, hm2 = HaplotypeMatrix.from_ts(ts), HaplotypeMatrix.from_ts(ts2)
        for t, m in ((ts, hm), (ts2, hm2)):
            nodes = [n for i in range(t.num_individuals)
                     for n in sorted(t.individual(i).nodes)]
            np.testing.assert_array_equal(m.haplotypes, t.genotype_matrix()[:, nodes].T)
        # Same individuals in the same rows, so every downstream statistic
        # that pairs rows agrees between the two loads.
        np.testing.assert_array_equal(hm.haplotypes, hm2.haplotypes)

    def test_population_sets_follow_individuals(self):
        ts2 = _scrambled(self._ts())
        hm = HaplotypeMatrix.from_ts(ts2)
        pop_id = {p.metadata["name"]: p.id for p in ts2.populations() if p.metadata}
        for name in ("A", "B"):
            expect = [r for i in range(ts2.num_individuals)
                      if ts2.node(ts2.individual(i).nodes[0]).population == pop_id[name]
                      for r in (2 * i, 2 * i + 1)]
            assert hm.sample_sets[name] == expect

    def test_no_individuals_keeps_sample_order(self):
        # sim_ancestry always records individuals, so strip them through the
        # tables: this is what hand-built or pre-individual tree sequences
        # look like.
        ts = msprime.sim_ancestry(3, sequence_length=1e3, random_seed=3, ploidy=2)
        ts = msprime.sim_mutations(ts, rate=1e-3, random_seed=3)
        tables = ts.dump_tables()
        tables.individuals.clear()
        tables.nodes.individual = np.full(tables.nodes.num_rows, tskit.NULL,
                                          dtype=np.int32)
        ts = tables.tree_sequence()
        assert ts.num_individuals == 0
        np.testing.assert_array_equal(HaplotypeMatrix.from_ts(ts).haplotypes,
                                      ts.genotype_matrix().T)

    @pytest.mark.filterwarnings("error")
    def test_haploid_keeps_sample_order_silently(self):
        ts = msprime.sim_ancestry(5, sequence_length=1e4, random_seed=3, ploidy=1)
        ts = msprime.sim_mutations(ts, rate=1e-3, random_seed=3)
        np.testing.assert_array_equal(HaplotypeMatrix.from_ts(ts).haplotypes,
                                      ts.genotype_matrix().T)

    def test_mixed_layouts_raise(self):
        ts = self._ts()

        def with_individual(node, value):
            tables = ts.dump_tables()
            individual = tables.nodes.individual.copy()
            individual[node] = value
            tables.nodes.individual = individual
            return tables.tree_sequence()

        # A sample node with no individual, next to samples that have one.
        with pytest.raises(ValueError, match="belongs to no individual"):
            HaplotypeMatrix.from_ts(with_individual(0, tskit.NULL))
        # An individual with three sample nodes.
        with pytest.raises(ValueError, match="individual 0 has 3"):
            HaplotypeMatrix.from_ts(with_individual(2, 0))

    def test_split_individual_across_populations_raises(self):
        # Legal in the tables (Nate's admixture-at-the-present example): one
        # individual with a gamete in each population. The auto-registered
        # sample_sets cannot pair it, so from_ts must say so instead of
        # building lists that mis-pair downstream.
        ts = self._ts()
        tables = ts.dump_tables()
        population = tables.nodes.population.copy()
        other = int(population[ts.samples()[-1]])
        population[int(ts.individual(0).nodes[1])] = other
        tables.nodes.population = population
        with pytest.raises(ValueError, match="one gamete of individual 0"):
            HaplotypeMatrix.from_ts(tables.tree_sequence())

    def test_non_sample_node_in_individual_is_ignored(self):
        ts = self._ts()
        tables = ts.dump_tables()
        tables.nodes.add_row(flags=0, time=1.0, individual=0)  # not a sample
        np.testing.assert_array_equal(
            HaplotypeMatrix.from_ts(tables.tree_sequence()).haplotypes,
            ts.genotype_matrix().T)


class TestAlleleCodeDtype:
    """A HaplotypeMatrix stores its allele codes as int8 whatever it is given."""

    POS = np.array([10, 20, 30], dtype=np.int64)
    CODES = np.array([[0, 1, -1], [2, 0, 1], [1, 1, 0], [0, 2, 1]])

    @pytest.mark.parametrize("device", ["CPU", "GPU"])
    def test_from_ts_stores_int8(self, sample_ts, device):
        # tskit's genotype matrix is int32; stored as is it took four times
        # the memory of every other loader's matrix.
        hm = HaplotypeMatrix.from_ts(sample_ts, device=device)
        assert hm.haplotypes.dtype == np.int8
        got = cp.asnumpy(hm.haplotypes)
        np.testing.assert_array_equal(got, sample_ts.genotype_matrix().T)

    @pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64, np.uint8])
    @pytest.mark.parametrize("xp", [np, cp])
    def test_wider_integers_are_cast_with_values_kept(self, dtype, xp):
        codes = self.CODES if np.issubdtype(dtype, np.signedinteger) else np.abs(self.CODES)
        hm = HaplotypeMatrix(xp.asarray(codes.astype(dtype)), xp.asarray(self.POS), 1, 40)
        assert hm.haplotypes.dtype == np.int8
        np.testing.assert_array_equal(cp.asnumpy(hm.haplotypes), codes)

    def test_boolean_array_is_cast(self):
        hm = HaplotypeMatrix(np.array([[True, False], [False, True]]), self.POS[:2], 1, 40)
        assert hm.haplotypes.dtype == np.int8
        np.testing.assert_array_equal(hm.haplotypes, [[1, 0], [0, 1]])

    @pytest.mark.parametrize("xp", [np, cp])
    def test_int8_input_is_kept_without_a_copy(self, xp):
        codes = xp.asarray(self.CODES.astype(np.int8))
        hm = HaplotypeMatrix(codes, xp.asarray(self.POS), 1, 40)
        assert hm.haplotypes is codes

    def test_setter_casts(self):
        hm = HaplotypeMatrix(self.CODES.astype(np.int8), self.POS, 1, 40)
        hm.haplotypes = self.CODES.astype(np.int64)
        assert hm.haplotypes.dtype == np.int8
        np.testing.assert_array_equal(hm.haplotypes, self.CODES)

    def test_code_outside_int8_raises(self):
        codes = self.CODES.astype(np.int16)
        codes[0, 0] = 200
        with pytest.raises(ValueError, match="int8 range"):
            HaplotypeMatrix(codes, self.POS, 1, 40)

    def test_float_array_raises(self):
        with pytest.raises(TypeError, match="integer array"):
            HaplotypeMatrix(self.CODES.astype(np.float64), self.POS, 1, 40)


class TestFromTsManyMutations:
    """from_ts checks a site's codes only when it has 127 or more mutations."""

    @staticmethod
    def _site_with_mutations(states):
        # One site carrying one mutation per sample node, with the given
        # derived states; tskit codes the alleles in order of appearance.
        ts = msprime.sim_ancestry(samples=70, sequence_length=100, random_seed=1)
        tables = ts.dump_tables()
        site = tables.sites.add_row(position=10, ancestral_state="A")
        for node, state in zip(ts.samples(), states):
            tables.mutations.add_row(site=site, node=node, derived_state=state)
        tables.compute_mutation_times()
        return tables.tree_sequence()

    def test_codes_beyond_int8_raise(self):
        ts = self._site_with_mutations([f"S{i}" for i in range(130)])
        with pytest.raises(ValueError, match="int8 range"):
            HaplotypeMatrix.from_ts(ts)

    def test_many_mutations_with_few_alleles_load(self):
        ts = self._site_with_mutations(["T"] * 130)
        hm = HaplotypeMatrix.from_ts(ts)
        assert hm.haplotypes.dtype == np.int8
        np.testing.assert_array_equal(hm.haplotypes, ts.genotype_matrix().T)
