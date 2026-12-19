"""Edge-case coverage for GenotypeMatrix: input validation, device transfer,
filtering, population-file loading, and the accessible-mask lifecycle.

These are public paths on the core diploid data structure that the broader
suite exercises only incidentally; each test drives one branch directly.
"""
import numpy as np
import cupy as cp
import pytest

from pg_gpu import BiallelicOnlyWarning, GenotypeMatrix
from pg_gpu.accessible import AccessibleMask


def _gm(genotypes, samples=None):
    """A small CPU GenotypeMatrix; genotypes is (n_individuals, n_variants)."""
    geno = np.asarray(genotypes, dtype=np.int8)
    positions = np.arange(geno.shape[1]) * 100 + 1
    chrom_end = int(positions[-1]) if positions.size else 1
    return GenotypeMatrix(geno, positions, 0, chrom_end, samples=samples)


class TestInitValidation:

    def test_empty_genotypes_raises(self):
        with pytest.raises(ValueError, match="genotypes cannot be empty"):
            GenotypeMatrix(np.empty((0, 0), dtype=np.int8), np.array([1]))

    def test_empty_positions_raises(self):
        with pytest.raises(ValueError, match="positions cannot be empty"):
            GenotypeMatrix(np.zeros((2, 3), dtype=np.int8), np.array([]))

    def test_sample_sets_must_be_a_dict(self):
        gm = _gm([[0, 1], [2, 0]])
        with pytest.raises(ValueError, match="must be a dictionary"):
            gm.sample_sets = [[0, 1]]


class TestInitNormalization:
    """Inputs the constructor reshapes rather than rejects."""

    def test_gpu_positions_follow_cpu_genotypes(self):
        # The genotype array decides the device; positions are moved to match.
        gm = GenotypeMatrix(np.zeros((2, 3), dtype=np.int8),
                            cp.arange(1, 4) * 100)
        assert isinstance(gm.positions, np.ndarray)

    def test_array_mask_without_bounds_counts_the_whole_mask(self):
        # A boolean array becomes a mask at offset 0, and with no chrom
        # bounds every accessible base in it counts as callable.
        arr = np.ones(300, dtype=bool)
        arr[:50] = False
        gm = GenotypeMatrix(np.zeros((2, 3), dtype=np.int8),
                            np.array([101, 201, 251]), accessible_mask=arr)
        assert isinstance(gm.accessible_mask, AccessibleMask)
        assert gm.n_total_sites == 250


class TestAccessors:
    """Defaults on a bare matrix: sample sets, invariant-site info, repr."""

    def test_sample_sets_default_to_every_individual(self):
        gm = _gm([[0, 1], [2, 0], [1, 1]])
        assert gm.sample_sets == {"all": [0, 1, 2]}

    def test_invariant_info_absent_without_total_sites(self):
        gm = _gm([[0, 1], [2, 0]])
        assert not gm.has_invariant_info
        assert gm.n_invariant_sites is None

    def test_repr_reports_shape_and_position_range(self):
        gm = _gm([[0, 1], [2, 0]])  # positions 1, 101
        text = repr(gm)
        assert "shape=(2, 2)" in text
        assert "first_position=1" in text
        assert "last_position=101" in text


class TestDeviceTransfer:

    def test_round_trip_cpu_gpu_cpu(self):
        gm = _gm([[0, 1, 2], [2, 1, 0]])
        assert gm.device == "CPU"
        gm.transfer_to_gpu()
        assert gm.device == "GPU"
        assert isinstance(gm.genotypes, cp.ndarray)
        gm.transfer_to_cpu()
        assert gm.device == "CPU"
        assert isinstance(gm.genotypes, np.ndarray)
        np.testing.assert_array_equal(gm.genotypes, [[0, 1, 2], [2, 1, 0]])

    def test_transfer_to_gpu_is_idempotent(self):
        # A second transfer on a store already on the GPU is a no-op.
        gm = _gm([[0, 1], [2, 0]])
        gm.transfer_to_gpu()
        gm.transfer_to_gpu()
        assert gm.device == "GPU"

    def test_round_trip_carries_accessible_index(self):
        # A partial mask sets _accessible_idx; both transfer directions must
        # move it across devices (the accessible-index branch of each).
        gm = _gm([[0, 1, 2], [2, 1, 0]])
        arr = np.ones(300, dtype=bool)
        arr[101] = False
        gm.set_accessible_mask(AccessibleMask(arr, offset=0))
        assert gm._accessible_idx is not None
        idx0 = np.asarray(gm._accessible_idx).copy()
        geno0 = np.asarray(gm.genotypes).copy()
        pos0 = np.asarray(gm.positions).copy()
        gm.transfer_to_gpu()
        assert isinstance(gm._accessible_idx, cp.ndarray)
        gm.transfer_to_cpu()
        assert isinstance(gm._accessible_idx, np.ndarray)
        # The round trip must preserve the index values, genotypes, and
        # positions -- not merely their array namespace.
        np.testing.assert_array_equal(np.asarray(gm._accessible_idx), idx0)
        np.testing.assert_array_equal(np.asarray(gm.genotypes), geno0)
        np.testing.assert_array_equal(np.asarray(gm.positions), pos0)


class TestFilter:

    def test_variants_mask_shape_mismatch_raises(self):
        gm = _gm([[0, 1, 2], [2, 1, 0]])  # n_variants = 3
        with pytest.raises(ValueError, match="variants mask shape mismatch"):
            gm.filter(variants=np.array([True, False]))

    def test_genotypes_mask_shape_mismatch_raises(self):
        gm = _gm([[0, 1, 2], [2, 1, 0]])  # expects a (n_var, n_ind) = (3, 2) mask
        with pytest.raises(ValueError, match="genotypes mask shape mismatch"):
            gm.filter(genotypes=np.ones((2, 3), dtype=bool))

    @pytest.mark.parametrize("device", ["CPU", "GPU"])
    def test_filtering_all_variants_out_returns_empty(self, device):
        # The empty result is built on the same device as its source.
        gm = _gm([[0, 1, 2], [2, 1, 0]])
        if device == "GPU":
            gm.transfer_to_gpu()
        out = gm.filter(variants=np.zeros(3, dtype=bool))
        assert out.device == device
        xp = cp if device == "GPU" else np
        assert isinstance(out.genotypes, xp.ndarray)
        assert isinstance(out.positions, xp.ndarray)
        assert out.genotypes.shape == (2, 0)
        assert out.positions.shape == (0,)
        assert out.n_total_sites is None


class TestSamplesFieldsPreservation:

    def test_restrict_to_segregating_slices_fields(self):
        # variants 0 and 2 are monomorphic (all-ref) and get dropped; only
        # variant 1 (het in both individuals) is segregating.
        geno = np.array([[0, 1, 0], [0, 1, 0]], dtype=np.int8)
        gm = GenotypeMatrix(geno, np.array([100, 200, 300]), 0, 300,
                            samples=['a', 'b'],
                            fields={'MQ': np.array([10.0, 20.0, 30.0],
                                                   dtype=np.float32)})
        out = gm.restrict_to_segregating()
        assert out.samples == ['a', 'b']
        np.testing.assert_array_equal(out.fields['MQ'], [20.0])

    def test_from_haplotype_matrix_preserves_samples_and_fields(self):
        from pg_gpu import HaplotypeMatrix
        hap = np.array([[0, 1, 0], [0, 1, 0], [1, 0, 1], [1, 0, 1]],
                       dtype=np.int8)
        pos = np.array([100, 200, 300])
        hm = HaplotypeMatrix(hap, pos, 0, 300, samples=['x', 'y'],
                             fields={'MQ': np.array([1.0, 2.0, 3.0],
                                                    dtype=np.float32)})
        gm = GenotypeMatrix.from_haplotype_matrix(hm)
        assert gm.samples == ['x', 'y']
        np.testing.assert_array_equal(gm.fields['MQ'], hm.fields['MQ'])

    def test_to_haplotype_matrix_preserves_samples_fields_and_sample_sets(self):
        geno = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int8)
        gm = GenotypeMatrix(geno, np.array([100, 200, 300]), 0, 300,
                            samples=['x', 'y'], sample_sets={'all': [0, 1]},
                            fields={'DP': np.array([5, 10, 15], dtype=np.int32)})
        hm = gm.to_haplotype_matrix()
        assert hm.samples == ['x', 'y']
        np.testing.assert_array_equal(hm.fields['DP'], gm.fields['DP'])
        assert hm._sample_sets == {'all': [0, 1, 2, 3]}


class TestFieldsUnderAccessibleMask:
    """The above tests never attach an accessible mask, so the view and the
    underlying storage always coincide -- exactly the condition where a
    view-vs-underlying fields indexing bug can't show up. These attach one."""

    @staticmethod
    def _assert_fields_match_positions(raw_pos, raw_fields, result):
        pos = result.positions
        result_pos = pos.get() if isinstance(pos, cp.ndarray) else np.asarray(pos)
        keep = np.searchsorted(raw_pos, result_pos)
        assert np.array_equal(raw_pos[keep], result_pos)
        for tag, arr in raw_fields.items():
            np.testing.assert_array_equal(result.fields[tag], arr[keep])

    def test_restrict_to_segregating_under_accessible_mask(self):
        # variant 1 is masked out; among the rest, variant 0 is monomorphic
        # and variant 2 is segregating.
        geno = np.array([[0, 0, 0], [0, 0, 1]], dtype=np.int8)
        pos = np.array([100, 200, 300])
        fields = {'MQ': np.array([10.0, 20.0, 30.0], dtype=np.float32)}
        gm = GenotypeMatrix(geno, pos, 0, 300, samples=['a', 'b'],
                            fields=fields)
        mask = np.ones(301, dtype=bool)
        mask[200] = False
        gm.set_accessible_mask(AccessibleMask(mask, offset=0))
        assert len(gm.positions) == 2

        out = gm.restrict_to_segregating()
        self._assert_fields_match_positions(pos, fields, out)

    def test_filter_under_accessible_mask(self):
        # variant 1 is masked out; filter() ignores the mask and operates
        # on the full underlying data (slice_fields with no accessible
        # index), so the result covers all three variants.
        geno = np.array([[0, 0, 0], [0, 0, 1]], dtype=np.int8)
        pos = np.array([100, 200, 300])
        fields = {'MQ': np.array([10.0, 20.0, 30.0], dtype=np.float32)}
        gm = GenotypeMatrix(geno, pos, 0, 300, samples=['a', 'b'],
                            fields=fields)
        mask = np.ones(301, dtype=bool)
        mask[200] = False
        gm.set_accessible_mask(AccessibleMask(mask, offset=0))
        assert len(gm.positions) == 2

        out = gm.filter()
        self._assert_fields_match_positions(pos, fields, out)

    def test_from_haplotype_matrix_under_accessible_mask(self):
        from pg_gpu import HaplotypeMatrix
        # Variant 1 (position 200) is masked out on the HaplotypeMatrix
        # side; converting a masked matrix with fields used to crash here
        # (length-mismatched boolean index).
        hap = np.array([[0, 1, 0], [0, 1, 0], [1, 0, 1], [1, 0, 1]],
                       dtype=np.int8)
        pos = np.array([100, 200, 300])
        fields = {'MQ': np.array([1.0, 2.0, 3.0], dtype=np.float32)}
        hm = HaplotypeMatrix(hap, pos, 0, 300, samples=['x', 'y'],
                             fields=fields)
        mask = np.ones(301, dtype=bool)
        mask[200] = False
        hm.set_accessible_mask(AccessibleMask(mask, offset=0))
        assert len(hm.positions) == 2

        gm = GenotypeMatrix.from_haplotype_matrix(hm)
        self._assert_fields_match_positions(pos, fields, gm)

    def test_to_haplotype_matrix_under_accessible_mask(self):
        # Variant 1 (position 200) is masked out.
        geno = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int8)
        pos = np.array([100, 200, 300])
        fields = {'DP': np.array([5, 10, 15], dtype=np.int32)}
        gm = GenotypeMatrix(geno, pos, 0, 300, samples=['x', 'y'],
                            fields=fields)
        mask = np.ones(301, dtype=bool)
        mask[200] = False
        gm.set_accessible_mask(AccessibleMask(mask, offset=0))
        assert len(gm.positions) == 2

        hm = gm.to_haplotype_matrix()
        self._assert_fields_match_positions(pos, fields, hm)

        # to_haplotype_matrix must copy, not alias, gm's field arrays.
        hm.fields['DP'][0] = -1
        assert gm.fields['DP'][0] != -1


class TestLoadPopFile:

    def test_no_sample_names_raises(self):
        gm = _gm([[0, 1], [2, 0]])  # no samples=
        with pytest.raises(ValueError, match="No sample names stored"):
            gm.load_pop_file({"s0": "A"})

    def test_dict_assignment_populates_sample_sets(self):
        gm = _gm([[0, 1], [2, 0]], samples=["s0", "s1"])
        gm.load_pop_file({"s0": "A", "s1": "B"})
        assert gm.sample_sets["A"] == [0]
        assert gm.sample_sets["B"] == [1]

    def test_file_assignment_populates_sample_sets(self, tmp_path):
        gm = _gm([[0, 1], [2, 0]], samples=["s0", "s1"])
        pop_file = tmp_path / "pops.tsv"
        pop_file.write_text("sample\tpop\ns0\tA\ns1\tB\n")
        gm.load_pop_file(str(pop_file))
        assert gm.sample_sets["A"] == [0]
        assert gm.sample_sets["B"] == [1]

    def test_population_with_no_member_is_dropped_with_warning(self):
        gm = _gm([[0, 1], [2, 0]], samples=["s0", "s1"])
        with pytest.warns(UserWarning, match="no member in this matrix"):
            gm.load_pop_file({"s0": "A", "s1": "A"}, pops=["A", "C"])
        assert "C" not in gm.sample_sets
        assert gm.sample_sets["A"] == [0, 1]


class TestAccessibleMaskLifecycle:

    def test_set_full_mask_then_remove(self):
        gm = _gm([[0, 1, 2], [2, 1, 0]])  # positions 1, 101, 201
        mask = AccessibleMask(np.ones(300, dtype=bool), offset=0)
        gm.set_accessible_mask(mask)
        assert gm.accessible_mask is mask
        assert gm.n_total_sites is not None
        # every position accessible -> no per-variant index needed
        assert gm._accessible_idx is None
        gm.remove_accessible_mask()
        assert gm.accessible_mask is None
        assert gm.n_total_sites is None

    def test_partial_mask_records_accessible_index(self):
        gm = _gm([[0, 1, 2], [2, 1, 0]])  # positions 1, 101, 201
        arr = np.ones(300, dtype=bool)
        arr[101] = False  # mask out the second variant's position
        gm.set_accessible_mask(AccessibleMask(arr, offset=0))
        idx = gm._accessible_idx
        assert idx is not None
        # Exactly the two unmasked variants (positions 1 and 201), in order --
        # an off-by-one that kept the wrong variant would still satisfy a bare
        # "1 not in idx".
        np.testing.assert_array_equal(
            idx.get() if hasattr(idx, "get") else idx, [0, 2])


@pytest.fixture
def vcz_with_fields(tmp_path):
    """A small VCZ store with sample names and a per-call GQ field."""
    from pg_gpu.zarr_io import write_vcz
    rng = np.random.default_rng(0)
    n_var, n_ind = 30, 4
    gt = rng.integers(0, 2, size=(n_var, n_ind, 2)).astype(np.int8)
    gq = rng.integers(0, 60, size=(n_var, n_ind)).astype(np.int32)
    path = str(tmp_path / "fields.vcz")
    write_vcz(path, gt, np.arange(1, n_var + 1) * 100,
              samples=[f"s{i}" for i in range(n_ind)], contig_name="1",
              fields={"GQ": gq})
    return path


@pytest.fixture
def contig1_bed(tmp_path):
    """A BED file marking bases 1-500 of contig ``1`` accessible."""
    bed = tmp_path / "acc.bed"
    bed.write_text("1\t0\t500\n")
    return str(bed)


class TestFromZarrEager:
    """The from_zarr argument guards and the eager build path: fields,
    population assignment, and the tolerated store-reopen failure."""

    def test_invalid_streaming_raises(self, vcz_with_fields):
        with pytest.raises(ValueError, match="streaming must be"):
            GenotypeMatrix.from_zarr(vcz_with_fields, streaming="bogus")

    def test_invalid_backend_raises(self, vcz_with_fields):
        with pytest.raises(ValueError, match="backend must be"):
            GenotypeMatrix.from_zarr(vcz_with_fields, backend="bogus")

    def test_streaming_always_rejects_fields(self, vcz_with_fields):
        with pytest.raises(NotImplementedError, match="not supported on the streaming"):
            GenotypeMatrix.from_zarr(vcz_with_fields, streaming="always",
                                     fields=["GQ"])

    def test_auto_streaming_rejects_fields(self, vcz_with_fields, monkeypatch):
        # Force the size probe to choose streaming so the fields= guard on
        # the auto path is reached without a matrix too large for the GPU.
        monkeypatch.setattr("pg_gpu.haplotype_matrix._decide_streaming_mode",
                            lambda *a, **k: ("streaming", None))
        with pytest.raises(NotImplementedError, match="would not fit"):
            GenotypeMatrix.from_zarr(vcz_with_fields, streaming="auto",
                                     fields=["GQ"])

    def test_eager_reads_requested_fields(self, vcz_with_fields):
        gm = GenotypeMatrix.from_zarr(vcz_with_fields, streaming="never",
                                      fields=["GQ"])
        assert "GQ" in gm.fields
        assert gm.fields["GQ"].shape[0] == 30

    def test_pop_assignment_dict_loads_populations(self, vcz_with_fields):
        gm = GenotypeMatrix.from_zarr(
            vcz_with_fields, streaming="never",
            pop_assignment={"s0": "A", "s1": "A", "s2": "B", "s3": "B"})
        assert set(gm.sample_sets) == {"A", "B"}
        assert gm.sample_sets["A"] == [0, 1]

    def test_eager_attaches_accessible_bed(self, vcz_with_fields, contig1_bed):
        gm = GenotypeMatrix.from_zarr(vcz_with_fields, streaming="never",
                                      accessible_bed=contig1_bed)
        assert gm.accessible_mask is not None

    def test_store_reopen_failure_is_tolerated(self, vcz_with_fields, monkeypatch):
        # The genotypes are already read; a failure re-opening the group for
        # the population lookup must not sink the load. Fail only the reopen
        # made inside _build_eager, so the size probe's own open still works.
        import sys
        import zarr
        real_open_group = zarr.open_group

        def _fail_reopen(*args, **kwargs):
            if sys._getframe(1).f_code.co_name == "_build_eager":
                raise RuntimeError("simulated open failure")
            return real_open_group(*args, **kwargs)

        monkeypatch.setattr("zarr.open_group", _fail_reopen)
        gm = GenotypeMatrix.from_zarr(vcz_with_fields, streaming="never")
        assert isinstance(gm, GenotypeMatrix)
        assert gm.num_variants == 30


class TestFromVcf:

    def test_accessible_bed_attaches_mask(self, sample_vcf, contig1_bed):
        # The BED is resolved on the VCF's own contig name, and the callable
        # span is the BED interval clipped to start at the first variant.
        with pytest.warns(BiallelicOnlyWarning):
            gm = GenotypeMatrix.from_vcf(sample_vcf, accessible_bed=contig1_bed)
        assert gm.accessible_mask is not None
        assert gm.n_total_sites == 500 - gm.chrom_start + 1

    @pytest.fixture
    def indexed_vcf(self, tmp_path):
        """A bgzipped, tabix-indexed VCF with the loaded positions as truth."""
        import msprime
        from .conftest import bgzip_index
        ts = msprime.sim_ancestry(samples=10, sequence_length=20_000,
                                  recombination_rate=1e-4, random_seed=7, ploidy=2)
        ts = msprime.sim_mutations(ts, rate=1e-3, random_seed=7)
        vcf = str(tmp_path / "r.vcf")
        with open(vcf, "w") as f:
            ts.write_vcf(f, contig_id="1")
        path = bgzip_index(vcf)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pos = cp.asnumpy(GenotypeMatrix.from_vcf(path).positions)
        return path, pos

    @pytest.mark.filterwarnings("ignore::pg_gpu.BiallelicOnlyWarning")
    def test_region_sets_bounds_and_selects_variants(self, indexed_vcf):
        path, pos = indexed_vcf
        first, mid = int(pos[0]), int(pos[len(pos) // 2])
        gm = GenotypeMatrix.from_vcf(path, region=f"1:{first}-{mid}")
        got = cp.asnumpy(gm.positions)
        assert int(got[-1]) == mid
        assert len(got) == int(np.sum(pos <= mid))
        assert (gm.chrom_start, gm.chrom_end) == (first, mid)

    @pytest.mark.filterwarnings("ignore::pg_gpu.BiallelicOnlyWarning")
    def test_samples_subsets_loaded_samples(self, indexed_vcf):
        path, _ = indexed_vcf
        full = GenotypeMatrix.from_vcf(path)
        subset = GenotypeMatrix.from_vcf(path, samples=full.samples[:3])
        assert subset.samples == full.samples[:3]
        assert subset.num_individuals == 3

    def test_empty_region_raises(self, indexed_vcf):
        path, pos = indexed_vcf
        past_the_end = int(pos[-1]) + 10_000
        with pytest.raises(ValueError, match="No variants found"):
            GenotypeMatrix.from_vcf(path, region=f"1:{past_the_end}-{past_the_end + 10}")


class TestToZarr:

    def test_allel_format_rejects_fields(self, tmp_path):
        gm = _gm([[0, 1, 2], [2, 1, 0]])
        gm.fields = {"GQ": np.zeros((3, 2), dtype=np.int32)}
        with pytest.raises(NotImplementedError, match="only supported for format='vcz'"):
            gm.to_zarr(str(tmp_path / "out.zarr"), format="scikit-allel")

    def test_unknown_format_raises(self, tmp_path):
        gm = _gm([[0, 1, 2], [2, 1, 0]])
        with pytest.raises(ValueError, match="Unknown format"):
            gm.to_zarr(str(tmp_path / "out.zarr"), format="bogus")


class TestGenotypeCodeDtype:
    """A GenotypeMatrix stores its genotypes as int8 whatever it is given."""

    POS = np.array([10, 20, 30], dtype=np.int64)
    GENO = np.array([[0, 1, -1], [2, 0, 1], [1, 2, 0]])

    @pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64])
    @pytest.mark.parametrize("xp", [np, cp])
    def test_wider_integers_are_cast_with_values_kept(self, dtype, xp):
        gm = GenotypeMatrix(xp.asarray(self.GENO.astype(dtype)), xp.asarray(self.POS))
        assert gm.genotypes.dtype == np.int8
        np.testing.assert_array_equal(cp.asnumpy(gm.genotypes), self.GENO)

    @pytest.mark.parametrize("xp", [np, cp])
    def test_int8_input_is_kept_without_a_copy(self, xp):
        geno = xp.asarray(self.GENO.astype(np.int8))
        assert GenotypeMatrix(geno, xp.asarray(self.POS)).genotypes is geno

    def test_setter_casts(self):
        gm = GenotypeMatrix(self.GENO.astype(np.int8), self.POS)
        gm.genotypes = self.GENO.astype(np.int64)
        assert gm.genotypes.dtype == np.int8
        np.testing.assert_array_equal(gm.genotypes, self.GENO)

    def test_value_outside_int8_raises(self):
        geno = self.GENO.astype(np.int16)
        geno[0, 0] = 300
        with pytest.raises(ValueError, match="int8 range"):
            GenotypeMatrix(geno, self.POS)

    def test_float_array_raises(self):
        with pytest.raises(TypeError, match="integer array"):
            GenotypeMatrix(self.GENO.astype(np.float64), self.POS)
