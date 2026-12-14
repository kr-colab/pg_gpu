"""Haploid / hemizygous detection at load time.

pg_gpu's loaders are diploid-only. These tests pin the behaviour added to make
non-diploid input fail loudly instead of silently producing doubled haplotype
counts and biased statistics: genuine haploid calls raise, and samples that
look hemizygous (homozygous at every variant they carry) warn.
"""
import os
import tempfile
import warnings

import numpy as np
import pytest

from pg_gpu import GenotypeMatrix, HaplotypeMatrix, HaploidDataWarning
from pg_gpu._warnings import check_diploid_encoding
from .conftest import bgzip_index


def _i8(rows):
    return np.array(rows, dtype=np.int8)


# --- direct unit tests of the detector -------------------------------------

def test_normal_diploid_passes_cleanly():
    # Every sample is heterozygous at site 0, so nothing looks haploid.
    gt = _i8([[[0, 1], [1, 0]],
              [[1, 1], [0, 0]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        check_diploid_encoding(gt, sample_names=["a", "b"], source="test")


def test_true_haploid_padding_raises():
    # scikit-allel pads GT=1 to [1, -1]: first allele called, second missing.
    gt = _i8([[[0, -1], [1, -1]]])
    with pytest.raises(ValueError, match="haploid genotype calls"):
        check_diploid_encoding(gt, sample_names=["m1", "m2"], source="test")


def test_haploid_error_names_samples():
    gt = _i8([[[0, 1], [1, -1]]])  # only the second sample is haploid
    with pytest.raises(ValueError, match="m2"):
        check_diploid_encoding(gt, sample_names=["f1", "m2"], source="test")


def test_mixed_haploid_and_diploid_raises():
    # One sample haploid-padded, one a normal diploid het: still an error,
    # since the haploid sample cannot be loaded correctly.
    gt = _i8([[[0, -1], [0, 1]]])
    with pytest.raises(ValueError, match="haploid"):
        check_diploid_encoding(gt, source="test")


def test_pseudo_diploid_homozygous_warns():
    # Polymorphic but no heterozygote anywhere -- looks hemizygous.
    gt = _i8([[[1, 1], [0, 0]],
              [[0, 0], [1, 1]]])
    with pytest.warns(HaploidDataWarning, match="no heterozygous"):
        check_diploid_encoding(gt, sample_names=["x", "y"], source="test")


def test_one_heterozygote_suppresses_warning():
    # A single real heterozygote anywhere rules out the haploid encoding, so
    # ordinary diploid data with some incidentally homozygous samples is quiet.
    gt = _i8([[[1, 1], [0, 1]],   # sample 1 is heterozygous here
              [[0, 0], [1, 0]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_diploid_encoding(gt, sample_names=["hom", "het"], source="test")


def test_monomorphic_reference_does_not_warn():
    # No alternate allele present -> nothing to diagnose, no warning.
    gt = _i8([[[0, 0], [0, 0]],
              [[0, 0], [0, 0]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_diploid_encoding(gt, source="test")


def test_partial_missing_diploid_not_treated_as_haploid():
    # A diploid sample with a half-missing call (GT=1/.) yields [1, -1], the
    # same shape as haploid padding -- but its other sites are fully called,
    # so it must not be misread as haploid.
    gt = _i8([[[1, -1], [0, 1]],   # sample 0 half-missing here
              [[0, 1], [1, 0]]])   # ... but fully called (and het) here
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_diploid_encoding(gt, source="test")


def test_fully_missing_diploid_not_treated_as_haploid():
    # [-1, -1] is a missing diploid, not a padded haploid.
    gt = _i8([[[-1, -1], [0, 1]],
              [[0, 1], [1, 0]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_diploid_encoding(gt, source="test")


def test_partial_pad_with_genuine_diploid_calls_raises():
    # Sample 0 is genuinely diploid at site 0 (both alleles called) but
    # padded with bio2zarr's -2 at site 1 -- e.g. a male's diploid PAR call
    # alongside a padded hemizygous X call. called1.any(axis=0) is True for
    # this sample (site 0's second allele is called), so the haploid-pattern
    # check below never flags it; only the direct -2 check does.
    gt = _i8([[[0, 1], [0, 0]],
             [[0, -2], [1, 1]]])
    with pytest.raises(ValueError, match="mixed-ploidy pad value"):
        check_diploid_encoding(gt, sample_names=["a", "b"], source="test")


@pytest.mark.parametrize("ploidy", [1, 3, 4])
def test_non_diploid_ploidy_raises(ploidy):
    gt = np.zeros((4, 3, ploidy), dtype=np.int8)
    with pytest.raises(ValueError, match=f"ploidy {ploidy}"):
        check_diploid_encoding(gt, source="test")


# --- integration through the VCF loaders -----------------------------------

_HEADER = (
    "##fileformat=VCFv4.2\n"
    "##contig=<ID=chrX>\n"
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tm1\tm2\tm3\n"
)


def _write_vcf(rows):
    text = _HEADER + "\n".join(rows) + "\n"
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False)
    f.write(text)
    f.close()
    return f.name


@pytest.fixture
def haploid_vcf():
    path = _write_vcf([
        "chrX\t100\t.\tA\tT\t.\tPASS\t.\tGT\t0\t1\t1",
        "chrX\t200\t.\tC\tG\t.\tPASS\t.\tGT\t1\t1\t0",
    ])
    yield path
    os.unlink(path)


@pytest.fixture
def pseudo_diploid_vcf():
    path = _write_vcf([
        "chrX\t100\t.\tA\tT\t.\tPASS\t.\tGT\t0/0\t1/1\t1/1",
        "chrX\t200\t.\tC\tG\t.\tPASS\t.\tGT\t1/1\t1/1\t0/0",
    ])
    yield path
    os.unlink(path)


def test_haplotype_from_vcf_rejects_haploid(haploid_vcf):
    with pytest.raises(ValueError, match="haploid genotype calls"):
        HaplotypeMatrix.from_vcf(haploid_vcf)


def test_genotype_from_vcf_rejects_haploid(haploid_vcf):
    with pytest.raises(ValueError, match="haploid genotype calls"):
        GenotypeMatrix.from_vcf(haploid_vcf)


def test_haplotype_from_vcf_warns_pseudo_diploid(pseudo_diploid_vcf):
    with pytest.warns(HaploidDataWarning):
        HaplotypeMatrix.from_vcf(pseudo_diploid_vcf)


def test_genotype_from_vcf_warns_pseudo_diploid(pseudo_diploid_vcf):
    with pytest.warns(HaploidDataWarning):
        GenotypeMatrix.from_vcf(pseudo_diploid_vcf)


def test_normal_vcf_loads_without_warning(simple_vcf_file):
    with warnings.catch_warnings():
        warnings.simplefilter("error", HaploidDataWarning)
        hm = HaplotypeMatrix.from_vcf(simple_vcf_file)
    assert hm.num_haplotypes == 4  # 2 diploid samples -> 4 haplotypes


# --- integration through the zarr loaders (dump to VCZ and reload) ----------
#
# from_vcf goes through scikit-allel; from_zarr reads a VCZ store via a separate
# path, so the detector is wired in independently and needs its own coverage.


def _to_vcz(hap, tmp_path, name="store.vcz"):
    """Write a (n_hap, n_var) haplotype matrix to a VCZ store and return its
    path. The matrix is paired into diploids as (hap[2i], hap[2i + 1]), so
    equal adjacent rows yield homozygous individuals."""
    path = str(tmp_path / name)
    hm = HaplotypeMatrix(np.asarray(hap, dtype=np.int8),
                         np.arange(1, hap.shape[1] + 1) * 100, 100,
                         hap.shape[1] * 100,
                         samples=[f"s{i}" for i in range(hap.shape[0] // 2)])
    hm.to_zarr(path, format="vcz", contig_name="chr1")
    return path


@pytest.fixture
def pseudo_diploid_vcz(tmp_path):
    # Each row repeated adjacently -> every individual is homozygous; the
    # alternate allele is present, so it is polymorphic but never het.
    block = _i8([[1, 0], [0, 1], [1, 1]])  # 3 samples, 2 variants
    return _to_vcz(np.repeat(block, 2, axis=0), tmp_path)


def test_haplotype_from_zarr_warns_pseudo_diploid(pseudo_diploid_vcz):
    with pytest.warns(HaploidDataWarning, match="no heterozygous"):
        HaplotypeMatrix.from_zarr(pseudo_diploid_vcz)


def test_genotype_from_zarr_warns_pseudo_diploid(pseudo_diploid_vcz):
    with pytest.warns(HaploidDataWarning, match="no heterozygous"):
        GenotypeMatrix.from_zarr(pseudo_diploid_vcz)


def test_normal_diploid_zarr_loads_without_warning(tmp_path):
    # Individual 0 = (row0, row2) is heterozygous at variant 0, so the data is
    # genuinely diploid and must reload quietly.
    hap = _i8([[1, 0], [0, 1], [0, 0], [1, 1]])  # 2 individuals, 2 variants
    path = _to_vcz(hap, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", HaploidDataWarning)
        hm = HaplotypeMatrix.from_zarr(path)
    assert hm.num_haplotypes == 4


# --- streaming: the source reads the store one chunk at a time, so it -----
# checks each chunk as it arrives rather than the whole store up front.
# bio2zarr pads a haploid call to a ploidy-2 axis with -2, distinct from
# -1 (a true missing call).


@pytest.fixture
def mixed_ploidy_vcz(tmp_path):
    # a is haploid, b and c diploid -- bio2zarr pads a's second allele with
    # -2 at every site.
    vcf_path = str(tmp_path / "mixed.vcf")
    with open(vcf_path, "w") as f:
        f.write(
            "##fileformat=VCFv4.2\n"
            "##contig=<ID=1>\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\n"
            "1\t100\t.\tA\tT\t.\t.\t.\tGT\t0\t1|0\t1|1\n"
            "1\t200\t.\tA\tT\t.\t.\t.\tGT\t1\t0|0\t.|.\n"
            "1\t300\t.\tA\tT\t.\t.\t.\tGT\t0\t0|1\t1|0\n"
        )
    vcf_gz = bgzip_index(vcf_path)
    zarr_path = str(tmp_path / "mixed.vcz")
    # zarr_format=3 so the fixture also covers the kvikio fetcher, not just host.
    HaplotypeMatrix.vcf_to_zarr(vcf_gz, zarr_path, worker_processes=1,
                               show_progress=False, zarr_format=3)
    return zarr_path


def test_eager_haplotype_from_zarr_rejects_mixed_ploidy(mixed_ploidy_vcz):
    with pytest.raises(ValueError, match=r"mixed-ploidy pad value.*\ba\b"):
        HaplotypeMatrix.from_zarr(mixed_ploidy_vcz)


@pytest.mark.parametrize("backend", ["host", "kvikio"])
def test_streaming_haplotype_from_zarr_rejects_mixed_ploidy(mixed_ploidy_vcz, backend):
    stream = HaplotypeMatrix.from_zarr(mixed_ploidy_vcz, streaming="always",
                                       backend=backend)
    with pytest.raises(ValueError, match=r"mixed-ploidy pad value.*\ba\b"):
        stream.materialize()


@pytest.mark.parametrize("backend", ["host", "kvikio"])
def test_streaming_genotype_from_zarr_rejects_mixed_ploidy(mixed_ploidy_vcz, backend):
    stream = GenotypeMatrix.from_zarr(mixed_ploidy_vcz, streaming="always",
                                      backend=backend)
    with pytest.raises(ValueError, match=r"mixed-ploidy pad value.*\ba\b"):
        stream.materialize()


@pytest.mark.parametrize("backend", ["host", "kvikio"])
def test_streaming_sample_subset_rejects_mixed_ploidy(mixed_ploidy_vcz, backend):
    # sample_subset exercises slice_subsample/slice_subsample_gpu, a
    # different read path than the full materialize above.
    stream = HaplotypeMatrix.from_zarr(mixed_ploidy_vcz, streaming="always",
                                       backend=backend)
    with pytest.raises(ValueError, match=r"mixed-ploidy pad value.*\ba\b"):
        stream.materialize(sample_subset=[0, 1])  # a's two haplotype rows


@pytest.mark.parametrize("backend", ["host", "kvikio"])
def test_streaming_sample_subset_without_haploid_sample_loads(mixed_ploidy_vcz, backend):
    # b and c are both genuinely diploid; excluding a's rows must load clean.
    stream = HaplotypeMatrix.from_zarr(mixed_ploidy_vcz, streaming="always",
                                       backend=backend)
    hm = stream.materialize(sample_subset=[2, 3, 4, 5])
    assert hm.num_haplotypes == 4


def test_streaming_uniform_ploidy_zarr_has_no_pad(tmp_path):
    hap = _i8([[1, 0], [0, 1], [0, 0], [1, 1]])  # 2 individuals, 2 variants
    path = _to_vcz(hap, tmp_path)
    stream = HaplotypeMatrix.from_zarr(path, streaming="always")
    hm = stream.materialize()
    assert hm.num_haplotypes == 4


def test_raise_if_ploidy_pad_handles_empty_block(tmp_path):
    # A block with variants but no samples must not crash min() on an
    # empty array.
    from pg_gpu.zarr_source import ZarrGenotypeSource
    hap = _i8([[1, 0], [0, 1], [0, 0], [1, 1]])
    path = _to_vcz(hap, tmp_path)
    src = ZarrGenotypeSource(path)
    src._raise_if_ploidy_pad(np.empty((3, 0, 2), dtype=np.int8))
