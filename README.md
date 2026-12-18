# pg_gpu

GPU-accelerated population genetics statistics using CuPy.

[![Documentation Status](https://readthedocs.org/projects/pg-gpu/badge/?version=latest)](https://pg-gpu.readthedocs.io/en/latest/?badge=latest)
[![bioRxiv](https://img.shields.io/endpoint?url=https%3A%2F%2Fandrewkern.github.io%2Fbiorxiv-badge%2Fbadges%2F10.64898__2026.05.29.728868.json)](https://doi.org/10.64898/2026.05.29.728868)

## Installation

pg_gpu requires a Linux x86_64 machine with an NVIDIA GPU and a CUDA 12 driver.
Nothing else is needed -- the full GPU runtime, including the CUDA toolkit
headers cupy uses to JIT-compile its kernels, is pulled from PyPI via the
`cupy-cuda12x[ctk]` dependency.

### With pixi (recommended)

The pinned, reproducible environment is managed with [pixi](https://pixi.sh)
and is the recommended way to install pg_gpu:

```bash
pixi install
pixi shell
```

### Into an existing conda / venv environment

To use pg_gpu from your own workflow (Snakemake, Jupyter, an existing conda
env), install it from PyPI with pip:

```bash
python -m pip install pg_gpu
```

This pulls the full runtime stack (cupy-cuda12x with toolkit headers, bio2zarr,
kvikio, nvcomp) as declared in `pyproject.toml`. For development against a local
checkout, use an editable install:

```bash
python -m pip install -e ".[dev]"
```

## Quick Start

```python
from pg_gpu import HaplotypeMatrix, diversity, divergence, selection, sfs

# Load from VCF. Region strings are samtools-style; both ends are inclusive.
# ihs and nsl need phased, polarized data: phased=True marks the phase, and
# ancestral="AA" polarizes from the VCF's AA tag (drop it if there is none).
hm = HaplotypeMatrix.from_vcf("data.vcf.gz", region="chr1:1-1000000",
                              phased=True, ancestral="AA")
hm.load_pop_file("populations.txt")

# Diversity
diversity.pi(hm, population="pop1")
diversity.tajimas_d(hm, population="pop1")

# Divergence
divergence.fst_hudson(hm, "pop1", "pop2")
divergence.dxy(hm, "pop1", "pop2")

# Selection scans
selection.ihs(hm)
selection.nsl(hm)

# Windowed statistics (fused CUDA kernels)
from pg_gpu import windowed_analysis
results = windowed_analysis(hm, statistics=["pi", "theta_w", "tajimas_d"],
                            window_size=50000)
```

## Documentation

Full documentation at [https://pg-gpu.readthedocs.io/](https://pg-gpu.readthedocs.io/).

Interactive walkthrough: [examples/pg_gpu_tour.ipynb](examples/pg_gpu_tour.ipynb).

## Statistics

| Category | Functions |
|----------|-----------|
| Diversity | `pi`, `theta_w`, `theta_h`, `theta_l`, `tajimas_d`, `fay_wus_h`, `normalized_fay_wus_h`, `zeng_e`, `zeng_dh`, `segregating_sites`, `singleton_count`, `haplotype_diversity`, `haplotype_count`, `heterozygosity_expected`, `heterozygosity_observed`, `inbreeding_coefficient`, `max_daf`, `daf_histogram`, `diplotype_frequency_spectrum`, `diversity_stats` |
| Divergence | `fst_hudson`, `fst_weir_cockerham`, `fst_nei`, `fst_tskit`, `dxy`, `da`, `pbs`, `pairwise_fst` |
| Distance-based two-pop | `snn`, `dxy_min`, `gmin`, `dd`, `dd_rank`, `zx` |
| Distance moments | `pairwise_diffs`, `dist_var`, `dist_skew`, `dist_kurt`, `dist_moments` |
| Selection scans | `ihs`, `nsl`, `xpehh`, `xpnsl`, `garud_h`, `moving_garud_h`, `ehh_decay` |
| LD | `r`, `r_squared`, `dd` (LD), `dz`, `pi2`, `zns`, `omega`, `mu_ld` |
| SFS | `sfs`, `sfs_folded`, `sfs_scaled`, `sfs_folded_scaled`, `joint_sfs`, `joint_sfs_folded`, `joint_sfs_scaled`, `joint_sfs_folded_scaled`, `project_joint_sfs`, `fold_sfs`, `fold_joint_sfs` |
| Admixture / F-stats | `patterson_f2`, `patterson_f3`, `patterson_f4`, `patterson_d`, `moving_patterson_f3`, `moving_patterson_d`, `average_patterson_f3`, `average_patterson_d` |
| Resampling | `block_jackknife`, `block_bootstrap` |
| Decomposition | `pca`, `randomized_pca`, `pca_dosage`, `randomized_pca_dosage`, `pairwise_distance`, `pcoa`, `local_pca`, `local_pca_jackknife`, `lostruct`, `pc_dist`, `corners` |
| Relatedness | `grm`, `ibs`, `genetic_relatedness` |
| Windowed pipeline | `windowed_analysis` — fused GPU windowing for any of the above |
| Biobank-scale streaming | `HaplotypeMatrix.from_zarr(streaming='always')` walks VCZ stores chunk by chunk; every per-window / SFS / LD / pairwise relatedness statistic dispatches transparently. See [tutorials/biobank_streaming](https://pg-gpu.readthedocs.io/en/latest/tutorials/biobank_streaming.html). |

## Development

```bash
pixi run pytest tests/
pixi run -e lint ruff check pg_gpu/
pixi run check-map      # pipeline-map drift test; needs no GPU
```

Before you change a statistic, a loader or a rule, read
[docs/dev/README.md](docs/dev/README.md). The pipeline map there lists the
parallel code paths that must change together, and CI fails when the map and
the code disagree.
