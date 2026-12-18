API Reference
=============

HaplotypeMatrix
---------------

.. autoclass:: pg_gpu.HaplotypeMatrix
   :members:
   :undoc-members:
   :show-inheritance:

GenotypeMatrix
--------------

.. autoclass:: pg_gpu.GenotypeMatrix
   :members:
   :undoc-members:
   :show-inheritance:

Region strings
--------------

Every loader that takes ``region=`` parses it with this function: a whole
contig (``'3L'``), an open end (``'3L:1000000'``), or both ends inclusive
(``'3L:1-2000000'``).

.. autofunction:: pg_gpu.zarr_io.parse_region

Biobank-Scale Streaming
-----------------------

A *VCZ store* is bio2zarr's Zarr-on-disk encoding of a VCF: the
genotype matrix is split into compressed chunks, each chunk a small
array of samples by variants. For VCZ stores that do not fit
entirely in GPU memory, ``HaplotypeMatrix.from_zarr`` /
``GenotypeMatrix.from_zarr`` can return a streaming view
(``streaming='always'``, or ``streaming='auto'`` with a too-large
projected footprint). The streaming object iterates the chromosome
chunk by chunk through every kernel that accepts a fully loaded
matrix; see :doc:`tutorials/biobank_streaming` for the end-to-end
pattern and the VCF-to-VCZ conversion step. ``HaplotypeMatrix.from_zarr``
reads diploid and haploid stores (a ploidy axis of 2 or 1);
``GenotypeMatrix.from_zarr`` needs diploid genotypes. Polyploid stores
are rejected. A store that holds both haploid and diploid samples (for
example males on the X, which bio2zarr pads with ``-2``) raises
``ValueError``. On the streaming path each chunk is checked as it is
read, so this error can come partway through a scan.

.. autoclass:: pg_gpu.streaming_matrix.StreamingHaplotypeMatrix
   :members: iter_gpu_chunks, materialize, num_haplotypes, num_variants,
             chrom, chrom_start, chrom_end, sample_sets,
             phased, set_phased, set_unphased, ploidy,
             polarized, set_polarized, set_unpolarized,
             compute_ld_statistics_gpu_single_pop,
             compute_ld_statistics_gpu_two_pops
   :show-inheritance:

.. autoclass:: pg_gpu.streaming_matrix.StreamingGenotypeMatrix
   :members: iter_gpu_chunks, materialize, num_individuals, num_variants,
             chrom, chrom_start, chrom_end, sample_sets
   :show-inheritance:

.. autoclass:: pg_gpu.zarr_source.ZarrGenotypeSource
   :members: slice_region, slice_region_gpu, slice_subsample,
             slice_subsample_gpu, iter_chunks
   :show-inheritance:

.. autoclass:: pg_gpu.streaming_matrix.KvikioChunkFetcher
   :members: iter_chunks, close
   :show-inheritance:

.. autoclass:: pg_gpu.streaming_matrix.HostChunkFetcher
   :members: iter_chunks
   :show-inheritance:

.. autofunction:: pg_gpu.zarr_io.allel_zarr_to_vcz

Warnings
--------

pg_gpu warns you when it silently changes or skips some of your data.
Each kind of warning has its own class, so you can turn off just the one
you have already understood and leave the rest on::

   import warnings
   from pg_gpu import BiallelicOnlyWarning
   warnings.filterwarnings("ignore", category=BiallelicOnlyWarning)

.. autoclass:: pg_gpu.BiallelicOnlyWarning
   :show-inheritance:

.. autoclass:: pg_gpu.FewCompleteHaplotypesWarning
   :show-inheritance:

.. autoclass:: pg_gpu.UnphasedDataWarning
   :show-inheritance:

   See :doc:`phasing` for which functions emit it and their unphased
   alternatives.

.. autoclass:: pg_gpu.UnknownAncestralWarning
   :show-inheritance:

.. autoclass:: pg_gpu.UnpolarizedDataWarning
   :show-inheritance:

   See :doc:`polarization` for which functions emit it.

.. autoclass:: pg_gpu.MultiallelicCapWarning
   :show-inheritance:

.. autoclass:: pg_gpu.MemoryLimitedWarning
   :show-inheritance:

.. autoclass:: pg_gpu.HaploidDataWarning
   :show-inheritance:

.. autoclass:: pg_gpu.BadlyChunkedWarning
   :show-inheritance:

.. autoclass:: pg_gpu.KvikioUnavailableWarning
   :show-inheritance:

.. autoclass:: pg_gpu.UnpairedRowsWarning
   :show-inheritance:

.. autoclass:: pg_gpu.ContigNameWarning
   :show-inheritance:

LD Statistics
-------------

Core Functions
~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.ld_statistics.dd

.. autofunction:: pg_gpu.ld_statistics.dz

.. autofunction:: pg_gpu.ld_statistics.pi2

.. autofunction:: pg_gpu.ld_statistics.r

.. autofunction:: pg_gpu.ld_statistics.r_squared

.. autofunction:: pg_gpu.ld_statistics.d_prime

.. autofunction:: pg_gpu.ld_statistics.rogers_huff_r

.. autofunction:: pg_gpu.ld_statistics.rogers_huff_r_squared

.. autofunction:: pg_gpu.ld_statistics.r2_matrix_diploid

Convenience Functions
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.ld_statistics.dd_within

.. autofunction:: pg_gpu.ld_statistics.dd_between

.. autofunction:: pg_gpu.ld_statistics.compute_ld_statistics

.. autofunction:: pg_gpu.ld_statistics.zns

.. autofunction:: pg_gpu.ld_statistics.omega

.. autofunction:: pg_gpu.ld_statistics.mu_ld

Aliases
~~~~~~~

``zns_diploid`` and ``omega_diploid`` are the same functions as ``zns``
and ``omega``.

.. autofunction:: pg_gpu.ld_statistics.zns_diploid

.. autofunction:: pg_gpu.ld_statistics.omega_diploid

Population Specifications
~~~~~~~~~~~~~~~~~~~~~~~~~

* Single population: ``populations=None`` or omit
* Two populations: ``populations=(0, 1)`` for DD
* Three indices: ``populations=(0, 0, 1)`` for Dz
* Four indices: ``populations=(0, 0, 1, 1)`` for pi2

Diversity Statistics
--------------------

Core Functions
~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.diversity.pi
.. autofunction:: pg_gpu.diversity.theta_w
.. autofunction:: pg_gpu.diversity.tajimas_d
.. autofunction:: pg_gpu.diversity.haplotype_diversity
.. autofunction:: pg_gpu.diversity.segregating_sites
.. autofunction:: pg_gpu.diversity.singleton_count
.. autofunction:: pg_gpu.diversity.fay_wus_h
.. autofunction:: pg_gpu.diversity.heterozygosity_expected
.. autofunction:: pg_gpu.diversity.heterozygosity_observed
.. autofunction:: pg_gpu.diversity.inbreeding_coefficient

Convenience Functions
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.diversity.theta_l
.. autofunction:: pg_gpu.diversity.normalized_fay_wus_h
.. autofunction:: pg_gpu.diversity.zeng_e
.. autofunction:: pg_gpu.diversity.zeng_dh
.. autofunction:: pg_gpu.diversity.diversity_stats
.. autofunction:: pg_gpu.diversity.neutrality_tests
.. autofunction:: pg_gpu.diversity.theta_h
.. autofunction:: pg_gpu.diversity.max_daf
.. autofunction:: pg_gpu.diversity.haplotype_count
.. autofunction:: pg_gpu.diversity.daf_histogram
.. autofunction:: pg_gpu.diversity.diplotype_frequency_spectrum
.. autofunction:: pg_gpu.diversity.mu_var
.. autofunction:: pg_gpu.diversity.mu_sfs

Divergence Statistics
---------------------

Core Functions
~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.divergence.fst
.. autofunction:: pg_gpu.divergence.fst_hudson
.. autofunction:: pg_gpu.divergence.fst_tskit
.. autofunction:: pg_gpu.divergence.fst_weir_cockerham
.. autofunction:: pg_gpu.divergence.fst_nei
.. autofunction:: pg_gpu.divergence.dxy
.. autofunction:: pg_gpu.divergence.da

Convenience Functions
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.divergence.divergence_stats
.. autofunction:: pg_gpu.divergence.pairwise_fst
.. autofunction:: pg_gpu.divergence.pbs

Component-Level Access
~~~~~~~~~~~~~~~~~~~~~~

Raw per-site difference and comparison counts, for callers doing their
own aggregation. See :doc:`missing_data` for worked usage.

.. autofunction:: pg_gpu.divergence.dxy_components
.. autofunction:: pg_gpu.diversity.pi_components

Distance-Based Two-Population Statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.divergence.snn
.. autofunction:: pg_gpu.divergence.dxy_min
.. autofunction:: pg_gpu.divergence.gmin
.. autofunction:: pg_gpu.divergence.dd
.. autofunction:: pg_gpu.divergence.dd_rank
.. autofunction:: pg_gpu.divergence.zx
.. autofunction:: pg_gpu.divergence.pairwise_distance_matrix
.. autofunction:: pg_gpu.divergence.distance_based_stats

Selection Scan Statistics
-------------------------

Haplotype-Based Selection Scans
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.selection.ihs
.. autofunction:: pg_gpu.selection.xpehh
.. autofunction:: pg_gpu.selection.nsl
.. autofunction:: pg_gpu.selection.xpnsl

EHH and Haplotype Homozygosity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.selection.ehh_decay
.. autofunction:: pg_gpu.selection.garud_h
.. autofunction:: pg_gpu.selection.moving_garud_h

Standardization
~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.selection.standardize
.. autofunction:: pg_gpu.selection.standardize_by_allele_count

Site Frequency Spectrum
-----------------------

Single Population
~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.sfs.sfs
.. autofunction:: pg_gpu.sfs.sfs_folded
.. autofunction:: pg_gpu.sfs.sfs_scaled
.. autofunction:: pg_gpu.sfs.sfs_folded_scaled
.. autofunction:: pg_gpu.diversity.project_sfs

Joint (Two-Population)
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.sfs.joint_sfs
.. autofunction:: pg_gpu.sfs.joint_sfs_folded
.. autofunction:: pg_gpu.sfs.joint_sfs_scaled
.. autofunction:: pg_gpu.sfs.joint_sfs_folded_scaled
.. autofunction:: pg_gpu.sfs.project_joint_sfs

Scaling and Folding Utilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.sfs.scale_sfs
.. autofunction:: pg_gpu.sfs.scale_sfs_folded
.. autofunction:: pg_gpu.sfs.scale_joint_sfs
.. autofunction:: pg_gpu.sfs.scale_joint_sfs_folded
.. autofunction:: pg_gpu.sfs.fold_sfs
.. autofunction:: pg_gpu.sfs.fold_joint_sfs

Resampling (Block Jackknife and Bootstrap)
------------------------------------------

General-purpose block-resampling estimators for calibrated standard error / CI on any
scalar genome-wide statistic. Both accept pre-binned per-block values
(single 1D array or tuple of arrays for ratio-of-sums statistics) and a
callable ``statistic``. See ``examples/sweep_tajimas_d_bootstrap.py`` for
an end-to-end CI on Tajima's D under a completed sweep.

.. autofunction:: pg_gpu.resampling.block_jackknife

.. autofunction:: pg_gpu.resampling.block_bootstrap

Admixture and F-Statistics
--------------------------

Per-Variant Statistics
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.admixture.patterson_f2
.. autofunction:: pg_gpu.admixture.patterson_f3
.. autofunction:: pg_gpu.admixture.patterson_f4
.. autofunction:: pg_gpu.admixture.patterson_d

Windowed Statistics
~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.admixture.moving_patterson_f3
.. autofunction:: pg_gpu.admixture.moving_patterson_d

Block-Jackknife Averaged
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.admixture.average_patterson_f3
.. autofunction:: pg_gpu.admixture.average_patterson_d

Dimensionality Reduction and Distance
--------------------------------------

PCA
~~~

.. autofunction:: pg_gpu.decomposition.pca
.. autofunction:: pg_gpu.decomposition.randomized_pca
.. autofunction:: pg_gpu.decomposition.pca_dosage
.. autofunction:: pg_gpu.decomposition.randomized_pca_dosage

Distance
~~~~~~~~

.. autofunction:: pg_gpu.decomposition.pairwise_distance
.. autofunction:: pg_gpu.decomposition.pcoa

Local PCA (lostruct)
~~~~~~~~~~~~~~~~~~~~

GPU port of the ``lostruct`` method (`Li & Ralph 2019
<https://www.genetics.org/content/211/1/289>`_) for detecting genomic
regions where population structure differs from the chromosome-wide
pattern (inversions, introgression, low-recombination regions). 
.. Per-window eigendecomposition is batched with a single ``cp.linalg.eigh`` over a
.. stacked ``(n_windows, n_samples, n_samples)`` tensor.

For most users, :func:`pg_gpu.decomposition.lostruct` is the
one-and-done entry point: it bundles per-window local PCA, the
between-window Frobenius distance, MDS on that distance, and corner /
outlier detection into a single call and returns a
:class:`~pg_gpu.decomposition.LostructResult`. The lower-level
functions below are exposed for callers who want intermediate access
or want to recompute one stage with different parameters.

.. autofunction:: pg_gpu.decomposition.lostruct
.. autofunction:: pg_gpu.decomposition.local_pca
.. autofunction:: pg_gpu.decomposition.local_pca_jackknife
.. autofunction:: pg_gpu.decomposition.pc_dist
.. autofunction:: pg_gpu.decomposition.corners

.. autoclass:: pg_gpu.decomposition.LocalPCAResult
   :members: to_lostruct_matrix, n_windows, n_samples
   :show-inheritance:

.. autoclass:: pg_gpu.decomposition.LostructResult
   :members: windows, n_windows
   :show-inheritance:

Accessibility Masks
-------------------

.. autoclass:: pg_gpu.AccessibleMask
   :members:
   :show-inheritance:

.. autofunction:: pg_gpu.bed_to_mask
.. autofunction:: pg_gpu.parse_bed

Relatedness and Kinship
-----------------------

.. autofunction:: pg_gpu.relatedness.genetic_relatedness
.. autofunction:: pg_gpu.relatedness.grm
.. autofunction:: pg_gpu.relatedness.ibs

Windowed Statistics (GPU-Native)
--------------------------------

The ``windowed_analysis()`` convenience function automatically routes
through fused CUDA kernels for maximum performance. A single kernel
launch processes all windows in parallel.

.. autofunction:: pg_gpu.windowed_analysis.windowed_analysis

.. autofunction:: pg_gpu.windowed_analysis.windowed_statistics_fused

.. autoclass:: pg_gpu.WindowedAnalyzer
   :members:
   :show-inheritance:

Supported Fused Windowed Statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Single-population (one kernel launch for all):

- ``pi`` -- nucleotide diversity
- ``theta_w`` -- Watterson's theta
- ``tajimas_d`` -- Tajima's D
- ``segregating_sites`` -- number of mutations (a site with 3 alleles counts as 2)
- ``singletons`` -- number of alternate alleles seen exactly once in the window
- ``theta_h``, ``theta_l`` -- Fay & Wu's theta_H and Zeng's theta_L
- ``fay_wu_h``, ``normalized_fay_wu_h``, ``zeng_e``, ``zeng_dh`` -- neutrality tests
- ``max_daf`` -- frequency of the most common alternate allele

Other single-population summaries:

- ``het_expected`` -- mean per-site expected heterozygosity
- ``daf_hist`` -- histogram of alternate-allele frequencies, scaled to sum to 1
- ``mu_sfs`` -- fraction of variable alleles at the very low or very high end of the frequency range
- ``mu_var`` -- variant density
- ``snp_dist_mean``, ``snp_dist_var``, ``snp_dist_min``, ``snp_dist_max`` -- inter-SNP spacing summaries
- ``zns``, ``omega``, ``mu_ld`` -- LD summaries
- ``dist_var``, ``dist_skew``, ``dist_kurt`` -- moments of the pairwise-distance distribution

Two-population (one kernel launch for all):

- ``fst`` -- Hudson's FST (ratio of averages)
- ``fst_hudson`` -- alias for ``fst``
- ``fst_wc`` -- Weir-Cockerham FST
- ``dxy`` -- absolute divergence
- ``da`` -- net divergence (Dxy - mean within-pop pi)

Selection scan statistics:

- ``garud_h1``, ``garud_h12``, ``garud_h123``, ``garud_h2h1`` -- Garud's H statistics per window (exact per-window haplotype hashing + GPU sort; no limit on haplotype count; EM frequencies in windows with missing calls, see :doc:`missing_data`)
- ``haplotype_count`` -- number of distinct haplotypes per window
- ``mean_nsl`` -- mean nSL per window (per-site nSL + scatter binning)

Structure / dimensionality reduction:

- ``local_pca`` -- Li & Ralph (2019) local PCA. Vector-valued per window; dispatches to :func:`pg_gpu.decomposition.local_pca` and returns a :class:`~pg_gpu.decomposition.LocalPCAResult` instead of the scalar-stat DataFrame. Can be combined with scalar statistics in the same call; the scalar columns are merged onto ``result.windows``.
- ``local_pca_jackknife`` -- delete-1 block jackknife standard error for local PCA eigenvectors. The jackknife is *block-within-window*: each window is partitioned into ``n_blocks`` SNP-blocks, the local-PCA eigendecomposition is recomputed with one block left out, and the per-window standard error is taken across the leave-one-out replicates. Sign alignment between replicates and per-window aggregation follow the procedure in `Li & Ralph (2019), Appendix <https://pmc.ncbi.nlm.nih.gov/articles/PMC6325702/>`_, which also discusses interpreting the resulting standard error as a signal-to-noise diagnostic for outlier windows. Returns a :class:`~pg_gpu.decomposition.LocalPCAResult` with the ``jackknife_se`` field populated. When requested alongside ``local_pca``, per-window matrix preparation is shared. Accepts ``n_blocks`` and ``aggregate`` kwargs.

Moments Integration (LD Inference)
-----------------------------------

GPU-accelerated drop-in replacement for ``moments.LD.Parsing.compute_ld_statistics()``.
Computes the 15 two-population LD statistics (DD, Dz, pi2) and 3 heterozygosity
statistics on GPU, returning output in the exact format moments expects for
demographic inference.

Requires the ``moments`` pixi environment: ``pixi install -e moments``.

.. autofunction:: pg_gpu.moments_ld.compute_ld_statistics

Distance Distribution Statistics
---------------------------------

.. autofunction:: pg_gpu.distance_stats.pairwise_diffs
.. autofunction:: pg_gpu.distance_stats.pairwise_diffs_haploid
.. autofunction:: pg_gpu.distance_stats.pairwise_diffs_diploid
.. autofunction:: pg_gpu.distance_stats.dist_moments
.. autofunction:: pg_gpu.distance_stats.dist_var
.. autofunction:: pg_gpu.distance_stats.dist_skew
.. autofunction:: pg_gpu.distance_stats.dist_kurt

Visualization
-------------

Site Frequency Spectrum
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.plotting.plot_sfs
.. autofunction:: pg_gpu.plotting.plot_joint_sfs

Linkage Disequilibrium
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.plotting.plot_pairwise_ld
.. autofunction:: pg_gpu.plotting.plot_ld_decay

PCA and Population Structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.plotting.plot_pca
.. autofunction:: pg_gpu.plotting.plot_pairwise_distance

Windowed Statistics
~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.plotting.plot_windowed
.. autofunction:: pg_gpu.plotting.plot_windowed_panel

Haplotype Structure
~~~~~~~~~~~~~~~~~~~

.. autofunction:: pg_gpu.plotting.plot_haplotype_frequencies
.. autofunction:: pg_gpu.plotting.plot_variant_locator

FrequencySpectrum (SFS-Based Estimation)
----------------------------------------

.. autoclass:: pg_gpu.diversity.FrequencySpectrum
   :members:
   :undoc-members:
