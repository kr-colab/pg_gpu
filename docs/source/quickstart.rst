Quick Start Guide
=================

Basic Usage
-----------

Loading Data
~~~~~~~~~~~~

The primary data structure, ``HaplotypeMatrix``, holds haplotypes (one row
per haplotype, with variants as columns). When loaded from a diploid
VCF, the two haploid copies of each sample become two adjacent rows.

The ``phased`` flag records whether the rows represent true phased
haplotypes or a pseudo-phased (arbitrary assignment of alleles within
each individual). ``from_vcf`` defaults to ``phased=False``, ``from_ts``
to ``phased=True`` for tree sequences, and ``from_zarr`` to the flag
that ``to_zarr`` saved in the store (``False`` for any other store).
You can override it at load time or change it later with ``set_phased()``
or ``set_unphased()``. Phase-dependent statistics warn on an unphased
matrix; see :doc:`phasing`.

The ``ploidy`` attribute is the number of rows per sample: 2 by default,
or 1 for haploid data, where each row is one sample. ``from_zarr`` takes
it from the store, ``from_ts`` gives 1 for a tree sequence with no
individuals or with one sample node per individual, and the raw
constructor takes ``ploidy=``. ``to_zarr`` writes the store with the
matrix's ploidy. The statistics that pair rows into diploid individuals
(``heterozygosity_observed``, ``inbreeding_coefficient``,
``fst_weir_cockerham``, the genotype conversion) raise ``ValueError`` on a
``ploidy=1`` matrix. If the adjacent rows of a ``from_ts`` matrix with no
individuals are the two copies of one sample, pass ``ploidy=2`` to
``from_ts`` or set ``matrix.ploidy = 2``. A ``ploidy=1`` matrix always
counts as phased.

Note some analyses use genotype dosages (0, 1, 2 or -1 for missing), in which case
you should use ``GenotypeMatrix`` (see "HaplotypeMatrix vs GenotypeMatrix" below).

.. code-block:: python

   from pg_gpu import HaplotypeMatrix

   # From VCF file (sample names are stored automatically). Diploid VCFs
   # are loaded as 2*n_samples haplotypes -- treated as unphased by default..
   h = HaplotypeMatrix.from_vcf("data.vcf.gz")

   # If the VCF is phased, you can set it at load time:
   h = HaplotypeMatrix.from_vcf("data.vcf.gz", phased=True)

   # Or change it after loading:
   h = HaplotypeMatrix.from_vcf("data.vcf.gz").set_phased()

   # Load a region; both ends are inclusive, as in samtools
   # (requires tabix index)
   h = HaplotypeMatrix.from_vcf("data.vcf.gz", region="chr1:1000000-2000000")

   # Load a subset of samples
   h = HaplotypeMatrix.from_vcf("data.vcf.gz", samples=["ind1", "ind2", "ind3"])

   # Polarize by the AA tag: allele 0 becomes the ancestral allele, which
   # the unfolded SFS, theta_h and Fay and Wu's H read as such
   h = HaplotypeMatrix.from_vcf("data.vcf.gz", ancestral="AA")

   # From NumPy array (n_haplotypes, n_variants)
   import numpy as np
   hap = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int8)
   positions = np.array([100, 200, 300])
   h = HaplotypeMatrix(hap, positions, chrom_start=0, chrom_end=400)

Populations can be assigned from a tab-delimited file (sample, pop) or
manually via ``sample_sets``:

.. code-block:: python

   # From a population file (uses stored sample names)
   h.load_pop_file("pops.txt")

   # Or manually. These are haplotype rows, not samples: sample i is rows
   # 2i and 2i + 1, so pop1 here is samples 0 and 1, not samples 0 to 3.
   h.sample_sets = {
       "pop1": [0, 1, 2, 3],
       "pop2": [4, 5, 6, 7]
   }
   # A list that splits a sample's two rows, such as [0, 2, 4], gives
   # UnpairedRowsWarning in the statistics that pair rows.

   # For a list of samples, take both rows of each
   samples = [0, 1, 5]
   h.sample_sets = {"pop1": [r for s in samples for r in (2 * s, 2 * s + 1)]}

Working with Zarr
~~~~~~~~~~~~~~~~~~

pg_gpu supports the VCZ zarr format (via `bio2zarr <https://sgkit-dev.github.io/bio2zarr/>`_)
as well as legacy scikit-allel zarr stores. The format is auto-detected on read.

**Converting VCF to Zarr** (recommended for large datasets):

.. code-block:: python

   # Convert VCF to VCZ zarr (uses bio2zarr, supports multicore)
   HaplotypeMatrix.vcf_to_zarr(
       "data.vcf.gz", "data.zarr",
       worker_processes=8,   # parallel conversion
   )

   # Load from zarr (much faster than VCF for repeated access)
   h = HaplotypeMatrix.from_zarr("data.zarr")

**Region queries and multi-chromosome stores:**

.. code-block:: python

   # Region queries work on all zarr layouts
   h = HaplotypeMatrix.from_zarr("data.zarr", region="chr1:1000000-2000000")

   # A VCF or zarr store with variants on more than one contig
   # (e.g., Ag1000G) requires a region
   h = HaplotypeMatrix.from_zarr("ag1000g.zarr", region="3L:1-10000000")
   h = HaplotypeMatrix.from_zarr("ag1000g.zarr", region="3L")  # whole chromosome

**Region strings** follow samtools, tabix, and bcftools, and every loader
takes the same forms:

* ``"3L"`` -- a whole chromosome, and the way to pick one contig out of a
  multi-contig store.
* ``"3L:1000000"`` or ``"3L:1000000-"`` -- from a position to the end of
  the chromosome.
* ``"3L:1000000-2000000"`` -- both ends inclusive, so a variant at
  2,000,000 is kept.
* Thousands separators are allowed: ``"3L:1,000,000-2,000,000"``.

The ``(left, right)`` tuple that ``materialize`` takes and the windows
``windowed_analysis`` returns stay half-open.
``pg_gpu.zarr_io.parse_region`` turns a region string into that half-open
form.

**Quick save/reload** (for intermediate results):

.. code-block:: python

   # Save to VCZ format (default). The store keeps the phased flag, so
   # from_zarr gives back a phased matrix.
   h = HaplotypeMatrix.from_vcf("data.vcf.gz", phased=True)
   h.to_zarr("data.zarr", contig_name="chr1")

   # Or legacy scikit-allel format
   h.to_zarr("data.zarr", format="scikit-allel")

LD Statistics
~~~~~~~~~~~~~

.. code-block:: python

   from pg_gpu import ld_statistics

   # Pairwise r-squared matrix
   r2 = h.pairwise_r2()

   # Haplotype count-based statistics
   counts, n_valid = h.tally_gpu_haplotypes()
   dd_vals = ld_statistics.dd(counts, n_valid=n_valid)
   r_vals = ld_statistics.r(counts, n_valid=n_valid)
   r2_vals = ld_statistics.r_squared(counts, n_valid=n_valid)

   # LD pruning
   unlinked = h.locate_unlinked(size=100, step=20, threshold=0.1)

   # Windowed r-squared
   result, pair_counts = h.windowed_r_squared(
       bp_bins=[0, 1000, 5000, 10000]
   )

   # Two-population LD
   stats = h.compute_ld_statistics_gpu_two_pops(
       bp_bins=[0, 1000, 5000, 10000],
       pop1="pop1", pop2="pop2"
   )

Diversity Statistics
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from pg_gpu import diversity

   # Basic diversity
   pi_val = diversity.pi(h, span_normalize=True)
   theta = diversity.theta_w(h, span_normalize=True)
   tajd = diversity.tajimas_d(h)

   # Heterozygosity -- per-variant arrays, shape (n_variants,)
   he = diversity.heterozygosity_expected(h)
   ho = diversity.heterozygosity_observed(h)
   f = diversity.inbreeding_coefficient(h)

   # Allele frequency spectrum -- see the sfs module
   from pg_gpu import sfs
   afs = sfs.sfs(h)

   # Population-specific
   pi_pop1 = diversity.pi(h, population='pop1')

Theta Estimators and Neutrality Tests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

pg_gpu ships eight theta estimators and five neutrality tests. They can
be called individually or batched (a single GPU pass for all requested
statistics):

.. code-block:: python

   from pg_gpu import diversity

   # Individual statistics
   diversity.pi(h, population="pop1")
   diversity.theta_w(h, population="pop1")
   diversity.tajimas_d(h, population="pop1")
   diversity.fay_wus_h(h, population="pop1")

   # Batched (single GPU pass for all)
   stats = diversity.diversity_stats(h, population="pop1",
       statistics=['pi', 'theta_w', 'theta_h', 'theta_l', 'tajimas_d'])

Available estimators: ``pi``, ``theta_w``, ``theta_h``, ``theta_l``,
``eta1``, ``eta1_star``, ``minus_eta1``, ``minus_eta1_star``. Available
tests: ``tajimas_d``, ``fay_wus_h``, ``normalized_fay_wus_h``,
``zeng_e``, ``zeng_dh``.

Divergence Statistics
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from pg_gpu import divergence

   # There are four FST estimators. They use the same ingredients but
   # combine them differently, so they give slightly different numbers.
   # method= picks one: 'hudson' (default), 'tskit', 'weir_cockerham',
   # or 'nei'. Use 'hudson' unless you have a reason not to.
   fst = divergence.fst(h, 'pop1', 'pop2')
   fst_tskit = divergence.fst(h, 'pop1', 'pop2', method='tskit')
   dxy_val = divergence.dxy(h, 'pop1', 'pop2')

   # Population Branch Statistic (3 populations)
   pbs_vals = divergence.pbs(h, 'pop1', 'pop2', 'pop3', window_size=50)

   # Distance-based two-population statistics
   snn = divergence.snn(h, 'pop1', 'pop2')              # Hudson (2000)
   dmin = divergence.dxy_min(h, 'pop1', 'pop2')          # Geneva et al. (2015)
   g = divergence.gmin(h, 'pop1', 'pop2')                # Geneva et al. (2015)
   dd1, dd2 = divergence.dd(h, 'pop1', 'pop2')           # Schrider et al. (2018)
   r1, r2 = divergence.dd_rank(h, 'pop1', 'pop2')        # Schrider et al. (2018)
   zx_val = divergence.zx(h, 'pop1', 'pop2')             # Schrider et al. (2018)

   # Efficient: pre-compute distance matrix once, pass to multiple stats
   dm = divergence.pairwise_distance_matrix(h, 'pop1', 'pop2')
   snn = divergence.snn(h, 'pop1', 'pop2', distance_matrices=dm)
   g = divergence.gmin(h, 'pop1', 'pop2', distance_matrices=dm)
   dd1, dd2 = divergence.dd(h, 'pop1', 'pop2', distance_matrices=dm)

   # Or compute all distance-based stats in one call
   stats = divergence.distance_based_stats(h, 'pop1', 'pop2')

Selection Scans
~~~~~~~~~~~~~~~

.. code-block:: python

   from pg_gpu import selection

   # Integrated haplotype score: one value per site for ordinary
   # two-allele data. If any site has more than two alleles you get one
   # column per alternate allele instead -- see the Features page.
   ihs_scores = selection.ihs(h)
   ihs_std = selection.standardize(ihs_scores)

   # Cross-population EHH
   xpehh_scores = selection.xpehh(h, 'pop1', 'pop2')

   # nSL (no distance weighting); same output shape rule as ihs
   nsl_scores = selection.nsl(h)

   # Garud's H statistics
   h1, h12, h123, h2_h1 = selection.garud_h(h)

   # EHH decay
   ehh = selection.ehh_decay(h)

Site Frequency Spectrum
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from pg_gpu import sfs

   # Unfolded and folded SFS
   s = sfs.sfs(h)
   s_folded = sfs.sfs_folded(h)

   # Scaled SFS
   s_scaled = sfs.sfs_scaled(h)

   # Joint SFS (two populations)
   j = sfs.joint_sfs(h, 'pop1', 'pop2')
   j_folded = sfs.joint_sfs_folded(h, 'pop1', 'pop2')  # (n1+1, n2+1), float64

If a site has more than one alternate allele, each one gets counted
separately rather than being lumped together. Sites where nothing
varies are left out. See :ref:`sfs-conventions` for the details --
including a few that change the answer even for ordinary two-allele
data.

Admixture / F-Statistics
~~~~~~~~~~~~~~~~~~~~~~~~

Patterson's F-statistics are *ratio-of-sums* statistics: each call returns
the per-site numerator and denominator separately, so that resampling
(jackknife / bootstrap) can be applied across sites with the correct
covariance structure. Wrappers like ``average_patterson_d`` do the
combine-and-jackknife step for you.

.. code-block:: python

   from pg_gpu import admixture

   # Patterson's F2 (branch length)
   f2 = admixture.patterson_f2(h, 'pop1', 'pop2')

   # Patterson's F3 (admixture test): per-site numerator and denominator.
   # The point estimate of F3* is sum(numer) / sum(denom).
   f3_numer, f3_denom = admixture.patterson_f3(
       h, 'test_pop', 'source1', 'source2')
   f3_star = np.nansum(f3_numer) / np.nansum(f3_denom)

   # Patterson's F4: tests whether four populations fit a given tree
   f4 = admixture.patterson_f4(h, 'popA', 'popB', 'popC', 'popD')

   # Patterson's D (ABBA-BABA): per-site numerator and denominator.
   # D only works on sites with two alleles. Sites with more are
   # skipped, and a warning tells you how many. If that matters for
   # your data, use patterson_f4 above -- it measures the same signal
   # and handles every site.
   d_numer, d_denom = admixture.patterson_d(
       h, 'popA', 'popB', 'popC', 'popD')

   # Block-jackknife wrapper for Patterson's D
   #   d_hat   point estimate
   #   d_se    jackknife standard error
   #   d_z     z-score
   #   v_block per-block leave-one-out values
   #   v_jack  jackknife pseudo-values
   d_hat, d_se, d_z, v_block, v_jack = admixture.average_patterson_d(
       h, 'popA', 'popB', 'popC', 'popD', blen=100
   )

Resampling (Block Jackknife and Bootstrap)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``block_jackknife`` and ``block_bootstrap`` are general-purpose resampling
estimators: you bin your data into blocks (typically genomic windows or
chromosome chunks) and pass an array of per-block values plus a
``statistic`` callable that maps blocks to a scalar. They return a point
estimate, a standard error, and either jackknife pseudo-values or
bootstrap replicates.

For *ratio-of-sums* statistics (Patterson's F-statistics, FST, etc.), the
numerator and denominator must be resampled with the same block
assignments. Pass a tuple ``(numer_blocks, denom_blocks)`` and write
``statistic`` to consume both arrays.

.. code-block:: python

   import numpy as np
   from pg_gpu import (block_jackknife, block_bootstrap, windowed_analysis,
                       admixture)

   # 1) Jackknife standard error of a windowed mean. windowed_analysis gives per-window
   #    Tajima's D; treat each window as a block and take the mean.
   df = windowed_analysis(h, window_size=50_000, step_size=25_000,
                          statistics=['tajimas_d'], window_type='bp')
   tajd = df['tajimas_d'].to_numpy()
   tajd = tajd[np.isfinite(tajd)]
   jack_est, jack_se, _ = block_jackknife(tajd, statistic=np.mean)

   # 2) Bootstrap 95% CI on the same mean.
   boot_est, boot_se, reps = block_bootstrap(
       tajd, statistic=np.mean, n_replicates=2000, rng=0)
   lo, hi = np.quantile(reps, [0.025, 0.975])

   # 3) Ratio-of-sums pattern: bin Patterson's D numer/denom into blocks
   #    (here, equal-size chunks of consecutive sites) and bootstrap the
   #    ratio of sums.
   d_numer, d_denom = admixture.patterson_d(
       h, 'popA', 'popB', 'popC', 'popD')
   block_size = 1000
   n_blocks = len(d_numer) // block_size
   numer_blocks = d_numer[:n_blocks * block_size].reshape(n_blocks, -1).sum(1)
   denom_blocks = d_denom[:n_blocks * block_size].reshape(n_blocks, -1).sum(1)
   ratio_est, ratio_se, reps = block_bootstrap(
       (numer_blocks, denom_blocks),
       statistic=lambda numer, denom: np.sum(numer) / np.sum(denom),
       n_replicates=2000, rng=0,
   )

PCA and Distance
~~~~~~~~~~~~~~~~

.. code-block:: python

pg_gpu has two PCAs. Pick based on what your samples are:

* **One point per haplotype:** use ``pca`` (or ``randomized_pca`` for a
  faster approximation) on a ``HaplotypeMatrix``. Every allele gets its
  own column, so this works no matter how many alleles a site has, and
  at any ploidy.

* **One point per individual:** use ``pca_dosage`` (or
  ``randomized_pca_dosage``) on a ``GenotypeMatrix``. This is the
  classical diploid PCA, counting each individual's alternate alleles
  as 0, 1, or 2 and scaling each variant by how variable it is. It
  gives the same answer as scikit-allel.

Passing the wrong matrix type raises a ``TypeError`` that tells you
which function you wanted.

.. code-block:: python

   from pg_gpu import decomposition, GenotypeMatrix

   # One point per haplotype
   coords, var_ratio = decomposition.pca(h, n_components=10)

   # Same thing, approximated -- much faster on large datasets
   coords, var_ratio = decomposition.randomized_pca(h, n_components=10)

   # One point per individual
   gm = GenotypeMatrix.from_haplotype_matrix(h)
   coords, var_ratio = decomposition.pca_dosage(gm, n_components=10)
   coords, var_ratio = decomposition.randomized_pca_dosage(
       gm, n_components=10)

   # Pairwise genetic distance
   dist = decomposition.pairwise_distance(h, metric='euclidean')

   # PCoA from distance matrix
   coords, var_ratio = decomposition.pcoa(dist)

Local PCA / lostruct
~~~~~~~~~~~~~~~~~~~~

GPU port of Li & Ralph's (2019) ``lostruct`` method for detecting
genomic regions where population structure differs from the
chromosome-wide pattern (inversions, introgression, low-recombination
regions). All four steps of the pipeline are available:

.. code-block:: python

   from pg_gpu.decomposition import local_pca, pc_dist, corners, pcoa

   # 1. Per-window top-k eigendecomposition (GPU-batched eigh)
   result = local_pca(h, window_size=500, window_type='snp', k=2)
   # result is a LocalPCAResult with:
   #   result.windows  -> DataFrame (chrom, start, end, center, n_variants,
   #                                 n_accessible, window_id)
   #   result.eigvals  -> (n_windows, k)
   #   result.eigvecs  -> (n_windows, k, n_samples)
   #   result.sumsq    -> (n_windows,)

   # 2. Frobenius distance between windows' low-rank covariance reps
   d = pc_dist(result, npc=2, normalize='L1')   # 'L1' | 'L2' | None

   # 3. MDS on the window-by-window distance matrix. A window pc_dist
   #    cannot compare (too few variants, or no variation) has NaN
   #    distances, and pcoa needs every distance, so drop such windows.
   import numpy as np
   ok = ~np.isnan(np.diag(d))
   coords, _ = pcoa(d[np.ix_(ok, ok)], n_components=2)

   # 4. Extreme-cluster detection in MDS space (Welzl MEC)
   corner_idx = np.flatnonzero(ok)[corners(coords, prop=0.05, k=3)]  # window indices

   # Optional: delete-1 block jackknife standard error of local PCs (standalone)
   from pg_gpu.decomposition import local_pca_jackknife
   se = local_pca_jackknife(h, window_size=500, window_type='snp',
                            k=2, n_blocks=10)  # (n_windows, k)

Both ``local_pca`` and ``local_pca_jackknife`` can be requested through
``windowed_analysis``.  When both are requested together, per-window
matrix preparation is shared for efficiency.  Scalar statistics can be
mixed in the same call; the scalar columns are merged onto
``result.windows``.

.. code-block:: python

   from pg_gpu import windowed_analysis

   result = windowed_analysis(h, window_size=500, window_type='snp',
                              statistics=['local_pca', 'local_pca_jackknife'],
                              k=2, n_blocks=10)
   result.jackknife_se  # (n_windows, k)

For an end-to-end example with a simulated partial sweep, see
``examples/local_pca.py``.

Windowed Statistics (GPU-Native)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compute statistics across all genomic windows in a single GPU pass via
fused CUDA kernels. The ``windowed_analysis()`` convenience function
automatically routes through fused kernels when possible.

.. code-block:: python

   from pg_gpu import windowed_analysis

   # Single-population diversity stats (fused: single kernel launch)
   results = windowed_analysis(
       h, window_size=100_000,
       statistics=['pi', 'theta_w', 'tajimas_d']
   )
   # results is a DataFrame with columns: chrom, start, end, center,
   # n_variants, n_accessible, window_id, pi, theta_w, tajimas_d

   # Two-population divergence stats
   results = windowed_analysis(
       h, window_size=100_000,
       statistics=['fst', 'fst_wc', 'dxy', 'da'],
       populations=['pop1', 'pop2']
   )

   # Everything at once -- diversity, divergence, and selection scans
   results = windowed_analysis(
       h, window_size=100_000,
       statistics=['pi', 'theta_w', 'tajimas_d', 'segregating_sites',
                   'fst', 'fst_wc', 'dxy', 'da',
                   'garud_h1', 'garud_h12', 'mean_nsl'],
       populations=['pop1', 'pop2']
   )
   # With two or more populations, each single-population statistic has
   # one column for each: pi_pop1, pi_pop2, garud_h1_pop1, ... The
   # two-population statistics keep one column: fst, fst_wc, dxy, da.

Supported fused windowed statistics:

- **Single-pop**: ``pi``, ``theta_w``, ``tajimas_d``, ``segregating_sites``, ``singletons``, ``theta_h``, ``theta_l``, ``fay_wu_h``, ``normalized_fay_wu_h``, ``zeng_e``, ``zeng_dh``, ``max_daf``
- **Two-pop**: ``fst``, ``fst_hudson``, ``fst_wc``, ``dxy``, ``da``
- **Selection**: ``garud_h1``†, ``garud_h12``†, ``garud_h123``†, ``garud_h2h1``†, ``haplotype_count``†, ``mean_nsl``†
- **LD**: ``zns``†, ``omega``†, ``mu_ld``†
- **diploSHIC / RAiSD**: ``mu_var``, ``mu_sfs``, ``daf_hist``, ``snp_dist_mean``, ``snp_dist_var``, ``snp_dist_min``, ``snp_dist_max``, ``dist_var``†, ``dist_skew``†, ``dist_kurt``†
- **Structure**: ``local_pca``† (lostruct); returns a ``LocalPCAResult`` rather than a scalar-stat DataFrame. See the `Local PCA / lostruct`_ section.

†: needs phased haplotypes, see :doc:`phasing`.

The single-pass fused kernels run with both ``missing_data='include'``
and ``missing_data='exclude'``. In either mode they drop a site with an
allele index of 8 or higher and give a ``MultiallelicCapWarning``;
the Garud's H statistics and ``haplotype_count`` keep such sites.

A windowed statistic should give you the same number as calling the
plain function on just that window's variants. See :doc:`features` for
the one case where that is not quite true.

For advanced usage with custom bin edges, use ``windowed_statistics_fused()``
directly:

.. code-block:: python

   from pg_gpu.windowed_analysis import windowed_statistics_fused

   result = windowed_statistics_fused(
       h, bp_bins=[0, 10000, 20000, 30000, 40000, 50000],
       statistics=('pi', 'theta_w', 'tajimas_d'),
   )

HaplotypeMatrix vs GenotypeMatrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``HaplotypeMatrix``, rows are haplotypes (0/1 per allele, two rows 
per diploid individual). In ``GenotypeMatrix``, rows are individuals 
(0/1/2 dosage). Use ``GenotypeMatrix`` only for statistics which need
dosage encoding. Many functions auto-dispatch on input type, so the same
call works on either a ``HaplotypeMatrix`` or a ``GenotypeMatrix``.

.. code-block:: python

   from pg_gpu import GenotypeMatrix, distance_stats

   # Load dosages directly from a VCF
   gm = GenotypeMatrix.from_vcf('data.vcf.gz', region='chr1:1-1000000',
                                samples=['ind1', 'ind2', 'ind3'])

   # Or convert to dosages: each pair of consecutive haplotype rows is
   # summed into one individual's 0/1/2 alternate-allele count.
   gm = GenotypeMatrix.from_haplotype_matrix(h)

   # Same functions work on both types
   h1, h12, h123, h2h1 = selection.garud_h(gm)  # uses diplotype frequencies
   z = ld_statistics.zns(gm)                      # uses genotype correlation
   hist, edges = diversity.daf_histogram(gm)       # DAF = sum / (2*n_ind)

   # Distance distribution moments
   var, skew, kurt = distance_stats.dist_moments(gm)

Note that ``gm.to_haplotype_matrix()`` always produces an unphased
(``phased=False``) matrix, because the conversion assigns heterozygous
sites as ``(0, 1)`` arbitrarily. See :doc:`phasing` for which statistics
that affects.

Custom Theta via FrequencySpectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For custom weight functions or hypergeometric SFS projection, build a
``FrequencySpectrum``. Any new theta estimator that can be written as a
weighted sum over the SFS is one ``fs.theta(weight_fn)`` call away.

.. code-block:: python

   from pg_gpu.diversity import FrequencySpectrum

   fs = FrequencySpectrum(h, population="pop1")
   fs.theta(my_custom_weight_fn)
   fs.project(target_n=50).theta("pi")

Missing Data and Accessibility Masks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Missing genotypes are encoded as ``-1`` and handled automatically. Two
modes control how sites with missing data contribute to per-site
statistics:

.. code-block:: python

   # Missing data modes
   pi_include = diversity.pi(h, missing_data='include')   # default: per-site valid data
   pi_exclude = diversity.pi(h, missing_data='exclude')   # only fully genotyped sites

A complementary concern is *site accessibility*: in real data, only
some bases are reliably callable (high-coverage, non-repeat, etc.).
Without an accessibility mask, span-normalized statistics divide by
total genomic span and look spuriously low in low-callability regions.
With a mask attached, both per-site sums and the denominator are
restricted to accessible bases, so statistics report the true rate over
the regions you can actually see.

.. code-block:: python

   import numpy as np
   from pg_gpu import HaplotypeMatrix, diversity, windowed_analysis

   # Simulate or load a chromosome where part of the sequence is hard
   # to call. Build a boolean mask: True = accessible, False = excluded.
   accessible = np.ones(seq_length, dtype=bool)
   accessible[exon_start:exon_end] = False  # mark a region inaccessible

   hm_unmasked = HaplotypeMatrix.from_ts(ts)
   hm_masked   = HaplotypeMatrix.from_ts(ts).set_accessible_mask(accessible)

   # Genome-wide pi: unmasked divides by full sequence length,
   # masked divides by accessible bases only.
   diversity.pi(hm_unmasked)
   diversity.pi(hm_masked)

   # Windowed pi: fully-inaccessible windows return NaN so they don't
   # show up as a misleading dip; partially-accessible windows are
   # normalized by their accessible base count.
   df_unmasked = windowed_analysis(hm_unmasked, window_size=10_000,
                                   statistics=["pi"])
   df_masked   = windowed_analysis(hm_masked,   window_size=10_000,
                                   statistics=["pi"])

   # n_accessible is each window's accessible base count. Use it to drop
   # windows with too little sequence behind them.
   well_covered = df_masked[df_masked["n_accessible"] >= 5_000]

For an end-to-end demo (with simulated data and a side-by-side plot)
see ``examples/accessibility_mask.py``. See :doc:`missing_data` for
masks-and-modes details.
