Missing Data Handling
=====================

pg_gpu provides support for missing data across all population genetics
statistics. Missing data is encoded as ``-1`` in haplotype and genotype
matrices.

Sites with more than two alleles are a separate topic; see
:doc:`multiallelic`.

Missing Data Modes
------------------

Every function that operates on genetic data accepts a ``missing_data``
parameter with two options:

**include** (default)
   Use all sites, computing statistics from observed data only. Each site
   uses its own sample size (``n_valid``). For haplotype identity
   (e.g., Garud's H), haplotype frequencies come from EM; see
   `Haplotype Identity and Missing Data`_.

**exclude**
   Drop sites with missing data. The rule is per statistic: a site
   counts when the rows the statistic uses (its populations, or every
   row when none is given) have no missing call there. In
   ``windowed_analysis`` with two or more populations, ``n_variants``
   counts the sites complete in every named population.

Simulation testing under the standard neutral model confirms that
``include`` mode is unbiased under MCAR (missing completely at random)
at missingness rates from 0--60% for pi, theta_w, theta_h, theta_l,
Tajima's D, dxy, Hudson FST, da, and all SFS-based estimators.

Basic Usage
-----------

.. code-block:: python

   from pg_gpu import HaplotypeMatrix, diversity, divergence

   h = HaplotypeMatrix.from_vcf("data.vcf")

   # Default: per-site valid data
   pi = diversity.pi(h)

   # Conservative: only fully genotyped sites
   pi_excl = diversity.pi(h, missing_data='exclude')

How It Works
------------

Consider a site with 100 haplotypes where 10 are missing (``-1``):

* **include**: Computes allele frequencies from the 90 observed
  haplotypes. The site contributes to the result with ``n_valid = 90``.
* **exclude**: The site is dropped entirely because it has missing data.

For statistics that require a single sample size (e.g., Tajima's D
variance formula), the harmonic mean of per-site sample sizes is used.

A population with no called gametes at a site has no allele frequency
there, so ``patterson_d`` excludes such sites entirely (both terms zero)
rather than treating the frequency as 0.

``fst_hudson``, ``fst_tskit``, ``da`` and ``pbs`` include sites where each
population has at least two copies, because both involve a within-population
term (and are NaN if an involved population has a single haplotype in the
matrix). Note that ``dxy`` has no within-population term and only needs one
copy per population.

Supported Statistics
--------------------

Every public function accepts the ``missing_data`` parameter:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Function
     - include
     - exclude
   * - Diversity (pi, theta_w, theta_h, theta_l)
     - per-site n
     - filter sites
   * - Neutrality tests (tajimas_d, fay_wus_h, H*, E, DH)
     - per-site n, harmonic mean for variance
     - filter sites
   * - Divergence (dxy, fst_hudson, fst_weir_cockerham, da)
     - per-site n
     - filter sites
   * - SFS (sfs, joint_sfs, folded variants)
     - per-site n
     - filter sites
   * - Admixture (patterson_d, f2, f3, f4)
     - per-site n; patterson_d also drops sites where a population has
       zero calls
     - filter sites
   * - Selection scans (ihs, nsl, xpehh)
     - wildcard in shared-site length (SSL)
     - filter sites
   * - Haplotype stats (garud_h, haplotype_count, haplotype_diversity,
       mu_ld)
     - EM frequencies anchored on complete haplotypes
     - filter sites
   * - Distance (pairwise_diffs, pca)
     - per-pair, over jointly non-missing sites
     - filter sites
   * - Two-population distance stats (snn, dxy_min, gmin, dd, dd_rank),
       pairwise_distance
     - per-pair differences scaled to all sites
     - filter sites
   * - LD (zns, omega)
     - per-site n
     - filter sites
   * - SFS estimators (FrequencySpectrum)
     - group by n
     - filter sites

The two-population distance statistics scale each pair's difference
count to all sites. This removes the bias toward haplotypes with many
missing calls, but a pair that shares only a few sites still gets a
coarse, noisy distance. Because ``snn``, ``dxy_min``, ``gmin``, ``dd``
and ``dd_rank`` use the closest pair, one such haplotype can set them by
chance. Remove haplotypes with a low call rate before you compute these
statistics. ``missing_data='exclude'`` does not prevent this, because a
haplotype with very few calls also reduces the set of complete sites to
those few sites.

A pair that shares no called site has no distance. ``pairwise_diffs``,
``decomposition.pairwise_distance`` and ``relatedness.ibs`` give NaN for
such a pair, not 0.0: a distance of 0.0 would mark the pair as
identical, and an IBS of 0.0 as sharing nothing. ``dist_var``,
``dist_skew`` and ``dist_kurt`` skip these pairs, and so do the windowed
columns of the same names in each window; a moment that missing data
leaves with too few defined pairs is NaN. Under
``missing_data='exclude'`` with no complete site, every pair is NaN.
``pcoa`` raises an error, because classical MDS needs every distance.

LD Estimator Choice
-------------------

For LD statistics, ``zns()`` and ``omega()`` accept an ``estimator``
parameter independent of missing data handling:

* ``estimator='auto'`` (default): ``sigma_d2`` for a
  ``HaplotypeMatrix``, ``rogers_huff`` for a ``GenotypeMatrix``, and
  ``r2`` for a pre-computed r² array.
* ``estimator='r2'``: naive r-squared on any input.
* ``estimator='sigma_d2'``: the unbiased multinomial projection
  estimators (Ragsdale & Gravel 2019), computing
  :math:`\sigma_D^2 = D^2 / \pi_2` with falling-factorial corrections.
  More robust with small or variable sample sizes; requires a
  ``HaplotypeMatrix``.
* ``estimator='rogers_huff'``: the diploid dosage-correlation r²
  (Rogers & Huff 2008). A ``HaplotypeMatrix`` is first paired into
  0/1/2 dosages by adjacent rows; on a ``GenotypeMatrix`` this is the
  same computation as ``'r2'``.

An estimator the input cannot compute raises: ``sigma_d2`` needs
haplotypes, ``rogers_huff`` needs genotype data, and a pre-computed
array accepts only ``'r2'``.

.. code-block:: python

   from pg_gpu import ld_statistics

   # Default 'auto': unbiased sigma_d2 when given a HaplotypeMatrix
   zns = ld_statistics.zns(h)

   # Force naive r²
   zns_naive = ld_statistics.zns(h, estimator='r2')

   # Pre-computed r² array: 'auto' falls back to 'r2'
   r2 = h.pairwise_r2()
   zns_from_array = ld_statistics.zns(r2)

Haplotype Identity and Missing Data
------------------------------------

Statistics based on haplotype identity (Garud's H, haplotype count,
haplotype diversity, the diplotype spectrum and ``mu_ld``) need to know
which haplotypes are the same. A missing call hides part of a haplotype,
so with ``missing_data='include'`` pg_gpu estimates the haplotype
frequencies:

1. The complete haplotypes (no missing call in the window) set the
   distinct haplotypes.
2. An incomplete haplotype is compatible with a complete one when the two
   agree at every called site of the incomplete haplotype.
3. EM (expectation-maximization) splits each incomplete haplotype across
   its compatible complete haplotypes in proportion to their
   frequencies. This gives the maximum-likelihood frequencies when calls
   are missing completely at random. The result does not depend on row
   order.
4. An incomplete haplotype with no compatible complete haplotype counts
   as a distinct haplotype of its own.
5. A window with no complete haplotype returns NaN.

.. code-block:: python

   # Rows [0, 0], [0, 0], [0, 0], [0, 1] are complete. The row [0, -1]
   # is compatible with both [0, 0] and [0, 1]; EM gives [0, 0] a
   # frequency of 0.75 and [0, 1] a frequency of 0.25.

   from pg_gpu import selection
   h1, h12, h123, h2_h1 = selection.garud_h(h)

Windows with few complete haplotypes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The complete haplotypes carry the estimate. When a true haplotype has no
complete copy in a window, rule 4 counts each of its incomplete copies as
a distinct haplotype, so H1 and H12 come out too low. In a selection scan,
windows with more missing calls then look less swept.

In simulations with 200 haplotypes and 400-site windows, the H12 error
against the same window with no missing calls was:

=====================  ========================  ==========================
Complete haplotypes    Sweep (true H12 0.117)    Neutral (true H12 0.012)
=====================  ========================  ==========================
1-9                    -0.032                    -0.006
10-24                  -0.007                    -0.005
25-49                  -0.002                    -0.003
100 or more            0.000                     0.000
=====================  ========================  ==========================

Missing calls in real data cluster at a few bad sites, and these sites
cause most of the thin windows. Remove them before a haplotype scan:

.. code-block:: python

   # Drop sites where more than 10% of haplotypes have a missing call.
   h_clean = h.filter_variants_by_missing(max_missing_freq=0.1)

In the simulations, this filter removed 0.3% of sites, left at least 146
complete haplotypes in every window, and removed the bias.

``windowed_analysis`` helps you check the result:

* A request with a Garud statistic or ``haplotype_count`` also returns
  ``n_complete_haplotypes``, the number of haplotypes with no missing call
  in each window.
* A ``FewCompleteHaplotypesWarning`` reports when 10% or more of the
  windows are thin. A window is thin when it has fewer than 25 complete
  haplotypes, or fewer than half the haplotypes when the sample has fewer
  than 50. ``selection.moving_garud_h`` gives the same warning.
* ``min_complete_haplotypes`` sets the Garud statistics and
  ``haplotype_count`` to NaN in every window below that count. Only
  ``windowed_analysis`` applies it and the warning; the lower-level
  ``windowed_statistics_fused`` returns the column and leaves the check to
  you:

.. code-block:: python

   df = windowed_analysis(h_clean, window_size=50_000,
                          statistics=['garud_h12'],
                          min_complete_haplotypes=25)

``mu_ld`` takes its haplotype groups from the complete haplotypes of each
half-window in the same way, so a half with few complete haplotypes biases
it too. The column and the warning cover only Garud's H and
``haplotype_count``.

Missing calls spread evenly at a high rate have no good fix. With
independent missing calls at rate ``m``, a haplotype is complete over
``L`` sites with probability ``(1 - m)^L``: at 1% missing over 400 sites,
fewer than 2% of haplotypes are complete, and the site filter removes
nothing. ``missing_data='exclude'`` drops every site with a missing call,
which at that rate with 200 haplotypes is about 87% of sites. Smaller
windows keep more complete haplotypes but change the statistic. Garud's H
expects phased haplotypes, and phased haplotypes from imputation tools
usually have no missing calls.

HaplotypeMatrix and GenotypeMatrix Utilities
--------------------------------------------

The same utilities are available on both ``HaplotypeMatrix`` and
``GenotypeMatrix`` -- substitute ``gm`` for ``h`` below if you are
working with diploid genotypes.

.. code-block:: python

   # Detect and count missing data
   missing_per_site = h.count_missing(axis=0)
   missing_per_sample = h.count_missing(axis=1)

   # Filter by missing data frequency
   h_clean = h.filter_variants_by_missing(max_missing_freq=0.1)

   # Summary statistics
   summary = h.summarize_missing_data()

Accessible Site Masks
---------------------

Genome accessibility masks (from BED files) define which sites are
callable in a sequencing experiment. This matters for normalization:
if only 60% of a region is accessible, per-base diversity estimates
should divide by the accessible base count, not the total span.

pg_gpu integrates accessibility masks into ``HaplotypeMatrix`` and
``GenotypeMatrix`` as a non-destructive filter. When a mask is set,
the ``haplotypes`` and ``positions`` properties transparently return
only variants within accessible regions. The original data is preserved
and the mask can be swapped or removed at any time.

.. code-block:: python

   from pg_gpu import HaplotypeMatrix

   h = HaplotypeMatrix.from_vcf("data.vcf.gz")
   print(h.num_variants)  # e.g. 50,000

   # Attach a mask -- only variants in accessible regions are visible
   h.set_accessible_mask("accessibility.bed", chrom="3L")
   print(h.num_variants)  # e.g. 42,000 (filtered)

   # n_total_sites is automatically set to the accessible base count
   print(h.n_total_sites)  # e.g. 30,000,000

   # Masks can also be set at load time
   h = HaplotypeMatrix.from_vcf("data.vcf.gz",
                                 accessible_bed="accessibility.bed")
   h = HaplotypeMatrix.from_zarr("data.zarr", region="3L:1-10000000",
                                  accessible_bed="accessibility.bed")

   # Remove the mask to restore all variants
   h.remove_accessible_mask()
   print(h.num_variants)  # back to 50,000

**Key behaviors:**

* ``set_accessible_mask()`` is non-destructive and returns ``self``
  for chaining. It automatically sets ``n_total_sites`` to the count
  of accessible bases.

* The mask covers the union of the BED's extent and the matrix's
  ``[chrom_start, chrom_end]`` range, so BED accessible bases that
  fall outside the variant range (common for variants-only VCFs) are
  not silently dropped. ``n_total_sites`` always equals the full BED
  accessible-base count.

* ``get_span('accessible')`` returns the accessible base count, used
  for per-base normalization. This matches the denominator used by
  ``allel.sequence_diversity(is_accessible=...)``.

* A BED whose contig names differ from the data's only by a leading
  ``chr`` or by case (``chr2L`` and ``2L``) still matches by name, with
  a ``ContigNameWarning``.

* The mask stays on CPU and uses a lazy prefix-sum for O(1) range
  queries, so windowed analysis over many windows is efficient.

* A mask given to ``from_zarr`` as ``accessible_bed`` works the same
  whether the data is loaded all at once or streamed in pieces, and for
  both ``HaplotypeMatrix`` and ``GenotypeMatrix``. Streaming applies the
  mask to each piece as it arrives, so you get exactly the same numbers
  either way.

Site Count Properties
---------------------

After a mask is attached (or ``include_invariant=True`` was passed at
load time), three properties decompose the analysis universe:

* ``n_callable_sites`` -- alias for ``n_total_sites``; the BED span when
  masked. A VCF or store loaded with ``include_invariant=True`` has a
  record for each called base, and the loader makes the record
  positions its accessible mask, so this is the count of called bases
  (only those in the BED, if ``accessible_bed`` is given too). Each
  window then divides by its own called bases.
* ``n_segregating_sites`` -- polymorphic sites in the matrix (at least
  two distinct alleles present among the non-missing haplotypes).
* ``n_invariant_sites`` -- ``n_callable_sites - n_segregating_sites``;
  may include implied invariants outside the matrix when the VCF was
  variants-only.

These satisfy ``n_callable_sites == n_segregating_sites + n_invariant_sites``.
Note that ``num_variants`` is the *physical* matrix row count and is
generally not equal to either ``n_segregating_sites`` (which excludes
monomorphic rows) or ``n_callable_sites`` (which can include implied
invariants).

.. code-block:: python

   h.set_accessible_mask("accessibility.bed", chrom="3L")
   h.n_callable_sites          # e.g. 30,000,000 (BED total)
   h.n_segregating_sites       # e.g. 1,200,000  (polymorphic in matrix)
   h.n_invariant_sites         # e.g. 28,800,000 (callable - segregating)
   h.num_variants              # whatever rows are physically present

* ``get_subset()`` and ``get_population_matrix()`` read from the
  filtered properties, so child matrices automatically contain only
  accessible variants.

**Interaction with missing data modes:**

Accessibility masks and missing data modes are complementary. The mask
controls *which variants are visible* (a site-level filter based on
genome quality), while ``missing_data`` controls *how missing genotypes
at visible sites are handled* (a sample-level concern). Both can be
active simultaneously:

.. code-block:: python

   h = HaplotypeMatrix.from_vcf("data.vcf.gz",
                                 accessible_bed="mask.bed")
   pi = diversity.pi(h)  # uses accessible mask + per-site valid counts

Span Normalization
------------------

Rate estimators (pi, theta_w, dxy, etc.) accept a ``span_normalize``
parameter that controls *how results are expressed*. This is orthogonal
to missing data handling.

``span_normalize`` accepts ``True`` or ``False``:

* ``True`` (default): auto-detect the best denominator. If an accessible
  mask is set, divides by the accessible bases in
  ``[chrom_start, chrom_end]``. Otherwise, if ``n_total_sites`` is set,
  divides by it. Otherwise divides by the genomic span (1-based
  inclusive, ``chrom_end - chrom_start + 1``).
* In ``windowed_analysis``, each window uses the same order: the
  accessible bases in the window; else the window's share of
  ``n_total_sites``, in proportion to its length (the shares of windows
  that tile the region add up to ``n_total_sites``); else the window
  length. Every engine uses this rule, and the ``n_accessible`` column
  of the result holds that denominator for each window. A per-base
  statistic times ``n_accessible`` is not always the raw sum. See the
  rescale rule below. For raw sums, pass ``span_normalize=False``.
* The per-base value, for windows and for the scalar functions, is
  rescaled by ``n_variants / n_qualifying``, where a site qualifies
  when it has enough calls for that statistic: at least 2 calls for
  pi and theta (in each population for da), at least 1 call in each
  population for dxy. The value is NaN when there are variants but
  none qualifies, or when ``'exclude'`` removes every variant.
* ``False``: return raw sum (used internally by composite statistics like
  Tajima's D, and by advanced users who need custom normalization).

.. code-block:: python

   # Per base pair (default -- auto-detects best denominator)
   pi = diversity.pi(h)

   # With accessible mask: auto uses accessible bases
   h.set_accessible_mask("mask.bed", chrom="3L")
   pi = diversity.pi(h)  # per accessible base, automatically

   # Raw sum (no normalization)
   pi_raw = diversity.pi(h, span_normalize=False)

Test statistics (Tajima's D, Fay-Wu's H, FST) do not accept
``span_normalize`` -- they are dimensionless by definition.

SFS Projection
--------------

When samples are missing at different sites the per-site sample size
varies, which complicates statistics that are sensitive to sample size
(notably theta estimators). *Hypergeometric projection* re-expresses an
observed SFS as the SFS that would have been seen if every site had
been called in exactly ``target_n`` randomly chosen samples. The
projection is unbiased and lets you build a single, comparable SFS from
data with mixed sample sizes -- and to compare populations that were
sequenced to different depths. ``FrequencySpectrum`` supports it
following Marth et al. (2004) / the implementation used in
:math:`\partial a \partial i` (Gutenkunst et al. 2009):

.. code-block:: python

   from pg_gpu.diversity import FrequencySpectrum

   fs = FrequencySpectrum(h, population="pop1")
   fs_proj = fs.project(target_n=50)   # project down to n=50
   pi_proj = fs_proj.theta("pi")        # any theta on the projected SFS

Component-Level Access
----------------------

For advanced use cases (e.g., custom windowed aggregation), raw pairwise
difference and comparison counts are available via separate functions:

.. code-block:: python

   from pg_gpu.diversity import pi_components
   from pg_gpu.divergence import dxy_components

   # Within-population: (total_diffs, total_comps, total_missing, n_sites)
   diffs, comps, missing, n = pi_components(h.haplotypes)
   pi_manual = diffs / comps

   # Between-population: (total_diffs, total_comps, n_sites)
   pop1_haps = h.haplotypes[h.sample_sets['pop1']]
   pop2_haps = h.haplotypes[h.sample_sets['pop2']]
   diffs, comps, n = dxy_components(pop1_haps, pop2_haps)
   dxy_manual = diffs / comps

Best Practices
--------------

1. **Use include mode** (default) for most analyses. It uses all
   available data at each site and is unbiased under MCAR.

2. **Use exclude mode** when you need all samples to be comparable
   at exactly the same sites (e.g., for certain LD analyses or when
   missingness is non-random).

3. **Use FrequencySpectrum** for theta estimators and neutrality tests
   when you want proper handling of variable sample sizes via group-by-n
   or SFS projection.

4. **The default ``estimator='auto'`` picks per input**: the unbiased
   ``sigma_d2`` estimator on a ``HaplotypeMatrix``, the dosage
   correlation (``rogers_huff``) on a ``GenotypeMatrix``, and plain
   ``r2`` on a pre-computed array. Pass ``estimator='r2'`` explicitly
   if you want the classical naive estimator everywhere (e.g. for
   backward comparison with older results).

5. **Check missingness patterns** before analysis with
   ``summarize_missing_data()`` and consider filtering sites with
   very high missing rates.

Example Workflow
----------------

.. code-block:: python

   from pg_gpu import HaplotypeMatrix, diversity, divergence
   from pg_gpu.windowed_analysis import windowed_analysis

   # Load data with accessible mask
   h = HaplotypeMatrix.from_zarr("data.zarr", region="3L:1-10000000",
                                  accessible_bed="accessibility.bed")

   # Inspect missing data
   summary = h.summarize_missing_data()
   print(f"Missing: {summary['missing_freq_overall']:.1%}")

   # Filter extreme missingness
   h = h.filter_variants_by_missing(max_missing_freq=0.5)

   # Scalar statistics (auto-normalized by accessible bases)
   pi = diversity.pi(h, population="pop1")
   tajd = diversity.tajimas_d(h, population="pop1")
   dxy = divergence.dxy(h, 'pop1', 'pop2')
   fst = divergence.fst_hudson(h, 'pop1', 'pop2')

   # Windowed analysis (accessible mask propagates per-window)
   df = windowed_analysis(h, window_size=50_000,
                          statistics=['pi', 'theta_w', 'tajimas_d',
                                      'fst', 'dxy'],
                          populations=['pop1', 'pop2'])
