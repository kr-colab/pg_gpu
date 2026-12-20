Changelog
=========

v0.2.1
------

This release stores every genotype matrix as 8-bit integers, which cuts the
memory and time of statistics on data loaded from a tree sequence. No result
changes.

Bug fixes
~~~~~~~~~

* ``HaplotypeMatrix`` and ``GenotypeMatrix`` store their codes as int8,
  the type every loader and kernel uses, whatever array they are given
  (#486). ``from_ts`` used to keep tskit's int32 genotype matrix, four
  times the memory: at 100,000 haplotypes and 107,000 sites, 43 GB on
  the GPU in place of 10.7 GB, which slowed every statistic and could run
  out of GPU memory. It now decodes the tree sequence straight into int8,
  which is also faster, and ``device='GPU'`` uploads only the int8
  matrix. An integer or boolean array passed to either constructor or
  array setter is cast to int8 after a check that every code fits; a
  float array raises ``TypeError``. ``xpehh`` and ``ehh_decay`` no longer
  copy the whole matrix to convert it.

Documentation
~~~~~~~~~~~~~

* The Read the Docs build installs CuPy as a prebuilt CUDA 12 wheel with
  the CUDA libraries it loads (``cupy-cuda12x[ctk]``). CuPy 14.3.0 no
  longer compiled on the build host, so the hosted documentation had
  stopped updating after v0.1.0 (#483, #484).

v0.2.0
------

This release fixes many bugs found since 0.1.0, and some results
change. If you compare with results from 0.1.0, read
`Results that change even for two-allele data`_ first.

The main changes:

* Sites with more than two alleles are handled correctly throughout,
  and a statistic that needs two-allele sites says how many it drops
  (``BiallelicOnlyWarning``).
* ``HaplotypeMatrix`` records its ``ploidy``, ``phased`` and
  ``polarized`` state. A statistic that depends on phase or on the
  ancestral allele warns when the matrix is not marked, and
  ``from_vcf`` and ``from_zarr`` take ``ancestral=`` to polarize.
* ``windowed_analysis`` gives each population its own columns and
  applies ``missing_data='exclude'`` to each statistic's own
  populations. Its engines no longer copy the matrix, and the LD and
  distance statistics hold one window, tile or block at a time.
* ``moments_ld.compute_ld_statistics`` now defaults to
  ``use_genotypes=True``, as moments does.

Polarize by an ancestral-allele tag
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

pg_gpu reads allele code 0 as the ancestral allele, and a VCF gives code
0 to REF. ``HaplotypeMatrix.from_zarr`` and ``HaplotypeMatrix.from_vcf``
now take an ``ancestral`` argument (typically ``'AA'``, but any INFO tag
in the VCF may be used) and recode each site so that
code 0 is the allele that the tag names; ``HaplotypeMatrix.polarize``
does the same for an array of ancestral alleles or allele codes. The
statistics that read a derived state (the unfolded SFS, ``theta_h``,
``theta_l``, Fay and Wu's H, Zeng's E, ``max_daf``, the sign of ``ihs``
and ``nsl``) are then correct on data whose REF is not ancestral.

* At a site whose ancestral allele is an ALT allele, that allele's code
  and code 0 change places, so a multiallelic site keeps its other codes.
* A site with no known ancestral allele (an empty value, or one that is
  none of the site's alleles, such as ``.`` or ``N``) is dropped, with an
  ``UnknownAncestralWarning`` that gives the count. The accessible mask
  and the span do not change, so per-base statistics still divide by
  bases that include the dropped sites.
* A lower-case (low-confidence) value counts as known;
  ``ancestral_lowercase_known=False`` makes it unknown. Of a value in the
  Ensembl form (``A|||``), the part before the first ``|`` counts.
* ``from_zarr`` needs a VCZ store with ``variant_<tag>`` and
  ``variant_allele``, as ``vcf_to_zarr`` writes, and works on the eager
  and the streaming path. A store from ``to_zarr`` has neither array and
  raises.
* The ancestral state must be set explicitly for polarized statistics to
  be correct. The genotype loaders do not take ``ancestral=``.

``HaplotypeMatrix`` has a ``polarized`` flag, and derived-state statistics warn without it
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HaplotypeMatrix.polarized`` records whether allele code 0 is the
ancestral allele at every site. It is ``False`` by default and from
``from_vcf``, and ``True`` from ``from_ts``, from a load with
``ancestral=`` and from ``polarize``. ``set_polarized()`` and the
``polarized=`` argument of the loaders declare it for data whose REF
already is ancestral. Every subset and copy keeps it, ``to_zarr`` saves
it, and ``from_zarr`` gives it back (eager and streaming). See
:doc:`polarization`.

* **Behavior change.** The statistics whose value changes when the
  ancestral and a derived allele change places emit an
  ``UnpolarizedDataWarning`` on a matrix that is not marked: ``theta_h``,
  ``theta_l``, ``fay_wus_h``, ``normalized_fay_wus_h``, ``zeng_e``,
  ``zeng_dh``, ``max_daf``, ``daf_histogram``, ``singleton_count``,
  ``neutrality_tests``, the unfolded ``sfs`` and ``joint_sfs`` with
  their scaled and projected forms, ``ihs``, ``nsl``,
  ``genetic_relatedness`` with ``polarised=True``,
  ``FrequencySpectrum``, and ``diversity_stats``, ``windowed_analysis``,
  ``WindowedAnalyzer`` and the fused engines when such a statistic is
  asked for. One call warns once. The values do not change.
* ``utils/genome_scan.py`` takes ``--ancestral TAG``.
* ``polarize``, and a load with ``ancestral=``, raise on data that are
  marked polarized when the recode would move code 0. A second call
  with the same codes used to change the codes back with no error.

``HaplotypeMatrix`` has a ``ploidy``, and haploid data round-trip through Zarr
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HaplotypeMatrix.ploidy`` is the number of rows per sample: 2 (the
default; sample ``i`` is rows ``2i`` and ``2i + 1``) or 1 (each row is
one sample). The constructor takes ``ploidy=``, the attribute can be
assigned, and every subset and copy keeps it. A ``ploidy=1`` matrix
always counts as phased, since each row is one chromosome.

* ``to_zarr`` writes the store with the matrix's ploidy. It used to pair
  rows ``2i`` and ``2i + 1`` whatever the matrix held: an odd number of
  rows failed with a broadcast error, and an even number of haploid rows
  gave a store whose sample axis and sample names disagreed. It now
  raises a ``ValueError`` when the rows do not make whole samples or
  when ``samples`` does not name each of them. ``GenotypeMatrix.to_zarr``
  makes the same check on its names and raises on a genotype above 2,
  which it used to write as a homozygote.
* ``HaplotypeMatrix.from_zarr`` reads a haploid store (a ploidy axis of
  1, which is what bio2zarr writes for haploid calls) into a
  ``ploidy=1`` matrix, on the eager and the streaming path. It used to
  refuse one. ``GenotypeMatrix.from_zarr`` still refuses it, and a VCF
  with haploid calls is still refused by ``from_vcf``.
* ``from_ts`` gives ``ploidy=1`` for a tree sequence with no individuals
  or with one sample node per individual, and takes ``ploidy=`` to
  declare the layout.
* ``get_population_matrix`` with a row list that does not make whole
  individuals (one gamete of each, or an odd count) gives a ``ploidy=1``
  subset, so ``to_zarr`` on it writes one sample per row and the genotype
  conversion raises on it.
* ``heterozygosity_observed`` and ``inbreeding_coefficient`` take their
  ``ploidy`` from the matrix by default (``ploidy=None``; it was 2).
* ``load_pop_file`` raises a ``ValueError`` when the sample names do not
  fit the rows at the matrix's ploidy.
* **Behavior change.** ``GenotypeMatrix.from_haplotype_matrix`` (and so
  genotype-mode LD on a ``HaplotypeMatrix``), ``heterozygosity_observed``,
  ``inbreeding_coefficient`` and ``fst_weir_cockerham`` (scalar and
  windowed) raise a ``ValueError`` on a ``ploidy=1`` matrix. They used to
  pair unrelated haploid rows into individuals with no error. This
  reaches a matrix from ``from_ts`` on a tree sequence with no
  individuals; if its adjacent rows are the two copies of one sample,
  pass ``ploidy=2`` to ``from_ts`` or set ``matrix.ploidy = 2``.

Phase-dependent statistics warn on unphased data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Added ``phased`` attribute to ``HaplotypeMatrix`` (which defaults to 
``False``). This tracks whether the haplotypes in the matrix 
represent true phased haplotypes or not. Each loader exposes a 
``phased`` keyword argument: ``from_vcf`` defaults to ``False``,
``from_zarr`` to the flag that ``to_zarr`` saved in the store (``False``
for any other store, since no loader infers phase from the calls), and
``from_ts`` to ``True``. A phased matrix also writes
``call_genotype_phased``, the VCZ field for phase. It is possible to
call ``set_phased()`` or ``set_unphased()`` to change it after
construction.

Statistics that depend on phased haplotypes emit an
``UnphasedDataWarning`` when given a ``HaplotypeMatrix`` with 
``phased=False``. These include Garud's H, iHS, XP-EHH, nSL, 
haplotype counts and diversity, haplotype r² and D, distance 
statistics between haplotypes, PCA and local PCA on haplotypes, and the
windowed scans that request any of these. Each call warns once and it 
names an unphased alternative where one exists. For
``garud_h``, ``pairwise_diffs``, the ``dist_*`` moments, ``zns`` and
``omega``, the unphased alternative is to pass a ``GenotypeMatrix``.
One small wrinkle: ``moments_ld.compute_ld_statistics`` with
``vcf_file=`` and ``use_genotypes=False`` now loads the VCF as phased, 
just to avoid the unphased data warning. See :doc:`phasing` for the full
list  of statistics and how to silence the warning.

Because ``from_vcf``, ``from_zarr``, the raw ``HaplotypeMatrix(...)``
constructor, and ``GenotypeMatrix.to_haplotype_matrix`` all give
``phased=False``, going forward all code that uses phased data without 
explicitly marking it as phased will start to see this warning. Load 
with ``phased=True`` or call ``set_phased()`` after loading.

Sites with more than two alleles are now handled correctly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Statistics used to lump every alternate allele into one "non-reference"
group. That is fine when a site has two alleles and wrong when it has
three or four. Each allele is now counted on its own, which is what
``tskit`` does. See :doc:`multiallelic` for what this means in
practice.

**If your data only has two alleles per site, nothing here changes your
results**, except where the next section says so.

* Diversity and frequency spectra: :math:`\pi`, ``theta_w`` /
  ``theta_h`` / ``theta_l``, ``tajimas_d``, ``fay_wus_h``, ``zeng_e``,
  ``segregating_sites``, ``singleton_count``,
  ``heterozygosity_expected``, and every SFS function.
  ``segregating_sites`` now counts mutations rather than variable
  sites, so a site with three alleles counts as 2. ``theta_w`` and
  Tajima's D use that count too.
* Divergence: ``dxy``, ``da``, ``fst_hudson``, ``fst_nei``,
  ``fst_weir_cockerham``, and ``pbs``. Added ``fst_tskit``, also
  available as ``fst(method='tskit')``.
* Admixture: ``patterson_f2`` and ``patterson_f3``. Added
  ``patterson_f4``. ``patterson_d`` only works on two-allele sites and
  now says so.
* Selection: ``ihs`` and ``nsl`` score each alternate allele against
  the reference separately, so they return one column per alternate
  allele when a site has more than two. ``min_maf`` now applies to each
  allele's own frequency. The promotion is matrix-wide: one site with a
  third allele anywhere makes the whole return two-dimensional, so
  ``plt.plot(pos, ihs)`` and ``np.argmax(ihs)`` change meaning; filter
  with ``restrict_to_biallelic`` first for the flat scan. A matrix with
  no alternate allele at all returns all ``NaN``.
* Distances: pairwise distances count how many sites two haplotypes
  differ at, instead of doing arithmetic on the allele numbers.
  ``decomposition.pairwise_distance`` uses the same count.
* Relatedness: added ``genetic_relatedness``, which matches
  ``tskit``'s function of the same name, including its ``proportion=True``
  default; ``polarised`` stays ``False`` by default, since a haplotype
  matrix has no ancestral state to assume one allele is derived. Under
  missing data, a pair's sum is rescaled to the full analyzed column count
  from the columns it actually shares, so it does not shrink with that
  pair's own call rate; a pair with no column called in both is NaN. With
  ``proportion=False``: an analysis with no column at all is 0.0, and NaN
  when the span is unmeasurable. With ``proportion=True``: NaN whenever no
  site segregates, whether or not any column exists.
* Windowed analysis: every windowed statistic now gives the same answer
  as running the plain function on that window's variants.
* LD statistics operate on only sites with two present alleles, but allow
  arbitrary integer coding. This is a break from parity with ``moments.LD``,
  which restricts to sites with ``{0, 1}`` coding only.
  ``pairwise_r2`` keeps its full square shape and returns dropped sites
  as ``NaN`` rows and columns, ``windowed_r_squared`` drops their pairs
  from its bins, and ``locate_unlinked`` returns ``False`` for them.
  ``moments_ld.compute_ld_statistics`` computes its heterozygosity
  terms on the same site set and 0/1 recoding as its LD sums, so both
  halves of the output describe the same sites.

Results that change even for two-allele data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Read this section if you are comparing against older pg_gpu results.

* Every ``windowed_analysis`` result has a new column, ``n_accessible``,
  after ``n_variants``. It is the window's base count, the denominator of
  the per-base statistics in that window: the accessible bases when the
  matrix has a mask, else the window's share of ``n_total_sites``, else
  the window length. Use it to filter windows with too little accessible
  sequence. ``LocalPCAResult.windows`` and the dict that
  ``windowed_statistics_fused`` returns have it too. Code that reads the
  statistic columns by position must move by one column.
* ``windowed_analysis`` with two or more populations returns one column
  for each population for every single-population statistic, named
  ``<statistic>_<population>`` (``pi_pop1``, ``pi_pop2``,
  ``garud_h1_pop1``, ...). It used to return one bare column that held
  the first population only, or the per-population columns, by
  ``missing_data`` mode and by the other statistics in the request. A
  request that reads ``df['pi']`` with two populations must now read
  ``df['pi_pop1']``. With one named population the columns keep the
  bare name on every window type; ``snp`` windows used to add the
  population there.
* Under ``missing_data='exclude'``, a windowed statistic now uses the
  sites where its own populations have no missing call: ``pi`` of
  ``pop1`` looks at ``pop1`` only, ``fst`` of ``pop1`` and ``pop2`` at
  both. This is what the scalar functions do. Before, a request with a
  two-population statistic could compute ``pi`` on the sites complete in
  both populations, so ``pi`` changed with the other statistics in the
  request. ``n_variants`` is one column for each window, and with two or
  more populations it counts the sites complete in every named
  population.
* Haplotype identity with missing calls has one rule on every path.
  ``garud_h``, ``moving_garud_h``, the windowed Garud's H columns,
  ``haplotype_count``, ``haplotype_diversity``,
  ``diplotype_frequency_spectrum`` and ``mu_ld`` used to treat ``-1`` as
  a wildcard with first-match grouping. That grouping depended on row
  order and merged haplotypes that share no called site, so H1 went up.
  The windowed engine instead treated ``-1`` as one more allele, so
  almost every haplotype was distinct and H1 went down. Now the complete
  haplotypes (no missing call) set the distinct haplotypes, and EM
  splits each incomplete haplotype across the complete ones it matches
  at its called sites. This gives the maximum-likelihood frequencies when
  calls are missing completely at random, and does not depend on row
  order. An incomplete haplotype that matches no complete one is a
  distinct haplotype of its own. A window with no complete haplotype returns NaN.
  Values change on any data with missing calls; data with no missing
  calls is unchanged. See :doc:`missing_data`. The windowed
  ``haplotype_count`` column is now float64, since a window can be NaN.
* ``moving_garud_h`` with ``missing_data='exclude'`` dropped every site
  with a missing call from the whole matrix before it tiled the windows,
  so windows moved and the window count could shrink. Windows now stay
  on the full variant grid and each drops only its own missing sites,
  the same as ``windowed_analysis``.
* Haplotype rows now follow one order everywhere: sample ``i`` owns rows
  ``2i`` and ``2i + 1``. ``from_ts`` already used this order, while
  ``from_vcf`` and ``from_zarr`` grouped all of the first gametes ahead of
  the second ones. Statistics that reconstruct individuals -- ``ibs``,
  ``grm``, ``fst_weir_cockerham``, ``heterozygosity_observed``,
  ``GenotypeMatrix.from_haplotype_matrix``, and genotype-mode LD -- now
  read the same order the loaders write, so their values change for data
  loaded from VCF or zarr. Statistics that treat rows as independent
  gametes are unaffected, as long as the same rows are selected.
  ``sample_sets`` built by ``load_pop_file`` now lists ``2i`` and
  ``2i + 1`` for each member, and hand-written index lists that assumed
  the previous order need updating.
* Region strings now include their end position, matching samtools,
  tabix, and bcftools: ``region='X:1-1000000'`` keeps a variant at
  1,000,000, and ``'X:500-500'`` names one position. The zarr loaders,
  ``ZarrGenotypeSource``, and ``allel_zarr_to_vcz`` used to stop one
  base short, so a variant on the window edge went missing;
  ``from_vcf`` reads through tabix and was already inclusive.
  ``materialize(region=(left, right))`` is now a closed interval too --
  it keeps a variant sitting exactly on ``right``, matching the loader
  convention. Windowed-analysis windows remain half-open, and
  ``pg_gpu.zarr_io.parse_region`` still turns a region string into that
  half-open ``(start, stop)`` form. Every loader also takes the other
  samtools forms now: ``'X'`` selects a whole chromosome from a
  multi-contig store, ``'X:1000'`` runs from a position to the chromosome
  end, and thousands separators (``'X:1,000-2,000'``) are allowed.

* ``from_zarr`` now reports ``chrom_start`` / ``chrom_end`` as the
  requested region, matching ``from_vcf``: ``region='X:1-1000000'`` gives
  ``chrom_start=1`` and ``chrom_end=1000000`` for both ``HaplotypeMatrix``
  and ``GenotypeMatrix``, on the eager and streaming paths. With no
  ``region`` the bounds stay the first and last variant position (also as
  ``from_vcf`` does). The loaders used to set the bounds to the first and
  last variant even when a region was given, so a span-normalized
  statistic over a region used a denominator that stopped at the variant
  hull; it now covers the whole requested region. A streaming
  ``accessible_bed`` mask is likewise resolved over the full region rather
  than the variant span, so its accessible-base denominator changes to
  match.
* ``windowed_analysis`` on a streaming matrix now returns a row for every
  window in the requested region, including windows with no variants
  (reported with ``n_variants=0``), instead of dropping empty chunks. The
  streaming result now matches the eager path row-for-row over the same
  region. One caveat: a non-empty window whose sites are all missing under
  ``missing_data='exclude'`` is currently reported the same way as a
  genuinely empty window; distinguishing the two (e.g. zeros vs. NaN) is a
  possible follow-up.
* Row lists are validated at assignment and at resolution: assigning
  ``sample_sets`` and passing a row list as a population argument both
  raise ``ValueError`` for out-of-range or duplicated rows instead of
  silently producing wrong numbers. The statistics that pair rows into
  individuals (``fst_weir_cockerham``, ``heterozygosity_observed``,
  windowed ``fst_wc``, and ``GenotypeMatrix.from_haplotype_matrix``)
  warn when a list does not carry each sample's two rows adjacently;
  gamete statistics accept any list, as before. An empty set also
  raises -- a population must name at least one row, matching tskit --
  and ``load_pop_file`` drops a population with no member in the matrix
  instead of storing it empty. Duplicates are a hard error, so
  bootstrapping over individuals by repeating rows in a set is not
  possible; resample windows or blocks instead.
* Streaming matrices follow one row space end to end: a stream's
  ``sample_sets`` and ``materialize(sample_subset=...)`` both speak
  haplotype rows on a haplotype stream and individual rows on a genotype
  stream, so ``materialize(sample_subset=stream.sample_sets[pop])``
  works on either class. This changes what a genotype stream's
  ``sample_subset`` means: it took haplotype columns before and takes
  individual rows now, so callers that passed columns must halve their
  values. The genotype stream's sets previously held
  haplotype columns that indexed past its individual axis. Assigning
  ``sample_sets`` on a stream validates like the eager classes, and pop
  files validate once at stream construction.
* Windowed ``fst_wc`` now gives the same estimate as
  ``divergence.fst_weir_cockerham``. It used to treat the data as haploid
  and lump every alternate allele together, so it returned a different
  number from the plain function on the same variants. Expect windowed
  values to move: the old ones were off by a small fixed amount, which is
  under a few percent once FST is above about 0.02 and much larger when
  FST is near zero. The plain function is unchanged.
* Frequency spectra: sites where nothing varies no longer contribute,
  folded spectra are returned as ``float64`` rather than integers, and
  ``joint_sfs_folded`` returns a full ``(n1 + 1, n2 + 1)`` grid folded
  by the site's overall minor allele.
* ``pca`` and ``randomized_pca`` now take haplotypes and give every
  allele its own column. The old diploid behavior is now
  ``pca_dosage`` / ``randomized_pca_dosage``, which take a
  ``GenotypeMatrix``. The ``scaler`` argument is gone, and each
  function raises a ``TypeError`` on the wrong matrix type.
  ``pca`` accumulates its Gram over variant chunks when the standardized
  matrix would not fit in GPU memory, so the exact decomposition runs at
  any matrix size.
  ``local_pca`` and ``lostruct`` changed the same way. They no longer
  match the R ``lostruct`` package number for number -- the eigenvalue
  scale differs -- though the component directions still agree closely,
  so plots and outlier detection are unaffected. Window eigenvectors
  are sign-aligned against the previous window, so individual entries
  can flip sign relative to older output, and ``LocalPCAResult`` no
  longer carries a ``scaler`` field.
* ``grm`` and ``ibs`` now require a ``GenotypeMatrix`` and reject
  haplotypes. ``grm(GenotypeMatrix, population=...)`` used to raise an
  error and now works.
* Windowed ``daf_hist`` is now a histogram normalized to sum to 1, and
  windowed ``mu_sfs`` divides by the number of variable sites.
* These statistics now return NaN when they are undefined. Before, they
  returned 0.0, which looks like a real value:

  - ``zns``: no pair of sites has a defined value;
  - ``omega``: fewer than five sites have a defined value, or no
    partition has a positive cross-partition LD sum;
  - ``mu_ld``: fewer than two segregating sites, or no haplotype;
  - ``mu_sfs``: no variable site;
  - ``mu_var``: a window length that is not positive;
  - ``haplotype_diversity``: fewer than two haplotypes.

  ``max_daf(missing_data='exclude')`` returned ``-1.0``, not even a
  plausible-looking real value, when no site was complete; it is NaN now.
  The windowed engines (``windowed_analysis``, ``windowed_statistics_fused``,
  ``windowed_statistics_fused_chunked``) had the same gap one level up: a
  window whose sites were all excluded gave ``0.0`` rather than NaN,
  indistinguishable from a window with no variant to begin with. Both now
  agree with the scalar function.

  With the default ``sigma_d2`` estimator, ``zns`` and ``omega`` leave
  out a pair that they cannot estimate (fewer than four haplotypes
  called at both sites, or a pi2 estimate of 0). Before, ``zns`` counted
  a pair with a pi2 estimate of 0 as 0, and ``omega`` counted every such
  pair as 0. ``mu_ld`` now uses the segregating sites only,
  as RAiSD does. Monomorphic sites no longer move its split point, so
  its value changes for data that contains invariant sites.
  ``zx`` is NaN when one of its ZnS terms is NaN.

  The windowed columns change the same way. The windowed ``zns``,
  ``omega``, ``mu_ld`` and ``dist_*`` columns skipped every window with
  fewer than four variants. Now a window with one to three variants
  gets the value that the scalar function gives for its variants.
* The scalar ``max_daf(missing_data='include')`` now needs at least two
  calls at a site to count it, matching ``pi``, ``theta_w``, and both
  windowed engines, which already worked this way. A single stray call
  of the derived allele used to be enough to set the whole-region value
  to that call's own frequency, as high as 1.0; it now takes the best
  value among sites with their own pair, the same answer the windowed
  path already gave.
* In ``windowed_statistics``, ``singletons`` now counts only alternate
  alleles seen once (it used to also count reference alleles seen
  once), and ``segregating_sites`` counts mutations.
* ``dxy(span_normalize=False)`` and ``da(span_normalize=False)`` return
  the raw sum, matching every other statistic. They used to divide by
  the number of sites.
* ``fst_hudson``, ``fst_tskit``, ``da``, and ``pbs`` were biased upward
  under missing data when a population had only one call at a site: the
  site counted toward the between-population term without counting
  toward that population's own within-population term, inflating Hb
  relative to Hw. A site now needs its own pair (at least two calls) in
  both populations to count toward any of these, in every engine
  (scalar, windowed, and the fused kernels). ``dxy`` is unaffected -- it
  has no within term to stay aligned with, so it keeps needing only one
  call per side. A population with a single haplotype can no longer
  produce a defined ``fst_hudson``/``da``/``pbs`` value against anything,
  since it never has its own pair; NaN where data allowed a number
  before.
* Scalar ``mu_var`` divides by ``get_span()``, the length that ``pi``
  uses. It used to divide by ``chrom_end - chrom_start``, one base short
  of the inclusive region, and it ignored an accessible mask. With or
  without a mask, or with ``n_total_sites``, it now agrees with windowed
  ``mu_var``.
* The bp window grid now covers the base at ``chrom_end``. When
  ``chrom_end - chrom_start`` was a multiple of ``step_size``, a variant at
  ``chrom_end`` was in no window; a 1-bp trailing window now holds it, and
  a one-variant matrix with no bounds gets one window on every engine.
  Bounds are inclusive, so a half-open ``chrom_end`` (one past the last
  base) now adds an empty 1-bp window.
* With ``n_total_sites`` set and no mask, the scatter engines gave each
  window a share of ``n_total_sites`` over ``chrom_end - chrom_start``
  bases, one short of the inclusive region. They now divide by
  ``chrom_end - chrom_start + 1``, so the shares add up to
  ``n_total_sites``.
* With ``n_total_sites`` set and no mask, each windowed engine divided a
  window by a different number: the scatter engines by the window's
  share of ``n_total_sites``, the fused and chunked engines by the window
  length, and the per-window fallback by the ``n_total_sites`` of the
  whole region (so its per-base values were too low by about the number
  of windows). Every engine now uses the share, in proportion to the
  window length, for ``bp``, ``snp`` and ``regions`` windows. The shares
  of windows that tile the region add up to ``n_total_sites``, the
  denominator of the scalar function. Windowed values from the fused,
  chunked and fallback engines change for such a matrix.
* ``include_invariant=True`` (``HaplotypeMatrix.from_vcf``,
  ``GenotypeMatrix.from_vcf``, ``GenotypeMatrix.from_zarr``) now makes
  the record positions the accessible mask, so each window divides by
  its own called bases. The streaming ``GenotypeMatrix.from_zarr`` path
  used to ignore the flag, so ``streaming='auto'`` gave a different
  denominator when the data did not fit in memory; both paths now build
  the same mask. ``n_total_sites`` is the count of distinct
  called positions (a split multiallelic site counts once), and only
  those inside ``accessible_bed`` when one is given. With the mask,
  ``ihs`` and ``xpehh`` scale gaps by their called fraction, not by
  ``gap_scale``.
* ``GenotypeMatrix.from_vcf`` set its region bounds from the records it
  kept after dropping multiallelic ones, so a multiallelic first or last
  record shortened the region. The bounds now span every loaded record,
  as in ``HaplotypeMatrix.from_vcf``.
* ``ihs`` and ``xpehh`` read a matrix's accessible mask as if it
  started at position 1. A mask that starts elsewhere (a region load, or
  a BED that does not start at the first base) gave each gap the
  accessible count of the wrong bases. They now use the mask's offset.
* ``get_subset_from_range`` with a range that starts before the
  accessible mask does shifted the subset's mask, so it marked the wrong
  bases accessible. The subset's mask now keeps its own start.
* ``get_subset_from_range`` on a matrix with ``n_total_sites`` and no
  mask dropped ``n_total_sites``, so the subset divided by its length.
  It now gets its share of ``n_total_sites``, by the rule the windowed
  engines use, so a windowed value equals the plain function on the
  window's range.
* Streaming chunks and ``materialize`` slices got neither the stream's
  accessible mask (``materialize``) nor its ``n_total_sites`` (both).
  Each now gets the mask, or else its share of ``n_total_sites``, so a
  streamed value equals the eager one. ``windowed_analysis`` on a stream
  that has a mask now ignores ``accessible_bed``, as it does on an eager
  matrix; it used to put the BED over the stream's mask.
* A bool ``is_accessible`` array has element 0 at position 1, as in
  scikit-allel, for ``ihs``, ``xpehh``, ``windowed_statistics_fused`` and
  ``windowed_statistics_fused_chunked``. The windowed functions read
  element 0 as position 0, one base off from ``ihs`` and ``xpehh``.
* The biallelic and segregating filters keep the parent matrix's
  chromosome bounds. The old filter moved the bounds to the first and
  last surviving variant, which quietly changed the denominator of any
  span-normalized statistic computed afterwards.
  ``exclude_missing_sites`` (and so every statistic under
  ``missing_data='exclude'``) and ``filter_variants_by_missing`` follow
  the same rule and also keep the accessibility mask: filtering sites
  changes neither the chromosome extent nor which bases are
  accessible.
* ``decomposition.pairwise_distance`` supports ``euclidean``,
  ``sqeuclidean``, and ``cityblock``. Other metrics now raise
  ``NotImplementedError``, and passing a ``GenotypeMatrix`` raises a
  ``TypeError``.
* ``pairwise_r2`` and ``ld_statistics.r2_matrix_diploid`` return
  ``NaN`` instead of ``0`` for a pair whose r-squared is undefined -- a
  site where nothing varies; for diploid dosages that includes an
  all-heterozygous site -- with either estimator. Reductions over a
  stored matrix need
  ``nanmean`` or friends now.
* ``windowed_analysis`` with exactly two populations names the
  two-population columns the same way on every path (``fst_hudson``);
  the non-fused fallback used to suffix them
  (``fst_hudson_pop1_pop2``).
* ``fst_weir_cockerham`` with a population holding a single row
  returns 0 (after the unpaired-rows warning) where it used to fall
  back to a haploid estimate. One row is half an individual and gives
  the diploid analysis no within-population variance to estimate.

* Undefined two-locus LD pairs are now NaN, not 0.0. A DD, Dz or
  ``pi2`` pair with too few samples called at both sites has no
  estimate. The per-pair functions and the CUDA kernels returned 0.0
  for it, so it read as a real zero and lowered any mean over the
  pairs; in the genotype path one such pair could also make a whole
  distance bin NaN. Every implementation now returns NaN for such a
  pair. The binned means of ``compute_ld_statistics`` skip it and divide
  by the count of defined pairs, and the sums that ``moments_ld`` gives
  to moments leave it out.
* ``ld_statistics.pi2`` now returns the symmetric statistic for every
  index pattern. It averaged its terms for the ``(i, i, k, k)`` pattern
  but returned one raw term for the others, so one function gave
  different kinds of value by pattern. ``pi2`` does not change when its
  two loci, or the two populations at one locus, change places, so it
  now averages its terms over those swaps. The two-population pipeline
  uses patterns whose terms are equal, so its values do not change.
* **Behavior change.** ``moments_ld.compute_ld_statistics`` now defaults
  to ``use_genotypes=True``, the default of
  ``moments.LD.Parsing.compute_ld_statistics``. It defaulted to
  ``False``, so changing only the import between moments and pg_gpu
  changed the estimator, from genotype counts to haplotype counts, with
  differences up to about 119% in the Dz statistics. Pass
  ``use_genotypes=False`` for the haplotype estimator.

``GenotypeMatrix.from_vcf`` takes ``region=`` and ``samples=``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``GenotypeMatrix.from_vcf`` had neither, unlike ``HaplotypeMatrix.from_vcf``:
selecting one contig or a sample subset meant pre-filtering the VCF with an
external tool first. It now accepts both, with the same semantics as
``HaplotypeMatrix.from_vcf`` (``region`` is samtools-style and needs a
bgzipped, tabix-indexed VCF; the chromosome bounds come from the region
when one is given, else from the first and last loaded record). Without
``region=``, a multi-contig VCF raises ``ValueError``, as in
``HaplotypeMatrix.from_vcf``.

``moments_ld.compute_ld_statistics`` takes ``region=``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``compute_ld_statistics`` passes its new ``region=`` to whichever loader
it uses for ``vcf_file=``, so a multi-contig VCF no longer needs
subsetting with an external tool first. No effect with
``haplotype_matrix=``/``genotype_matrix=``.

Bug fixes
~~~~~~~~~

* ``FrequencySpectrum`` double-counted a site whose reference allele is
  absent from the sample: with two alternates present and neither of
  them allele 0, ``pi`` and ``watterson`` (and so Tajima's D) treated
  both as derived relative to a reference that was not there, inflating
  the result. Such a site is now dropped instead, the same way a true
  three-or-more-allele site already was, with the combined count in one
  ``BiallelicOnlyWarning``; see :ref:`fs-biallelic-only`. ``theta_h``,
  ``theta_l`` and the eta estimators no longer cover a dropped site,
  where they previously did, so they can differ from the scalar
  functions on data that has one.
* A VCZ store with a mixed-ploidy sample set (haploid and diploid
  samples, e.g. males and females on the X) could load with no error on
  either path. The eager path's ``check_diploid_encoding`` only caught a
  sample whose calls were entirely haploid; a sample with some
  genuinely diploid calls and some haploid calls padded with bio2zarr's
  ``-2`` fill value (e.g. a male's diploid PAR alongside his padded
  hemizygous X) loaded with no error on either path, each padded call
  counted as a half-missing diploid call, doubling the haplotype count
  and biasing every statistic. ``check_diploid_encoding`` now raises for
  any ``-2`` in the data, not only a wholly-haploid sample, so the eager
  path also rejects stores it previously loaded silently; the streaming
  path (``from_zarr(..., streaming="always")``) checks each chunk as it
  is read and raises the same way. Affects both ``HaplotypeMatrix`` and
  ``GenotypeMatrix``.
* ``moments_ld.compute_ld_statistics`` ignored ``accessible_bed`` when
  the input was a ``haplotype_matrix`` or a ``genotype_matrix``, and
  returned the unmasked statistics with no error; only the VCF path read
  the BED. The BED is now the mask of the matrix for the call, and the
  matrix is as it was afterwards. A matrix that already has a mask
  raises ``ValueError``. A new ``chrom`` argument names the contig of a
  BED with more than one, because a matrix does not name its own.
* ``plot_joint_sfs`` with ``clip_endpoints=True`` (the default) dropped
  all of row 0 and column 0. Only two cells of a joint SFS are
  monomorphic, ``[0, 0]`` and ``[n1, n2]``; the rest of row 0 and column
  0 holds the sites that are polymorphic in one population only, so the
  default plot hid every private polymorphism. It now leaves only the
  two monomorphic cells blank and draws the whole grid, with each tick
  at the centre of its allele count (the old plot was one count off). A
  new ``folded`` argument is for a folded spectrum: no cell is left
  blank, because a fold of each axis puts the fixed differences in
  ``[0, 0]``, and the axes are labelled as minor allele counts.
* The log colour scale of ``plot_joint_sfs`` started at 1, so the cells
  below 1 of a projected or scaled spectrum all took the lowest colour.
  It now runs from the smallest to the largest positive cell.
* ``plot_windowed`` and ``plot_windowed_panel`` raised a NumPy reduction
  error for a result with no window; they now draw empty axes.
  ``plot_windowed_panel`` raises a ``ValueError`` that names the cause
  when the results have no ``start`` column, which is what
  ``windowed_analysis`` returns when it has no window, or no statistic
  to plot.
* ``distance_stats.dist_moments`` (and ``dist_var``, ``dist_skew``,
  ``dist_kurt``) gave a variance near 1e-33 and a skewness of rounding
  noise for some samples in which every pairwise distance is the same
  (for example three distances of 0.1): the mean of equal values can
  round away from them. It now finds equal distances by their range and
  returns exactly ``(0.0, 0.0, 0.0)``.
* ``dist_moments`` copied every pairwise distance to the host and
  computed the moments there with NumPy. The distances now stay on the
  GPU and six scalars come to the host. A call takes about 1 ms for 100
  to 1,000 haplotypes, where it took 1 ms at 100 and 35 ms at 1,000. The
  windowed ``dist_var``, ``dist_skew`` and ``dist_kurt`` gain with it: a
  scan of 1,000 windows went from 24 s to about 1 s with 1,000
  haplotypes. The values agree to rounding.
* ``pairwise_diffs_haploid`` and ``pairwise_diffs_diploid`` raise
  ``TypeError`` for a matrix of the other class. They raised
  ``AttributeError``.
* Four defects in ``pg_gpu.plotting``. Every plot function now takes a
  CuPy array; ``plot_pairwise_ld`` raised ``TypeError`` on the output of
  ``HaplotypeMatrix.pairwise_r2()``, the input that its docstring names.
  ``plot_joint_sfs`` raised ``ValueError`` at draw time for a spectrum
  with no positive cell (for example when one population is
  monomorphic) or with a NaN cell; it now leaves those cells blank and
  draws the plot. ``plot_ld_decay`` with an
  int ``bins`` left the pair at the largest distance out of the last
  bin; that bin is now closed on the right, as in ``np.histogram``.
  ``plot_ld_decay`` raised a NumPy reduction error for empty input or
  when every r-squared is NaN; it now raises a ``ValueError`` that says
  so, and it drops a pair with a NaN distance.
* ``xpnsl`` and ``xpehh`` with ``missing_data='exclude'`` dropped a site
  for a missing call anywhere in the matrix, not only in ``pop1`` or
  ``pop2``, so a missing call in a population neither function reads
  removed a site it should have kept, shifting the scores at every
  other site too. Both now filter on ``pop1`` and ``pop2`` only, as
  every other two-population statistic does.
* ``ihs`` and ``xpehh`` with ``map_pos`` and ``missing_data='exclude'``
  cut ``pos`` to the complete sites but left ``map_pos`` at its
  original length, which raised ``IndexError`` with the default gap
  settings and gave wrong gaps with ``gap_scale=None, max_gap=None``.
  ``map_pos`` is now cut the same way; a ``map_pos`` that does not have
  one entry per variant before the cut now raises a ``ValueError`` that
  names it.
* ``sfs.fold_sfs`` paired bin ``i`` with bin ``n - 1 - i`` instead of
  bin ``n - i``. For an even ``n`` -- every diploid sample size -- this
  never read the top bin, merged the middle bin into its neighbor, and
  returned ``n // 2`` bins instead of ``n // 2 + 1``; ``fold_joint_sfs``
  made the same error on each even axis. Odd ``n`` was already correct.
  Both now return the correct bins and shape for every ``n``; ``fold_sfs``
  applied to ``sfs()`` now agrees with ``sfs_folded`` on biallelic data.
  scikit-allel's own ``fold_sfs``/``fold_joint_sfs`` have the same
  even-``n`` error, so they are no longer used as a reference there.
* ``theta_l``, ``normalized_fay_wu_h``, ``zeng_e`` and ``zeng_dh`` were
  computed by one windowed engine only, so a ``windowed_analysis``
  request that mixed one of them with a statistic of another engine (a
  Garud statistic, ``mean_nsl``, ``zns``, ...) raised an error, and so
  did ``snp`` windows. Every windowed engine now computes them, with the
  scalar function's value on each window, so they can be mixed with any
  other statistic and used with every window type. The per-window
  fallback also computes ``theta_h``, ``fay_wu_h`` and ``max_daf`` now,
  so ``snp`` windows accept them. Which engine serves a request under
  ``missing_data='exclude'`` does not change.
* ``diversity_stats`` now accepts ``zeng_dh``.
* ``ld_statistics.dd`` and ``ld_statistics.pi2`` raised
  ``AttributeError`` when ``n_valid`` was a tuple of per-population
  arrays and the statistic was for one population. ``dd`` between two
  populations read the tuple by position, not by population index, so
  with three or more populations a pair such as ``(1, 2)`` used the
  sample sizes of populations 0 and 1 and gave a wrong value. A tuple,
  an ``(N, P)`` array and one ``(N,)`` array now give the same value in
  ``dd``, ``dz`` and ``pi2``, and ``dd_within``, ``r``, ``r_squared``
  and ``d_prime`` read each form for the first population. A tuple with
  no entry for a requested population now raises ``IndexError``; ``dz``
  and ``pi2`` took that population's size from its counts.
* The SFS functions on a ``StreamingHaplotypeMatrix`` had two errors.
  Over a region with no variants, ``sfs``, ``sfs_folded``, ``joint_sfs``
  and ``joint_sfs_folded`` returned ``None``, and their scaled forms
  returned ``[nan]`` or raised; each now returns zeros of its usual
  shape. ``sfs_folded_scaled`` with ``population=`` raised
  ``NotImplementedError``; it now returns the eager value.
* ``average_patterson_f3`` and ``average_patterson_d`` raised
  ``ZeroDivisionError`` in two undefined cases. When the jackknife
  standard error is exactly 0 (for example, all sites monomorphic), ``z``
  is now NaN or an infinity, as in scikit-allel. When
  ``missing_data='exclude'`` leaves no site, both return NaN for the
  estimate, the standard error and ``z``, with empty block arrays.
* Under ``missing_data='exclude'``, the fused and scatter windowed
  engines copied every complete site into a new matrix before they
  started. The chunked
  engine runs when the matrix does not fit on the GPU twice, so a request
  could run out of memory under ``'exclude'`` at sizes where ``'include'``
  worked. The engines now keep an index of the kept sites and gather
  through it, one chunk at a time, so ``'exclude'`` needs about the
  memory of ``'include'``. The scatter engines keep the complete sites'
  entries of their per-site allele counts. The allele-cap filter uses the same index, so
  the kernels' input no longer needs a filtered copy either. Results do
  not change. After an allele cap, ``mu_sfs``, ``daf_hist`` and
  ``het_expected`` gather one block of kept sites at a time.
* Under ``missing_data='exclude'``, with ``n_total_sites`` set and no
  chromosome bounds or mask, the fused engines and the two-population
  scatter engine took each window's share of ``n_total_sites`` over the
  span of the complete sites, while the window grid and the
  single-population scatter engine use the span of every site. When the
  first or last site had a missing call, the engines disagreed. All now
  use the span of every site.
* ``windowed_analysis`` raised ``Unknown statistic`` when a request
  mixed statistics that no single engine computes, even for
  ``n_variants`` (a column of every result) and ``n_singletons``
  (another name for ``singletons``). Naming ``n_variants`` no longer
  sends a request to the per-window fallback, and ``n_singletons`` and
  ``singletons`` are one statistic on every engine, with the column named
  as requested. So ``['n_variants', 'pi']`` now gives the same rows as
  ``['pi']``, empty windows included. A mix that still has no single
  engine (for example ``theta_l`` with ``zns``) raises a ``ValueError``
  that names the engine of each statistic; a misspelled name says
  ``Unknown statistic`` for every window type.
* The per-window fallback of ``windowed_analysis`` (used under
  ``missing_data='exclude'`` for most statistics, for ``snp`` windows,
  and for requests the fast engines cannot serve) skipped a window or
  region with no variant, while the scatter and fused engines gave it a
  row, so the rows of a request depended on the engine. The fallback now
  gives every window a row, with the values the other engines give an
  empty window (for example ``pi`` 0.0, ``tajimas_d`` NaN). A custom
  statistic gets NaN on a window with no variant, without a call; on
  any other window it is called with the unfiltered window, as before.
  With two or more populations, its empty rows also use the
  per-population column names, as its other rows do. The fallback now
  computes every statistic on each empty window (about 1 to 3 ms per
  window), so a fallback scan with many empty windows takes longer.
* ``diversity_stats``, ``divergence_stats`` and ``compute_ld_statistics``
  check the requested names before they compute anything, and the
  ``Unknown statistic`` error names every unknown name, not only the
  first.
* A scalar statistic given a streaming matrix failed deep inside with a
  bare ``AttributeError`` (no attribute ``device``), which did not say
  what to do. Every function that needs the whole matrix in memory now
  raises ``NotImplementedError`` that points to ``windowed_analysis``
  for a genome scan and to ``.materialize(region=(lo, hi))`` for a
  sub-region. ``mu_var``, which returned a value on a stream, now
  rejects one too: the stream's variant count ignores its accessible
  mask, while its span reads it. ``pca_dosage``,
  ``randomized_pca_dosage`` and ``sigma_d2_geno`` raise the same error
  in place of a ``TypeError`` about the matrix class.
* ``pairwise_diffs_diploid`` (and so ``dist_moments`` on a
  ``GenotypeMatrix``) raised ``TypeError`` for a population given as a
  list of rows. It now selects rows as the haploid path does.
* ``windowed_analysis`` with ``missing_data='exclude'`` raised
  ``Unknown statistic`` for ``zns``, ``omega``, ``mu_ld``, ``mu_var``,
  ``mu_sfs``, ``daf_hist``, the ``snp_dist_*`` and ``dist_*``
  statistics, and ``mean_nsl``. It also raised for ``theta_h``,
  ``singletons``, ``fay_wu_h`` and ``max_daf`` when they were requested
  with a Garud statistic, or with two populations and no two-population
  statistic. These requests now use the fused engine, which keeps only
  the sites with no missing call in the rows the request reads. Called
  directly, ``windowed_statistics_fused`` and
  ``windowed_statistics_fused_chunked`` ignored ``'exclude'`` for every
  statistic except the Garud family and ``omega``; they now apply it to
  every statistic. Under ``'exclude'``, ``n_variants`` now counts only
  the complete sites on every path; a Garud-only request and the
  per-window fallback counted every site. Called with a two-population
  statistic and no ``pop1`` or ``pop2``, the fused engines raised
  ``TypeError`` under ``'exclude'``; they now raise the same
  ``ValueError`` as under ``'include'``.
* ``windowed_analysis`` raised ``TypeError`` when a population was given
  as a list of rows and the request took the per-window fallback (for
  example ``['pi', 'garud_h1']`` with ``missing_data='exclude'``). The
  fallback now accepts row lists and names their columns as it names
  the columns of a named population.
* ``tally_gpu_haplotypes`` and ``tally_gpu_haplotypes_two_pops`` gave
  wrong counts on complete data when more than 127 haplotypes carried
  the alternate allele at both sites of a pair. The pair count used an
  ``int8`` matrix product, which wraps above 127. The tally now uses
  ``float32``, which is exact up to 2^24 haplotypes, also with
  ``CUPY_TF32=1``, and ``float64`` above that. Both methods also counted
  raw allele codes, so ``{0,2}`` and ``{1,2}`` codings gave wrong
  counts. They now recode each site to a 0/1 indicator first, as
  ``windowed_r_squared`` does. Counts are ``int32`` on every path.
  ``tally_gpu_haplotypes_two_pops_with_missing`` no longer loops over
  pairs in Python. ``tally_gpu_haplotypes_two_pops`` now looks for
  missing calls only in the two populations, so missing data in a third
  population no longer turns ``n_valid1`` and ``n_valid2`` into arrays.
* ``pairwise_r2`` and the naive ``r2`` estimator behind ``zns``/``omega``
  computed the joint 11-frequency over the pairwise-complete sample but
  each site's own frequency over its separate, larger marginal sample,
  biasing ``D`` and ``r2`` under structured missing data with
  ``missing_data='include'``. Both frequencies now come from the same
  pairwise-complete sample. The diploid dosage-correlation path
  (``_r2_matrix_diploid``, reached by ``zns``/``omega`` on a
  ``GenotypeMatrix`` with ``estimator='r2'``) had the same bug in its
  continuous form -- mean/variance from each site's own marginal valid
  set instead of the pair's jointly-valid individuals -- and is fixed
  the same way.
* ``omega`` and ``zns`` mishandled a single pair left undefined by the
  fix above (both sites otherwise fine, just no -- or locally
  degenerate -- jointly-valid sample): the NaN propagated through
  ``omega``'s prefix sum and collapsed results to ``0.0``, and both
  statistics divided by a closed-form pair count that assumed every
  pair was defined. Both now count only their actually-defined pairs,
  in the full-matrix path and in ``zns``'s tiled naive-``r2`` path
  (``_zns_tiled``/``_zns_from_precomputed``).
* ``get_population_matrix`` returned a subset with no sample names and no
  QC ``fields``. It now keeps both: per-variant fields keep every variant
  of the subset, and per-genotype fields and ``samples`` keep the
  population's individuals. On a ``HaplotypeMatrix`` that works only when
  the population's rows pair into whole individuals (sample ``i`` at rows
  ``2i`` and ``2i + 1``); otherwise the subset drops them and warns.
  ``samples`` or a per-genotype field that does not hold one entry per
  individual is also dropped with a warning, since picking by individual
  would mislabel it. ``metadata=False`` skips the copy.
* ``zeng_dh``, scalar and windowed, returned 0.0 ("no sweep") when
  Tajima's D or Fay & Wu's H was undefined because of too few
  segregating sites. It now returns NaN in that case.
* ``diversity_stats`` returned NaN for ``fay_wus_h`` with fewer than three
  segregating sites, a gate meant only for the variance-based tests. It
  now matches ``fay_wus_h``.
* ``FrequencySpectrum.neutrality_test`` used the sample size with the
  most sites for the Achaz variance. It now uses the harmonic mean of the
  per-site sample sizes, as ``tajimas_d``, ``normalized_fay_wu_h`` and
  ``zeng_e`` do, so it matches them under missing data.
* ``FrequencySpectrum.theta`` raises ``ValueError`` for a custom weight
  vector whose length is not ``n + 1``; it used to cut the vector to fit.
  ``FrequencySpectrum.project`` warns, with a count, when it leaves out
  sites that have fewer valid haplotypes than the target.
* The two-population distance statistics (``snn``, ``dxy_min``,
  ``gmin``, ``dd``, ``dd_rank`` and ``distance_based_stats``) used raw
  difference counts, and a pair can only differ at the sites both
  haplotypes call. So under missing data a haplotype with many missing
  calls looked close to everything and could set ``dxy_min``. Each
  pair's count is now scaled to all sites (``pairwise_distance_matrix``
  returns the scaled values), and a pair with no site in common is
  skipped. ``dd`` now takes pi from the same distances, so it matches
  ``distance_based_stats``; before, the two disagreed under missing data.
  Results on data with no missing call are unchanged.
* A pair with no site called in both samples gets NaN, not 0.0, from
  ``pairwise_diffs`` (haploid and diploid),
  ``decomposition.pairwise_distance`` and ``relatedness.ibs``.
  ``dist_var``, ``dist_skew`` and ``dist_kurt``, and their windowed
  columns, skip these pairs; a moment is NaN when missing data leaves
  too few defined pairs for it.
  ``pcoa`` raises ``ValueError`` on a NaN distance. ``lostruct`` gives a
  window that ``pc_dist`` cannot compare (too few variants, or no
  variation) a NaN ``mds`` row; before, such a window made ``pcoa`` fail
  with ``LinAlgError``. ``lostruct`` now raises ``ValueError`` when fewer
  than two windows can be compared, or when corners are requested and
  the MDS has fewer than two dimensions.
* ``grm`` divided every pair by the dataset-wide count of called,
  polymorphic SNPs instead of that pair's own jointly-called count, so an
  individual's relatedness (including to itself) shrank with its own
  missing-call rate. It now divides each pair by its own count, and gives
  NaN for a pair with no jointly-called polymorphic SNP, and for the
  whole matrix when no SNP is polymorphic (before, both were 0.0). Values
  on data with no missing call are unchanged.
* ``pbs`` counted a population's own diversity at a site where another
  population in the pair had no data, which pulled that pair's FST down;
  a single such site could change the sign of PBS. PBS now uses, for all
  three FSTs, only the sites where all three populations have data, so the
  three branches describe the same loci. Sites where every population has
  at least one call are unchanged.
* ``garud_h`` on a ``GenotypeMatrix`` ignored ``missing_data``, and
  ``windowed_analysis`` with a Garud's H statistic or ``haplotype_count``
  under ``missing_data='exclude'`` raised ``Unknown statistic``. Both now
  apply ``missing_data``.
* ``fst_hudson``, ``fst_weir_cockerham``, ``fst_tskit``, and ``fst_nei``
  returned ``0.0`` for an undefined ratio (no site with data in both
  populations) while every windowed engine already used ``NaN`` for the
  same case; they now return ``NaN`` too.
* Several ``HaplotypeMatrix``/``GenotypeMatrix`` methods that subset or
  convert a matrix by variant (``get_subset``, ``get_subset_from_range``,
  ``restrict_to_biallelic``, ``restrict_to_segregating``,
  ``exclude_missing_sites``, ``filter_variants_by_missing``,
  ``from_haplotype_matrix``, ``to_haplotype_matrix``) dropped ``samples``
  and/or ``fields`` on the result instead of carrying/slicing them as
  ``filter`` already did. All now match ``filter``.
* Windowed ``fst_wc`` could only be computed by the fused CUDA kernel
  (``missing_data='include'``) or a slow per-window scalar loop
  (``'exclude'``), since nothing exposed Weir-Cockerham's per-site
  decomposition for the vectorized scatter engine to reuse. It now shares
  that decomposition with the scalar function and runs through the same
  fast scatter path as the other two-population statistics under both
  modes.
* ``da``, and the windowed scatter engine's ``fst``/``fst_hudson``, computed
  their within-population terms independently of the other population
  instead of restricting every term to sites where both populations have
  data (as ``fst_hudson`` and the fused kernel already did), so they gave
  the wrong answer whenever one population was entirely missing at a site.
  All three now share one site set, matching the fused kernel.
* ``fst_tskit`` summed its within-population term over every site with no
  such restriction at all, so it could count a site's within-population
  diversity toward Hw even where the other population had no data there
  to compare against. It now shares the same site set as ``fst_hudson``.
* Windowed Garud's H made three float64 copies of the haplotype matrix
  (109 GB each for 2,940 haplotypes across 4.7 million sites) and, for
  a Garud-only request, a transposed int8 copy on top. Each window is
  now hashed straight from the int8 matrix, in batches sized to free
  GPU memory, and Garud-only scans skip the transposed copy.
* A window with no variants borrowed the next window's first variant
  and reported its Garud H; a grid whose windows all lay past the last
  variant raised ``IndexError``. Such a window now reports one
  haplotype (``garud_h1``, ``garud_h12`` and ``garud_h123`` of 1,
  ``garud_h2h1`` of 0, ``haplotype_count`` of 1) on tile and sliding
  grids alike.
* Windowed Garud's H sorted each window's haplotypes in shared memory
  and left every haplotype past the 2,048th unsorted, so haplotype
  counts and H statistics were wrong for larger cohorts, and the kernel
  failed outright past 3,072 haplotypes. The sort now runs in global
  memory with no limit on the haplotype count.
* ``haplotype_diversity``, ``haplotype_count``, ``garud_h`` and
  ``moving_garud_h`` no longer make a float copy of the matrix; they
  share the exact haplotype hash of the windowed scan.
  ``moving_garud_h`` rejects windows outside the matrix instead of
  reading past it.
* Windowed ``tajimas_d``, ``normalized_fay_wu_h``, ``zeng_e``, and
  ``zeng_dh`` computed their null variance from the nominal haplotype
  count instead of the harmonic mean of per-site valid counts the scalar
  functions use, so values diverged from the scalar reference under
  missing data. All four windowed engines now use the same per-window
  effective sample size the scalar functions do.
* The fused engine's ``tajimas_d`` built a temporary proportional to the
  window-overlap depth times the variant count, large enough to run out
  of memory on large, deeply overlapping window grids; it and the fused
  ``theta_w`` now come from a small per-window accumulator computed
  inside the kernel itself, and agree with the scalar reference under
  missing data (previously only ``tajimas_d``'s variance term did).
* ``HaplotypeMatrix.pairwise_r2`` and ``windowed_r_squared`` rejected
  ``estimator='auto'`` -- the default name for the LD estimator
  everywhere else -- with an "unknown estimator" error. They accept it
  now (it means ``'r2'`` there), sharing the one estimator resolver.
* ``mu_ld`` and the ``rogers_huff_r`` family raised a bare
  ``AttributeError``/``TypeError`` on a streaming matrix; they now give
  the same "call ``materialize``" message ``zns``/``omega`` do.
* ``diversity_stats`` listed the Achaz eta-family estimators (``eta1``,
  ``eta1_star``, ``minus_eta1``, ``minus_eta1_star``) as available but
  raised ``Unknown statistic`` when asked for them. It now computes them
  through the per-allele scalar path, giving the same values as
  ``FrequencySpectrum.theta`` on both biallelic and multiallelic data.
* ``zns`` and ``omega`` accepted ``estimator='rogers_huff'`` on a
  ``HaplotypeMatrix`` and silently computed naive ``r2`` instead. They
  now pair adjacent haplotypes into 0/1/2 dosages and compute the
  dosage correlation.
* ``zns`` and ``omega`` reject an estimator their input cannot compute:
  the estimator names raise on a pre-computed r² array
  (``estimator='auto'`` there means ``r2``, as documented), and a
  streaming matrix gets a clear error pointing at ``materialize``.
* ``zns`` under the default ``sigma_d2`` estimator silently ignored
  ``missing_data='exclude'`` and returned the ``include`` result,
  because the estimator was smuggled through the ``missing_data``
  argument. ``exclude`` is now applied before the estimator on every
  path, matching ``omega``.
* ``zns`` and ``omega`` on a ``GenotypeMatrix`` scored sites with no
  dosage variance -- monomorphic sites, and all-heterozygous sites --
  as r^2 = 0 instead of undefined, which diluted ZnS and inflated
  omega. Both statistics now drop those sites, as the haplotype path
  already did.
* ``patterson_d`` kept sites where one of the four populations had no
  called gametes, treating the missing population as frequency 0, which
  can flip D's sign. Such sites are now excluded from both the
  numerator and denominator (num = den = 0), matching scikit-allel,
  which returns nan there. ``moving_patterson_d`` and
  ``average_patterson_d`` share the fix. ``missing_data='exclude'`` was
  already correct.
* ``HaplotypeMatrix.from_ts`` laid out rows in ``ts.samples()`` order and
  assumed each individual's two nodes were adjacent there. tskit does not
  promise that (``simplify`` renumbers samples freely), so on a reordered
  tree sequence every statistic that rebuilds individuals from adjacent
  rows (``fst_weir_cockerham``, ``heterozygosity_observed``,
  ``GenotypeMatrix.from_haplotype_matrix``) was silently wrong. Rows now
  follow the individuals, so individual ``i`` owns rows ``2i`` and
  ``2i + 1`` whatever the sample order; ordinary msprime output is
  unchanged.
* ``divergence.zx`` computed each of its three ZnS values on a different
  site set, because ``zns`` drops the sites that are multiallelic within
  the matrix it is handed. The whole matrix is now restricted to
  biallelic sites before any ZnS is computed, and one
  ``BiallelicOnlyWarning`` reports the count.
* Pairwise distances treated a missing genotype as if it were a
  reference homozygote, so a missing call could count as a difference.
  Missing data is now skipped on both sides of the calculation.
* ``GenotypeMatrix.from_zarr`` ignored ``accessible_bed`` when
  streaming, so streaming ``grm`` and ``ibs`` silently used every
  variant while the non-streaming path filtered correctly. Both now
  apply the mask, and results agree exactly.
* The three ``GenotypeMatrix`` loaders disagreed about which sites to
  keep and how to build genotype values, so the same data could give
  different matrices. They now share one definition. Sites showing only
  alleles ``0`` and ``2``, or only ``1`` and ``2``, are kept rather
  than dropped, and sites where nothing varies are kept too.
* ``moments_ld.compute_ld_statistics`` ran out of GPU memory for three
  and four populations: the automatic pair-chunk size assumed the work
  per pair grew in proportion to the number of populations, but the
  number of LD statistics grows faster (3, 15, 45, 105 for one to four
  populations), so it chose a chunk several times too large. The
  estimate now scales with the statistic count.
  ``compute_ld_statistics`` also gained ``chunk_size`` and
  ``available_memory_bytes`` arguments to override the estimate; they do
  not change results, only memory use.
* ``windowed_analysis`` ignored ``window_type='regions'`` or ``'snp'`` and ``regions``
  kwarg for statistics that went to the scatter or fused paths; only the
  fallback used them. Now ``window_type`` defaults to ``'bp'`` and if
  ``'regions'`` or ``'snp'`` is specified, it is sent to the proper engines. An error is
  raised if no engine can compute the requested set of statistics or if
  ``regions`` is not passed alongside ``window_type='regions'`` and vice-versa.
  An error is raised when ``window_type='snp'`` or ``'regions'`` for a
  ``StreamingHaplotypeMatrix``.
* ``fay_wus_h`` and the ``fay_wus_h`` key of ``diversity_stats`` gave
  NaN for a region with no variants, while windowed ``fay_wu_h`` and
  ``FrequencySpectrum.fay_wu_h`` gave 0.0. H is a difference of two thetas
  that are both 0 there, and it has no variance term, so every path now
  gives 0.0. ``normalized_fay_wus_h`` and ``zeng_dh`` stay NaN.
* ``zns`` and ``omega`` on a ``GenotypeMatrix`` with
  ``missing_data='exclude'`` raised ``ValueError: genotypes cannot be
  empty`` when no site had a call for every sample, since the filtering
  step built a zero-column ``GenotypeMatrix`` and the constructor rejects
  that. They now give the same no-pair result (NaN) as every other
  undefined case there, without constructing the empty matrix.
* A BED file with more than one contig was merged into one mask when no
  contig was named, so other contigs' intervals counted as accessible
  bases of the data. Eager ``from_zarr`` now takes the store's contig (as
  streaming does), streaming ``windowed_analysis`` the stream's, and
  ``compute_ld_statistics`` the VCF's. Elsewhere (``set_accessible_mask``,
  eager ``windowed_analysis``), a multi-contig BED with no ``chrom`` raises
  ``ValueError``. A BED that names the contig differently, such as ``chr1``
  for the data's ``1``, is matched by name without ``chr`` and case, with a
  ``ContigNameWarning``. ``from_vcf`` and ``from_zarr`` with
  ``accessible_bed`` on data with more than one contig and no ``region``
  raise ``ValueError``; ``from_vcf`` used to take the first variant's
  contig and drop the other contigs' intervals.
* ``window_type='regions'`` now computes every windowed statistic. The theta
  estimators and neutrality tests (``theta_l``, ``zeng_e``, ``zeng_dh``,
  ``normalized_fay_wu_h``) and the per-site statistics (``mean_nsl``,
  ``daf_hist``, ``mu_sfs``) used to raise ``NotImplementedError`` for region
  windows; they are now served over regions by the scatter and fused engines.
  Those engines share one window-membership rule that maps each window to its
  contiguous variant range -- handling overlapping, nested or unordered
  regions -- so a region's values match a bp grid of the same windows.
* ``windowed_analysis`` ignored an unknown keyword argument when the
  scatter or fused engine served the request, so a misspelled name, or
  ``population=`` in place of ``populations=``, changed nothing and gave
  no error. It now raises ``TypeError`` for any name that no engine reads,
  whichever engine serves the request, and suggests the closest valid
  name. ``population``, ``k``, ``n_blocks``, ``batch_size`` and
  ``aggregate`` are valid only with ``local_pca`` or
  ``local_pca_jackknife``.
* Windowed ``mu_var`` gave NaN for a window with accessible bases but no
  variants, while the scalar ``mu_var`` gives 0.0 there. The fused engine
  (and the chunked engine, which shares its code for this statistic) now
  give 0.0 too, keeping NaN only for a window with no accessible base.
* ``daf_histogram`` on a ``GenotypeMatrix`` put monomorphic sites and
  sites with no valid call in bin 0, and ignored ``missing_data``, so
  ``'exclude'`` gave the same result as ``'include'``. A site with no
  present derived allele, or no call at all, now contributes nothing.
* ``daf_histogram`` and the windowed ``daf_hist`` counted a site fixed for
  the derived allele at frequency 1.0, in the top bin, while ``sfs``
  already left such a site out. A fixed-derived site now contributes
  nothing in both, matching ``sfs``.
* ``pi``, ``theta_w``, ``theta_h``, ``theta_l`` and the Achaz eta-family
  (``diversity_stats``'s ``eta1``, ``eta1_star``, ``minus_eta1``,
  ``minus_eta1_star``) silently treated a site where the population has
  fewer than two calls as invariant: the site added 0 to the raw sum but
  stayed in the span denominator, biasing the default per-base rate
  toward 0 under missing data. The raw sum is now rescaled to the sites
  where the population actually had two calls before the span divides it;
  the rate is NaN when variants exist but none qualifies, and 0.0 (as
  before) with no variants at all (``span_normalize=False`` is
  unaffected; it already returned the plain raw sum).
* Windowed ``pi``, ``theta_w``, ``theta_h`` and ``theta_l`` (the scatter
  engine) had the same per-window bias and now get the same rescale.
* ``dxy`` and ``da`` had the same bias: a site where a population lacked
  enough calls (one call each for ``dxy``, two for ``da``) added 0 to the
  raw sum but stayed in the span denominator. Both are now rescaled the
  same way, and ``dxy(per_site=True)`` gives NaN rather than 0.0 at a site
  where either population has no call.
* Windowed ``dxy``/``da`` (the scatter engine) had the same per-window
  bias and now get the same rescale.
* Windowed ``pi``, ``theta_w`` and ``theta_h`` (the fused CUDA engine, used
  when a request mixes one of these with a Garud's H statistic, a diploSHIC
  statistic, or ``mean_nsl``) had the same per-window bias and now get the
  same rescale.
* Windowed ``dxy``/``da`` (both fused CUDA engines) had the same per-window
  bias and now get the same rescale, using dxy's and da's own gates as the
  scatter engine does.
* ``fay_wus_h`` is a difference of two estimators, not a rate, and has no
  ``span_normalize`` parameter at the scalar level. Windowed ``fay_wu_h``
  divided it by the window span anyway, giving a value that depended on
  window size and didn't match the scalar. It is now the raw difference
  on every engine, matching ``diversity.fay_wus_h`` on the window's
  variants exactly, like the other neutrality tests. The scatter engine's
  ``zeng_dh`` reused the same span-divided value for its own H term and
  had the same bias; it is now the same raw difference too.
* ``zeng_dh`` combined Tajima's D with the raw, unnormalized H
  (``pi - theta_h``), whose scale depends on the sample's
  segregating-site count and isn't comparable across windows or
  datasets. It now combines D with the normalized H*
  (``normalized_fay_wus_h``), matching the statistic Zeng et al. (2006)
  actually uses in their joint test.
* ``HaplotypeMatrix.n_segregating_sites`` summed allele codes and called a
  site polymorphic when the sum fell strictly between 0 and the valid
  count, so a multiallelic site could be missed at some allele
  frequencies (and so could ``n_invariant_sites``, which is computed from
  it). It now counts a site as segregating when at least two distinct
  alleles are present among the non-missing haplotypes.
* ``pi``, ``theta_w``, ``theta_h``, ``theta_l``, ``dxy`` and ``da`` gave
  0.0, not NaN, when ``missing_data='exclude'`` removed every variant a
  matrix or window originally had. They now give NaN in that case, the
  same convention ``max_daf`` already used; 0.0 stays for a matrix or
  window with no variant to begin with. This covers the scalar
  functions, ``diversity_stats``'s theta/eta-family batch, and the
  scatter and fused windowed engines.
* ``patterson_f2``, ``patterson_f3`` (its ``T``) and ``patterson_f4`` gave
  0.0, not NaN, at a site where the estimate is undefined. They now give
  NaN there, matching scikit-allel. This changes ``average_patterson_f3``
  and ``moving_patterson_f3`` with ``normed=False``: their mean now skips
  those sites instead of counting them as 0, which had biased the mean
  toward 0. ``normed=True`` is unaffected, since its ratio of sums already
  excluded them.
* That same change let a block with no estimable site reach
  ``average_patterson_f3``'s ``normed=False`` jackknife as a block with a
  NaN value. Every other leave-one-out estimate still carried that NaN,
  so ``se``/``z`` came out NaN even though only one block out of many was
  uninformative. Such a block is now dropped from the jackknife
  resampling instead. Every other block still contributes its own
  unweighted mean, matching scikit-allel exactly whenever no block is
  fully undefined.
* ``divergence.zx``'s total ZnS term read every row of the matrix, not
  only ``pop1`` and ``pop2``, so a third population in ``sample_sets``
  changed the result. With ``missing_data='exclude'``, each of the three
  ZnS terms also excluded sites based only on its own rows, so a call
  missing in one population could be dropped from that population's term
  and the total but kept in the other population's term. The total term
  now reads only ``pop1`` and ``pop2``, and all three terms now share one
  site set, filtered once on the combined ``pop1`` + ``pop2`` rows.
* ``local_pca`` (every engine) and ``local_pca_jackknife`` decided a
  window's validity from its variant count before ``missing_data='exclude'``
  removed incomplete sites, so a window with no complete site got
  eigenvalues of 0, a ``sumsq`` of 0, and a degenerate unit-vector PC1
  instead of NaN. ``_local_pca_with_jackknife`` (used by
  ``lostruct(jackknife=True)`` and ``windowed_analysis``) also gated its
  jackknife on the one-hot column count rather than the variant count,
  which could disagree with ``local_pca_jackknife`` on the same window
  once a site's one-hot encoding spans more than one column. Both are
  now gated on the real number of complete sites. A window whose calls
  are all missing standardizes to zero one-hot columns while its site
  count still clears the gate, so all four window-processing paths now
  also treat that as invalid.
* ``local_pca_jackknife``, ``_local_pca_with_jackknife`` (``lostruct(jackknife=True)``
  and ``windowed_analysis``) silently gave a jackknife SE of 0.0 for
  ``n_blocks=1``: leaving out the only block empties every window, which
  standardizes to a valid-looking all-zero Gram instead of NaN.
  ``n_blocks < 2`` now raises ``ValueError``.
* ``windowed_analysis`` and ``WindowedAnalyzer`` raised ``TypeError`` for
  ``mean_r2`` or ``ld_decay`` unless the maximum distance was passed
  through ``custom_stat_kwargs``; the documented ``ld_max_distance``
  argument had no effect. ``ld_max_distance`` (default 10000) is now the
  distance both statistics use, overridable per-statistic with
  ``custom_stat_kwargs={'mean_r2' or 'ld_decay': {'max_distance': ...}}``.
  ``mean_r2``'s older ``max_dist`` spelling of this keyword is no longer
  accepted.
* ``HaplotypeMatrix.from_vcf`` loaded a VCF spanning more than one contig
  with no ``region=`` given, concatenating every contig's positions into
  one coordinate axis with no record of where one contig ends and the
  next begins. ``chrom_start``/``chrom_end`` then spanned the gap between
  contigs as if it were real sequence, so distance- and span-based
  statistics (pairwise LD, span-normalized rates, ``include_invariant``'s
  accessible mask, windowed analysis) could pair or window sites from two
  different chromosomes as if they were adjacent. It now raises
  ``ValueError`` without ``region=``, the same as ``from_zarr``.
* ``GenotypeMatrix.from_vcf`` had the same multi-contig gap; it now
  raises the same ``ValueError`` without ``region=``, checked before
  the biallelic filtering and dosage conversion so a rejected VCF does
  not pay for either.
* The fused engine's Garud's H columns (and ``haplotype_count``) took on
  the rest of a mixed request's site filter instead of judging
  completeness over their own population, so a request sharing a call
  with a two-population statistic (``fst``, ``dxy``, ``da``) could give
  a wrong Garud value whenever the other population had missing calls
  Garud's own population did not. Garud's H also silently dropped a
  site with an allele index of 8 or more under the fused kernels' shared
  cap, which its hash never needed. Both are gone: Garud's H now always
  judges completeness over its own population and reads every site
  regardless of allele count, on every request shape. A Garud-only
  request also no longer runs the allele-cap check at all, so it no
  longer wrongly warns that a site was excluded or undercounts
  ``n_variants`` for a site nothing in the request actually dropped.
* ``HaplotypeMatrix.from_zarr`` and ``GenotypeMatrix.from_zarr`` checked
  a flat scikit-allel store for more than one contig only when
  ``accessible_bed`` was given. Without a BED, they loaded every contig
  on one position axis. They now raise ``ValueError`` without
  ``region=`` on every layout, before any work on the genotype calls.
* On a flat scikit-allel store, ``region=`` selected variants by
  position only, so ``region='2:1-1000'`` also loaded contig 1's
  variants at those positions. A region that names a contig now selects
  by the store's CHROM column too, and raises ``ValueError`` for a
  contig that the column does not have. A bare ``'start-end'`` span
  still selects by position only.
* ``windowed_analysis`` under ``missing_data='exclude'`` sent some
  requests other than a pure single-population scatter request or a
  pure two-population request -- for example one holding
  ``het_expected``, a Garud name together with another statistic, or a
  two-population name together with a single-population one -- to the
  slower per-window loop rather than the fused engine. These now run on
  the fused (or chunked)
  engine like any other ``'exclude'`` request, which is faster but gives
  a window containing a site with an allele index of 8 or higher a
  different value: that site is dropped, with a
  ``MultiallelicCapWarning``, where it used to be included.
* ``windowed_statistics_fused`` and ``windowed_statistics_fused_chunked``,
  called directly under ``missing_data='exclude'`` with a population and
  a ``pop1``/``pop2`` pair in one request, judged completeness over every
  named population for every statistic. So ``pi`` of ``population``
  changed when ``fst`` was added to the request. Each single-population
  statistic now uses the sites complete in ``population``, and each
  two-population statistic the sites complete in ``pop1`` and ``pop2``,
  as in the scalar functions and ``windowed_analysis``. ``n_variants``
  counts the sites complete in every named population. The allele cap
  had the same problem under both modes: a site over the cap in ``pop2``
  only also dropped out of the single-population statistics. Each group
  now judges the cap over its own rows too.
* The windowed ``mean_nsl`` built a filtered copy of the whole matrix
  under ``missing_data='exclude'`` or when the allele cap dropped a
  site, also in the chunked engine, which hands ``mean_nsl`` to the
  single-shot one. A matrix that the dispatcher sent to the chunked
  engine because of its size could then run out of GPU memory. The nSL
  scan now carries each haplotype pair's shared length from one block of
  kept sites to the next, so it gathers one block at a time and gives
  the same scores as one scan of the whole region.
* The windowed ``zns`` built two float64 arrays the shape of the whole
  matrix before its window loop, under both modes: about 17 times the
  memory of the int8 matrix. The per-window LD and distance statistics
  (``zns``, ``omega``, ``mu_ld``, ``dist_var``, ``dist_skew``,
  ``dist_kurt``) also read a filtered copy of the matrix under
  ``missing_data='exclude'`` or after an allele cap. The fused engines'
  memory check counts neither, and the chunked engine hands these
  statistics to the single-shot one, so a large matrix could run out of
  GPU memory. Each window now gathers only its own kept sites and builds
  the ZnS arrays for those sites. Results do not change.
* ``omega`` built its r^2 matrix and two 2-D prefix sums of it, about
  120 bytes per pair of sites: about 1.8 GB for a window of 4000 sites
  and 46 GB for 20,000. Every block sum it needs comes from per-site row
  and column sums, so it now reads r^2 a tile at a time, sized to free
  GPU memory. With the ``sigma_d2`` estimator (the default for a
  ``HaplotypeMatrix``) and the ``rogers_huff`` estimator (the default
  for a ``GenotypeMatrix``) no m x m matrix is built at all; the naive
  ``r2`` matrix of a ``HaplotypeMatrix`` is still built whole. ``zns``
  with ``rogers_huff`` or a ``GenotypeMatrix`` built its dosage r^2
  matrix too, and now also reads it a tile at a time. Results change
  only in the last bits of the sums, except at a split whose cross-block
  sum is 0 in exact arithmetic (all zeros, or ``sigma_d2`` values that
  cancel, which small samples' coarse values often do). A float sum
  cannot tell the sign of such a sum, and a positive rounding error
  divided into an astronomically large ``omega``. Such a split is now
  undefined, as it is in exact arithmetic: one whose cross sum is within
  the rounding bound of its sums, from the same sums of ``|r^2|``.
  The 2-D prefix sums before this release had the same flaw. In 20,000
  random windows of 4 to 16 haplotypes, compared with exact rational
  arithmetic, it gave 26 wrong values before this fix and none after.
* ``dist_var``, ``dist_skew`` and ``dist_kurt`` built the whole matrix
  of pairwise distances and five temporaries of its size, about 47 bytes
  per pair of rows: 0.75 GB for 4000 haplotypes and about 4.7 GB for
  10,000, in every window of a windowed scan. They now take the
  distances a block of rows at a time, sized to free GPU memory, with a
  second pass for the centered sums. Results change only in the last
  bits of the sums.
* ``max_daf`` with ``missing_data='exclude'`` returned 0.0 instead of
  NaN for a site with no call at all. No allele is observed in either
  case, but it was read the same as a window with no site at all; only
  a window that had a site should become NaN, matching the windowed
  engines' own handling. It now checks for a site that exists but is
  left with no complete call before the "no derived allele anywhere"
  check, and returns NaN there.
* A zarr v2 store, the bio2zarr default, cannot be decoded on the GPU,
  but it could reach the kvikio fetcher and fail during the read. The
  kvikio fetcher is now used only for a zarr v3 store with a codec that
  nvCOMP decodes. ``backend='auto'`` takes the host fetcher for any other
  store, with a ``KvikioUnavailableWarning`` for a large one, and
  ``backend='kvikio'`` on such a store raises a ``ValueError`` that says
  a zarr v3 store is needed.
* ``genetic_relatedness`` on a ``StreamingGenotypeMatrix`` failed with an
  ``AttributeError``. It now raises the ``TypeError`` that an eager
  ``GenotypeMatrix`` gets: the statistic needs haplotype rows.

New warnings
~~~~~~~~~~~~

* ``BiallelicOnlyWarning`` -- something that only works on two-allele
  sites threw multiallelic sites away, and tells you how many. Comes
  from ``patterson_d``, ``FrequencySpectrum``, ``divergence.zx``, the
  ``GenotypeMatrix`` loaders and ``from_haplotype_matrix``, and the LD
  statistics that restrict to two-allele sites (``zns``, ``omega``,
  ``pairwise_r2``, ``pairwise_LD_v``, ``locate_unlinked``,
  ``windowed_r_squared``).
  The ``tally_gpu_haplotypes*`` methods keep multiallelic sites, count
  the highest allele against all others, and warn with the number of
  such sites.
* ``FewCompleteHaplotypesWarning`` -- 10% or more of the windows in a
  ``windowed_analysis`` or ``moving_garud_h`` call have few haplotypes
  with no missing call (fewer than 25, or fewer than half the sample
  when it is under 50). Garud's H and ``haplotype_count`` come out too
  low there. ``windowed_analysis`` now returns ``n_complete_haplotypes``
  with any Garud statistic or ``haplotype_count``, and
  ``min_complete_haplotypes`` sets thinner windows to NaN. See
  :doc:`missing_data`.
* ``UnpairedRowsWarning`` -- a statistic that pairs rows into
  individuals got a population list that does not keep each sample's
  two rows together. The row-validation entry above says when it
  fires.
* ``MultiallelicCapWarning`` -- a windowed calculation skipped sites
  with an allele index of 8 or higher, which its kernels cannot count.
  You will not see this with DNA.
* ``HaploidDataWarning`` -- a loaded dataset is polymorphic but has no
  heterozygous call. That is what hemizygous samples (males on the X)
  coded as diploid homozygotes look like, and also what a fully inbred
  panel looks like. If the samples are hemizygous, treating them as
  diploid doubles their haplotype count and biases every statistic.
* ``KvikioUnavailableWarning`` -- ``backend='auto'`` chose the host
  fetcher because the store cannot be decoded on the GPU, most often a
  zarr v2 store. Encoding the store as zarr v3 enables the GPU decode.
* ``UnphasedDataWarning``, ``UnpolarizedDataWarning``,
  ``UnknownAncestralWarning`` and ``ContigNameWarning`` are described in
  their own sections above.

Removed
~~~~~~~
* The ``windowed_analysis.windowed_statistics`` scatter engine is
  removed. It was a lower-level entry point that the ``windowed_analysis``
  dispatcher never called. Its only capability not already in
  ``windowed_analysis`` -- expected heterozygosity -- is now the
  ``het_expected`` statistic, the per-window mean of per-site
  ``heterozygosity_expected`` over the sites with a defined value. Use
  ``windowed_analysis`` (or ``windowed_statistics_fused`` for the custom
  bin-edge interface).
* The ``align_bp`` argument on the streaming windowed path (unused; it
  defaulted to ``chunk_bp``). The streaming windowed path now requires
  ``window_size`` to be no larger than ``chunk_bp`` and to divide it
  evenly, raising a clear error otherwise.
* The deprecated LD wrappers ``ld_statistics.DD``, ``DD_two_pops``,
  ``Dz_two_pops``, and ``pi2_two_pops``. Use ``dd`` / ``dz`` / ``pi2``
  with the ``populations=`` argument.
* ``pg_gpu/utils.py`` and its ``read_vcf`` helper (unused, superseded by
  ``HaplotypeMatrix.from_vcf``).
* ``diversity.allele_frequency_spectrum`` and
  ``HaplotypeMatrix.allele_frequency_spectrum``. Use the ``sfs`` module
  instead.
* The ``scaler`` argument on the PCA functions.
* ``apply_biallelic_filter`` on both matrix classes. Use
  ``restrict_to_biallelic``, which keeps sites with at most two
  distinct present alleles whatever their coding -- including sites
  where nothing varies, which the old filter dropped -- or
  ``restrict_to_segregating`` to drop the non-varying ones.
* The ``ac_filter`` argument on
  ``compute_ld_statistics_gpu_single_pop`` / ``..._two_pops`` (eager
  and streaming) and ``moments_ld.compute_ld_statistics``. The LD
  pipeline always restricts to two-present-allele sites now.
* ``HaplotypeMatrix`` input to ``rogers_huff_r`` /
  ``rogers_huff_r_squared``. Rogers-Huff r is a diploid dosage
  correlation: convert with ``GenotypeMatrix.from_haplotype_matrix``
  first, or call ``pairwise_r2(estimator='rogers_huff')`` on the
  haplotype matrix, which converts internally.
* The ``genotype_matrix_or_haplotype_matrix`` keyword on ``grm`` and
  ``ibs``; the parameter is named ``genotype_matrix`` now

v0.1.0
------

First public release of pg_gpu.

Core Data Structures
~~~~~~~~~~~~~~~~~~~~

* ``HaplotypeMatrix`` -- phased haplotype data (0/1 with -1 for missing).
  Loaders: ``from_vcf`` (with ``region=`` and ``samples=`` subsetting),
  ``from_zarr`` (auto-detects VCZ / scikit-allel / chromosome-grouped
  layouts), ``from_ts``, and direct NumPy construction. ``to_zarr`` writes
  VCZ by default. ``vcf_to_zarr`` provides multicore VCF-to-zarr conversion.
  Sample names from VCFs are preserved; ``load_pop_file('pops.txt')``
  assigns populations using stored sample names.

* ``GenotypeMatrix`` -- diploid genotypes (0/1/2). Same loaders and
  zarr round-trip as ``HaplotypeMatrix``. Many public functions
  auto-dispatch on input type (haplotype vs genotype).

Linkage Disequilibrium
~~~~~~~~~~~~~~~~~~~~~~

* Core statistics: ``r``, ``r_squared``, ``dd`` (D-squared), ``dz``,
  ``pi2`` (Ragsdale & Gravel 2019), ``zns`` (Kelly), ``omega``
  (Kim & Nielsen), ``mu_ld`` (RAiSD).
* LD pruning: ``locate_unlinked``; windowed :math:`r^2` decay:
  ``windowed_r_squared``.
* Two-population LD via ``compute_ld_statistics_gpu_two_pops`` with
  chunked GPU execution.

Diversity Statistics
~~~~~~~~~~~~~~~~~~~~

* Theta estimators: ``pi``, ``theta_w``, ``theta_h``, ``theta_l``,
  ``eta1``, ``eta1_star``, ``minus_eta1``, ``minus_eta1_star``.
* Neutrality tests: ``tajimas_d``, ``fay_wus_h``,
  ``normalized_fay_wus_h``, ``zeng_e``, ``zeng_dh``.
* Heterozygosity / inbreeding: ``heterozygosity_expected``,
  ``heterozygosity_observed``, ``inbreeding_coefficient``.
* Haplotype-level: ``haplotype_diversity``, ``haplotype_count``,
  ``daf_histogram``, ``diplotype_frequency_spectrum``.
* ``FrequencySpectrum`` class for custom weight functions, SFS
  projection, and the Achaz (2009) variance framework.
* All statistics accept ``missing_data='include' | 'exclude'`` and a
  unified ``span_normalize`` parameter that auto-detects the best
  denominator (accessible bases if mask set, else genomic span).

Divergence Statistics
~~~~~~~~~~~~~~~~~~~~~

* FST estimators: ``fst_hudson`` (ratio of averages),
  ``fst_weir_cockerham``, ``fst_nei``; ``pairwise_fst`` for multiple
  populations.
* Absolute / net divergence: ``dxy``, ``da``.
* Population Branch Statistic: ``pbs`` (normalized PBSn1).
* Distance-based two-population statistics (Schrider et al. 2018 and
  related): ``snn``, ``dxy_min``, ``gmin``, ``dd``, ``dd_rank``, ``zx``.
  Callers can pre-compute ``pairwise_distance_matrix`` once and pass it
  to multiple stats, or use the combined ``distance_based_stats``.

Selection Scans
~~~~~~~~~~~~~~~

* Haplotype-based: ``ihs`` (fused CUDA kernel, bitmask pair tracking,
  block-level EHH reductions), ``nsl``, ``xpehh``, ``xpnsl``,
  ``ehh_decay``.
* Garud's H: ``garud_h`` (H1, H12, H123, H2/H1) via GPU dot-product
  hashing of haplotypes; ``moving_garud_h`` uses cumulative prefix sums
  for O(1) per-window hash computation.
* Standardization: ``standardize``, ``standardize_by_allele_count``.
* Diploid variants: ``zns_diploid``, ``omega_diploid``,
  ``garud_h_diploid``, ``daf_histogram_diploid``.

Site Frequency Spectrum
~~~~~~~~~~~~~~~~~~~~~~~

* Unfolded and folded SFS: ``sfs``, ``sfs_folded``, ``sfs_scaled``,
  ``sfs_folded_scaled``.
* Two-population joint SFS: ``joint_sfs``, ``joint_sfs_folded``,
  ``joint_sfs_scaled``, ``joint_sfs_folded_scaled``.
* Folding utilities: ``fold_sfs``, ``fold_joint_sfs``.

Admixture / F-Statistics
~~~~~~~~~~~~~~~~~~~~~~~~

* Per-variant: ``patterson_f2`` (F2 branch length), ``patterson_f3``
  (admixture test), ``patterson_d`` (ABBA-BABA).
* Windowed: ``moving_patterson_f3``, ``moving_patterson_d``.
* Block-jackknife with standard error: ``average_patterson_f3``,
  ``average_patterson_d``.

Resampling
~~~~~~~~~~

* Public ``pg_gpu.resampling`` module with ``block_jackknife`` and
  ``block_bootstrap`` for block-resampled standard errors / CIs on any scalar
  genome-wide statistic (genome-wide mean Tajima's D, ratio-of-sums
  estimators, etc.). Promotes the previously private ``_jackknife`` helper
  from ``admixture``. The weighted jackknife follows the Busing et al.
  (1999) delete-:math:`m_j` formulation for unequal block sizes.
* ``examples/sweep_tajimas_d_bootstrap.py`` -- 95% bootstrap CI on
  Tajima's D under a completed sweep, showing sweep-local vs distal mean
  difference CIs that exclude zero.

Dimensionality Reduction and Distance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``pca`` -- GPU-accelerated SVD PCA.
* ``randomized_pca`` -- truncated-SVD approximation for large
  datasets.
* ``pairwise_distance`` -- GPU-accelerated with memory-safe batching.
* ``pcoa`` -- classical MDS from a distance matrix.
* ``local_pca`` -- GPU port of Li & Ralph (2019) lostruct for detecting
  regions where population structure differs from the chromosome-wide
  pattern. Per-window top-k eigendecomposition via a single batched
  ``cp.linalg.eigh`` over a stacked
  ``(n_windows, n_samples, n_samples)`` tensor.
* ``pc_dist`` -- Frobenius distance between per-window low-rank
  covariance reps via the trace identity (no cov-matrix
  re-materialization). L1, L2, or no normalization.
* ``corners`` -- extreme-cluster selection in a 2D MDS embedding via
  Welzl's minimum enclosing circle.
* ``local_pca_jackknife`` -- delete-1 block jackknife standard error of local PCs,
  also GPU-batched with sign-aligned replicates.
* ``LocalPCAResult`` dataclass with ``.windows`` / ``.eigvals`` /
  ``.eigvecs`` / ``.sumsq`` plus ``.to_lostruct_matrix()`` for
  compatibility with the R ``lostruct::eigen_windows`` layout.

Relatedness and Kinship
~~~~~~~~~~~~~~~~~~~~~~~

* ``grm`` -- Genetic Relationship Matrix (Yang et al. 2011).
* ``ibs`` -- pairwise Identity-By-State proportions.

Fused Windowed Analysis
~~~~~~~~~~~~~~~~~~~~~~~

The ``windowed_analysis()`` convenience function routes through fused
CUDA kernels (one kernel launch for all windows) when using
non-overlapping windows with ``missing_data='include'``:

* Single-population: ``pi``, ``theta_w``, ``tajimas_d``,
  ``segregating_sites``, ``singletons``.
* Two-population: ``fst``, ``fst_hudson``, ``fst_wc``, ``dxy``, ``da``.
* Selection: ``garud_h1``, ``garud_h12``, ``garud_h123``, ``garud_h2h1``,
  ``mean_nsl``.
* Structure: ``local_pca`` (returns a ``LocalPCAResult``; scalar stats
  requested alongside are merged onto ``result.windows``).
* Structure: ``local_pca_jackknife`` computes delete-1 block jackknife
  standard error and populates ``LocalPCAResult.jackknife_se``. When both are
  requested together, per-window matrix preparation is shared.

Lower-level windowed entry points: ``windowed_statistics`` (scatter-add
aggregation) and ``windowed_statistics_fused`` (custom bin edges, one
thread block per window).

Distance Distribution Statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``pairwise_diffs`` -- Hamming distance distributions (haploid or
  diploid).
* ``dist_var``, ``dist_skew``, ``dist_kurt`` -- moments of the
  pairwise-distance distribution (Schrider et al. 2018).
* ``dist_moments`` -- all three in one call.

diploSHIC / RAiSD Statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``mu_var``, ``mu_sfs`` -- SNP density and SFS edge fraction (RAiSD).
* ``max_daf`` -- maximum derived allele frequency.

Visualization (``pg_gpu.plotting``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* SFS: ``plot_sfs``, ``plot_joint_sfs``.
* LD: ``plot_pairwise_ld``, ``plot_ld_decay``.
* PCA / structure: ``plot_pca``, ``plot_pairwise_distance``.
* Windowed statistics: ``plot_windowed``, ``plot_windowed_panel``.
* Haplotypes: ``plot_haplotype_frequencies``, ``plot_variant_locator``.

Missing Data Handling
~~~~~~~~~~~~~~~~~~~~~

* Missing values are encoded as ``-1`` (haplotype) or ``-1`` sentinel
  (genotype).
* Every statistic accepts ``missing_data='include'`` (per-site valid
  data, default) or ``missing_data='exclude'`` (only fully genotyped
  sites). Simulation testing confirms ``include`` is unbiased under
  MCAR.
* LD projection estimator available via ``estimator='sigma_d2'`` on
  ``zns`` / ``omega``. The default is ``estimator='auto'``, which
  resolves to ``'sigma_d2'`` on ``HaplotypeMatrix`` inputs (the
  recommended path; uses the unbiased Ragsdale & Gravel 2019
  estimators) and falls back to ``'r2'`` for pre-computed r² arrays
  or ``GenotypeMatrix`` inputs. ``windowed_analysis`` follows the
  same default for windowed ``zns`` and ``omega``.

Moments Integration
~~~~~~~~~~~~~~~~~~~

``pg_gpu.moments_ld.compute_ld_statistics`` is a GPU drop-in for
``moments.LD.Parsing.compute_ld_statistics``. Returns the 15
two-population LD statistics and 3 heterozygosity statistics in the
exact layout moments expects for demographic inference. Requires the
``moments`` pixi environment: ``pixi install -e moments``.

Validation
~~~~~~~~~~

* Cross-validation script (``tests/validate_against_allel.py``)
  comparing 31 statistics against scikit-allel on real Ag1000G data
  (1M variants, 200 haplotypes). Divergence, diversity, and selection
  statistics match scikit-allel at machine precision; a timing table
  is included.
* Local PCA (lostruct) outputs validated against the R ``lostruct``
  package via frozen JSON references committed under ``tests/data/``.
  R is **not** a dependency of the pixi env or CI -- the comparison
  runs against the committed JSON. An optional ``requires_r`` test
  regenerates the references via rpy2 when R + lostruct are available
  locally.

Performance
~~~~~~~~~~~

All statistics run on CuPy with custom CUDA kernels for compute-bound
paths.

Scalar statistics at 1M variants, 200 haplotypes:

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 15

   * - Statistic
     - allel (s)
     - pg_gpu (s)
     - Speedup
   * - Weir-Cockerham FST
     - 9.85
     - 0.02
     - **468x**
   * - Patterson F2
     - 0.15
     - 0.009
     - **18x**
   * - nSL (255k variants)
     - 8.1
     - 0.56
     - **15x**
   * - Patterson F3
     - 0.14
     - 0.016
     - **9x**
   * - EHH decay (255k)
     - 0.06
     - 0.008
     - **8x**
   * - Hudson FST
     - 0.12
     - 0.017
     - **7x**
   * - iHS (255k variants)
     - 9.9
     - 1.5
     - **7x**
   * - Dxy
     - 0.07
     - 0.016
     - **4x**

Windowed statistics at 5.3M variants, 100kb windows, 200 haplotypes:

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 15

   * - Statistic
     - allel (s)
     - pg_gpu (s)
     - Speedup
   * - pi + theta_w + tajimas_d
     - 0.81
     - 0.013
     - **60x**
   * - All 5 single-pop stats
     - 0.81
     - 0.013
     - **60x**
   * - FST (Hudson)
     - 0.59
     - 0.18
     - **3x**
   * - All 12 stats together
     - n/a
     - 0.66
     - single call

Examples
~~~~~~~~

End-to-end demo scripts in ``examples/``:

* ``pg_gpu_tour.ipynb`` -- interactive tour using Anopheles gambiae X
  chromosome data.
* ``admixture_detection.py`` -- block-jackknife ABBA-BABA on simulated
  null and admixed msprime scenarios.
* ``accessibility_mask.py`` -- windowed :math:`\pi` with and without
  an accessibility mask over a low-:math:`\mu` "exon" region.
* ``ld_blocks.py`` -- LD-block partitioning via :math:`r^2` bridging
  scores.
* ``local_pca.py`` -- lostruct pipeline on a simulated partial
  selective sweep (``SweepGenicSelection`` with end frequency 0.5).

Infrastructure
~~~~~~~~~~~~~~

* pixi-based environment management; ``moments`` integration lives in
  a separate pixi feature.
* Shared ``_utils.py`` module for population extraction.
* Public API returns NumPy arrays (not CuPy) -- no need to call
  ``.get()`` on results.
