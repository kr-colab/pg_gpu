"""
Tests for windowed analysis module.
"""

import pytest
import numpy as np
import pandas as pd
from pg_gpu import HaplotypeMatrix, diversity, divergence
from pg_gpu.windowed_analysis import (
    WindowedAnalyzer, windowed_analysis, WindowParams,
    WindowIterator, WindowData, CANONICAL_WINDOW_PREFIX,
    _window_variant_ranges, _WindowAccumulator,
    _windows_emptied_by_exclude,
)


class TestWindowIterator:
    """Test window iteration functionality."""

    def test_bp_windows_non_overlapping(self):
        """Test base pair windows without overlap."""
        # Create test data
        n_variants = 100
        positions = np.linspace(0, 99_999, n_variants).astype(int)
        haplotypes = np.random.randint(0, 2, size=(10, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)
        params = WindowParams(window_type='bp', window_size=10000, step_size=10000)

        iterator = WindowIterator(matrix, params)
        windows = list(iterator)

        # Should have 10 windows
        assert len(windows) == 10

        # Check first and last windows
        assert windows[0].start == 0
        assert windows[0].end == 10000
        assert windows[-1].start == 90000
        assert windows[-1].end == 100000

        # Check no overlap
        for i in range(len(windows) - 1):
            assert windows[i].end == windows[i+1].start

    def test_bp_windows_overlapping(self):
        """Test base pair windows with overlap."""
        n_variants = 100
        positions = np.linspace(0, 99_999, n_variants).astype(int)
        haplotypes = np.random.randint(0, 2, size=(10, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)
        params = WindowParams(window_type='bp', window_size=10000, step_size=5000)

        iterator = WindowIterator(matrix, params)
        windows = list(iterator)

        # Should have 19 windows with 50% overlap
        assert len(windows) >= 18

        # Check overlap
        for i in range(len(windows) - 1):
            assert windows[i].start + 5000 == windows[i+1].start

    def test_snp_windows(self):
        """Test SNP-based windows."""
        n_variants = 100
        positions = np.arange(n_variants) * 1000
        haplotypes = np.random.randint(0, 2, size=(10, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)
        params = WindowParams(window_type='snp', window_size=10, step_size=5)

        iterator = WindowIterator(matrix, params)
        windows = list(iterator)

        # Check window sizes
        for window in windows[:-1]:  # Except possibly the last
            assert window.n_variants == 10

        # Check step size
        assert len(windows) == 19  # (100 - 10) / 5 + 1

    def test_region_windows(self):
        """Test custom region windows."""
        n_variants = 100
        positions = np.linspace(0, 99_999, n_variants).astype(int)
        haplotypes = np.random.randint(0, 2, size=(10, n_variants))

        regions = pd.DataFrame({
            'start': [10000, 30000, 70000],
            'end': [20000, 50000, 90000]
        })

        matrix = HaplotypeMatrix(haplotypes, positions)
        params = WindowParams(window_type='regions', window_size=0,
                            step_size=0, regions=regions)

        iterator = WindowIterator(matrix, params)
        windows = list(iterator)

        assert len(windows) == 3
        assert windows[0].start == 10000
        assert windows[0].end == 20000
        assert windows[1].start == 30000
        assert windows[1].end == 50000


class TestStatisticsComputer:
    """Test statistics computation."""

    def test_single_pop_stats(self):
        """Test single population statistics."""
        n_variants = 50
        n_samples = 20
        positions = np.arange(n_variants) * 1000

        # Create haplotypes with known properties
        haplotypes = np.zeros((n_samples, n_variants), dtype=int)
        # Add some variation
        haplotypes[:10, :25] = 1  # First half samples, first half variants

        matrix = HaplotypeMatrix(haplotypes, positions, 0, positions[-1])

        from pg_gpu.windowed_analysis import StatisticsComputer
        computer = StatisticsComputer(['pi', 'n_variants'])

        window = WindowData(
            chrom=1, start=0, end=50000, center=25000,
            matrix=matrix, n_variants=n_variants, window_id=0
        )

        results = computer.compute(window)

        assert 'pi' in results
        assert 'n_variants' in results
        assert results['n_variants'] == n_variants
        assert results['pi'] > 0  # Should have some diversity

    def test_two_pop_stats(self):
        """Test two population statistics."""
        n_variants = 50
        n_samples = 20
        positions = np.arange(n_variants) * 1000

        # Create differentiated populations
        haplotypes = np.zeros((n_samples, n_variants), dtype=int)
        haplotypes[:10, :25] = 1  # Pop1 fixed for first 25 variants
        haplotypes[10:, 25:] = 1  # Pop2 fixed for last 25 variants

        matrix = HaplotypeMatrix(haplotypes, positions, 0, positions[-1])
        matrix.sample_sets = {
            'pop1': list(range(10)),
            'pop2': list(range(10, 20))
        }

        from pg_gpu.windowed_analysis import StatisticsComputer
        computer = StatisticsComputer(['fst'], populations=['pop1', 'pop2'])

        window = WindowData(
            chrom=1, start=0, end=50000, center=25000,
            matrix=matrix, n_variants=n_variants, window_id=0
        )

        results = computer.compute(window)

        assert 'fst_pop1_pop2' in results
        # Should show differentiation
        assert results['fst_pop1_pop2'] > 0

    def test_empty_window(self):
        """Test handling of windows with no variants."""
        positions = np.array([1000, 2000, 3000])
        haplotypes = np.random.randint(0, 2, size=(10, 3))

        matrix = HaplotypeMatrix(haplotypes, positions)

        from pg_gpu.windowed_analysis import StatisticsComputer
        computer = StatisticsComputer(['pi', 'tajimas_d'])

        # Create empty window
        empty_matrix = matrix.get_subset(np.array([]))
        window = WindowData(
            chrom=1, start=5000, end=6000, center=5500,
            matrix=empty_matrix, n_variants=0, window_id=0
        )

        results = computer.compute(window)

        assert np.isnan(results['pi'])
        assert np.isnan(results['tajimas_d'])


class TestWindowedAnalyzer:
    """Test main WindowedAnalyzer class."""

    def test_basic_analysis(self):
        """Test basic windowed analysis."""
        n_variants = 1000
        n_samples = 50
        positions = np.sort(np.random.randint(0, 1000000, size=n_variants))
        haplotypes = np.random.randint(0, 2, size=(n_samples, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions, positions[0], positions[-1])

        analyzer = WindowedAnalyzer(
            window_size=100000,
            step_size=50000,
            statistics=['pi', 'n_variants'],
            progress_bar=False
        )

        results = analyzer.compute(matrix)

        assert isinstance(results, pd.DataFrame)
        assert 'pi' in results.columns
        assert 'n_variants' in results.columns
        assert 'start' in results.columns
        assert 'end' in results.columns
        assert len(results) > 0

    def test_compute_region(self):
        """compute_region takes genomic coordinates, which normally run far
        past the variant count."""
        rng = np.random.RandomState(7)
        n_variants = 400
        positions = np.sort(rng.choice(np.arange(1, 1000000), n_variants,
                                       replace=False))
        haplotypes = rng.randint(0, 2, size=(20, n_variants))
        matrix = HaplotypeMatrix(haplotypes, positions, 1, 999999)

        analyzer = WindowedAnalyzer(
            window_size=20000, step_size=20000,
            statistics=['pi', 'n_variants'], progress_bar=False)

        results = analyzer.compute_region(matrix, '1', 200000, 300000)

        assert isinstance(results, pd.DataFrame)
        assert len(results) > 0
        in_region = ((positions >= 200000) & (positions < 300000)).sum()
        assert results['n_variants'].sum() == in_region

    def test_compute_region_without_variants(self):
        """A region that covers no variant gives its empty windows, with the
        values the scatter and fused engines give them, not an error."""
        positions = np.array([1000, 2000, 900000])
        haplotypes = np.random.randint(0, 2, size=(10, 3))
        matrix = HaplotypeMatrix(haplotypes, positions, 1, 999999)

        analyzer = WindowedAnalyzer(
            window_size=10000, statistics=['pi'], progress_bar=False)

        results = analyzer.compute_region(matrix, '1', 400000, 500000)

        assert isinstance(results, pd.DataFrame)
        assert len(results) == 10
        assert (results['n_variants'] == 0).all()
        assert (results['pi'] == 0.0).all()

    def test_population_analysis(self):
        """Test analysis with multiple populations."""
        n_variants = 500
        n_samples = 40
        positions = np.sort(np.random.randint(0, 500000, size=n_variants))
        haplotypes = np.random.randint(0, 2, size=(n_samples, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions, positions[0], positions[-1])
        matrix.sample_sets = {
            'popA': list(range(20)),
            'popB': list(range(20, 40))
        }

        analyzer = WindowedAnalyzer(
            window_size=100000,
            statistics=['pi', 'fst'],
            populations=['popA', 'popB'],
            progress_bar=False
        )

        results = analyzer.compute(matrix)

        assert 'pi_popA' in results.columns
        assert 'pi_popB' in results.columns
        assert 'fst_popA_popB' in results.columns

    def test_convenience_function(self):
        """Test windowed_analysis convenience function."""
        n_variants = 200
        n_samples = 20
        positions = np.linspace(0, 99_999, n_variants).astype(int)
        haplotypes = np.random.randint(0, 2, size=(n_samples, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)

        results = windowed_analysis(
            matrix,
            window_size=20000,
            statistics=['pi'],
            progress_bar=False
        )

        assert isinstance(results, pd.DataFrame)
        assert len(results) == 5  # 100k / 20k

    def test_streaming_computation(self):
        """Test streaming mode."""
        n_variants = 500
        n_samples = 20
        positions = np.linspace(0, 499_999, n_variants).astype(int)
        haplotypes = np.random.randint(0, 2, size=(n_samples, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)

        analyzer = WindowedAnalyzer(
            window_size=50000,
            statistics=['pi'],
            progress_bar=False
        )

        batches = list(analyzer.compute_streaming(matrix, batch_size=3))

        assert len(batches) > 1
        assert all(isinstance(batch, pd.DataFrame) for batch in batches)

        # Combine all batches
        all_results = pd.concat(batches, ignore_index=True)
        assert len(all_results) == 10  # 500k / 50k

    @pytest.mark.skipif(not hasattr(np, 'GPU'), reason="GPU not available")
    def test_gpu_computation(self):
        """Test computation on GPU."""
        n_variants = 500
        n_samples = 50
        positions = np.sort(np.random.randint(0, 500000, size=n_variants))
        haplotypes = np.random.randint(0, 2, size=(n_samples, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)
        matrix.transfer_to_gpu()

        analyzer = WindowedAnalyzer(
            window_size=100000,
            statistics=['pi', 'tajimas_d'],
            progress_bar=False
        )

        results = analyzer.compute(matrix)

        assert isinstance(results, pd.DataFrame)
        assert len(results) > 0
        assert matrix.device == 'GPU'  # Should stay on GPU


class TestCustomStatistics:
    """Test custom statistics functionality."""

    def test_custom_function(self):
        """Test using custom statistic function."""
        def allele_count_variance(window):
            """Variance in allele counts across variants."""
            matrix = window.matrix
            if matrix.device == 'GPU':
                import cupy as cp
                counts = cp.sum(matrix.haplotypes, axis=0)
                return float(cp.var(counts).get())
            else:
                counts = np.sum(matrix.haplotypes, axis=0)
                return float(np.var(counts))

        n_variants = 200
        n_samples = 30
        positions = np.linspace(0, 99_999, n_variants).astype(int)
        haplotypes = np.random.randint(0, 2, size=(n_samples, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)

        analyzer = WindowedAnalyzer(
            window_size=25000,
            statistics=['pi', allele_count_variance],
            progress_bar=False
        )

        results = analyzer.compute(matrix)

        assert 'allele_count_variance' in results.columns
        assert results['allele_count_variance'].notna().any()

    def test_custom_with_kwargs(self):
        """Test custom statistic with keyword arguments."""
        def maf_above_threshold(window, threshold=0.05):
            """Count variants with MAF above threshold."""
            matrix = window.matrix
            n_haps = matrix.num_haplotypes
            if matrix.device == 'GPU':
                import cupy as cp
                af = cp.sum(matrix.haplotypes, axis=0) / n_haps
                maf = cp.minimum(af, 1 - af)
                return int(cp.sum(maf > threshold).get())
            else:
                af = np.sum(matrix.haplotypes, axis=0) / n_haps
                maf = np.minimum(af, 1 - af)
                return int(np.sum(maf > threshold))

        n_variants = 100
        n_samples = 40
        positions = np.arange(n_variants) * 1000
        haplotypes = np.random.randint(0, 2, size=(n_samples, n_variants))

        matrix = HaplotypeMatrix(haplotypes, positions)

        analyzer = WindowedAnalyzer(
            window_size=25000,
            statistics=[maf_above_threshold],
            custom_stat_kwargs={'maf_above_threshold': {'threshold': 0.1}},
            progress_bar=False
        )

        results = analyzer.compute(matrix)

        assert 'maf_above_threshold' in results.columns


class TestChunkedFused:
    """Test that chunked fused path matches single-shot fused."""

    @pytest.fixture
    def matrix_with_pops(self):
        import msprime
        ts = msprime.sim_ancestry(
            samples=50, sequence_length=500_000,
            recombination_rate=1e-8, population_size=10_000,
            random_seed=42, ploidy=2)
        ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=42)
        hm = HaplotypeMatrix.from_ts(ts)
        n = hm.num_haplotypes
        hm.sample_sets = {
            "pop1": list(range(n // 2)),
            "pop2": list(range(n // 2, n)),
        }
        return hm

    def test_single_pop_chunked_matches_fused(self, matrix_with_pops):
        from pg_gpu.windowed_analysis import (
            windowed_statistics_fused,
            windowed_statistics_fused_chunked,
        )
        from pg_gpu import _memutil

        hm = matrix_with_pops
        hm.transfer_to_gpu()

        bp_bins = np.arange(0, 500_001, 50_000, dtype=np.float64)

        r1 = windowed_statistics_fused(
            hm, bp_bins=bp_bins,
            statistics=('pi', 'theta_w', 'tajimas_d', 'segregating_sites'))

        # Force small chunks
        orig = _memutil.estimate_fused_chunk_size
        _memutil.estimate_fused_chunk_size = lambda n, memory_fraction=0.35: 500
        try:
            r2 = windowed_statistics_fused_chunked(
                hm, bp_bins=bp_bins,
                statistics=('pi', 'theta_w', 'tajimas_d', 'segregating_sites'))
        finally:
            _memutil.estimate_fused_chunk_size = orig

        for k in ('pi', 'theta_w', 'tajimas_d', 'segregating_sites'):
            np.testing.assert_allclose(r1[k], r2[k], rtol=1e-10, atol=1e-14,
                                       equal_nan=True,
                                       err_msg=f"Mismatch in {k}")

    def test_two_pop_chunked_matches_fused(self, matrix_with_pops):
        from pg_gpu.windowed_analysis import (
            windowed_statistics_fused,
            windowed_statistics_fused_chunked,
        )
        from pg_gpu import _memutil

        hm = matrix_with_pops
        hm.transfer_to_gpu()

        bp_bins = np.arange(0, 500_001, 50_000, dtype=np.float64)

        r1 = windowed_statistics_fused(
            hm, bp_bins=bp_bins,
            statistics=('fst', 'fst_wc', 'dxy', 'da'),
            pop1='pop1', pop2='pop2')

        orig = _memutil.estimate_fused_chunk_size
        _memutil.estimate_fused_chunk_size = lambda n, memory_fraction=0.35: 500
        try:
            r2 = windowed_statistics_fused_chunked(
                hm, bp_bins=bp_bins,
                statistics=('fst', 'fst_wc', 'dxy', 'da'),
                pop1='pop1', pop2='pop2')
        finally:
            _memutil.estimate_fused_chunk_size = orig

        for k in ('fst', 'fst_wc', 'dxy', 'da'):
            np.testing.assert_allclose(r1[k], r2[k], rtol=1e-10, atol=1e-14,
                                       equal_nan=True,
                                       err_msg=f"Mismatch in {k}")

    def test_two_pop_scatter_matches_fused_for_fst_wc(self, matrix_with_pops):
        """The scatter engine's fst_wc must agree exactly with the fused
        kernel, not just approximately."""
        from pg_gpu.windowed_analysis import (
            windowed_analysis,
            windowed_statistics_fused,
        )

        hm = matrix_with_pops
        hm.transfer_to_gpu()

        r_scatter = windowed_analysis(
            hm, window_size=50_000, step_size=50_000,
            statistics=['fst_wc'], populations=['pop1', 'pop2'],
            span_normalize=False)

        bp_bins = np.arange(0, 500_001, 50_000, dtype=np.float64)
        r_fused = windowed_statistics_fused(
            hm, bp_bins=bp_bins, statistics=('fst_wc',),
            pop1='pop1', pop2='pop2', per_base=False)

        np.testing.assert_allclose(r_scatter['fst_wc'].to_numpy(),
                                   r_fused['fst_wc'], rtol=1e-10, atol=1e-14)

    def test_two_pop_chunked_with_population_subset(self, matrix_with_pops):
        """Chunked two-pop values must not depend on the population= subset.

        The dispatcher passes population=pop1 alongside pop1/pop2, so the
        chunked engine holds the pop1 subset while the sample_sets row
        numbers index the original matrix. The engine must read the rows
        from the original matrix; indexing the subset selected the wrong
        haplotypes without raising (#189).
        """
        from pg_gpu.windowed_analysis import (
            windowed_statistics_fused,
            windowed_statistics_fused_chunked,
        )
        from pg_gpu import _memutil

        hm = matrix_with_pops
        hm.transfer_to_gpu()

        bp_bins = np.arange(0, 500_001, 50_000, dtype=np.float64)
        stats = ('pi', 'fst', 'fst_wc', 'dxy', 'da')

        r1 = windowed_statistics_fused(
            hm, bp_bins=bp_bins, statistics=stats,
            population='pop1', pop1='pop1', pop2='pop2')

        orig = _memutil.estimate_fused_chunk_size
        _memutil.estimate_fused_chunk_size = lambda n, memory_fraction=0.35: 500
        try:
            r2 = windowed_statistics_fused_chunked(
                hm, bp_bins=bp_bins, statistics=stats,
                population='pop1', pop1='pop1', pop2='pop2')
        finally:
            _memutil.estimate_fused_chunk_size = orig

        for k in stats:
            np.testing.assert_allclose(r1[k], r2[k], rtol=1e-10, atol=1e-14,
                                       equal_nan=True,
                                       err_msg=f"Mismatch in {k}")

    def test_two_pop_chunked_accepts_row_lists(self, matrix_with_pops):
        """Row-list populations work in both engines, not only names."""
        from pg_gpu.windowed_analysis import (
            windowed_statistics_fused,
            windowed_statistics_fused_chunked,
        )
        from pg_gpu import _memutil

        hm = matrix_with_pops
        hm.transfer_to_gpu()
        n = hm.num_haplotypes
        l1, l2 = list(range(n // 2)), list(range(n // 2, n))

        bp_bins = np.arange(0, 500_001, 50_000, dtype=np.float64)
        r1 = windowed_statistics_fused(
            hm, bp_bins=bp_bins, statistics=('fst', 'fst_wc'),
            pop1=l1, pop2=l2)
        orig = _memutil.estimate_fused_chunk_size
        _memutil.estimate_fused_chunk_size = lambda n, memory_fraction=0.35: 500
        try:
            r2 = windowed_statistics_fused_chunked(
                hm, bp_bins=bp_bins, statistics=('fst', 'fst_wc'),
                pop1=l1, pop2=l2)
        finally:
            _memutil.estimate_fused_chunk_size = orig
        for k in ('fst', 'fst_wc'):
            np.testing.assert_allclose(r1[k], r2[k], rtol=1e-10, atol=1e-14,
                                       equal_nan=True,
                                       err_msg=f"Mismatch in {k}")

    def test_over_cap_allele_in_pop2_drops_site_with_warning(self):
        """An over-cap allele only pop2 carries must drop the site, warned.

        The cap filter used to reduce over the population= subset (always
        pop1 from the dispatcher), so a site with an allele index >= 8 in
        pop2 alone survived it; the kernel's bounds checks then dropped
        those gametes from the tallies while the valid count kept them,
        skewing every statistic with no warning.
        """
        from pg_gpu.windowed_analysis import (
            windowed_statistics_fused,
            windowed_statistics_fused_chunked,
        )
        from pg_gpu._warnings import MultiallelicCapWarning

        rng = np.random.RandomState(5)
        n_hap, n_var = 40, 300
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        hap[25, 40] = 9                       # pop2 row only
        pos = np.arange(1, n_var + 1) * 100
        hm = HaplotypeMatrix(hap, pos, 0, (n_var + 1) * 100)
        hm.sample_sets = {"p1": list(range(20)), "p2": list(range(20, 40))}
        hm.transfer_to_gpu()

        # Scalar reference on the sites the cap keeps.
        keep = np.ones(n_var, dtype=bool)
        keep[40] = False
        ref_hm = HaplotypeMatrix(hap[:, keep], pos[keep], 0, (n_var + 1) * 100)
        ref_hm.sample_sets = hm.sample_sets
        ref = divergence.fst_weir_cockerham(ref_hm, 'p1', 'p2')

        bp = np.array([0.0, (n_var + 1) * 100.0])
        for fn in (windowed_statistics_fused, windowed_statistics_fused_chunked):
            with pytest.warns(MultiallelicCapWarning):
                r = fn(hm, bp_bins=bp, statistics=('fst_wc',),
                       population='p1', pop1='p1', pop2='p2')
            np.testing.assert_allclose(r['fst_wc'][0], ref, rtol=1e-9,
                                       err_msg=fn.__name__)

    def test_mixed_single_twopop_chunked(self, matrix_with_pops):
        """Mixed single+two-pop stats should not crash (KeyError regression)."""
        from pg_gpu.windowed_analysis import windowed_statistics_fused_chunked
        from pg_gpu import _memutil

        hm = matrix_with_pops
        hm.transfer_to_gpu()

        bp_bins = np.arange(0, 500_001, 50_000, dtype=np.float64)

        orig = _memutil.estimate_fused_chunk_size
        _memutil.estimate_fused_chunk_size = lambda n, memory_fraction=0.35: 500
        try:
            r = windowed_statistics_fused_chunked(
                hm, bp_bins=bp_bins,
                statistics=('pi', 'theta_w', 'fst', 'fst_wc', 'dxy'),
                population='pop1', pop1='pop1', pop2='pop2')
        finally:
            _memutil.estimate_fused_chunk_size = orig

        for k in ('pi', 'theta_w', 'fst', 'fst_wc', 'dxy'):
            assert k in r, f"Missing {k}"
            assert len(r[k]) > 0


class TestTwoPopColumnNaming:
    """One request, one column set, whichever engine serves it (#193)."""

    def test_mixed_single_and_fst_wc_matches_scalar(self):
        """A mixed single+two-pop request gives pi for each population next
        to fst_wc, each equal to its scalar function on the window."""
        from pg_gpu import diversity, divergence

        rng = np.random.RandomState(11)
        n_hap, n_var = 40, 300
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        pos = np.arange(1, n_var + 1) * 100
        hm = HaplotypeMatrix(hap, pos, 0, (n_var + 1) * 100)
        hm.sample_sets = {'p1': list(range(20)), 'p2': list(range(20, 40))}

        window_size = 5_000
        df = windowed_analysis(hm, window_size=window_size,
                               step_size=window_size,
                               statistics=['pi', 'fst_wc'],
                               populations=['p1', 'p2'], span_normalize=False)
        assert {'pi_p1', 'pi_p2', 'fst_wc'} <= set(df.columns)

        for start, pi_w, pi2_w, wc_w in zip(df['start'], df['pi_p1'], df['pi_p2'], df['fst_wc']):
            stop = start + window_size
            mask = (pos >= start) & (pos < stop)
            if not mask.any():
                continue
            sub = HaplotypeMatrix(hap[:, mask], pos[mask], int(start),
                                  int(stop))
            sub.sample_sets = {'p1': list(range(20)), 'p2': list(range(20, 40))}
            assert np.isclose(pi_w, diversity.pi(sub, population='p1',
                                                 span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            assert np.isclose(pi2_w, diversity.pi(sub, population='p2',
                                                  span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            wc_ref = divergence.fst_weir_cockerham(sub, 'p1', 'p2')
            if np.isnan(wc_w):
                # fst_weir_cockerham returns 0.0, not NaN, for this
                # undefined-ratio case.
                assert wc_ref == 0.0
            else:
                assert np.isclose(wc_w, wc_ref, rtol=1e-9, atol=1e-12)

    def test_two_pop_columns_match_across_modes(self):
        rng = np.random.RandomState(7)
        n_hap, n_var = 40, 400
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        pos = np.arange(1, n_var + 1) * 100
        hm = HaplotypeMatrix(hap, pos, 0, (n_var + 1) * 100)
        hm.sample_sets = {"p1": list(range(20)), "p2": list(range(20, 40))}

        # Both modes route fst_wc through the scatter engine; both must
        # name the column after the statistic alone.
        frames = {
            mode: windowed_analysis(
                hm, window_size=10_000, step_size=10_000,
                statistics=['fst_wc'], populations=['p1', 'p2'],
                missing_data=mode)
            for mode in ('include', 'exclude')
        }
        for mode, df in frames.items():
            assert 'fst_wc' in df.columns, f"no bare fst_wc under {mode!r}"
        assert list(frames['include'].columns) == list(frames['exclude'].columns)

    def test_three_pop_request_returns_every_pair(self):
        """Three populations must yield all pairs under both modes, never a
        bare column silently holding the first pair only."""
        rng = np.random.RandomState(8)
        n_hap, n_var = 60, 400
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        pos = np.arange(1, n_var + 1) * 100
        hm = HaplotypeMatrix(hap, pos, 0, (n_var + 1) * 100)
        hm.sample_sets = {"p1": list(range(20)), "p2": list(range(20, 40)),
                          "p3": list(range(40, 60))}

        frames = {
            mode: windowed_analysis(
                hm, window_size=10_000, step_size=10_000,
                statistics=['fst'], populations=['p1', 'p2', 'p3'],
                missing_data=mode)
            for mode in ('include', 'exclude')
        }
        for mode, df in frames.items():
            assert 'fst' not in df.columns, f"bare fst under {mode!r}"
            for pair in ('fst_p1_p2', 'fst_p1_p3', 'fst_p2_p3'):
                assert pair in df.columns, f"missing {pair} under {mode!r}"
        assert list(frames['include'].columns) == list(frames['exclude'].columns)


class TestFusedMissingData:
    """Fused two-pop kernel must use per-site valid counts under missingness."""

    @pytest.fixture
    def matrix_with_missing(self):
        """Two-pop matrix where ~50% of sites have missing data in one pop."""
        rng = np.random.RandomState(123)
        n_hap, n_var = 40, 2000
        hap = rng.randint(0, 2, (n_hap, n_var), dtype=np.int8)
        # Inject missing data: ~50% of pop1 entries at even-indexed variants
        for v in range(0, n_var, 2):
            for h in range(n_hap // 2):
                if rng.random() < 0.5:
                    hap[h, v] = -1
        pos = np.arange(1, n_var + 1) * 100
        hm = HaplotypeMatrix(hap, pos, 0, (n_var + 1) * 100)
        hm.sample_sets = {
            "pop1": list(range(n_hap // 2)),
            "pop2": list(range(n_hap // 2, n_hap)),
        }
        return hm

    def _compare_fused_vs_scatter(self, hm):
        """Compare fused kernel FST with scatter-add FST using aligned windows.

        Uses windowed_analysis() which routes to scatter-add for pure two-pop,
        vs calling windowed_statistics_fused() directly.
        Both paths use the same window boundaries via the convenience function.
        """
        from pg_gpu.windowed_analysis import windowed_statistics_fused

        hm.transfer_to_gpu()

        # Use windowed_analysis to get scatter-add results (pure two-pop request)
        r_scatter = windowed_analysis(
            hm, window_size=50_000,
            statistics=["fst", "dxy"],
            populations=["pop1", "pop2"],
            span_normalize=False)

        # Build the same windows the scatter path used
        ws = r_scatter['start'].values.astype(np.float64)
        we = r_scatter['end'].values.astype(np.float64)
        bp_bins = np.concatenate([ws, [we[-1]]])

        # Fused kernel path with identical windows
        r_fused = windowed_statistics_fused(
            hm, bp_bins=bp_bins,
            statistics=('fst', 'dxy'),
            pop1='pop1', pop2='pop2',
            _win_starts=ws, _win_stops=we,
            per_base=False)

        both_valid = np.isfinite(r_fused['fst']) & np.isfinite(r_scatter['fst'].values)
        assert np.sum(both_valid) > 0, "No valid FST values to compare"
        np.testing.assert_allclose(
            r_fused['fst'][both_valid],
            r_scatter['fst'].values[both_valid],
            rtol=1e-10,
            err_msg="Fused kernel FST disagrees with scatter-add")

    def test_fused_twopop_missing_matches_scatter(self, matrix_with_missing):
        """Fused kernel FST must match scatter-add FST under missingness."""
        self._compare_fused_vs_scatter(matrix_with_missing)

    def test_fused_twopop_no_missing_matches_scatter(self, matrix_with_missing):
        """Sanity: without missing data, fused and scatter should agree."""
        rng = np.random.RandomState(456)
        n_hap, n_var = 40, 2000
        hap = rng.randint(0, 2, (n_hap, n_var), dtype=np.int8)
        pos = np.arange(1, n_var + 1) * 100
        hm = HaplotypeMatrix(hap, pos, 0, (n_var + 1) * 100)
        hm.sample_sets = {
            "pop1": list(range(n_hap // 2)),
            "pop2": list(range(n_hap // 2, n_hap)),
        }
        self._compare_fused_vs_scatter(hm)


def test_fused_tajimas_d_and_theta_w_match_scalar_under_missing_data():
    """The fused single-pop kernel's tajimas_d and theta_w must match the
    scalar reference under missing data, using the same per-site n_valid the
    scalar uses for both the Watterson numerator and the variance term."""
    from pg_gpu.windowed_analysis import windowed_statistics_fused

    rng = np.random.RandomState(0)
    n_hap, n_var = 8, 60
    hap = rng.randint(0, 2, size=(n_hap, n_var)).astype(np.int8)
    hap[rng.random(hap.shape) < 0.3] = -1
    pos = np.arange(1, n_var + 1) * 100
    hm = HaplotypeMatrix(hap, pos, 0, (n_var + 1) * 100)
    hm.transfer_to_gpu()

    bp_bins = np.array([0.0, float((n_var + 1) * 100)])
    out = windowed_statistics_fused(
        hm, bp_bins=bp_bins, statistics=('tajimas_d', 'theta_w'),
        population=None, per_base=False, missing_data='include')

    d_fused = float(np.asarray(out['tajimas_d'])[0])
    theta_w_fused = float(np.asarray(out['theta_w'])[0])
    d_scalar = diversity.tajimas_d(hm)
    theta_w_scalar = diversity.theta_w(hm, span_normalize=False)

    assert np.isclose(theta_w_fused, theta_w_scalar, rtol=1e-9, atol=1e-11)
    assert np.isclose(d_fused, d_scalar, rtol=1e-9, atol=1e-11)


def _leading_gap_hm(seq_len=100_000, first_pos=243):
    """Haplotype matrix with chrom_start=0 and a first variant > 0."""
    rng = np.random.RandomState(7)
    positions = np.concatenate([
        [first_pos],
        np.sort(rng.choice(
            np.arange(first_pos + 1, seq_len), size=499, replace=False)),
    ])
    hap = rng.randint(0, 2, (20, len(positions)), dtype=np.int8)
    return HaplotypeMatrix(hap, positions,
                           chrom_start=0, chrom_end=seq_len - 1)


class TestChromStartZero:
    """Windows must be anchored at chrom_start=0, not the first variant position.

    Regression: `chrom_start or int(pos_cpu[0])` used truthy-check, which
    treats an explicit chrom_start of 0 as unset and falls back to the first
    variant. Windows then start at pos[0] instead of 0, mis-aligning every
    user-provided interval (BED boundaries, accessibility masks, exon
    coordinates, etc.) against the reported window boundaries.
    """

    def _simple_hm(self, seq_len=100_000, first_pos=243):
        return _leading_gap_hm(seq_len, first_pos)

    def test_single_pop_windows_start_at_zero(self):
        hm = self._simple_hm()
        df = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                               statistics=["pi"])
        assert int(df["start"].iloc[0]) == 0, (
            f"first window start should be chrom_start=0, got "
            f"{int(df['start'].iloc[0])} (likely the first variant position)")
        # Windows should tile [0, 100_000) exactly: 10 windows, step=10k
        assert list(df["start"]) == list(range(0, 100_000, 10_000))

    def test_twopop_windows_start_at_zero(self):
        hm = self._simple_hm()
        hm.sample_sets = {"a": list(range(0, 10)), "b": list(range(10, 20))}
        df = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                               statistics=["fst", "dxy"],
                               populations=["a", "b"])
        assert int(df["start"].iloc[0]) == 0
        assert list(df["start"]) == list(range(0, 100_000, 10_000))

    def test_non_zero_chrom_start_still_honored(self):
        """chrom_start=50_000 should anchor windows at 50_000."""
        rng = np.random.RandomState(11)
        positions = np.sort(rng.choice(
            np.arange(50_100, 150_000), size=500, replace=False))
        hap = rng.randint(0, 2, (20, len(positions)), dtype=np.int8)
        hm = HaplotypeMatrix(hap, positions,
                             chrom_start=50_000, chrom_end=149_999)
        df = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                               statistics=["pi"])
        assert int(df["start"].iloc[0]) == 50_000
        assert list(df["start"]) == list(range(50_000, 150_000, 10_000))


class TestFullyMaskedWindowNaN:
    """Windows with zero accessible bases must return NaN per-base rates.

    Regression: `spans = np.maximum(spans, 1.0)` clamped the denominator
    to 1.0 for fully-masked windows, so the output was 0 (numerator also
    0 after variant filtering). A per-base rate with zero accessible
    territory is undefined, not zero.
    """

    def _build_hm_with_mask(self, seq_len=100_000, mask_start=40_000,
                            mask_end=60_000):
        """HM with a contiguous inaccessible region in the middle."""
        rng = np.random.RandomState(13)
        positions = np.sort(rng.choice(np.arange(1, seq_len), size=400,
                                        replace=False))
        hap = rng.randint(0, 2, (20, len(positions)), dtype=np.int8)
        hm = HaplotypeMatrix(hap, positions,
                             chrom_start=0, chrom_end=seq_len - 1)
        mask = np.ones(seq_len, dtype=bool)
        mask[mask_start:mask_end] = False
        hm.set_accessible_mask(mask)
        return hm, mask_start, mask_end

    def test_pi_is_nan_for_fully_masked_windows(self):
        hm, ms, me = self._build_hm_with_mask()
        df = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                               statistics=["pi", "theta_w"])
        fully_masked = (df["start"] >= ms) & (df["end"] <= me)
        assert fully_masked.sum() > 0, "test needs at least one fully-masked window"
        assert df.loc[fully_masked, "pi"].isna().all(), (
            "fully-masked windows must report pi = NaN, got "
            f"{df.loc[fully_masked, 'pi'].tolist()}")
        assert df.loc[fully_masked, "theta_w"].isna().all()

    def test_accessible_windows_unaffected(self):
        hm, ms, me = self._build_hm_with_mask()
        df = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                               statistics=["pi"])
        # Windows entirely outside the mask should have finite pi.
        accessible = (df["end"] <= ms) | (df["start"] >= me)
        assert accessible.sum() > 0
        assert df.loc[accessible, "pi"].notna().all()
        assert (df.loc[accessible, "pi"] > 0).all()

    def test_segregating_sites_stays_zero_not_nan(self):
        """Raw-count stats remain 0 (not NaN) for fully-masked windows."""
        hm, ms, me = self._build_hm_with_mask()
        df = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                               statistics=["segregating_sites"])
        fully_masked = (df["start"] >= ms) & (df["end"] <= me)
        assert (df.loc[fully_masked, "segregating_sites"] == 0).all()

    def test_twopop_dxy_is_nan_for_fully_masked_windows(self):
        hm, ms, me = self._build_hm_with_mask()
        hm.sample_sets = {"a": list(range(0, 10)), "b": list(range(10, 20))}
        df = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                               statistics=["dxy", "da"],
                               populations=["a", "b"])
        fully_masked = (df["start"] >= ms) & (df["end"] <= me)
        assert fully_masked.sum() > 0
        assert df.loc[fully_masked, "dxy"].isna().all()
        assert df.loc[fully_masked, "da"].isna().all()

    def test_mu_var_is_nan_for_fully_masked_windows(self):
        """Fused snp_dist path: mu_var should be NaN, not 1.0 or count."""
        from pg_gpu.windowed_analysis import windowed_statistics_fused

        hm, ms, me = self._build_hm_with_mask()
        hm.transfer_to_gpu()
        bp_bins = np.arange(0, 100_001, 10_000, dtype=np.float64)
        r = windowed_statistics_fused(
            hm, bp_bins=bp_bins, statistics=("mu_var",),
            per_base=True)

        starts = r["start"]
        stops = r["end"]
        fully_masked = (starts >= ms) & (stops <= me)
        assert fully_masked.sum() > 0
        assert np.isnan(r["mu_var"][fully_masked]).all(), (
            "fully-masked windows must report mu_var = NaN, got "
            f"{r['mu_var'][fully_masked]}")


class TestOverlappingWindowsScatter:
    """Regression tests for issue #64.

    The scatter-add path in ``_windowed_thetas_scatter`` and
    ``_windowed_twopop_scatter`` used to assign each variant to exactly
    one window (the latest one whose start was <= pos), which for
    overlapping windows (``step_size < window_size``) under-counted
    every variant by ``step_size / window_size``. The fix replicates
    each variant's contribution across every window that actually
    contains it.
    """

    @pytest.fixture(scope="class")
    def sim_hm(self):
        import msprime
        ts = msprime.sim_ancestry(
            samples=50, sequence_length=1_000_000,
            recombination_rate=1e-8, population_size=10_000,
            ploidy=2, random_seed=42)
        ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=42)
        hm = HaplotypeMatrix.from_ts(ts)
        n = hm.num_haplotypes
        hm.sample_sets = {
            "pop1": list(range(n // 2)),
            "pop2": list(range(n // 2, n)),
        }
        return hm

    @pytest.mark.parametrize("step", [10_000, 5_000, 2_000, 1_000])
    def test_pi_overlapping_mean_matches_scalar(self, sim_hm, step):
        scalar = diversity.pi(sim_hm)
        df = windowed_analysis(sim_hm, window_size=10_000, step_size=step,
                               statistics=['pi'])
        # Coverage-weighted mean: each base is covered by up to
        # ceil(window/step) overlapping windows, so the mean of finite
        # per-window pi values is an unbiased estimator of the scalar.
        mean_pi = df['pi'].mean()
        assert np.isclose(mean_pi, scalar, rtol=0.1), (
            f"step={step}: mean_pi={mean_pi:.3e}, scalar={scalar:.3e}")

    @pytest.mark.parametrize("step", [10_000, 5_000, 1_000])
    def test_theta_w_overlapping_mean_matches_scalar(self, sim_hm, step):
        scalar = diversity.theta_w(sim_hm)
        df = windowed_analysis(sim_hm, window_size=10_000, step_size=step,
                               statistics=['theta_w'])
        mean_tw = df['theta_w'].mean()
        assert np.isclose(mean_tw, scalar, rtol=0.1), (
            f"step={step}: mean_theta_w={mean_tw:.3e}, scalar={scalar:.3e}")

    def _window_subset(self, hm, start, stop):
        """Build a fresh HM covering positions in [start, stop)."""
        import cupy as cp
        pos = hm.positions.get() if isinstance(hm.positions, cp.ndarray) else np.asarray(hm.positions)
        hap = hm.haplotypes.get() if isinstance(hm.haplotypes, cp.ndarray) else np.asarray(hm.haplotypes)
        mask = (pos >= start) & (pos < stop)
        return HaplotypeMatrix(hap[:, mask], pos[mask],
                               chrom_start=int(start), chrom_end=int(stop))

    def test_overlapping_matches_per_window_reference(self):
        """Every window's scatter output equals diversity.pi on its subset."""
        rng = np.random.RandomState(7)
        seq_len = 100_000
        positions = np.sort(rng.choice(np.arange(1, seq_len), size=600,
                                        replace=False))
        hap = rng.randint(0, 2, (20, len(positions)), dtype=np.int8)
        hm = HaplotypeMatrix(hap, positions, chrom_start=0, chrom_end=seq_len)

        window_size, step_size = 20_000, 5_000
        df = windowed_analysis(hm, window_size=window_size,
                               step_size=step_size, statistics=['pi'],
                               span_normalize=False)
        for start, pi_scatter in zip(df['start'], df['pi']):
            stop = start + window_size
            if stop > seq_len:
                continue  # edge windows use clipped spans — skip
            sub = self._window_subset(hm, start, stop)
            pi_ref = (diversity.pi(sub, span_normalize=False)
                      if sub.num_variants > 0 else 0.0)
            assert np.isclose(pi_scatter, pi_ref, rtol=1e-10, atol=1e-12), (
                f"window [{start}, {stop}): scatter={pi_scatter}, "
                f"ref={pi_ref}")

    def test_twopop_overlapping_mean_matches_scalar(self, sim_hm):
        scalar_dxy = divergence.dxy(sim_hm, "pop1", "pop2")
        for step in (10_000, 5_000, 1_000):
            df = windowed_analysis(sim_hm, window_size=10_000, step_size=step,
                                   statistics=['dxy', 'fst'],
                                   populations=['pop1', 'pop2'])
            mean_dxy = df['dxy'].mean()
            assert np.isclose(mean_dxy, scalar_dxy, rtol=0.1), (
                f"step={step}: mean_dxy={mean_dxy:.3e}, "
                f"scalar_dxy={scalar_dxy:.3e}")
            # fst is already a ratio so replication should leave it invariant
            # across step sizes (modulo sampling from different windows).
            assert df['fst'].notna().any()
            assert (df['fst'].dropna() >= -0.5).all()

    def test_non_overlapping_unchanged(self, sim_hm):
        """Guard: step==window windowed pi equals per-window diversity.pi, now
        that windowed_analysis uses the per-allele path (issue #100)."""
        window_size, step_size = 50_000, 50_000
        df = windowed_analysis(sim_hm, window_size=window_size,
                               step_size=step_size, statistics=['pi'],
                               span_normalize=False)
        for start, pi_scatter in zip(df['start'], df['pi']):
            stop = start + window_size
            if stop > sim_hm.chrom_end:
                continue
            sub = self._window_subset(sim_hm, start, stop)
            pi_ref = (diversity.pi(sub, span_normalize=False)
                      if sub.num_variants > 0 else 0.0)
            assert np.isclose(pi_scatter, pi_ref, rtol=1e-10, atol=1e-12)

    def test_twopop_non_overlapping_dxy_matches_scalar(self, sim_hm):
        """Per-window windowed dxy equals scalar divergence.dxy on the window
        subset, now that the two-pop path is per-allele (issue #100)."""
        window_size, step_size = 50_000, 50_000
        df = windowed_analysis(sim_hm, window_size=window_size,
                               step_size=step_size, statistics=['dxy'],
                               populations=['pop1', 'pop2'], span_normalize=False)
        for start, dxy_scatter in zip(df['start'], df['dxy']):
            stop = start + window_size
            if stop > sim_hm.chrom_end:
                continue
            sub = self._window_subset(sim_hm, start, stop)
            sub.sample_sets = sim_hm.sample_sets
            dxy_ref = (divergence.dxy(sub, 'pop1', 'pop2', span_normalize=False)
                       if sub.num_variants > 0 else 0.0)
            assert np.isclose(dxy_scatter, dxy_ref, rtol=1e-10, atol=1e-12)

    def test_max_daf_overlapping_windows(self):
        """max_daf per window reflects max DAF among contained variants,
        including variants shared between overlapping windows."""
        rng = np.random.RandomState(3)
        seq_len = 50_000
        positions = np.sort(rng.choice(np.arange(1, seq_len), size=300,
                                        replace=False))
        hap = rng.randint(0, 2, (20, len(positions)), dtype=np.int8)
        hm = HaplotypeMatrix(hap, positions, chrom_start=0, chrom_end=seq_len)

        window_size, step_size = 10_000, 2_500
        df = windowed_analysis(hm, window_size=window_size,
                               step_size=step_size, statistics=['max_daf'])
        # Reference: brute-force per-window max of d/n for variants in window
        dac = hap.sum(axis=0).astype(float)
        n = hap.shape[0]
        daf_all = dac / n
        for start, max_daf_scatter in zip(df['start'], df['max_daf']):
            stop = start + window_size
            in_win = (positions >= start) & (positions < stop)
            if not in_win.any():
                assert max_daf_scatter == 0.0
                continue
            seg = (dac > 0) & (dac < n)
            contrib = np.where(seg & in_win, daf_all, 0.0)
            ref = float(contrib.max()) if contrib.size else 0.0
            assert np.isclose(max_daf_scatter, ref, atol=1e-12), (
                f"window [{start}, {stop}): scatter={max_daf_scatter}, "
                f"ref={ref}")


class TestMultiallelicSinglePop:
    """Issue #100: single-pop windowed scalar stats must
    be multiallelic-correct -- each window equals the per-allele scalar
    ``diversity`` function on that window's subset -- on BOTH single-pop
    engines: the host scatter path (``_windowed_thetas_scatter``, reached by a
    pure single-pop scalar request) and the fused CUDA kernel
    (``_fused_windowed_kernel_v2`` via ``windowed_statistics_fused``)."""

    @pytest.fixture(scope="class")
    def sim_hm(self):
        import msprime
        ts = msprime.sim_ancestry(
            samples=25, sequence_length=100_000, recombination_rate=1e-8,
            population_size=20_000, ploidy=2, random_seed=42)
        ts = msprime.sim_mutations(
            ts, rate=1e-6, model=msprime.JC69(state_independent=True),
            random_seed=43)
        # Sanity: this configuration produces genuinely multiallelic sites,
        # so the per-allele path is actually exercised (not just biallelic).
        G = ts.genotype_matrix()
        n_multi = sum(np.unique(G[i]).size >= 3 for i in range(ts.num_sites))
        assert n_multi > 50, f"fixture not multiallelic enough: {n_multi}"
        return HaplotypeMatrix.from_ts(ts)

    def _window_subset(self, hm, start, stop):
        import cupy as cp
        pos = hm.positions.get() if isinstance(hm.positions, cp.ndarray) else np.asarray(hm.positions)
        hap = hm.haplotypes.get() if isinstance(hm.haplotypes, cp.ndarray) else np.asarray(hm.haplotypes)
        mask = (pos >= start) & (pos < stop)
        return HaplotypeMatrix(hap[:, mask], pos[mask],
                               chrom_start=int(start), chrom_end=int(stop))

    def test_scatter_path_matches_scalar(self, sim_hm):
        """Host scatter engine (no missing data): per-window pi/theta_w/
        segregating_sites/singletons/tajimas_d equal the per-allele scalar
        functions on the window subset."""
        window_size = 25_000
        df = windowed_analysis(sim_hm, window_size=window_size,
                               step_size=window_size,
                               statistics=['pi', 'theta_w', 'segregating_sites',
                                           'singletons', 'tajimas_d'],
                               span_normalize=False)
        for start, pi_w, tw_w, seg_w, sing_w, td_w in zip(
                df['start'], df['pi'], df['theta_w'], df['segregating_sites'],
                df['singletons'], df['tajimas_d']):
            stop = start + window_size
            if stop > sim_hm.chrom_end:
                continue
            sub = self._window_subset(sim_hm, start, stop)
            if sub.num_variants == 0:
                continue
            assert np.isclose(pi_w, diversity.pi(sub, span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            assert np.isclose(tw_w, diversity.theta_w(sub, span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            assert np.isclose(seg_w, diversity.segregating_sites(sub),
                              rtol=1e-9, atol=1e-12)
            assert sing_w == diversity.singleton_count(sub)
            td_ref = diversity.tajimas_d(sub)
            if np.isnan(td_w) or np.isnan(td_ref):
                assert np.isnan(td_w) and np.isnan(td_ref)
            else:
                assert np.isclose(td_w, td_ref, rtol=1e-9, atol=1e-12)

    def test_fused_kernel_matches_scalar(self, sim_hm):
        """Fused CUDA kernel: per-window pi/segregating/theta_h equal the
        per-allele scalar functions on the window subset."""
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        window_size = 25_000
        bp = np.arange(0, int(sim_hm.chrom_end) + window_size, window_size,
                       dtype=float)
        r = windowed_statistics_fused(
            sim_hm, bp_bins=bp,
            statistics=('pi', 'segregating_sites', 'theta_h'),
            per_base=False, chrom='1')
        for start, pi_w, seg_w in zip(r['start'], r['pi'],
                                      r['segregating_sites']):
            stop = start + window_size
            if stop > sim_hm.chrom_end:
                continue
            sub = self._window_subset(sim_hm, start, stop)
            if sub.num_variants == 0:
                continue
            assert np.isclose(pi_w, diversity.pi(sub, span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            assert np.isclose(seg_w, diversity.segregating_sites(sub),
                              rtol=1e-9, atol=1e-12)

    @pytest.fixture(scope="class")
    def sim_hm_missing(self, sim_hm):
        """Multiallelic data with ~10% missing calls injected (-1)."""
        import cupy as cp
        hap = (sim_hm.haplotypes.get()
               if isinstance(sim_hm.haplotypes, cp.ndarray)
               else np.asarray(sim_hm.haplotypes)).copy()
        pos = (sim_hm.positions.get()
               if isinstance(sim_hm.positions, cp.ndarray)
               else np.asarray(sim_hm.positions))
        rng = np.random.RandomState(7)
        hap[rng.random(hap.shape) < 0.1] = -1
        return HaplotypeMatrix(hap, pos, chrom_start=sim_hm.chrom_start,
                               chrom_end=sim_hm.chrom_end)

    def _check_fused_missing_data(self, hm, fn, **kwargs):
        """Shared body for the fused/chunked missing-data checks below."""
        window_size = 25_000
        bp = np.arange(0, int(hm.chrom_end) + window_size, window_size,
                       dtype=float)
        stats = ('pi', 'theta_w', 'segregating_sites', 'singletons',
                 'tajimas_d')
        r = fn(hm, bp_bins=bp, statistics=stats, per_base=False, chrom='1',
              **kwargs)
        for i, start in enumerate(r['start']):
            stop = start + window_size
            if stop > hm.chrom_end:
                continue
            sub = self._window_subset(hm, start, stop)
            if sub.num_variants == 0:
                continue
            assert np.isclose(r['pi'][i], diversity.pi(sub, span_normalize=False),
                              rtol=1e-9, atol=1e-11)
            assert np.isclose(r['theta_w'][i],
                              diversity.theta_w(sub, span_normalize=False),
                              rtol=1e-9, atol=1e-11)
            assert r['segregating_sites'][i] == diversity.segregating_sites(sub)
            assert r['singletons'][i] == diversity.singleton_count(sub)
            td_w, td_ref = r['tajimas_d'][i], diversity.tajimas_d(sub)
            if np.isnan(td_w) or np.isnan(td_ref):
                assert np.isnan(td_w) and np.isnan(td_ref)
            else:
                assert np.isclose(td_w, td_ref, rtol=1e-9, atol=1e-11)

    def test_fused_missing_data_matches_scalar(self, sim_hm_missing):
        """Fused CUDA kernel: pi/theta_w/segregating_sites/singletons/
        tajimas_d per window equal the scalar functions on the window
        subset, under missing data."""
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        self._check_fused_missing_data(sim_hm_missing, windowed_statistics_fused)

    def test_chunked_missing_data_matches_scalar(self, sim_hm_missing,
                                                 monkeypatch):
        """Chunked fused engine: same check as the fused test above, with
        chunking forced to a small size so multiple chunks per window are
        actually exercised."""
        from pg_gpu import _memutil
        from pg_gpu.windowed_analysis import windowed_statistics_fused_chunked
        monkeypatch.setattr(_memutil, 'estimate_fused_chunk_size',
                            lambda n_hap: 10)
        self._check_fused_missing_data(sim_hm_missing,
                                       windowed_statistics_fused_chunked)


class TestMultiallelicTwoPop:
    """Issue #100: two-pop windowed scalar stats must be
    multiallelic-correct -- each window equals the per-allele scalar
    ``divergence`` functions on that window's subset. Exercises the host scatter
    engine (``_windowed_twopop_scatter``, reached by a pure two-pop request)."""

    @pytest.fixture(scope="class")
    def sim_hm(self):
        import msprime
        ts = msprime.sim_ancestry(
            samples=30, sequence_length=100_000, recombination_rate=1e-8,
            population_size=20_000, ploidy=2, random_seed=42)
        ts = msprime.sim_mutations(
            ts, rate=1e-6, model=msprime.JC69(state_independent=True),
            random_seed=43)
        G = ts.genotype_matrix()
        n_multi = sum(np.unique(G[i]).size >= 3 for i in range(ts.num_sites))
        assert n_multi > 50, f"fixture not multiallelic enough: {n_multi}"
        hm = HaplotypeMatrix.from_ts(ts)
        n = hm.num_haplotypes
        hm.sample_sets = {"p1": list(range(n // 2)),
                          "p2": list(range(n // 2, n))}
        return hm

    def _window_subset(self, hm, start, stop):
        import cupy as cp
        pos = hm.positions.get() if isinstance(hm.positions, cp.ndarray) else np.asarray(hm.positions)
        hap = hm.haplotypes.get() if isinstance(hm.haplotypes, cp.ndarray) else np.asarray(hm.haplotypes)
        mask = (pos >= start) & (pos < stop)
        sub = HaplotypeMatrix(hap[:, mask], pos[mask],
                              chrom_start=int(start), chrom_end=int(stop))
        sub.sample_sets = hm.sample_sets
        return sub

    def test_scatter_dxy_fst_da_wc_match_scalar(self, sim_hm):
        window_size = 25_000
        df = windowed_analysis(sim_hm, window_size=window_size,
                               step_size=window_size,
                               statistics=['dxy', 'fst', 'da', 'fst_wc'],
                               populations=['p1', 'p2'], span_normalize=False)
        for start, dxy_w, fst_w, da_w, wc_w in zip(
                df['start'], df['dxy'], df['fst'], df['da'], df['fst_wc']):
            stop = start + window_size
            if stop > sim_hm.chrom_end:
                continue
            sub = self._window_subset(sim_hm, start, stop)
            if sub.num_variants == 0:
                continue
            assert np.isclose(dxy_w,
                              divergence.dxy(sub, 'p1', 'p2', span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            assert np.isclose(da_w,
                              divergence.da(sub, 'p1', 'p2', span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            wc_ref = divergence.fst_weir_cockerham(sub, 'p1', 'p2')
            if np.isnan(wc_w):
                # fst_weir_cockerham returns 0.0, not NaN, for this
                # undefined-ratio case.
                assert wc_ref == 0.0
            else:
                assert np.isclose(wc_w, wc_ref, rtol=1e-9, atol=1e-12)
            fst_ref = divergence.fst_hudson(sub, 'p1', 'p2')
            if np.isnan(fst_w) or np.isnan(fst_ref):
                assert np.isnan(fst_w) and np.isnan(fst_ref)
            else:
                assert np.isclose(fst_w, fst_ref, rtol=1e-9, atol=1e-12)

    def test_fused_dxy_fst_da_match_scalar(self, sim_hm):
        """Fused CUDA two-pop kernel: dxy/fst_hudson/fst_wc/da per window == scalar."""
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        window_size = 25_000
        bp = np.arange(0, int(sim_hm.chrom_end) + window_size, window_size,
                       dtype=float)
        r = windowed_statistics_fused(
            sim_hm, bp_bins=bp, statistics=('dxy', 'fst_hudson', 'fst_wc', 'da'),
            pop1='p1', pop2='p2', per_base=False, chrom='1')
        for start, dxy_w, fst_w, wc_w, da_w in zip(
                r['start'], r['dxy'], r['fst_hudson'], r['fst_wc'], r['da']):
            stop = start + window_size
            if stop > sim_hm.chrom_end:
                continue
            sub = self._window_subset(sim_hm, start, stop)
            if sub.num_variants == 0:
                continue
            assert np.isclose(dxy_w,
                              divergence.dxy(sub, 'p1', 'p2', span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            assert np.isclose(da_w,
                              divergence.da(sub, 'p1', 'p2', span_normalize=False),
                              rtol=1e-9, atol=1e-12)
            for got, ref in ((fst_w, divergence.fst_hudson(sub, 'p1', 'p2')),
                             (wc_w, divergence.fst_weir_cockerham(sub, 'p1', 'p2'))):
                if np.isnan(got) or np.isnan(ref):
                    assert np.isnan(got) and np.isnan(ref)
                else:
                    assert np.isclose(got, ref, rtol=1e-9, atol=1e-12)


class TestWindowedOneCallSiteBias:
    """The one-call-pair gate fixed in divergence._site_components_from_counts
    (see divergence.TestOneCallSiteBias) must hold wherever an engine
    recomputes its own per-site components, not just in the scalar
    functions: the host scatter engine and both fused kernels. dxy keeps
    its own looser one-call gate throughout, so this also checks it hasn't
    been dragged along by the fst/da fix."""

    @pytest.fixture(scope="class")
    def hm(self):
        rng = np.random.default_rng(1)
        n_sites = 4000
        hap = rng.integers(0, 2, (14, n_sites)).astype(np.int8)
        # pop2 is small with heavy random missingness, so many sites land it
        # at exactly one call -- the case the fix must drop.
        hap[12:14][rng.random((2, n_sites)) < 0.5] = -1
        pos = np.arange(n_sites) * 25 + 1
        matrix = HaplotypeMatrix(hap, pos, 1, n_sites * 25)
        matrix.sample_sets = {'p1': list(range(12)), 'p2': [12, 13]}
        return matrix

    def _window_subset(self, hm, start, stop):
        import cupy as cp
        pos = hm.positions.get() if isinstance(hm.positions, cp.ndarray) else np.asarray(hm.positions)
        hap = hm.haplotypes.get() if isinstance(hm.haplotypes, cp.ndarray) else np.asarray(hm.haplotypes)
        mask = (pos >= start) & (pos < stop)
        sub = HaplotypeMatrix(hap[:, mask], pos[mask],
                              chrom_start=int(start), chrom_end=int(stop))
        sub.sample_sets = hm.sample_sets
        return sub

    def _check_windows(self, hm, starts, window_size, dxy_vals, fst_vals,
                       da_vals=None):
        checked = 0
        for i, start in enumerate(starts):
            stop = start + window_size
            if stop > hm.chrom_end:
                continue
            sub = self._window_subset(hm, start, stop)
            if sub.num_variants == 0:
                continue
            assert np.isclose(
                dxy_vals[i], divergence.dxy(sub, 'p1', 'p2', span_normalize=False),
                rtol=1e-9, atol=1e-12)
            if da_vals is not None:
                assert np.isclose(
                    da_vals[i], divergence.da(sub, 'p1', 'p2', span_normalize=False),
                    rtol=1e-9, atol=1e-12)
            fst_w, fst_ref = fst_vals[i], divergence.fst_hudson(sub, 'p1', 'p2')
            if np.isnan(fst_w) or np.isnan(fst_ref):
                assert np.isnan(fst_w) and np.isnan(fst_ref)
            else:
                assert np.isclose(fst_w, fst_ref, rtol=1e-9, atol=1e-12)
            checked += 1
        # Would pass vacuously on an empty window set; make sure it didn't.
        assert checked > 5

    def test_scatter_matches_scalar(self, hm):
        window_size = 500
        df = windowed_analysis(hm, window_size=window_size, step_size=window_size,
                               statistics=['dxy', 'fst_hudson', 'da'],
                               populations=['p1', 'p2'], span_normalize=False)
        self._check_windows(hm, df['start'].to_numpy(), window_size,
                            df['dxy'].to_numpy(), df['fst_hudson'].to_numpy(),
                            df['da'].to_numpy())

    def test_fused_matches_scalar(self, hm):
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        hm.transfer_to_gpu()
        window_size = 500
        bp = np.arange(0, int(hm.chrom_end) + window_size, window_size,
                       dtype=float)
        r = windowed_statistics_fused(
            hm, bp_bins=bp, statistics=('dxy', 'fst_hudson', 'da'),
            pop1='p1', pop2='p2', per_base=False, chrom='1')
        self._check_windows(hm, r['start'], window_size, r['dxy'],
                            r['fst_hudson'], r['da'])

    def test_fused_chunked_matches_scalar(self, hm):
        """Same as the non-chunked fused kernel, but forced into several
        small chunks, so the fix's fst/da-vs-dxy accumulator split (acc_fst_den
        vs acc_dxy) is also checked across chunk boundaries, not just within
        one kernel launch."""
        from pg_gpu.windowed_analysis import windowed_statistics_fused_chunked
        from pg_gpu import _memutil
        hm.transfer_to_gpu()
        window_size = 500
        bp = np.arange(0, int(hm.chrom_end) + window_size, window_size,
                       dtype=float)
        orig = _memutil.estimate_fused_chunk_size
        _memutil.estimate_fused_chunk_size = lambda n, memory_fraction=0.35: 50
        try:
            r = windowed_statistics_fused_chunked(
                hm, bp_bins=bp, statistics=('dxy', 'fst_hudson', 'da'),
                pop1='p1', pop2='p2', per_base=False, chrom='1')
        finally:
            _memutil.estimate_fused_chunk_size = orig
        self._check_windows(hm, r['start'], window_size, r['dxy'],
                            r['fst_hudson'], r['da'])


class TestMultiallelicCap:
    """The fused windowed kernels can't represent an allele index at/above the
    per-allele cap (``_FUSED_MAX_ALLELES``); such sites are dropped before launch
    with a MultiallelicCapWarning, and the retained sites are computed exactly as
    if the over-cap sites were absent. (The host scatter engine has no cap, so
    this is fused-only.)"""

    def _build(self, seed=0):
        """Data with two over-cap sites among normal biallelic/low-multiallelic
        sites. Returns (hm, hm_clean, bp, overcap)."""
        from pg_gpu.windowed_analysis import _FUSED_MAX_ALLELES
        rng = np.random.RandomState(seed)
        n_hap, n_var, seq_len = 30, 60, 60_000
        # nucleotide-scale alleles that stay strictly under the cap
        within = min(4, _FUSED_MAX_ALLELES)
        positions = np.sort(rng.choice(np.arange(1, seq_len), size=n_var,
                                       replace=False)).astype(float)
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        # a few genuine multiallelic sites within the cap
        for j in range(0, n_var, 12):
            hap[:, j] = rng.randint(0, within, n_hap)
        # two sites that hit the cap: one allele index == _FUSED_MAX_ALLELES,
        # which the filter (>= cap) must drop
        overcap = [15, 37]
        for j in overcap:
            hap[:, j] = rng.randint(0, within, n_hap)
            hap[0, j] = _FUSED_MAX_ALLELES
        hm = HaplotypeMatrix(hap, positions, chrom_start=0, chrom_end=seq_len)
        keep = np.ones(n_var, dtype=bool)
        keep[overcap] = False
        hm_clean = HaplotypeMatrix(hap[:, keep], positions[keep],
                                   chrom_start=0, chrom_end=seq_len)
        for h in (hm, hm_clean):
            n = h.num_haplotypes
            h.sample_sets = {"p1": list(range(n // 2)),
                             "p2": list(range(n // 2, n))}
        bp = np.arange(0, seq_len + 20_000, 20_000, dtype=float)
        return hm, hm_clean, bp, overcap

    def test_fused_single_pop_cap_warns_and_matches(self):
        from pg_gpu import MultiallelicCapWarning
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        hm, hm_clean, bp, _ = self._build()
        stats = ('pi', 'segregating_sites', 'theta_h')
        with pytest.warns(MultiallelicCapWarning):
            r = windowed_statistics_fused(hm, bp_bins=bp, statistics=stats,
                                          per_base=False, chrom='1')
        r_clean = windowed_statistics_fused(hm_clean, bp_bins=bp,
                                            statistics=stats, per_base=False,
                                            chrom='1')
        for k in stats:
            np.testing.assert_allclose(r[k], r_clean[k], rtol=1e-12,
                                       equal_nan=True)
        # dropped sites are not counted
        np.testing.assert_array_equal(r['n_variants'], r_clean['n_variants'])

    def test_fused_chunked_cap_warns_and_matches(self):
        from pg_gpu import MultiallelicCapWarning
        from pg_gpu.windowed_analysis import windowed_statistics_fused_chunked
        hm, hm_clean, bp, _ = self._build()
        stats = ('pi', 'segregating_sites')
        with pytest.warns(MultiallelicCapWarning):
            r = windowed_statistics_fused_chunked(hm, bp_bins=bp,
                                                  statistics=stats,
                                                  per_base=False, chrom='1')
        r_clean = windowed_statistics_fused_chunked(hm_clean, bp_bins=bp,
                                                    statistics=stats,
                                                    per_base=False, chrom='1')
        for k in stats:
            np.testing.assert_allclose(r[k], r_clean[k], rtol=1e-12,
                                       equal_nan=True)

    def test_fused_two_pop_cap_warns_and_matches(self):
        from pg_gpu import MultiallelicCapWarning
        from pg_gpu.windowed_analysis import windowed_statistics_fused
        hm, hm_clean, bp, _ = self._build()
        stats = ('dxy', 'fst_hudson')
        with pytest.warns(MultiallelicCapWarning):
            r = windowed_statistics_fused(hm, bp_bins=bp, statistics=stats,
                                          pop1='p1', pop2='p2', per_base=False,
                                          chrom='1')
        r_clean = windowed_statistics_fused(hm_clean, bp_bins=bp, statistics=stats,
                                            pop1='p1', pop2='p2', per_base=False,
                                            chrom='1')
        for k in stats:
            np.testing.assert_allclose(r[k], r_clean[k], rtol=1e-12,
                                       equal_nan=True)


class TestCanonicalWindowSchema:
    """Regression for issue #70: every dispatch path must emit the same
    window prefix columns so that cross-path requests and downstream joins
    are not path-sensitive."""

    @pytest.fixture
    def hm(self):
        rng = np.random.default_rng(1)
        haps = rng.integers(0, 2, (20, 500), dtype=np.int8)
        return HaplotypeMatrix(haps, np.arange(500) * 1000, 0, 500_000)

    @pytest.mark.parametrize("stats", [
        ['pi'],
        ['tajimas_d'],
        ['pi', 'tajimas_d'],
        ['garud_h12'],
        ['garud_h12', 'garud_h2h1'],
        ['pi', 'garud_h12'],
    ])
    def test_prefix_is_canonical(self, hm, stats):
        df = windowed_analysis(hm, window_size=50_000, step_size=25_000,
                               statistics=stats, window_type='bp')
        assert tuple(df.columns[:len(CANONICAL_WINDOW_PREFIX)]) == CANONICAL_WINDOW_PREFIX, (
            f"statistics={stats}: expected prefix {CANONICAL_WINDOW_PREFIX}, "
            f"got {tuple(df.columns[:len(CANONICAL_WINDOW_PREFIX)])}")
        for stat in stats:
            assert stat in df.columns

    def test_twopop_prefix_is_canonical(self, hm):
        hm.sample_sets = {"a": list(range(10)), "b": list(range(10, 20))}
        df = windowed_analysis(hm, window_size=50_000, step_size=25_000,
                               statistics=['fst', 'dxy'],
                               populations=['a', 'b'])
        assert tuple(df.columns[:len(CANONICAL_WINDOW_PREFIX)]) == CANONICAL_WINDOW_PREFIX

    def test_mixed_singlepop_twopop_prefix_is_canonical(self, hm):
        hm.sample_sets = {"a": list(range(10)), "b": list(range(10, 20))}
        df = windowed_analysis(hm, window_size=50_000, step_size=25_000,
                               statistics=['pi', 'fst'],
                               populations=['a', 'b'])
        assert tuple(df.columns[:len(CANONICAL_WINDOW_PREFIX)]) == CANONICAL_WINDOW_PREFIX

    def test_center_equals_midpoint(self, hm):
        df = windowed_analysis(hm, window_size=50_000, step_size=25_000,
                               statistics=['pi'])
        np.testing.assert_array_equal(
            df['center'].to_numpy(),
            (df['start'].to_numpy() + df['end'].to_numpy()) // 2)

    def test_window_id_is_monotonic(self, hm):
        df = windowed_analysis(hm, window_size=50_000, step_size=25_000,
                               statistics=['garud_h12'])
        np.testing.assert_array_equal(
            df['window_id'].to_numpy(), np.arange(len(df)))


class TestWindowedGarudCorrectness:
    """Anchor windowed Garud H against scikit-allel's per-window
    garud_h. ``pg_gpu`` runs the windowed pass on the fallback engine;
    this confirms each window's H1 / H12 / H123 / H2H1 lines
    up with the canonical implementation."""

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_matches_allel_per_window(self, seed):
        import allel
        rng = np.random.default_rng(seed)
        n_hap = 32
        n_var = 600
        window_size_var = 50  # variants per window
        # Spread positions on a non-unit stride so a 50-bp grid and a 50-variant snp
        # grid diverge. Previous check passed even though the fused engine was silently using
        # a bp window_type, not snp.
        positions = (np.arange(n_var) * 100).astype(np.int64)
        chrom_len = int(positions[-1]) + 1
        haps = rng.integers(0, 2, (n_hap, n_var), dtype=np.int8)

        hm = HaplotypeMatrix(haps, positions, 0, chrom_len)
        df = windowed_analysis(hm,
                               window_size=window_size_var,
                               step_size=window_size_var,
                               window_type="snp",
                               statistics=["garud_h1", "garud_h12",
                                            "garud_h123", "garud_h2h1"])
        assert len(df) == n_var // window_size_var   # 12 genuine snp windows

        # Each tile window is exactly window_size_var variants on the
        # contiguous range; allel.garud_h expects (n_var, n_hap).
        for w, row in df.iterrows():
            v_lo = w * window_size_var
            v_hi = v_lo + window_size_var
            h_allel = haps[:, v_lo:v_hi].T.astype(np.int8)
            h1_a, h12_a, h123_a, h2h1_a = allel.garud_h(h_allel)
            np.testing.assert_allclose(row["garud_h1"], h1_a, rtol=1e-9,
                                        err_msg=f"H1 window {w}")
            np.testing.assert_allclose(row["garud_h12"], h12_a, rtol=1e-9,
                                        err_msg=f"H12 window {w}")
            np.testing.assert_allclose(row["garud_h123"], h123_a, rtol=1e-9,
                                        err_msg=f"H123 window {w}")
            np.testing.assert_allclose(row["garud_h2h1"], h2h1_a, rtol=1e-9,
                                        err_msg=f"H2H1 window {w}")


class TestWindowVariantRanges:
    """``_window_variant_ranges`` maps each window's bounds to its right-open
    contiguous variant-index range ``[start, stop)`` by locating them in a
    sorted reference axis -- the one membership rule every window family shares.

    Covered for all three reference modes: bp/regions (reference = positions,
    bp-valued bounds), snp + exclude (reference = kept variant indices, raw
    variant-index bounds remapped onto the post-exclude axis), and the ``None``
    passthrough (bounds already variant indices). Each is exercised across
    contiguous, overlapping, nested, unordered, empty and boundary-exact
    windows, with reference values recomputed by brute force (a boolean
    membership mask + ``searchsorted``), independent of any engine.
    """

    # Sorted variant positions, and a battery of windows exercising every
    # membership shape at once (listed out of start order on purpose, so the
    # unordered case is covered too).
    POS = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.int64)
    WIN = np.array([
        (0, 35), (35, 65), (65, 1000),   # a contiguous tiling
        (0, 1000),                        # nested superset of every variant
        (25, 55),                         # overlaps the first two
        (20, 20),                         # zero-width -> empty
        (200, 300),                       # out of range -> empty
        (40, 60),                         # boundary-exact: 40 in, 60 out
    ], dtype=np.float64)
    STARTS = WIN[:, 0]
    STOPS = WIN[:, 1]

    # snp-window case: the "windows" are raw variant-index ranges, and under
    # missing-data exclusion the surviving ("kept") variant indices are a sorted
    # subset of 0..n_var. Locating the raw bounds in `keep` remaps each window
    # onto the post-exclude axis. Bounds listed out of start order again, with
    # the empty and boundary-exact cases.
    KEEP = np.array([0, 2, 3, 5, 6, 9], dtype=np.int32)
    VAR = np.array([
        (0, 3),      # kept {0, 2}                   -> [0, 2)
        (3, 6),      # kept {3, 5}                   -> [2, 4)
        (0, 10),     # every kept index              -> [0, 6)
        (1, 2),      # 1 is excluded -> empty        -> [1, 1)
        (6, 9),      # boundary-exact: 6 in, 9 out   -> [4, 5)
        (9, 10),     # kept {9}                      -> [5, 6)
        (10, 20),    # out of range -> empty         -> [6, 6)
    ], dtype=np.int64)
    VAR_STARTS = VAR[:, 0]
    VAR_STOPS = VAR[:, 1]

    @classmethod
    def _member(cls):
        """Brute-force right-open membership mask, shape (n_win, n_var)."""
        return ((cls.POS[None, :] >= cls.STARTS[:, None])
                & (cls.POS[None, :] < cls.STOPS[:, None]))

    def test_ranges_match_bruteforce_membership(self):
        start, stop = _window_variant_ranges(self.POS, self.STARTS, self.STOPS)
        start, stop = start.get(), stop.get()
        # Right-open bounds, found by searching each window edge into positions.
        np.testing.assert_array_equal(
            start, np.searchsorted(self.POS, self.STARTS, side='left'))
        np.testing.assert_array_equal(
            stop, np.searchsorted(self.POS, self.STOPS, side='left'))
        # Membership is contiguous because positions are sorted, so the
        # [start, stop) index slice is exactly the member variants -- for every
        # window shape, empty windows (start == stop) included.
        member = self._member()
        for w in range(len(self.WIN)):
            np.testing.assert_array_equal(
                np.arange(start[w], stop[w]), np.where(member[w])[0],
                err_msg=f"window {w} = {tuple(self.WIN[w])}")

    def test_snp_ranges_remap_onto_kept_axis(self):
        # reference = keep: each raw variant-index bound is located among the
        # kept indices, so [start, stop) picks exactly the kept variants whose
        # raw index lies in the raw window [raw_start, raw_stop).
        start, stop = _window_variant_ranges(
            self.KEEP, self.VAR_STARTS, self.VAR_STOPS)
        start, stop = start.get(), stop.get()
        assert start.dtype == np.int64 and stop.dtype == np.int64
        np.testing.assert_array_equal(
            start, np.searchsorted(self.KEEP, self.VAR_STARTS, side='left'))
        np.testing.assert_array_equal(
            stop, np.searchsorted(self.KEEP, self.VAR_STOPS, side='left'))
        # Brute force: on the kept axis (position j holds raw index keep[j]) the
        # members of a raw window are a contiguous [start, stop) slice.
        for w in range(len(self.VAR)):
            lo, hi = self.VAR_STARTS[w], self.VAR_STOPS[w]
            member = np.where((self.KEEP >= lo) & (self.KEEP < hi))[0]
            np.testing.assert_array_equal(
                np.arange(start[w], stop[w]), member,
                err_msg=f"snp window {w} = {tuple(self.VAR[w])}")

    def test_none_reference_is_passthrough(self):
        # reference = None: the bounds are already variant indices (snp with no
        # exclusion, or raw pre-exclude windows), returned unchanged as int64.
        start, stop = _window_variant_ranges(
            None, self.VAR_STARTS, self.VAR_STOPS)
        assert start.dtype == np.int64 and stop.dtype == np.int64
        np.testing.assert_array_equal(start.get(), self.VAR_STARTS)
        np.testing.assert_array_equal(stop.get(), self.VAR_STOPS)


class TestWindowAccumulator:
    """Every ``_WindowAccumulator`` reducer equals the brute-force numpy result
    over each window's variant membership, across the contiguous / overlapping /
    nested / unordered / empty / boundary-exact windows of
    ``TestWindowVariantRanges``. This validates the helper directly, without an
    engine's statistic math in the way.
    """

    POS = TestWindowVariantRanges.POS
    WIN = TestWindowVariantRanges.WIN
    STARTS = TestWindowVariantRanges.STARTS
    STOPS = TestWindowVariantRanges.STOPS

    @classmethod
    def setup_class(cls):
        cls.member = TestWindowVariantRanges._member()
        cls.acc = _WindowAccumulator(cls.POS, cls.STARTS, cls.STOPS)

    @staticmethod
    def _host(a):
        return np.asarray(a.get()) if hasattr(a, 'get') else np.asarray(a)

    def test_counts(self):
        # counts() == stop - start == the per-window variant count.
        np.testing.assert_array_equal(self._host(self.acc.counts()),
                                      self.member.sum(axis=1))

    def test_sum(self):
        rng = np.random.RandomState(0)
        v = rng.randn(len(self.POS))
        got = self._host(self.acc.sum(v))
        exp = np.array([v[m].sum() for m in self.member])
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)

    def test_sum2d(self):
        rng = np.random.RandomState(1)
        mat = rng.randn(len(self.POS), 3)
        got = self._host(self.acc.sum2d(mat))
        exp = np.array([mat[m].sum(axis=0) for m in self.member])
        assert got.shape == (len(self.WIN), 3)
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)

    def test_mean_1d_default_ignores_nan(self):
        # The default valid mask is the finite entries, so a NaN inside a
        # populated window is dropped, not propagated; an empty window is NaN.
        v = np.arange(len(self.POS), dtype=float)
        v[2] = np.nan
        v[7] = np.nan
        got = self._host(self.acc.mean(v))
        exp = []
        for m in self.member:
            vals = v[m][np.isfinite(v[m])]
            exp.append(vals.mean() if vals.size else np.nan)
        np.testing.assert_allclose(got, np.array(exp), rtol=1e-12,
                                   equal_nan=True)

    def test_mean_1d_explicit_valid(self):
        import cupy as cp
        rng = np.random.RandomState(2)
        v = rng.randn(len(self.POS))
        valid = np.zeros(len(self.POS), dtype=bool)
        valid[::2] = True      # only even-index variants count
        got = self._host(self.acc.mean(v, valid=cp.asarray(valid)))
        exp = []
        for m in self.member:
            sel = m & valid
            exp.append(v[sel].mean() if sel.any() else np.nan)
        np.testing.assert_allclose(got, np.array(exp), rtol=1e-12,
                                   equal_nan=True)

    def test_mean_2d_divides_by_valid_entries(self):
        # A 2-D per_var averages over every valid (variant, item) entry, so a
        # window's divisor is its number of valid entries, not its variant
        # count; masked-out (NaN) entries never reach the sum.
        mat = np.arange(len(self.POS) * 2, dtype=float).reshape(-1, 2)
        mat[1, 0] = np.nan
        mat[4, 1] = np.nan
        got = self._host(self.acc.mean(mat))
        exp = []
        for m in self.member:
            block = mat[m]
            fin = block[np.isfinite(block)]
            exp.append(fin.mean() if fin.size else np.nan)
        np.testing.assert_allclose(got, np.array(exp), rtol=1e-12,
                                   equal_nan=True)

    def test_max_and_empty_init(self):
        rng = np.random.RandomState(3)
        v = rng.randn(len(self.POS))
        got = self.acc.max(v, init=-np.inf)     # host reduction -> numpy
        exp = np.array([v[m].max() if m.any() else -np.inf
                        for m in self.member])
        np.testing.assert_array_equal(got, exp)

    def test_max_preserves_float64(self):
        # cupy's indexed max reduces in float32, which is why this reducer runs
        # on the host. Two values equal in float32 but distinct in float64,
        # dropped into the same window: the float64-correct max must come back.
        hi = 1.0 + 2.0 ** -30
        assert np.float32(hi) == np.float32(1.0)   # they collapse in float32
        v = np.ones(len(self.POS), dtype=np.float64)
        v[0] = hi                                  # window 0 [0, 35) holds it
        got = self.acc.max(v)
        assert got[0] == hi                        # exact, not rounded to 1.0
        assert got[0] > 1.0

    def test_snp_keep_reference_counts_and_sum(self):
        # Building from a keep reference (snp + exclude) wires the remap through
        # __init__: counts and sum match a brute-force reduction over the kept
        # variants whose raw index falls in each raw window.
        keep = TestWindowVariantRanges.KEEP
        vs = TestWindowVariantRanges.VAR_STARTS
        ve = TestWindowVariantRanges.VAR_STOPS
        acc = _WindowAccumulator(keep, vs, ve)
        member = [np.where((keep >= lo) & (keep < hi))[0]
                  for lo, hi in zip(vs, ve)]
        np.testing.assert_array_equal(
            self._host(acc.counts()), np.array([len(m) for m in member]))
        rng = np.random.RandomState(4)
        v = rng.randn(len(keep))     # one value per kept variant (kept axis)
        got = self._host(acc.sum(v))
        exp = np.array([v[m].sum() for m in member])
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)

    def test_none_reference_counts_are_raw_spans(self):
        # reference = None: ranges are the raw variant indices verbatim, so each
        # window's count is simply hi - lo (no searchsort applied).
        vs = np.array([0, 2, 4, 6], dtype=np.int64)
        ve = np.array([3, 5, 7, 9], dtype=np.int64)
        acc = _WindowAccumulator(None, vs, ve)
        np.testing.assert_array_equal(self._host(acc.start), vs)
        np.testing.assert_array_equal(self._host(acc.stop), ve)
        np.testing.assert_array_equal(self._host(acc.counts()), ve - vs)


class TestWindowsEmptiedByExclude:
    """``_windows_emptied_by_exclude`` flags only windows that held variants
    before missing-data exclusion but none after -- the max_daf NaN-vs-0.0
    distinction. A window that never held a variant, or that keeps at least one
    after exclusion (even if partially excluded), is not flagged.
    """

    # Positions before exclusion, and the subset surviving it: the sites at
    # bp 20 and 30 are the ones dropped by missing_data='exclude'.
    PRE = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    POST = np.array([10, 40, 50], dtype=np.int64)
    WIN = np.array([
        (15, 35),    # had {20, 30}, both excluded -> emptied -> True
        (0, 15),     # had {10}, keeps {10}                   -> False
        (45, 55),    # had {50}, keeps {50}                   -> False
        (100, 200),  # never held a variant                   -> False
        (15, 45),    # had {20, 30, 40}, keeps {40}           -> False
    ], dtype=np.float64)
    STARTS = WIN[:, 0]
    STOPS = WIN[:, 1]

    def test_flags_only_fully_excluded_windows(self):
        post = _WindowAccumulator(self.POST, self.STARTS, self.STOPS)
        got = _windows_emptied_by_exclude(
            self.PRE, post, self.STARTS, self.STOPS)
        exp = np.array([True, False, False, False, False])
        assert got.dtype == bool          # host numpy mask, not a device array
        np.testing.assert_array_equal(got, exp)

    def test_matches_bruteforce(self):
        # Independent reference: emptied == (had any pre) AND (none post).
        pre_member = ((self.PRE[None, :] >= self.STARTS[:, None])
                      & (self.PRE[None, :] < self.STOPS[:, None]))
        post_member = ((self.POST[None, :] >= self.STARTS[:, None])
                       & (self.POST[None, :] < self.STOPS[:, None]))
        exp = (pre_member.sum(axis=1) > 0) & (post_member.sum(axis=1) == 0)
        post = _WindowAccumulator(self.POST, self.STARTS, self.STOPS)
        got = _windows_emptied_by_exclude(
            self.PRE, post, self.STARTS, self.STOPS)
        np.testing.assert_array_equal(got, exp)


class TestFusedPerSiteWindowMembership:
    """Per-site scatter stats land in the right-open [start, end) window
    that n_variants uses, and in every window covering them when windows
    overlap. Each window must equal the value recomputed from its own
    variant slice."""

    n_hap = 24
    n_var = 120

    @pytest.fixture
    def data(self):
        from pg_gpu.windowed_analysis import N_DAF_BINS
        rng = np.random.RandomState(4)
        hap = rng.randint(0, 2, (self.n_hap, self.n_var)).astype(np.int8)
        # Evenly spaced positions put variants exactly on window boundaries
        # (3000, 6000, 9000 for 3 kb windows).
        pos = np.arange(self.n_var) * 100
        hm = HaplotypeMatrix(hap, pos, 0, self.n_var * 100)
        dac = hap.sum(axis=0)
        # The engine's own binning formula; the subject here is membership,
        # not binning.
        daf_bin = np.minimum((dac / self.n_hap * N_DAF_BINS).astype(int),
                             N_DAF_BINS - 1)
        return hm, pos, dac, daf_bin

    def _check_window(self, row_hist, row_mu, member, dac, daf_bin, label,
                      row_nsl=None, nsl_all=None):
        from pg_gpu.windowed_analysis import N_DAF_BINS
        exp_hist = np.bincount(daf_bin[member],
                               minlength=N_DAF_BINS).astype(float)
        if exp_hist.sum() > 0:
            exp_hist = exp_hist / exp_hist.sum()   # daf_hist rows sum to 1
        np.testing.assert_allclose(row_hist, exp_hist,
                                   err_msg=f"daf_hist mismatch in {label}")
        is_edge = (dac[member] == 1) | (dac[member] == self.n_hap - 1)
        np.testing.assert_allclose(row_mu, is_edge.mean(), atol=1e-12,
                                   err_msg=f"mu_sfs mismatch in {label}")
        if nsl_all is None:
            return
        v = nsl_all[member]
        v = v[np.isfinite(v)]
        if len(v):
            np.testing.assert_allclose(row_nsl, v.mean(), atol=1e-9,
                                       err_msg=f"mean_nsl mismatch in {label}")

    @pytest.mark.parametrize("window,step", [
        pytest.param(3000, 3000, id="boundary-non-overlapping"),
        pytest.param(100, 100, id="every-variant-on-a-boundary"),
        pytest.param(2000, 1000, id="overlap-two-deep"),
        pytest.param(3000, 1000, id="overlap-three-deep"),
    ])
    def test_window_matches_own_slice(self, data, window, step):
        from pg_gpu import selection
        from pg_gpu.windowed_analysis import N_DAF_BINS
        hm, pos, dac, daf_bin = data
        nsl_all = np.asarray(selection.nsl(hm))
        wa = windowed_analysis(hm, window_size=window, step_size=step,
                               statistics=['mu_sfs', 'daf_hist',
                                           'mean_nsl', 'pi'])
        assert len(wa) > 1
        for _, row in wa.iterrows():
            s, e = row['start'], row['end']
            member = (pos >= s) & (pos < e)
            assert int(member.sum()) == int(row['n_variants'])
            if not member.any():
                continue
            hist = np.array([row[f'daf_bin_{b}'] for b in range(N_DAF_BINS)])
            self._check_window(hist, row['mu_sfs'], member, dac, daf_bin,
                               f"[{s}, {e})", row_nsl=row['mean_nsl'],
                               nsl_all=nsl_all)

    def test_direct_bp_bins_branch(self, data):
        # Calling the fused function with explicit contiguous bp_bins
        # exercises the branch without _win_starts/_win_stops.
        from pg_gpu.windowed_analysis import (windowed_statistics_fused,
                                              N_DAF_BINS)
        hm, pos, dac, daf_bin = data
        bp = np.array([0., 3000., 6000., 9000., 12000.])
        res = windowed_statistics_fused(
            hm, bp_bins=bp, statistics=('daf_hist', 'mu_sfs'),
            per_base=False)
        for wi in range(4):
            member = (pos >= bp[wi]) & (pos < bp[wi + 1])
            got_hist = np.array([res[f'daf_bin_{b}'][wi]
                                 for b in range(N_DAF_BINS)])
            self._check_window(got_hist, res['mu_sfs'][wi], member, dac,
                               daf_bin, f"bp bin {wi}")


def _region_case(seed=0):
    """A matrix plus custom regions (unsorted, overlapping/nested, gapped, and
    one with no variant) for the regions-dispatch agreement tests. Every
    engine gives a row per region, the empty one included.
    """
    rng = np.random.RandomState(seed)
    n_var = 400
    pos = np.sort(rng.choice(np.arange(1, 1_000_000), n_var, replace=False))
    hap = rng.randint(0, 2, (40, n_var)).astype(np.int8)
    hm = HaplotypeMatrix(hap, pos, 1, 999_999)
    hm.sample_sets = {'p1': list(range(20)), 'p2': list(range(20, 40))}
    # The last region falls between two variants, so it holds none.
    gap = int(np.argmax(np.diff(pos)))
    regions = pd.DataFrame({
        'start': [600_000, 100_000, 100_000, 400_000, int(pos[gap]) + 1],
        'end':   [900_000, 300_000, 250_000, 500_000, int(pos[gap + 1])],
    })
    return hm, regions


class TestEngineGridAgreement:
    """Both windowed engines tile the same grid for the same matrix,
    anchored at the matrix chromosome bounds when they are set."""

    def test_iterator_anchors_at_chrom_start(self):
        hm = _leading_gap_hm()
        it = WindowedAnalyzer(window_size=10_000, step_size=10_000,
                              statistics=['pi'],
                              progress_bar=False).compute(hm)
        assert int(it['start'].iloc[0]) == 0
        assert all(int(s) % 10_000 == 0 for s in it['start'])

    def test_iterator_grid_matches_fused(self):
        hm = _leading_gap_hm()
        fused = windowed_analysis(hm, window_size=10_000, step_size=10_000,
                                  statistics=['pi'])
        it = WindowedAnalyzer(window_size=10_000, step_size=10_000,
                              statistics=['pi'],
                              progress_bar=False).compute(hm)
        # Both engines report every window, empty ones included.
        assert list(fused['start'].astype(int)) == list(it['start'].astype(int))
        assert list(fused['end'].astype(int)) == list(it['end'].astype(int))
        assert list(fused['n_variants'].astype(int)) == \
            list(it['n_variants'].astype(int))
        np.testing.assert_allclose(it['pi'].values, fused['pi'].values,
                                   rtol=1e-9)

    def test_positions_fallback_without_chrom_bounds(self):
        rng = np.random.RandomState(3)
        pos = np.sort(rng.choice(np.arange(5_000, 50_000), 200,
                                 replace=False))
        hap = rng.randint(0, 2, (12, len(pos)), dtype=np.int8)
        hm = HaplotypeMatrix(hap, pos)
        it = WindowedAnalyzer(window_size=5_000, step_size=5_000,
                              statistics=['pi'],
                              progress_bar=False).compute(hm)
        assert int(it['start'].iloc[0]) == int(pos[0])

    def test_compute_region_tiles_from_region_start(self):
        rng = np.random.RandomState(0)
        n_var = 400
        pos = np.sort(rng.choice(np.arange(1, 1_000_000), n_var,
                                 replace=False))
        hm = HaplotypeMatrix(
            rng.randint(0, 2, (20, n_var)).astype(np.int8),
            pos, 1, 999_999)
        wa = WindowedAnalyzer(window_size=20_000, step_size=20_000,
                              statistics=['pi'],
                              progress_bar=False)
        r1 = wa.compute_region(hm, '1', 200_000, 300_000)
        r2 = wa.compute_region(hm, '1', 300_000, 400_000)
        # Windows anchor at each region's start, so consecutive region
        # calls tile without gaps or overlap.
        assert list(r1['start'].astype(int)) == \
            list(range(200_000, 300_000, 20_000))
        assert list(r2['start'].astype(int)) == \
            list(range(300_000, 400_000, 20_000))
        in1 = int(((pos >= 200_000) & (pos < 300_000)).sum())
        in2 = int(((pos >= 300_000) & (pos < 400_000)).sum())
        assert int(r1['n_variants'].sum()) == in1
        assert int(r2['n_variants'].sum()) == in2

    def test_region_windows_single_pop_all_engines(self):
        # window_type='regions' must honour the regions (one window each, not
        # the default bp grid -- the reported bug) and agree across all three
        # engines on the single-pop stats. A pure shared-stat request runs the
        # scatter engine; adding 'garud_h1' (fused-only) forces the fused
        # engine; the per-window fallback is the scalar-library reference both
        # are checked against. pi's agreement also confirms every path
        # normalizes by the region span (the second fault).
        hm, regions = _region_case()
        shared = ['pi', 'theta_w', 'tajimas_d', 'segregating_sites']
        scatter = windowed_analysis(hm, window_type='regions', regions=regions,
                                    statistics=shared)
        fused = windowed_analysis(hm, window_type='regions', regions=regions,
                                  statistics=shared + ['garud_h1'])
        fb = WindowedAnalyzer(window_type='regions', regions=regions,
                              statistics=shared + ['garud_h1'],
                              progress_bar=False).compute(hm)
        # Regions honoured, not the default bp grid.
        assert len(scatter) == len(fused) == len(fb) == len(regions)
        assert list(fused['start'].astype(int)) == list(regions['start'])
        assert list(fused['end'].astype(int)) == list(regions['end'])
        # Raw values agree against the fallback reference: scatter on the shared
        # stats, fused on those plus garud_h1 (which the scatter engine does
        # not compute).
        for k in shared + ['garud_h1']:
            np.testing.assert_allclose(fused[k].to_numpy(dtype=float),
                                       fb[k].to_numpy(dtype=float),
                                       rtol=1e-9, atol=1e-11, equal_nan=True,
                                       err_msg=f"fused vs fallback: {k}")
            if k in shared:
                np.testing.assert_allclose(
                    scatter[k].to_numpy(dtype=float),
                    fb[k].to_numpy(dtype=float),
                    rtol=1e-9, atol=1e-11, equal_nan=True,
                    err_msg=f"scatter vs fallback: {k}")

    def test_region_windows_two_pop_all_engines(self):
        # Two-pop stats over regions agree across all three engines, and dxy's
        # agreement confirms the region span normalization on the two-pop path.
        # The scatter and fused engines name a single pair after the bare
        # statistic; the fallback suffixes it with the population pair.
        # 'garud_h1' forces the fused engine off the pure-two-pop scatter path.
        hm, regions = _region_case(seed=1)
        pops = ['p1', 'p2']
        scatter = windowed_analysis(hm, window_type='regions', regions=regions,
                                    statistics=['fst_hudson', 'dxy'],
                                    populations=pops)
        fused = windowed_analysis(hm, window_type='regions', regions=regions,
                                  statistics=['fst_hudson', 'dxy', 'garud_h1'],
                                  populations=pops)
        fb = WindowedAnalyzer(window_type='regions', regions=regions,
                              statistics=['fst_hudson', 'dxy'],
                              populations=pops,
                              progress_bar=False).compute(hm)
        assert len(scatter) == len(fused) == len(fb) == len(regions)
        for bare, suffixed in (('fst_hudson', 'fst_hudson_p1_p2'),
                               ('dxy', 'dxy_p1_p2')):
            np.testing.assert_allclose(fused[bare].to_numpy(dtype=float),
                                       fb[suffixed].to_numpy(dtype=float),
                                       rtol=1e-9, atol=1e-11, equal_nan=True,
                                       err_msg=f"fused vs fallback: {bare}")
            np.testing.assert_allclose(scatter[bare].to_numpy(dtype=float),
                                       fb[suffixed].to_numpy(dtype=float),
                                       rtol=1e-9, atol=1e-11, equal_nan=True,
                                       err_msg=f"scatter vs fallback: {bare}")

    def test_snp_windows_single_pop_all_engines(self):
        # Fixed-count snp windows agree across all three engines on the
        # single-pop stats. As with the region case, a pure shared-stat request
        # runs the scatter engine, 'garud_h1' forces the fused engine, and the
        # per-window fallback is the reference. pi's agreement confirms every
        # path divides by the inclusive per-base span of a snp window
        # (first..last variant position) -- the span off-by-one these tests
        # guard against.
        hm, _ = _region_case()
        shared = ['pi', 'theta_w', 'tajimas_d', 'segregating_sites']
        kw = dict(window_type='snp', window_size=60, step_size=60)
        scatter = windowed_analysis(hm, statistics=shared, **kw)
        fused = windowed_analysis(hm, statistics=shared + ['garud_h1'], **kw)
        fb = WindowedAnalyzer(statistics=shared + ['garud_h1'],
                              progress_bar=False, **kw).compute(hm)
        assert len(scatter) == len(fused) == len(fb) > 1
        for k in shared + ['garud_h1']:
            np.testing.assert_allclose(fused[k].to_numpy(dtype=float),
                                       fb[k].to_numpy(dtype=float),
                                       rtol=1e-9, atol=1e-11, equal_nan=True,
                                       err_msg=f"fused vs fallback: {k}")
            if k in shared:
                np.testing.assert_allclose(
                    scatter[k].to_numpy(dtype=float),
                    fb[k].to_numpy(dtype=float),
                    rtol=1e-9, atol=1e-11, equal_nan=True,
                    err_msg=f"scatter vs fallback: {k}")

    def test_snp_windows_two_pop_all_engines(self):
        # Two-pop stats over fixed-count snp windows agree across all three
        # engines; dxy's agreement confirms the per-base span normalization on
        # the two-pop snp path. The fallback suffixes the population pair.
        hm, _ = _region_case(seed=1)
        pops = ['p1', 'p2']
        kw = dict(window_type='snp', window_size=60, step_size=60)
        scatter = windowed_analysis(hm, statistics=['fst_hudson', 'dxy'],
                                    populations=pops, **kw)
        fused = windowed_analysis(hm, statistics=['fst_hudson', 'dxy',
                                                  'garud_h1'],
                                  populations=pops, **kw)
        fb = WindowedAnalyzer(statistics=['fst_hudson', 'dxy'],
                              populations=pops,
                              progress_bar=False, **kw).compute(hm)
        assert len(scatter) == len(fused) == len(fb) > 1
        for bare, suffixed in (('fst_hudson', 'fst_hudson_p1_p2'),
                               ('dxy', 'dxy_p1_p2')):
            np.testing.assert_allclose(fused[bare].to_numpy(dtype=float),
                                       fb[suffixed].to_numpy(dtype=float),
                                       rtol=1e-9, atol=1e-11, equal_nan=True,
                                       err_msg=f"fused vs fallback: {bare}")
            np.testing.assert_allclose(scatter[bare].to_numpy(dtype=float),
                                       fb[suffixed].to_numpy(dtype=float),
                                       rtol=1e-9, atol=1e-11, equal_nan=True,
                                       err_msg=f"scatter vs fallback: {bare}")


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


class TestWindowedHetExpected:
    """``het_expected`` -- the per-window mean of per-site expected
    heterozygosity over the sites with a defined value -- equals the scalar
    ``diversity.heterozygosity_expected`` averaged over each window's variant
    subset, on every window family and both missing-data modes.

    This is the scalar-parity coverage that the removed ``windowed_statistics``
    engine carried (bp windows only), retargeted to ``windowed_analysis`` and
    extended to snp and regions (sorted, unordered, overlapping) windows.
    """

    @staticmethod
    def _matrix(missing=False, seed=0):
        rng = np.random.RandomState(seed)
        n_hap, n_var = 40, 400
        hap = rng.randint(0, 2, (n_hap, n_var)).astype(np.int8)
        if missing:
            hap[rng.random(hap.shape) < 0.1] = -1
        pos = np.sort(rng.choice(np.arange(1, 1_000_000), n_var, replace=False))
        return HaplotypeMatrix(hap, pos, 1, 999_999)

    @staticmethod
    def _subset(hm, start, stop):
        pos, hap = _host(hm.positions), _host(hm.haplotypes)
        mask = (pos >= start) & (pos < stop)
        return HaplotypeMatrix(hap[:, mask], pos[mask],
                               chrom_start=int(start), chrom_end=int(stop))

    @staticmethod
    def _ref(sub, missing_data):
        """np.nanmean of the per-site scalar He over the window subset, NaN for
        a window with no defined site -- the value het_expected must return."""
        he = np.asarray(
            diversity.heterozygosity_expected(sub, missing_data=missing_data),
            dtype=float)
        return float(np.nanmean(he)) if np.any(np.isfinite(he)) else np.nan

    def _check(self, hm, df, missing_data, inclusive_end=False):
        assert len(df) > 0
        for _, row in df.iterrows():
            # snp windows report 'end' as the last variant's position
            # (inclusive); bp and regions windows are half-open [start, end).
            stop = row['end'] + 1 if inclusive_end else row['end']
            got = row['het_expected']
            if row['n_variants'] == 0:
                # A window with no variant has no site to average.
                assert np.isnan(got), (row['start'], got)
                continue
            sub = self._subset(hm, row['start'], stop)
            ref = self._ref(sub, missing_data)
            if np.isnan(got) or np.isnan(ref):
                assert np.isnan(got) and np.isnan(ref), (row['start'], got, ref)
            else:
                assert np.isclose(got, ref, rtol=1e-9, atol=1e-11), \
                    (row['start'], got, ref)

    @pytest.mark.parametrize('missing_data', ['include', 'exclude'])
    def test_bp_windows(self, missing_data):
        hm = self._matrix(missing=(missing_data == 'exclude'))
        df = windowed_analysis(hm, window_size=100_000, step_size=100_000,
                               statistics=['het_expected'],
                               missing_data=missing_data)
        self._check(hm, df, missing_data)

    def test_snp_windows(self):
        hm = self._matrix()
        df = windowed_analysis(hm, window_size=50, step_size=50,
                               statistics=['het_expected'], window_type='snp')
        self._check(hm, df, 'include', inclusive_end=True)

    @pytest.mark.parametrize('missing_data', ['include', 'exclude'])
    def test_region_windows_unordered_overlapping(self, missing_data):
        hm, regions = _region_case()
        if missing_data == 'exclude':
            pos, hap = _host(hm.positions), _host(hm.haplotypes).copy()
            rng = np.random.RandomState(9)
            hap[rng.random(hap.shape) < 0.1] = -1
            hm = HaplotypeMatrix(hap, pos, 1, 999_999)
        df = windowed_analysis(hm, window_type='regions', regions=regions,
                               statistics=['het_expected'],
                               missing_data=missing_data)
        self._check(hm, df, missing_data)


class TestOneGridAllModes:
    """Every engine tiles the same grid whatever the missing-data mode, the
    trailing window clips at the chromosome end (an inclusive base), and
    degenerate inputs return empty results instead of crashing."""

    def _two_pop_edge_missing(self):
        rng = np.random.RandomState(11)
        hap = rng.randint(0, 2, (12, 60)).astype(np.int8)
        hap[0:6, 0:8] = -1     # pop1 missing at the left edge
        hap[6:12, 52:] = -1    # pop2 missing at the right edge
        pos = np.sort(rng.choice(np.arange(10, 9990), 60, replace=False))
        hm = HaplotypeMatrix(hap, pos.astype(np.int64))
        hm.sample_sets = {"p1": list(range(6)), "p2": list(range(6, 12))}
        return hm

    def test_mixed_exclude_asymmetric_missing_runs_on_one_grid(self):
        hm = self._two_pop_edge_missing()
        wa_ex = windowed_analysis(hm, window_size=1000, step_size=1000,
                                  statistics=['pi', 'fst_hudson'],
                                  populations=['p1', 'p2'],
                                  missing_data='exclude')
        wa_in = windowed_analysis(hm, window_size=1000, step_size=1000,
                                  statistics=['pi', 'fst_hudson'],
                                  populations=['p1', 'p2'],
                                  missing_data='include')
        assert list(wa_ex['start']) == list(wa_in['start'])
        assert list(wa_ex['end']) == list(wa_in['end'])
        assert {'fst_hudson', 'pi_p1', 'pi_p2'} <= set(wa_ex.columns)

    def test_exclude_fst_lands_on_labeled_window(self):
        from pg_gpu import divergence
        hm = self._two_pop_edge_missing()
        wa = windowed_analysis(hm, window_size=1000, step_size=1000,
                               statistics=['fst_hudson'],
                               populations=['p1', 'p2'],
                               missing_data='exclude',
                               span_normalize=False)
        pos = _host(hm.positions)
        complete = _host((hm.haplotypes >= 0).all(axis=0))
        for _, row in wa.iterrows():
            member = (pos >= row['start']) & (pos < row['end']) & complete
            if member.sum() == 0:
                continue
            sub = hm.get_subset(np.where(member)[0])
            sub.sample_sets = hm.sample_sets
            expected = divergence.fst(sub, 'p1', 'p2')
            got = row['fst_hudson']
            if np.isnan(expected) and np.isnan(got):
                continue
            np.testing.assert_allclose(got, expected, rtol=1e-10,
                                       err_msg=f"window {row['start']}")

    def test_trailing_window_clips_across_engines(self):
        from pg_gpu import diversity
        rng = np.random.RandomState(7)
        hap = rng.randint(0, 2, (10, 40)).astype(np.int8)
        pos = np.sort(rng.choice(np.arange(1, 9990), 40, replace=False))
        hm = HaplotypeMatrix(hap, pos.astype(np.int64), 0, 10000)
        wa_f = windowed_analysis(hm, window_size=3000, step_size=3000,
                                 statistics=['pi'])
        assert int(wa_f['end'].iloc[-1]) == 10001
        wa_it = WindowedAnalyzer(window_size=3000, step_size=3000,
                                 statistics=['pi'],
                                 progress_bar=False).compute(hm)
        assert int(np.asarray(wa_it['end'])[-1]) == 10001
        # per-base pi of the clipped window divides by the 1001 bases
        # 9000..10000 that exist inside the inclusive bounds
        member = (pos >= 9000) & (pos <= 10000)
        sub = hm.get_subset(np.where(member)[0])
        raw = diversity.pi(sub, span_normalize=False)
        np.testing.assert_allclose(wa_f['pi'].iloc[-1], raw / 1001,
                                   rtol=1e-10)

    def test_allele_cap_drop_keeps_per_site_stats_aligned(self):
        import warnings as _w
        rng = np.random.RandomState(3)
        hap = rng.randint(0, 2, (12, 40)).astype(np.int8)
        hap[0, 5] = 9          # beyond the fused per-allele capacity
        pos = (np.arange(40) * 100 + 50).astype(np.int64)
        hm = HaplotypeMatrix(hap, pos, 0, 3999)
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            wa = windowed_analysis(hm, window_size=1000, step_size=1000,
                                   statistics=['daf_hist', 'mu_sfs',
                                               'mean_nsl'])
        assert len(wa) == 4
        assert np.isfinite(wa['mu_sfs']).all()
        # the capped site is gone from its window's entries
        from pg_gpu import diversity
        sub = hm.get_subset(np.where((np.arange(40) != 5) & (pos < 1000))[0])
        exp_mu = diversity.mu_sfs(sub)
        np.testing.assert_allclose(wa['mu_sfs'].iloc[0], exp_mu, atol=1e-12)

    @pytest.mark.parametrize("engine", ["scatter", "fused", "fallback"])
    @pytest.mark.parametrize("missing_data", ["include", "exclude"])
    def test_single_variant_no_bounds_one_window(self, engine, missing_data):
        # With no bounds the region is [500, 500], one base: every engine
        # gives one 1-bp window that holds the variant.
        hm = HaplotypeMatrix(np.array([[0], [1], [1], [0]], dtype=np.int8),
                             np.array([500], dtype=np.int64))
        if engine == "fallback":
            wa = WindowedAnalyzer(window_size=1000, step_size=1000, statistics=['pi'],
                                  missing_data=missing_data, progress_bar=False).compute(hm)
        else:
            stats = ['pi'] if engine == "scatter" else ['pi', 'zns']
            wa = windowed_analysis(hm, window_size=1000, step_size=1000,
                                   statistics=stats, missing_data=missing_data)
        assert wa[['start', 'end', 'n_variants']].values.tolist() == [[500, 501, 1]]

    def test_variant_at_chrom_end_membership(self):
        # A variant at the inclusive chrom_end stays in a partial trailing
        # window.
        hap = np.tile(np.array([[0], [1], [1], [0]], dtype=np.int8), (1, 5))
        pos = np.array([100, 800, 1500, 2200, 2500], dtype=np.int64)
        partial = HaplotypeMatrix(hap.copy(), pos, 0, 2500)
        wa = windowed_analysis(partial, window_size=1000, step_size=1000,
                               statistics=['pi'])
        assert int(wa['n_variants'].sum()) == 5
        assert int(wa['end'].iloc[-1]) == 2501

    @pytest.mark.parametrize("engine", ["scatter", "fused", "fallback"])
    def test_aligned_grid_covers_variant_at_chrom_end(self, engine):
        # chrom_end is a base (bounds are inclusive). With chrom_end - chrom_start
        # a multiple of the step, the last window must still cover it, so a
        # variant sitting exactly there is counted on every engine.
        rng = np.random.default_rng(0)
        hap = rng.integers(0, 2, (20, 11)).astype(np.int8)
        pos = np.r_[np.arange(10) * 100 + 1, 1001]
        hm = HaplotypeMatrix(hap, pos, 1, 1001)
        if engine == "fallback":
            df = WindowedAnalyzer(window_size=1000, step_size=1000, statistics=["pi"],
                                  progress_bar=False).compute(hm)
        else:
            stats = ["pi"] if engine == "scatter" else ["pi", "zns"]
            df = windowed_analysis(hm, 1000, step_size=1000, statistics=stats)
        assert df["start"].tolist() == [1, 1001]
        assert df["end"].tolist() == [1001, 1002]
        assert df["n_variants"].tolist() == [10, 1]


class TestFallbackKeepsEmptyWindows:
    """The per-window fallback gives a row for a window or region with no
    variant, with the values the scatter and fused engines give it, so the
    rows of a request do not depend on which engine serves it."""

    REGIONS = pd.DataFrame({'start': [1, 1001, 2001, 1500],
                            'end': [1001, 2001, 3001, 1600]})

    @staticmethod
    def _hm():
        rng = np.random.default_rng(0)
        hap = rng.integers(0, 2, (8, 40)).astype(np.int8)
        hap[rng.random(hap.shape) < 0.05] = -1
        # No variant in [1001, 2001).
        pos = np.r_[np.arange(20) * 40 + 1, np.arange(20) * 40 + 2001]
        return HaplotypeMatrix(hap, pos, 1, 3000,
                               sample_sets={'a': [0, 1, 2, 3], 'b': [4, 5, 6, 7]})

    @pytest.mark.parametrize("window_type", ["bp", "regions", "snp"])
    @pytest.mark.parametrize("missing_data", ["include", "exclude"])
    @pytest.mark.parametrize("pops, stats", [
        (None, ['pi', 'theta_w', 'tajimas_d', 'segregating_sites', 'garud_h1',
                'het_expected']),
        (['a'], ['pi', 'theta_w', 'tajimas_d']),
        (['a', 'b'], ['dxy', 'fst', 'fst_hudson', 'fst_wc', 'da']),
    ], ids=["no-pop", "one-pop", "two-pop"])
    def test_fallback_matches_fast_engine(self, window_type, missing_data,
                                          pops, stats):
        if window_type == 'regions':
            kw = dict(window_type='regions', regions=self.REGIONS)
        elif window_type == 'snp':
            # 40 variants -> four non-overlapping 10-variant snp windows.
            kw = dict(window_type='snp', window_size=10, step_size=10)
        else:
            kw = dict(window_size=1000)
        fallback = WindowedAnalyzer(statistics=stats, populations=pops,
                                    missing_data=missing_data,
                                    progress_bar=False, **kw).compute(self._hm())
        fast = windowed_analysis(self._hm(), statistics=stats, populations=pops,
                                 missing_data=missing_data,
                                 **({'window_size': 1000} | kw))
        suffix = f"_{'_'.join(pops)}" if pops else ""
        fallback = fallback.rename(columns={f"{s}{suffix}": s for s in stats})
        assert len(fallback) == len(fast)
        # bp/regions have a window with no variant here; snp windows always hold
        # exactly window_size variants, so there is no empty one to assert on.
        if window_type != 'snp':
            assert 0 in fallback['n_variants'].tolist()
        np.testing.assert_array_equal(fallback['n_variants'], fast['n_variants'])
        for s in stats:
            np.testing.assert_allclose(fallback[s].to_numpy(float),
                                       fast[s].to_numpy(float),
                                       rtol=1e-9, equal_nan=True)


class TestSnpWindowEdges:
    """Fixed-count snp windows past the straightforward case: overlapping
    windows, a matrix with too few variants to fill one, and a window that
    'exclude' empties. The fast engines (scatter for the shared stats, fused
    once 'garud_h1' is asked for) must give the per-window fallback's rows and
    values in each.
    """

    @staticmethod
    def _hm(n_var, n_hap=10, seed=3, missing_cols=None):
        rng = np.random.default_rng(seed)
        hap = rng.integers(0, 2, (n_hap, n_var)).astype(np.int8)
        if missing_cols is not None:
            # Put a missing call in every listed column so 'exclude' drops it.
            hap[0, missing_cols] = -1
        pos = np.arange(n_var) * 100 + 1
        return HaplotypeMatrix(hap, pos, 1, n_var * 100,
                               sample_sets={'a': list(range(n_hap // 2)),
                                            'b': list(range(n_hap // 2, n_hap))})

    # A pure shared-stat list runs the scatter engine; adding 'garud_h1'
    # (fused-only) forces the fused engine. Both are checked against the
    # fallback.
    SCATTER = ['pi', 'theta_w', 'tajimas_d', 'segregating_sites']
    FUSED = ['pi', 'theta_w', 'garud_h1', 'het_expected']

    @pytest.mark.parametrize("stats", [SCATTER, FUSED], ids=["scatter", "fused"])
    @pytest.mark.parametrize("missing_data", ["include", "exclude"])
    def test_overlapping_windows_match_fallback(self, stats, missing_data):
        # step_size < window_size: consecutive snp windows share variants. The
        # fast path must advance by step and still divide each window by its
        # own inclusive span, so it agrees with the fallback window for window.
        missing = [2, 7, 11, 20, 26] if missing_data == 'exclude' else None
        hm = self._hm(30, missing_cols=missing)
        kw = dict(window_type='snp', window_size=10, step_size=4)
        fast = windowed_analysis(hm, statistics=stats,
                                 missing_data=missing_data, **kw)
        fb = WindowedAnalyzer(statistics=stats, missing_data=missing_data,
                              progress_bar=False, **kw).compute(hm)
        assert len(fast) == len(fb) > 1
        np.testing.assert_array_equal(fast['n_variants'], fb['n_variants'])
        for s in stats:
            np.testing.assert_allclose(fast[s].to_numpy(float),
                                       fb[s].to_numpy(float),
                                       rtol=1e-9, equal_nan=True,
                                       err_msg=f"{s}")

    @pytest.mark.parametrize("stats", [SCATTER, FUSED], ids=["scatter", "fused"])
    def test_too_few_variants_is_empty(self, stats):
        # n_variants < window_size: no window can be filled, so every engine
        # returns an empty frame (the fallback never enters its loop) rather
        # than one short window or a crash.
        hm = self._hm(6)
        kw = dict(window_type='snp', window_size=10, step_size=10)
        fb = WindowedAnalyzer(statistics=stats,
                              progress_bar=False, **kw).compute(hm)
        fast = windowed_analysis(hm, statistics=stats, **kw)
        assert len(fb) == 0
        assert len(fast) == 0

    @pytest.mark.parametrize("stats", [
        ['pi', 'theta_w', 'max_daf', 'segregating_sites'],
        ['pi', 'max_daf', 'garud_h1'],
    ], ids=["scatter", "fused"])
    def test_window_emptied_by_exclude_matches_fallback(self, stats):
        # Under 'exclude' a whole snp window can lose every variant to missing
        # data. max_daf must come back NaN there (not 0.0), matching the
        # fallback, which needs the pre-exclude variant ranges to tell an
        # exclude-emptied window from one that genuinely held no variant.
        hm = self._hm(15, missing_cols=range(5, 10))  # middle window emptied
        kw = dict(window_type='snp', window_size=5, step_size=5)
        fast = windowed_analysis(hm, statistics=stats,
                                 missing_data='exclude', **kw)
        fb = WindowedAnalyzer(statistics=stats, missing_data='exclude',
                              progress_bar=False, **kw).compute(hm)
        assert len(fast) == len(fb) == 3
        # The middle window is emptied by exclude; its neighbours keep variants.
        assert fast['n_variants'].tolist() == [5, 0, 5]
        assert np.isnan(fast['max_daf'].to_numpy(float)[1])
        for s in stats:
            np.testing.assert_allclose(fast[s].to_numpy(float),
                                       fb[s].to_numpy(float),
                                       rtol=1e-9, equal_nan=True,
                                       err_msg=f"{s}")


class TestMixedRequests:
    """Every engine returns n_variants and computes the singleton count, so
    naming either does not send a request to the per-window fallback; a mix
    that no one engine can compute gets an error that says why."""

    @staticmethod
    def _hm():
        rng = np.random.default_rng(1)
        hap = rng.integers(0, 2, (20, 30)).astype(np.int8)
        hap[rng.random(hap.shape) < 0.05] = -1
        return HaplotypeMatrix(hap, np.arange(30) * 100 + 1, 1, 3000,
                               sample_sets={'a': list(range(10)),
                                            'b': list(range(10, 20))})

    @pytest.mark.parametrize("stats", [['zns'], ['theta_h'], ['pi']])
    def test_n_variants_does_not_change_the_engine(self, stats):
        alone = windowed_analysis(self._hm(), 1000, statistics=stats)
        mixed = windowed_analysis(self._hm(), 1000,
                                  statistics=['n_variants'] + stats)
        pd.testing.assert_frame_equal(mixed, alone)

    def test_n_variants_alone(self):
        df = windowed_analysis(self._hm(), 1000, statistics=['n_variants'])
        assert df['n_variants'].tolist() == [10, 10, 10]

    @pytest.mark.parametrize("window_type", ["bp", "snp"])
    @pytest.mark.parametrize("pops", [None, ['a']])
    def test_singleton_names_are_one_count(self, window_type, pops):
        size = 1000 if window_type == 'bp' else 10
        kw = dict(window_type=window_type, populations=pops)
        both = windowed_analysis(self._hm(), size,
                                 statistics=['singletons', 'n_singletons'], **kw)
        cols = [c for c in both.columns if 'singletons' in str(c)]
        # One named population gives bare columns on every window type.
        assert sorted(cols) == ['n_singletons', 'singletons']
        pairs = [(c, 'n_' + c) for c in cols if c.startswith('singletons')]
        for a, b in pairs:
            np.testing.assert_array_equal(both[a], both[b])
        alias = windowed_analysis(self._hm(), size, statistics=['n_singletons'], **kw)
        assert not any(str(c).startswith('singletons') for c in alias.columns)

    @pytest.mark.parametrize("stats, names", [
        (['mean_r2', 'mu_var'], ['mu_var (fused engine)']),
        (['ld_decay', 'zns'], ['zns (fused engine)']),
    ])
    def test_mix_no_engine_computes_names_the_engines(self, stats, names):
        with pytest.raises(ValueError, match="No single windowed engine") as err:
            windowed_analysis(self._hm(), 1000, statistics=stats)
        for name in names:
            assert name in str(err.value)

    def test_unknown_name_is_called_unknown(self):
        with pytest.raises(ValueError, match="Unknown statistic: pie"):
            windowed_analysis(self._hm(), 1000, statistics=['pi', 'pie'])


def test_custom_statistic_sees_the_unfiltered_window():
    # A callable gets the window's matrix before any 'exclude' filter. It is
    # called on a window that 'exclude' emptied (n_variants 0, but two sites
    # in the matrix), and skipped only on a window with no variant at all.
    hap = np.array([[0, 1, -1, -1, 0],
                    [1, 0, 0, 0, -1]], dtype=np.int8)
    hm = HaplotypeMatrix(hap, np.array([10, 30, 50, 110, 130]), 1, 300)

    def matrix_variants_seen(window):
        return window.matrix.num_variants

    df = windowed_analysis(hm, window_size=100,
                           statistics=[matrix_variants_seen],
                           missing_data='exclude')
    assert df['n_variants'].tolist() == [2, 0, 0]
    np.testing.assert_array_equal(df['matrix_variants_seen'], [3, 2, np.nan])


class TestExcludeAlwaysPrefersFused:
    """Under 'exclude', a request mixing statistics the scatter engines
    can't jointly serve reaches the fused engine, not the per-window
    fallback."""

    @staticmethod
    def _hm(seed=0, rate=0.02):
        rng = np.random.default_rng(seed)
        n_hap, n_var = 30, 400
        hap = rng.integers(0, 2, (n_hap, n_var)).astype(np.int8)
        hap[rng.random(hap.shape) < rate] = -1
        return HaplotypeMatrix(hap, np.arange(n_var, dtype=np.int64) * 10)

    @pytest.mark.parametrize("stats", [
        ['pi', 'garud_h1'], ['segregating_sites', 'het_expected'],
    ])
    def test_routes_to_fused_not_fallback(self, stats):
        from unittest import mock
        from pg_gpu.windowed_analysis import StatisticsComputer
        with mock.patch.object(StatisticsComputer, "compute") as spy:
            windowed_analysis(self._hm(), window_size=1000, step_size=1000,
                              statistics=stats, missing_data='exclude')
        spy.assert_not_called()

    @pytest.mark.parametrize("stats", [
        ['pi'], ['garud_h1'], ['pi', 'garud_h1'],
    ])
    def test_matches_the_fallback(self, stats):
        kw = dict(window_size=1000, step_size=1000, statistics=stats,
                  missing_data='exclude')
        fast = windowed_analysis(self._hm(), **kw)
        fallback = WindowedAnalyzer(progress_bar=False, **kw).compute(self._hm())
        for s in stats:
            np.testing.assert_allclose(fast[s], fallback[s], equal_nan=True)

    def test_allele_cap_now_differs_from_the_fallback(self):
        # segregating_sites + het_expected isn't servable by a scatter
        # engine, so it reaches the fused engine, which has an allele cap
        # the fallback doesn't.
        from pg_gpu._warnings import MultiallelicCapWarning
        n_hap, n_var = 4, 5
        hap = np.zeros((n_hap, n_var), dtype=np.int8)
        hap[0, 3] = 9
        hm = HaplotypeMatrix(hap, np.arange(n_var, dtype=np.int64) * 10)
        kw = dict(window_size=n_var * 10, step_size=n_var * 10,
                  statistics=['segregating_sites', 'het_expected'], missing_data='exclude')
        with pytest.warns(MultiallelicCapWarning):
            fast = windowed_analysis(hm, **kw)
        fallback = WindowedAnalyzer(progress_bar=False, **kw).compute(hm)
        assert fast['n_variants'][0] == n_var - 1
        assert fallback['n_variants'][0] == n_var
