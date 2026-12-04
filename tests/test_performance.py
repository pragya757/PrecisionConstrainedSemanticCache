"""
Performance regression test to ensure new features stay within latency budget.
Measures p50, p95, p99 latencies and compares against baseline.
"""

import time
import statistics
from typing import List, Dict, Any
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.pipeline import SimilarityPipeline
import config


# ============================================================================
# Test Queries (representative sample)
# ============================================================================

PERF_TEST_QUERIES = [
    # Simple paraphrases
    ("What is force?", "Define force"),
    ("Weather in Delhi", "Delhi weather"),
    
    # Time canonicalization
    ("Call at 2 PM", "Call at 14:00"),
    ("Meet at 9 AM", "Meeting at 09:00"),
    
    # Date canonicalization
    ("Book flight for 6th June", "Flight on June 6"),
    ("Meeting on 15th March", "March 15 meeting"),
    
    # Person matching
    ("Who is Ramesh Singh?", "Who is Ramesh Kapoor?"),
    ("Call Ramesh", "Call Ramesh Singh"),
    
    # PA intents
    ("Set alarm for 6 AM", "Wake me up at 6 AM"),
    ("Send message to Priya", "Text Priya"),
    
    # Definition queries
    ("What is ML?", "Define machine learning"),
    ("What is a CPU?", "What is a GPU?"),
    
    # Complex queries
    ("Best hotels in New York City", "Hotels near NYC"),
    ("Distance between Delhi and Mumbai", "How far is Delhi from Mumbai?"),
    
    # Edge cases
    ("Turn on Bluetooth", "Turn off Bluetooth"),
    ("Population of France", "Area of France"),
]


# ============================================================================
# Performance Testing Functions
# ============================================================================

def measure_latency(
    pipeline: SimilarityPipeline,
    query_pairs: List[tuple],
    warmup_runs: int = 3,
    test_runs: int = 20
) -> Dict[str, float]:
    """
    Measure latency statistics for a set of query pairs.
    
    Args:
        pipeline: Initialized SimilarityPipeline
        query_pairs: List of (query1, query2) tuples
        warmup_runs: Number of warmup iterations
        test_runs: Number of test iterations per pair
        
    Returns:
        Dictionary with latency statistics (p50, p95, p99, mean)
    """
    latencies = []
    
    # Warmup phase (load models, JIT compilation, etc.)
    print("Warming up...")
    for q1, q2 in query_pairs[:2]:  # Use first 2 pairs for warmup
        for _ in range(warmup_runs):
            pipeline.compare(q1, q2, include_trace=False)
    
    # Test phase
    print(f"Running {len(query_pairs)} query pairs x {test_runs} iterations...")
    
    for idx, (q1, q2) in enumerate(query_pairs, 1):
        for run in range(test_runs):
            start = time.perf_counter()
            pipeline.compare(q1, q2, include_trace=False)
            end = time.perf_counter()
            
            latency_ms = (end - start) * 1000
            latencies.append(latency_ms)
        
        if idx % 5 == 0:
            print(f"  Completed {idx}/{len(query_pairs)} pairs")
    
    # Calculate statistics
    latencies.sort()
    n = len(latencies)
    
    stats = {
        'mean': statistics.mean(latencies),
        'median': statistics.median(latencies),
        'stdev': statistics.stdev(latencies) if n > 1 else 0.0,
        'min': min(latencies),
        'max': max(latencies),
        'p50': latencies[int(n * 0.50)],
        'p95': latencies[int(n * 0.95)],
        'p99': latencies[int(n * 0.99)],
        'total_measurements': n,
    }
    
    return stats


def run_performance_test(
    feature_preset: str = None,
    baseline_p95: float = None
) -> Dict[str, Any]:
    """
    Run performance test with specified feature preset.
    
    Args:
        feature_preset: Feature preset to test ('conservative', 'balanced', etc.)
        baseline_p95: Baseline p95 latency for comparison
        
    Returns:
        Performance test results
    """
    print("\n" + "="*80)
    print(f"Performance Regression Test - Preset: {feature_preset or 'default'}")
    print("="*80 + "\n")
    
    # Apply preset if specified
    if feature_preset:
        print(f"Applying preset: {feature_preset}")
        config.apply_preset(feature_preset)
        print(f"Active features: {config.get_active_features()}\n")
    
    # Initialize pipeline
    pipeline = SimilarityPipeline(enable_cache=False)  # Disable cache for fair measurement
    
    # Measure latency
    print(f"Testing with {len(PERF_TEST_QUERIES)} query pairs\n")
    stats = measure_latency(pipeline, PERF_TEST_QUERIES, warmup_runs=3, test_runs=20)
    
    # Print results
    print("\n" + "="*80)
    print("Latency Statistics")
    print("="*80 + "\n")
    
    print(f"Mean:     {stats['mean']:7.2f} ms")
    print(f"Median:   {stats['median']:7.2f} ms")
    print(f"Std Dev:  {stats['stdev']:7.2f} ms")
    print(f"Min:      {stats['min']:7.2f} ms")
    print(f"Max:      {stats['max']:7.2f} ms")
    print(f"\nPercentiles:")
    print(f"P50:      {stats['p50']:7.2f} ms")
    print(f"P95:      {stats['p95']:7.2f} ms")
    print(f"P99:      {stats['p99']:7.2f} ms")
    
    # Check against budget
    budget = config.PERF_BUDGET_MS_P95
    budget_status = "✓ PASS" if stats['p95'] <= budget else "✗ FAIL"
    print(f"\nBudget:   {budget:7.2f} ms (p95)")
    print(f"Status:   {budget_status}")
    
    # Check against baseline if provided
    if baseline_p95:
        increase_ms = stats['p95'] - baseline_p95
        increase_pct = (increase_ms / baseline_p95) * 100
        
        print(f"\nBaseline: {baseline_p95:7.2f} ms (p95)")
        print(f"Increase: {increase_ms:+7.2f} ms ({increase_pct:+.1f}%)")
        
        regression_status = "✓ ACCEPTABLE" if increase_ms <= 10 else "✗ REGRESSION"
        print(f"Status:   {regression_status}")
    
    return {
        'preset': feature_preset or 'default',
        'stats': stats,
        'budget': budget,
        'passes_budget': stats['p95'] <= budget,
        'baseline_p95': baseline_p95,
        'regression': stats['p95'] - baseline_p95 if baseline_p95 else None,
    }


def compare_all_presets():
    """
    Compare performance across all feature presets.
    """
    presets = [None, 'conservative', 'balanced', 'production', 'aggressive']
    
    print("\n" + "="*80)
    print("Performance Comparison - All Presets")
    print("="*80 + "\n")
    
    results = []
    
    # Measure baseline (no features)
    print("Measuring baseline (all features OFF)...")
    config.KILL_SWITCH_NEW_LOGIC = True
    baseline_result = run_performance_test(feature_preset=None)
    baseline_p95 = baseline_result['stats']['p95']
    results.append(baseline_result)
    
    # Reset kill switch
    config.KILL_SWITCH_NEW_LOGIC = False
    
    # Test each preset
    for preset in presets[1:]:  # Skip None (already tested as baseline)
        print(f"\n\nTesting preset: {preset}")
        result = run_performance_test(feature_preset=preset, baseline_p95=baseline_p95)
        results.append(result)
    
    # Print comparison table
    print("\n\n" + "="*80)
    print("Performance Comparison Table")
    print("="*80 + "\n")
    
    print(f"{'Preset':<20} {'P50 (ms)':<12} {'P95 (ms)':<12} {'P99 (ms)':<12} {'vs Baseline':<15} {'Budget':<10}")
    print("-" * 90)
    
    for result in results:
        preset_name = result['preset'] if result['preset'] else 'baseline'
        stats = result['stats']
        
        regression = ""
        if result['regression'] is not None:
            regression = f"+{result['regression']:.1f} ms"
        
        budget_status = "✓" if result['passes_budget'] else "✗"
        
        print(f"{preset_name:<20} {stats['p50']:>7.2f}     {stats['p95']:>7.2f}     "
              f"{stats['p99']:>7.2f}     {regression:<15} {budget_status:<10}")
    
    # Recommendations
    print("\n" + "="*80)
    print("Recommendations")
    print("="*80 + "\n")
    
    # Find preset with best balance of speed and features
    valid_results = [r for r in results if r['passes_budget'] and r['preset'] is not None]
    
    if valid_results:
        # Prefer production preset if it passes, otherwise most aggressive that passes
        recommended = None
        for r in reversed(valid_results):  # Check from aggressive to conservative
            if r['preset'] == 'production':
                recommended = r
                break
        
        if not recommended:
            recommended = valid_results[-1]  # Most aggressive that passes
        
        print(f"✓ Recommended preset: {recommended['preset']}")
        print(f"  P95 latency: {recommended['stats']['p95']:.2f} ms")
        print(f"  Regression: +{recommended['regression']:.1f} ms from baseline")
    else:
        print("✗ No preset meets performance budget")
        print(f"  Budget: {config.PERF_BUDGET_MS_P95} ms (p95)")


def run_stress_test(iterations: int = 100):
    """
    Run stress test with many iterations to check for performance degradation.
    
    Args:
        iterations: Number of iterations per query pair
    """
    print("\n" + "="*80)
    print(f"Stress Test - {iterations} iterations")
    print("="*80 + "\n")
    
    # Use production preset
    config.apply_preset('production')
    pipeline = SimilarityPipeline(enable_cache=False)
    
    latencies = []
    
    print(f"Running {len(PERF_TEST_QUERIES)} query pairs x {iterations} iterations...")
    
    for idx, (q1, q2) in enumerate(PERF_TEST_QUERIES, 1):
        pair_latencies = []
        
        for i in range(iterations):
            start = time.perf_counter()
            pipeline.compare(q1, q2, include_trace=False)
            end = time.perf_counter()
            
            latency_ms = (end - start) * 1000
            pair_latencies.append(latency_ms)
            latencies.append(latency_ms)
        
        # Check for degradation over time
        first_half = statistics.mean(pair_latencies[:iterations//2])
        second_half = statistics.mean(pair_latencies[iterations//2:])
        degradation = ((second_half - first_half) / first_half) * 100
        
        print(f"  Pair {idx:2d}: Mean={statistics.mean(pair_latencies):6.2f} ms, "
              f"Degradation={degradation:+.1f}%")
    
    # Overall statistics
    print("\n" + "="*80)
    print("Overall Statistics")
    print("="*80 + "\n")
    
    latencies.sort()
    n = len(latencies)
    
    print(f"Total measurements: {n}")
    print(f"Mean:     {statistics.mean(latencies):7.2f} ms")
    print(f"Median:   {statistics.median(latencies):7.2f} ms")
    print(f"P95:      {latencies[int(n * 0.95)]:7.2f} ms")
    print(f"P99:      {latencies[int(n * 0.99)]:7.2f} ms")
    
    # Check for overall degradation
    first_100 = statistics.mean(latencies[:100])
    last_100 = statistics.mean(latencies[-100:])
    overall_degradation = ((last_100 - first_100) / first_100) * 100
    
    print(f"\nFirst 100 mean:  {first_100:.2f} ms")
    print(f"Last 100 mean:   {last_100:.2f} ms")
    print(f"Degradation:     {overall_degradation:+.1f}%")
    
    if abs(overall_degradation) < 5:
        print("\n✓ No significant performance degradation detected")
    else:
        print(f"\n✗ Performance degradation detected: {overall_degradation:+.1f}%")


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Performance regression test")
    parser.add_argument('--preset', choices=['conservative', 'balanced', 'production', 'aggressive'],
                       help='Test specific preset')
    parser.add_argument('--compare', action='store_true',
                       help='Compare all presets')
    parser.add_argument('--stress', action='store_true',
                       help='Run stress test')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Stress test iterations (default: 100)')
    parser.add_argument('--baseline-p95', type=float,
                       help='Baseline p95 latency for comparison')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_all_presets()
    elif args.stress:
        run_stress_test(args.iterations)
    elif args.preset:
        run_performance_test(args.preset, args.baseline_p95)
    else:
        # Default: test production preset
        run_performance_test('production', args.baseline_p95)