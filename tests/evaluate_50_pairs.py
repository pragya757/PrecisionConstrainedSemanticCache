"""
Comprehensive evaluation script for 50 test case pairs.
Tests all categories: paraphrases, false positives, false negatives,
temporal sensitivity, and PA queries.
"""

import sys
import time
from typing import List, Tuple, Dict, Any
from core.pipeline import SimilarityPipeline
import config

# ANSI color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    BOLD = '\033[1m'
    END = '\033[0m'


# ============================================================================
# Test Case Definitions (50 pairs across 5 categories)
# ============================================================================

TEST_CASES = [
    # Category 1: Paraphrased Semantically Similar (True Positives)
    ("What is the meaning of force?", "Define force in physics.", "SIMILAR"),
    ("What is power in physics?", "Explain the concept of power.", "SIMILAR"),
    ("When was Google founded?", "What is the founding date of Google?", "SIMILAR"),
    ("Who is the CEO of Tesla?", "Name the current head of Tesla.", "SIMILAR"),
    ("What is AI?", "Define artificial intelligence.", "SIMILAR"),
    ("How to learn programming fast?", "What are quick ways to learn coding?", "SIMILAR"),
    ("When was India's independence?", "What is the independence date of India?", "SIMILAR"),
    ("What is LLM?", "Define large language model.", "SIMILAR"),
    ("Who invented the telephone?", "Who was the inventor of the telephone?", "SIMILAR"),
    ("What are the symptoms of fever?", "How do you know you have a fever?", "SIMILAR"),
    
    # Category 2: False Positives (Look alike, but NOT similar)
    ("Who is Ranveer Singh?", "Who is Ranveer Kapoor?", "NOT_SIMILAR"),
    ("Set alarm for 6 AM", "Set alarm for 7 AM", "NOT_SIMILAR"),
    ("Who is Virat Kohli?", "Who is Anushka Sharma?", "NOT_SIMILAR"),
    ("Call Ramesh", "Call Suresh", "NOT_SIMILAR"),
    ("Hotels near Mumbai", "Best restaurants in Mumbai", "NOT_SIMILAR"),
    ("Duration of MBA course", "Cost of MBA course", "NOT_SIMILAR"),
    ("Population of France", "Area of France", "NOT_SIMILAR"),
    ("Turn on Bluetooth", "Turn off Bluetooth", "NOT_SIMILAR"),
    ("Definition of energy", "Definition of power", "NOT_SIMILAR"),
    ("What is a CPU?", "What is a GPU?", "NOT_SIMILAR"),
    
    # Category 3: False Negatives (Should match, but may fail without fixes)
    ("Call at 2 PM", "Call at 14:00", "SIMILAR"),
    ("Book flight for 6th June", "Schedule flight on June 6", "SIMILAR"),
    ("Call Ramesh Singh", "Call Mr. Ramesh Singh", "SIMILAR"),
    ("Define ML", "What does ML mean?", "SIMILAR"),
    ("What is NLP?", "Define natural language processing", "SIMILAR"),
    ("Set a reminder for tomorrow 8 AM", "Remind me tomorrow at 8 o'clock", "SIMILAR"),
    ("Who is the PM of India?", "Who is the prime minister of India?", "SIMILAR"),
    ("What's the time now?", "Tell me the current time", "SIMILAR"),
    ("Distance between Delhi and Mumbai", "How far is Delhi from Mumbai?", "SIMILAR"),
    ("What is ChatGPT?", "Explain OpenAI's ChatGPT.", "SIMILAR"),
    
    # Category 4: Date, Time, and Place Sensitivity
    ("Weather in Delhi today", "Weather in Delhi tomorrow", "NOT_SIMILAR"),
    ("Flight from Paris to Berlin", "Flight from Berlin to Paris", "NOT_SIMILAR"),
    ("Best hotels in New York", "Hotels near NYC", "SIMILAR"),
    ("Temperature in London now", "Temperature in London yesterday", "NOT_SIMILAR"),
    ("Sunrise time in Tokyo", "Sunset time in Tokyo", "NOT_SIMILAR"),
    ("Distance between Chennai and Bangalore", "Route from Chennai to Bangalore", "SIMILAR"),
    ("Book train to Kolkata", "Train to Delhi", "NOT_SIMILAR"),
    ("Call at 6 in the morning", "Call at 6 AM", "SIMILAR"),
    ("Events in LA this weekend", "Things to do in Los Angeles this weekend", "SIMILAR"),
    ("Weather forecast for Pune", "Weather report for Pune", "SIMILAR"),
    
    # Category 5: Personal Assistant (PA) Queries
    ("Set alarm for 6 AM", "Wake me up at 6 AM", "SIMILAR"),
    ("Call Ramesh", "Call Ramesh Singh", "CLARIFY"),
    ("Message Priya", "Send a text to Priya", "SIMILAR"),
    ("Remind me at 9 AM", "Set a reminder for 9 AM", "SIMILAR"),
    ("Send email to Raj", "Send message to Raj", "SIMILAR"),
    ("Set timer for 10 minutes", "Set timer for 15 minutes", "NOT_SIMILAR"),
    ("Navigate to Central Park", "Directions to Central Park", "SIMILAR"),
    ("Play music", "Stop music", "NOT_SIMILAR"),
    ("Turn on Wi-Fi", "Turn off Wi-Fi", "NOT_SIMILAR"),
    ("Schedule meeting tomorrow", "Create calendar event for tomorrow", "SIMILAR"),
]


# ============================================================================
# Evaluation Functions
# ============================================================================

def run_evaluation(
    test_cases: List[Tuple[str, str, str]],
    feature_preset: str = None,
    verbose: bool = True,
    save_results: bool = True
) -> Dict[str, Any]:
    """
    Run evaluation on all test cases.
    
    Args:
        test_cases: List of (query1, query2, expected) tuples
        feature_preset: Optional preset to apply ('conservative', 'balanced', 'aggressive', 'production')
        verbose: Print detailed output
        save_results: Save results to file
        
    Returns:
        Evaluation results dictionary
    """
    # Apply feature preset if specified
    if feature_preset:
        print(f"\n{Colors.CYAN}Applying feature preset: {feature_preset}{Colors.END}")
        config.apply_preset(feature_preset)
        print(f"Active features: {config.get_active_features()}\n")
    
    # Initialize pipeline
    pipeline = SimilarityPipeline(enable_cache=False)  # Disable cache for clean test
    
    # Print header
    print(f"\n{Colors.BOLD}{'='*80}{Colors.END}")
    print(f"{Colors.BOLD}Text Similarity Pipeline - 50 Test Case Evaluation{Colors.END}")
    print(f"{Colors.BOLD}{'='*80}{Colors.END}\n")
    
    # Track results by category
    categories = {
        "Paraphrases (True Positives)": (0, 10),
        "False Positives Prevention": (10, 20),
        "False Negatives Prevention": (20, 30),
        "Temporal & Spatial": (30, 40),
        "Personal Assistant": (40, 50),
    }
    
    results = []
    category_stats = {cat: {"correct": 0, "total": 0} for cat in categories}
    
    start_time = time.time()
    
    # Run all test cases
    for idx, (q1, q2, expected) in enumerate(test_cases, 1):
        # Determine category
        current_category = None
        for cat_name, (start_idx, end_idx) in categories.items():
            if start_idx < idx <= end_idx:
                current_category = cat_name
                break
        
        # Run comparison
        result = pipeline.compare(q1, q2, include_trace=False)
        
        # Check correctness
        is_correct = result['label'] == expected
        
        # Store result
        test_result = {
            'id': idx,
            'category': current_category,
            'query1': q1,
            'query2': q2,
            'expected': expected,
            'predicted': result['label'],
            'correct': is_correct,
            'confidence': result.get('confidence', 0.0),
            'reason': result['reason'],
            'score': result.get('score'),
            'latency_ms': result.get('_metadata', {}).get('latency_ms', 0),
        }
        results.append(test_result)
        
        # Update category stats
        if current_category:
            category_stats[current_category]['total'] += 1
            if is_correct:
                category_stats[current_category]['correct'] += 1
        
        # Print result
        if verbose:
            status_symbol = f"{Colors.GREEN}✓{Colors.END}" if is_correct else f"{Colors.RED}✗{Colors.END}"
            print(f"{status_symbol} Test {idx:2d}/{len(test_cases)} | {current_category}")
            print(f"   Q1: {q1}")
            print(f"   Q2: {q2}")
            print(f"   Expected: {Colors.CYAN}{expected}{Colors.END} | "
                  f"Got: {Colors.GREEN if is_correct else Colors.RED}{result['label']}{Colors.END}")
            if not is_correct:
                print(f"   Reason: {result['reason']}")
            print()
    
    total_time = time.time() - start_time
    
    # Calculate overall statistics
    total_correct = sum(1 for r in results if r['correct'])
    total_tests = len(results)
    accuracy = total_correct / total_tests if total_tests > 0 else 0.0
    avg_latency = sum(r['latency_ms'] for r in results) / total_tests if total_tests > 0 else 0.0
    
    # Print category breakdown
    print(f"\n{Colors.BOLD}{'='*80}{Colors.END}")
    print(f"{Colors.BOLD}Category Breakdown{Colors.END}")
    print(f"{Colors.BOLD}{'='*80}{Colors.END}\n")
    
    for cat_name, stats in category_stats.items():
        cat_acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
        status = f"{Colors.GREEN}PASS{Colors.END}" if cat_acc >= 0.8 else f"{Colors.RED}FAIL{Colors.END}"
        print(f"{status} {cat_name:30s} | Accuracy: {cat_acc:5.1%} ({stats['correct']}/{stats['total']})")
    
    # Print overall results
    print(f"\n{Colors.BOLD}{'='*80}{Colors.END}")
    print(f"{Colors.BOLD}Overall Results{Colors.END}")
    print(f"{Colors.BOLD}{'='*80}{Colors.END}\n")
    
    print(f"Total Accuracy:  {Colors.BOLD}{accuracy:.1%}{Colors.END} ({total_correct}/{total_tests})")
    print(f"Avg Latency:     {avg_latency:.1f} ms")
    print(f"Total Time:      {total_time:.2f} seconds")
    print(f"Performance:     {'✓ Within budget' if avg_latency <= config.PERF_BUDGET_MS_P95 else '✗ Exceeds budget'} "
          f"({config.PERF_BUDGET_MS_P95} ms p95)")
    
    # Save results to file
    if save_results:
        filename = f"evaluation_results_{feature_preset or 'default'}_{int(time.time())}.txt"
        with open(filename, 'w') as f:
            f.write(f"Test Results - Feature Preset: {feature_preset or 'default'}\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Overall Accuracy: {accuracy:.1%}\n\n")
            
            for r in results:
                f.write(f"Test {r['id']}: {'PASS' if r['correct'] else 'FAIL'}\n")
                f.write(f"  Q1: {r['query1']}\n")
                f.write(f"  Q2: {r['query2']}\n")
                f.write(f"  Expected: {r['expected']} | Got: {r['predicted']}\n")
                f.write(f"  Reason: {r['reason']}\n\n")
        
        print(f"\nResults saved to: {filename}")
    
    return {
        'accuracy': accuracy,
        'total_correct': total_correct,
        'total_tests': total_tests,
        'avg_latency_ms': avg_latency,
        'total_time_seconds': total_time,
        'category_stats': category_stats,
        'results': results,
        'feature_flags': config.get_active_features(),
    }


def compare_presets():
    """
    Compare all feature presets and show which performs best.
    """
    presets = ['conservative', 'balanced', 'production', 'aggressive']
    
    print(f"\n{Colors.BOLD}{'='*80}{Colors.END}")
    print(f"{Colors.BOLD}Comparing Feature Presets{Colors.END}")
    print(f"{Colors.BOLD}{'='*80}{Colors.END}\n")
    
    comparison_results = []
    
    for preset in presets:
        print(f"\n{Colors.CYAN}Testing preset: {preset}{Colors.END}")
        print("-" * 80)
        
        # Reset config
        config.KILL_SWITCH_NEW_LOGIC = False
        
        # Run evaluation
        eval_result = run_evaluation(
            TEST_CASES,
            feature_preset=preset,
            verbose=False,
            save_results=False
        )
        
        comparison_results.append({
            'preset': preset,
            'accuracy': eval_result['accuracy'],
            'avg_latency': eval_result['avg_latency_ms'],
        })
    
    # Print comparison table
    print(f"\n{Colors.BOLD}{'='*80}{Colors.END}")
    print(f"{Colors.BOLD}Preset Comparison{Colors.END}")
    print(f"{Colors.BOLD}{'='*80}{Colors.END}\n")
    
    print(f"{'Preset':<20} {'Accuracy':<15} {'Avg Latency':<15}")
    print("-" * 50)
    
    for result in sorted(comparison_results, key=lambda x: x['accuracy'], reverse=True):
        print(f"{result['preset']:<20} {result['accuracy']:>6.1%}         {result['avg_latency']:>6.1f} ms")
    
    # Recommend best preset
    best = max(comparison_results, key=lambda x: x['accuracy'])
    print(f"\n{Colors.GREEN}Recommended preset: {best['preset']} (Accuracy: {best['accuracy']:.1%}){Colors.END}")


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate 50 test case pairs")
    parser.add_argument('--preset', choices=['conservative', 'balanced', 'production', 'aggressive'],
                       help='Feature flag preset to use')
    parser.add_argument('--compare', action='store_true',
                       help='Compare all presets')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress detailed output')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results to file')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_presets()
    else:
        run_evaluation(
            TEST_CASES,
            feature_preset=args.preset,
            verbose=not args.quiet,
            save_results=not args.no_save
        )