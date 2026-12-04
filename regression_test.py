#!/usr/bin/env python3
"""
Regression test to verify changes don't break existing 100% accuracy.
Run this BEFORE and AFTER applying changes to compare results.
"""

import sys
from core.pipeline import SimilarityPipeline

# Critical person-name tests
PERSON_TESTS = [
    # Test 11: Different last names (block)
    ("Who is Ranveer Singh?", "Who is Ranveer Kapoor?", "NOT_SIMILAR"),
    
    # Test 13: Different people entirely (block)
    ("Who is Virat Kohli?", "Who is Anushka Sharma?", "NOT_SIMILAR"),
    
    # Test 14: Different first names (block)
    ("Call Ramesh", "Call Suresh", "NOT_SIMILAR"),
    
    # Test 23: Same person with honorific (similar)
    ("Call Ramesh Singh", "Call Mr. Ramesh Singh", "SIMILAR"),
    
    # Test 42: Ambiguous - partial name (clarify)
    ("Call Ramesh", "Call Ramesh Singh", "CLARIFY"),
    
    # Test 45: Same single name (similar)
    ("Send email to Raj", "Send message to Raj", "SIMILAR"),
    
    # NEW: Your bug case (should block)
    ("call ramesh singh", "call ramesh kapoor", "NOT_SIMILAR"),
]

def run_regression_test():
    """Run regression test on person name handling."""
    print("="*70)
    print("REGRESSION TEST: Person Name Handling")
    print("="*70)
    print()
    
    # Create fresh pipeline (no cache)
    pipeline = SimilarityPipeline(enable_cache=False)
    
    passed = 0
    failed = 0
    
    for i, (q1, q2, expected) in enumerate(PERSON_TESTS, 1):
        result = pipeline.compare(q1, q2, include_trace=False)
        actual = result['label']
        
        status = "✓ PASS" if actual == expected else "✗ FAIL"
        
        if actual == expected:
            passed += 1
            print(f"{status} Test {i}/7")
        else:
            failed += 1
            print(f"{status} Test {i}/7")
            print(f"   Q1: {q1}")
            print(f"   Q2: {q2}")
            print(f"   Expected: {expected} | Got: {actual}")
            print(f"   Reason: {result.get('reason', 'N/A')}")
        
        print()
    
    print("="*70)
    print(f"Results: {passed}/7 passed, {failed}/7 failed")
    print("="*70)
    
    if failed == 0:
        print("✓ NO REGRESSION - All person name tests passing!")
        return 0
    else:
        print(f"✗ REGRESSION DETECTED - {failed} test(s) failing!")
        return 1

if __name__ == "__main__":
    sys.exit(run_regression_test())