"""
Quick diagnostic test to verify person detection and blocking.
Run this to see exactly what's happening.
"""

from core.pipeline import SimilarityPipeline
from core.entity_extractor import EntityExtractor

print("="*80)
print("DIAGNOSTIC TEST: Person Detection and Blocking")
print("="*80)

# Test 1: Entity Extraction
print("\n1. Testing Entity Extraction")
print("-" * 40)

extractor = EntityExtractor()

test_queries = [
    "call ramesh singh",
    "call ramesh kapoor",
    "who is ranveer singh?",
    "who is ranveer kapoor?",
]

for query in test_queries:
    print(f"\nQuery: '{query}'")
    result = extractor.extract(query)
    persons = result.get('persons', [])
    pa_action = result.get('pa_action')
    
    print(f"  PA Action: {pa_action}")
    print(f"  Persons detected: {len(persons)}")
    
    if persons:
        for p in persons:
            print(f"    - {p['text']} (first={p['first']}, last={p['last']})")
    else:
        print(f"    ⚠️  NO PERSONS DETECTED!")

# Test 2: Pipeline Comparison
print("\n\n2. Testing Pipeline Comparisons")
print("-" * 40)

pipeline = SimilarityPipeline(enable_cache=False)

test_pairs = [
    ("call ramesh singh", "call ramesh kapoor", "NOT_SIMILAR"),
    ("call ramesh singh", "call ramesh singh", "SIMILAR"),
    ("who is ranveer singh?", "who is ranveer kapoor?", "NOT_SIMILAR"),
    ("set alarm for 6 AM", "set alarm for 7 AM", "NOT_SIMILAR"),
]

for q1, q2, expected in test_pairs:
    print(f"\nComparing:")
    print(f"  Q1: '{q1}'")
    print(f"  Q2: '{q2}'")
    
    result = pipeline.compare(q1, q2, include_trace=True)
    
    print(f"  Expected: {expected}")
    print(f"  Got: {result['label']}")
    print(f"  Reason: {result.get('reason', 'N/A')}")
    
    # Check trace for person info
    trace = result.get('trace', [])
    for t in trace:
        if 'person' in t.lower() or 'blocked' in t.lower():
            print(f"  Trace: {t}")
    
    if result['label'] == expected:
        print(f"  ✅ PASS")
    else:
        print(f"  ❌ FAIL - Got {result['label']} instead of {expected}")
        
        # Debug metadata
        metadata = result.get('_metadata', {})
        print(f"  Debug:")
        print(f"    Q1 persons: {metadata.get('q1_persons', [])}")
        print(f"    Q2 persons: {metadata.get('q2_persons', [])}")

print("\n" + "="*80)
print("Test complete!")
print("="*80)