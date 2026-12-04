"""
Unit tests for helper functions, especially canonicalization logic.
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import config
from utils.helpers import (
    normalize_text,
    expand_abbreviations,
    parse_time_expr,
    parse_date,
    normalize_name,
    is_definition_query,
    extract_definition_subject,
    canonicalize_time_24h,
    canonicalize_date_iso,
    canonicalize_pa_actions,
    split_person_name,
    PA_ACTION_CALL,
    PA_ACTION_MESSAGE,
    PA_ACTION_ALARM,
)


class TestTextNormalization(unittest.TestCase):
    """Test basic text normalization functions."""
    
    def test_normalize_text(self):
        """Test text normalization."""
        self.assertEqual(normalize_text("  Hello   World  "), "hello world")
        self.assertEqual(normalize_text("Test?"), "test")
        self.assertEqual(normalize_text("Multiple   Spaces"), "multiple spaces")
    
    def test_expand_abbreviations(self):
        """Test abbreviation expansion."""
        self.assertEqual(expand_abbreviations("what is ml"), "what is machine learning")
        self.assertEqual(expand_abbreviations("define llm"), "define large language model")
        self.assertEqual(expand_abbreviations("ai and nlp"), "artificial intelligence and natural language processing")


class TestTimeCanonicalization(unittest.TestCase):
    """Test time canonicalization functions."""
    
    def setUp(self):
        """Enable canonicalization for tests."""
        config.ENABLE_CANONICALIZATION = True
    
    def test_parse_time_12h_format(self):
        """Test 12-hour time parsing."""
        self.assertEqual(parse_time_expr("2 PM"), "14:00")
        self.assertEqual(parse_time_expr("2 AM"), "02:00")
        self.assertEqual(parse_time_expr("12 PM"), "12:00")
        self.assertEqual(parse_time_expr("12 AM"), "00:00")
    
    def test_parse_time_24h_format(self):
        """Test 24-hour time parsing."""
        self.assertEqual(parse_time_expr("14:00"), "14:00")
        self.assertEqual(parse_time_expr("9:30"), "09:30")
        self.assertEqual(parse_time_expr("23:45"), "23:45")
    
    def test_canonicalize_time_24h(self):
        """Test time canonicalization with tags."""
        text, found = canonicalize_time_24h("Call at 2 PM")
        self.assertTrue(found)
        self.assertIn("<TIME:14:00>", text)
        
        text, found = canonicalize_time_24h("Call at 14:00")
        self.assertTrue(found)
        self.assertIn("<TIME:14:00>", text)
        
        text, found = canonicalize_time_24h("Call tomorrow")
        self.assertFalse(found)
    
    def test_time_equivalence(self):
        """Test that different time formats canonicalize to same value."""
        text1, _ = canonicalize_time_24h("Meeting at 2 PM")
        text2, _ = canonicalize_time_24h("Meeting at 14:00")
        
        # Extract canonical times
        import re
        time1 = re.search(r'<TIME:(\d{2}:\d{2})>', text1).group(1)
        time2 = re.search(r'<TIME:(\d{2}:\d{2})>', text2).group(1)
        
        self.assertEqual(time1, time2)


class TestDateCanonicalization(unittest.TestCase):
    """Test date canonicalization functions."""
    
    def setUp(self):
        """Enable canonicalization for tests."""
        config.ENABLE_CANONICALIZATION = True
    
    def test_parse_date_formats(self):
        """Test various date format parsing."""
        # Note: Results depend on current year
        result = parse_date("6th June")
        self.assertIsNotNone(result)
        self.assertIn("-06-06", result)
        
        result = parse_date("June 6")
        self.assertIsNotNone(result)
        self.assertIn("-06-06", result)
    
    def test_canonicalize_date_iso(self):
        """Test date canonicalization with tags."""
        text, found, ambig = canonicalize_date_iso("Book flight for 6th June")
        self.assertTrue(found)
        self.assertIn("<DATE:", text)
        self.assertIn("-06-06>", text)
        self.assertFalse(ambig)
    
    def test_date_equivalence(self):
        """Test that different date formats canonicalize to same value."""
        text1, _, _ = canonicalize_date_iso("Meeting on 6th June")
        text2, _, _ = canonicalize_date_iso("Meeting on June 6")
        
        # Extract canonical dates
        import re
        date1 = re.search(r'<DATE:(\d{4}-\d{2}-\d{2})>', text1)
        date2 = re.search(r'<DATE:(\d{4}-\d{2}-\d{2})>', text2)
        
        self.assertIsNotNone(date1)
        self.assertIsNotNone(date2)
        self.assertEqual(date1.group(1), date2.group(1))


class TestPAActionCanonicalization(unittest.TestCase):
    """Test Personal Assistant action canonicalization."""
    
    def setUp(self):
        """Enable canonicalization for tests."""
        config.ENABLE_CANONICALIZATION = True
    
    def test_detect_call_action(self):
        """Test CALL action detection."""
        text, action = canonicalize_pa_actions("Call Ramesh")
        self.assertEqual(action, PA_ACTION_CALL)
        
        text, action = canonicalize_pa_actions("Phone John")
        self.assertEqual(action, PA_ACTION_CALL)
    
    def test_detect_message_action(self):
        """Test MESSAGE action detection."""
        text, action = canonicalize_pa_actions("Send a text to Priya")
        self.assertEqual(action, PA_ACTION_MESSAGE)
        
        text, action = canonicalize_pa_actions("Message Sarah")
        self.assertEqual(action, PA_ACTION_MESSAGE)
    
    def test_detect_alarm_action(self):
        """Test ALARM action detection."""
        text, action = canonicalize_pa_actions("Set alarm for 6 AM")
        self.assertEqual(action, PA_ACTION_ALARM)
        
        text, action = canonicalize_pa_actions("Wake me up at 7")
        self.assertEqual(action, PA_ACTION_ALARM)
    
    def test_no_action_detected(self):
        """Test non-PA queries."""
        text, action = canonicalize_pa_actions("What is the weather?")
        self.assertIsNone(action)


class TestPersonNameParsing(unittest.TestCase):
    """Test person name component parsing."""
    
    def test_full_name(self):
        """Test parsing full names."""
        result = split_person_name("Ramesh Singh")
        self.assertEqual(result['first'], 'ramesh')
        self.assertEqual(result['last'], 'singh')
        self.assertIsNone(result['middle'])
        self.assertEqual(result['full'], 'ramesh singh')
    
    def test_single_name(self):
        """Test parsing single names."""
        result = split_person_name("Ramesh")
        self.assertEqual(result['first'], 'ramesh')
        self.assertIsNone(result['last'])
        self.assertIsNone(result['middle'])
    
    def test_three_part_name(self):
        """Test parsing names with middle component."""
        result = split_person_name("John Michael Smith")
        self.assertEqual(result['first'], 'john')
        self.assertEqual(result['middle'], 'michael')
        self.assertEqual(result['last'], 'smith')
    
    def test_honorific_removal(self):
        """Test that honorifics are removed."""
        result = normalize_name("Mr. Ramesh Singh")
        self.assertNotIn('mr', result)
        
        result = normalize_name("Dr. Sarah Johnson")
        self.assertNotIn('dr', result)


class TestDefinitionDetection(unittest.TestCase):
    """Test definition query detection."""
    
    def test_what_is_pattern(self):
        """Test 'what is' pattern."""
        self.assertTrue(is_definition_query("What is force?"))
        self.assertTrue(is_definition_query("What is machine learning?"))
    
    def test_define_pattern(self):
        """Test 'define' pattern."""
        self.assertTrue(is_definition_query("Define AI"))
        self.assertTrue(is_definition_query("Define neural networks"))
    
    def test_non_definition(self):
        """Test non-definition queries."""
        self.assertFalse(is_definition_query("Call Ramesh"))
        self.assertFalse(is_definition_query("Weather in Delhi"))
    
    def test_extract_definition_subject(self):
        """Test extracting the subject being defined."""
        subject = extract_definition_subject("what is force")
        self.assertEqual(subject, "force")
        
        subject = extract_definition_subject("define machine learning")
        self.assertEqual(subject, "machine learning")
        
        subject = extract_definition_subject("what is ml")
        self.assertEqual(subject, "machine learning")  # After expansion


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and boundary conditions."""
    
    def test_empty_strings(self):
        """Test handling of empty strings."""
        self.assertEqual(normalize_text(""), "")
        self.assertIsNone(parse_time_expr(""))
        self.assertIsNone(parse_date(""))
    
    def test_special_characters(self):
        """Test handling of special characters."""
        result = normalize_text("Test @#$ Special !!! Characters ???")
        self.assertIsInstance(result, str)
    
    def test_multiple_times_in_text(self):
        """Test text with multiple time expressions."""
        text, found = canonicalize_time_24h("Call at 2 PM and meet at 3 PM")
        self.assertTrue(found)
        # Should have two TIME tags
        self.assertEqual(text.count("<TIME:"), 2)
    
    def test_case_insensitivity(self):
        """Test case insensitive matching."""
        _, action1 = canonicalize_pa_actions("CALL RAMESH")
        _, action2 = canonicalize_pa_actions("call ramesh")
        self.assertEqual(action1, action2)


class TestCacheBehavior(unittest.TestCase):
    """Test LRU cache behavior for expensive operations."""
    
    def test_time_parse_caching(self):
        """Test that time parsing is cached."""
        from utils.helpers import _cached_time_parse
        
        # First call
        result1 = _cached_time_parse("2 PM")
        
        # Second call should hit cache
        result2 = _cached_time_parse("2 PM")
        
        self.assertEqual(result1, result2)
        self.assertEqual(result1, "14:00")
    
    def test_date_parse_caching(self):
        """Test that date parsing is cached."""
        from utils.helpers import _cached_date_parse
        
        result1 = _cached_date_parse("6th June")
        result2 = _cached_date_parse("6th June")
        
        self.assertIsNotNone(result1)
        self.assertEqual(result1, result2)


class TestFeatureFlagRespect(unittest.TestCase):
    """Test that feature flags are properly respected."""
    
    def test_canonicalization_disabled(self):
        """Test that canonicalization can be disabled."""
        config.ENABLE_CANONICALIZATION = False
        
        text, found = canonicalize_time_24h("Call at 2 PM")
        self.assertFalse(found)
        self.assertEqual(text, "Call at 2 PM")  # Unchanged
        
        # Re-enable for other tests
        config.ENABLE_CANONICALIZATION = True
    
    def test_kill_switch(self):
        """Test that kill switch disables all features."""
        config.KILL_SWITCH_NEW_LOGIC = True
        config.ENABLE_CANONICALIZATION = True
        
        features = config.get_active_features()
        self.assertTrue(features['KILL_SWITCH_ACTIVE'])
        
        # Reset
        config.KILL_SWITCH_NEW_LOGIC = False


class TestIntegrationScenarios(unittest.TestCase):
    """Test realistic integration scenarios."""
    
    def test_time_variant_matching(self):
        """Test that 2 PM and 14:00 canonicalize identically."""
        config.ENABLE_CANONICALIZATION = True
        
        text1, _ = canonicalize_time_24h("Call at 2 PM")
        text2, _ = canonicalize_time_24h("Call at 14:00")
        
        # Extract canonical times
        import re
        times1 = re.findall(r'<TIME:(\d{2}:\d{2})>', text1)
        times2 = re.findall(r'<TIME:(\d{2}:\d{2})>', text2)
        
        self.assertEqual(times1, times2)
        self.assertEqual(times1[0], "14:00")
    
    def test_person_name_ambiguity(self):
        """Test person name ambiguity detection."""
        name1 = split_person_name("Ramesh")
        name2 = split_person_name("Ramesh Singh")
        
        # First names match
        self.assertEqual(name1['first'], name2['first'])
        
        # But one has surname, other doesn't (ambiguous)
        self.assertIsNone(name1['last'])
        self.assertIsNotNone(name2['last'])
    
    def test_definition_subject_extraction(self):
        """Test that different definition phrasings extract same subject."""
        subj1 = extract_definition_subject("what is cpu")
        subj2 = extract_definition_subject("define cpu")
        subj3 = extract_definition_subject("meaning of cpu")
        
        self.assertEqual(subj1, subj2)
        self.assertEqual(subj2, subj3)


# ============================================================================
# Test Runner
# ============================================================================

def run_tests(verbosity=2):
    """Run all unit tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestTextNormalization))
    suite.addTests(loader.loadTestsFromTestCase(TestTimeCanonicalization))
    suite.addTests(loader.loadTestsFromTestCase(TestDateCanonicalization))
    suite.addTests(loader.loadTestsFromTestCase(TestPAActionCanonicalization))
    suite.addTests(loader.loadTestsFromTestCase(TestPersonNameParsing))
    suite.addTests(loader.loadTestsFromTestCase(TestDefinitionDetection))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestCacheBehavior))
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureFlagRespect))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegrationScenarios))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*80)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*80)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run unit tests")
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Verbose output')
    parser.add_argument('-q', '--quiet', action='store_true',
                       help='Minimal output')
    
    args = parser.parse_args()
    
    verbosity = 1 if args.quiet else (3 if args.verbose else 2)
    success = run_tests(verbosity)
    
    sys.exit(0 if success else 1)