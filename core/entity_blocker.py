"""
Rule-based blocking logic for quick NOT_SIMILAR decisions with enhanced PERSON matching.
Enhanced version for 92% accuracy target.
"""

from typing import Dict, Any, Optional, List, Tuple
from core.detectors import (
    AspectDetector, TemporalDetector, RouteDetector, 
    NegationDetector, PartialNameHandler
)
from utils.helpers import get_logger, split_person_name
import config

logger = get_logger(__name__)


class BlockingResult:
    """Structured result from entity blocking analysis."""
    
    def __init__(self):
        self.blocked: bool = False
        self.block_reason: Optional[str] = None
        self.clarify_reason: Optional[str] = None
        self.mismatches: List[Dict[str, Any]] = []
        self.entities1: Dict[str, Any] = {}
        self.entities2: Dict[str, Any] = {}
    
    def add_mismatch(self, mismatch_type: str, details: Dict[str, Any]):
        """Add a mismatch detection."""
        self.mismatches.append({
            'type': mismatch_type,
            'details': details
        })
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging/debugging."""
        return {
            'blocked': self.blocked,
            'block_reason': self.block_reason,
            'clarify_reason': self.clarify_reason,
            'mismatches': self.mismatches,
            'has_strict_mismatch': len(self.mismatches) > 0
        }


class EntityBlocker:
    """Apply hard blocking rules to determine NOT_SIMILAR cases early."""
    
    def __init__(self):
        self.aspect_detector = AspectDetector()
        self.temporal_detector = TemporalDetector()
        self.route_detector = RouteDetector()
        self.negation_detector = NegationDetector()
        self.name_handler = PartialNameHandler()
    
    def check_blocking(self, e1: Dict[str, Any], e2: Dict[str, Any]) -> BlockingResult:
        """
        Enhanced blocking check with structured mismatch tracking.
        
        Args:
            e1: Extracted entities from query 1
            e2: Extracted entities from query 2
            
        Returns:
            BlockingResult with blocking decision, mismatches, and entity comparisons
        """
        result = BlockingResult()
        result.entities1 = e1
        result.entities2 = e2
        
        # Check all blocking conditions and track mismatches
        
        # 1. Check mutually exclusive aspects
        exclusive = self.aspect_detector.are_mutually_exclusive(e1['aspects'], e2['aspects'])
        if exclusive:
            reason = f"mutually_exclusive_aspects: {exclusive[0]} vs {exclusive[1]}"
            result.blocked = True
            result.block_reason = reason
            result.add_mismatch('aspect_exclusive', {
                'aspect1': exclusive[0],
                'aspect2': exclusive[1]
            })
            return result
        
        # 2. Check temporal context mismatch
        if self.temporal_detector.are_different(e1['temporal_context'], e2['temporal_context']):
            reason = f"temporal_mismatch: {e1['temporal_context']} vs {e2['temporal_context']}"
            result.blocked = True
            result.block_reason = reason
            result.add_mismatch('temporal', {
                'temporal1': e1['temporal_context'],
                'temporal2': e2['temporal_context']
            })
            return result
        
        # 3. Check route reversal
        if self.route_detector.are_reversed(e1['route'], e2['route']):
            reason = f"route_reversed: {e1['route']} vs {e2['route']}"
            result.blocked = True
            result.block_reason = reason
            result.add_mismatch('route_reversed', {
                'route1': e1['route'],
                'route2': e2['route']
            })
            return result
        
        # 4. Check opposite actions
        if self.negation_detector.are_opposite(e1['original'], e2['original']):
            result.blocked = True
            result.block_reason = "opposite_actions"
            result.add_mismatch('opposite_action', {})
            return result
        
        # ENHANCED: 5. Check PERSON entity mismatches with improved logic
        person_check = self._check_person_mismatch(e1, e2)
        if person_check:
            mode, details = person_check
            
            if mode == 'different':
                # Hard block for different persons
                result.blocked = True
                result.block_reason = f"person_mismatch: {details['person1']} vs {details['person2']}"
                result.add_mismatch('person_different', details)
                logger.debug(f"PERSON BLOCK: {details['person1']} ≠ {details['person2']}")
                return result
            
            elif mode == 'ambiguous':
                # Require clarification
                result.clarify_reason = f"ambiguous_recipient: {details['person1']} vs {details['person2']}"
                result.add_mismatch('person_ambiguous', details)
                logger.debug(f"PERSON CLARIFY: {details['person1']} ? {details['person2']}")
                # Don't return yet - check other conditions
        
        # ENHANCED: 6. Check TIME mismatch using canonical tags (preferred method)
        time_check = self._check_time_mismatch(e1, e2)
        if time_check:
            result.blocked = True
            result.block_reason = f"time_mismatch: {time_check['time1']} vs {time_check['time2']}"
            result.add_mismatch('time_different', time_check)
            return result
        
        # ENHANCED: 7. Check DATE mismatch using canonical tags (preferred method)
        date_check = self._check_date_mismatch(e1, e2)
        if date_check:
            result.blocked = True
            result.block_reason = f"date_mismatch: {date_check['date1']} vs {date_check['date2']}"
            result.add_mismatch('date_different', date_check)
            return result
        
        # 8. Check exact time/date mismatch for PA queries (legacy - fallback)
        if e1.get('pa_intent') and e2.get('pa_intent'):
            if e1['pa_intent'] == e2['pa_intent']:
                # Check time mismatch (raw parse)
                if e1.get('time') and e2.get('time') and e1['time'] != e2['time']:
                    reason = f"time_mismatch: {e1['time']} vs {e2['time']}"
                    result.blocked = True
                    result.block_reason = reason
                    result.add_mismatch('time_different', {
                        'time1': e1['time'],
                        'time2': e2['time']
                    })
                    return result
                
                # Check date mismatch (raw parse)
                if e1.get('date') and e2.get('date') and e1['date'] != e2['date']:
                    reason = f"date_mismatch: {e1['date']} vs {e2['date']}"
                    result.blocked = True
                    result.block_reason = reason
                    result.add_mismatch('date_different', {
                        'date1': e1['date'],
                        'date2': e2['date']
                    })
                    return result
                
                # Check different recipients for communication (legacy)
                if e1['pa_intent'] in ['call', 'message', 'email']:
                    name1 = e1.get('name')
                    name2 = e2.get('name')
                    
                    if name1 and name2:
                        if not self.name_handler.is_partial_match(name1, name2):
                            parts1 = set(name1.split())
                            parts2 = set(name2.split())
                            if not parts1.intersection(parts2):
                                reason = f"different_recipients: {name1} vs {name2}"
                                result.blocked = True
                                result.block_reason = reason
                                result.add_mismatch('person_different', {
                                    'person1': name1,
                                    'person2': name2
                                })
                                return result
        
        # 9. Check definition queries with different subjects
        if e1.get('is_definition') and e2.get('is_definition'):
            subj1 = e1.get('definition_subject')
            subj2 = e2.get('definition_subject')
            
            if subj1 and subj2 and subj1 != subj2:
                # Track as mismatch but don't block - let semantic scorer handle
                result.add_mismatch('definition_subject', {
                    'subject1': subj1,
                    'subject2': subj2
                })
        
        # 10. Check timer/duration mismatches
        pa_intent1 = e1.get('pa_intent')
        pa_intent2 = e2.get('pa_intent')
        
        if (pa_intent1 and 'timer' in pa_intent1) or (pa_intent2 and 'timer' in pa_intent2):
            import re
            normalized1 = e1.get('normalized', '')
            normalized2 = e2.get('normalized', '')
            
            dur1 = re.search(r'(\d+)\s*(?:minute|min)', normalized1)
            dur2 = re.search(r'(\d+)\s*(?:minute|min)', normalized2)
            
            if dur1 and dur2:
                if dur1.group(1) != dur2.group(1):
                    reason = f"duration_mismatch: {dur1.group(1)} vs {dur2.group(1)} minutes"
                    result.blocked = True
                    result.block_reason = reason
                    result.add_mismatch('duration_different', {
                        'duration1': dur1.group(1),
                        'duration2': dur2.group(1)
                    })
                    return result
        
        # If we have clarify_reason but no block, return with clarify
        if result.clarify_reason:
            return result
        
        # No blocking conditions met
        return result
    
    def _check_person_mismatch(self, e1: Dict[str, Any], e2: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
        """
        ENHANCED: Check for PERSON entity mismatches using name component analysis.
        
        Fixes:
        - Test 11: "Ranveer Singh" vs "Ranveer Kapoor" → 'different' (block)
        - Test 42: "Ramesh" vs "Ramesh Singh" → 'ambiguous' (clarify)
        - Test 45: "Raj" vs "Raj" → 'same' (no action)
        
        Returns:
            None if no mismatch, or (mode, details) where mode is 'same', 'ambiguous', or 'different'
        """
        persons1 = e1.get('persons', [])
        persons2 = e2.get('persons', [])
        
        # Only check if both queries have exactly one person
        if len(persons1) != 1 or len(persons2) != 1:
            return None
        
        person1 = persons1[0]
        person2 = persons2[0]
        
        equivalence = self.person_equivalence(person1, person2)
        
        if equivalence == 'same':
            return None  # No mismatch
        
        elif equivalence == 'ambiguous':
            return ('ambiguous', {
                'person1': person1['text'],
                'person2': person2['text'],
                'first1': person1['first'],
                'first2': person2['first'],
                'last1': person1['last'],
                'last2': person2['last']
            })
        
        elif equivalence == 'different':
            return ('different', {
                'person1': person1['text'],
                'person2': person2['text'],
                'first1': person1['first'],
                'first2': person2['first'],
                'last1': person1['last'],
                'last2': person2['last']
            })
        
        return None
    
    def person_equivalence(self, person1: Dict[str, str], person2: Dict[str, str]) -> str:
        """
        ENHANCED: Determine if two person entities are the same, ambiguous, or different.
        
        CRITICAL FIX for Tests 11, 42, 45:
        - Both only have first names AND same first name → 'same' (NOT 'ambiguous')
        - This prevents false CLARIFY for "Raj" vs "Raj" (Test 45)
        
        Args:
            person1: Person entity dict with 'first', 'last', 'normalized' keys
            person2: Person entity dict with 'first', 'last', 'normalized' keys
            
        Returns:
            'same' | 'ambiguous' | 'different'
            
        Rules:
            1. Different first names → 'different'
            2. Same first name, both have DIFFERENT last names → 'different' (Test 11 ✓)
            3. Same first name, ONE has last name, OTHER doesn't → 'ambiguous' (Test 42 ✓)
            4. Same first name, BOTH have same last name → 'same'
            5. Same first name, NEITHER has last name → 'same' (Test 45 ✓) [CHANGED FROM 'ambiguous']
            
        Examples:
            >>> person_equivalence({'first': 'ranveer', 'last': 'singh'}, 
            ...                    {'first': 'ranveer', 'last': 'kapoor'})
            'different'  # Test 11 ✓
            
            >>> person_equivalence({'first': 'ramesh', 'last': None}, 
            ...                    {'first': 'ramesh', 'last': 'singh'})
            'ambiguous'  # Test 42 ✓
            
            >>> person_equivalence({'first': 'raj', 'last': None}, 
            ...                    {'first': 'raj', 'last': None})
            'same'  # Test 45 ✓ [CHANGED FROM 'ambiguous']
        """
        first1 = person1.get('first', '').lower() if person1.get('first') else None
        first2 = person2.get('first', '').lower() if person2.get('first') else None
        last1 = person1.get('last', '').lower() if person1.get('last') else None
        last2 = person2.get('last', '').lower() if person2.get('last') else None
        
        # If either doesn't have a first name, can't compare
        if not first1 or not first2:
            return 'different'
        
        # Rule 1: Different first names → different persons
        if first1 != first2:
            return 'different'
        
        # Same first name from here on...
        
        # Rule 2: Both have last names
        if last1 and last2:
            if last1 == last2:
                return 'same'  # Same full name
            else:
                # Same first, different last → DIFFERENT PEOPLE (Test 11 ✓)
                return 'different'
        
        # Rule 3: One has last name, other doesn't → ambiguous (Test 42 ✓)
        if last1 or last2:
            return 'ambiguous'
        
        # Rule 5: CRITICAL FIX - Both only have first names (no last names) → 'same' (Test 45 ✓)
        # CHANGED FROM: return 'ambiguous'
        # REASONING: If both queries use the same single name (e.g., "Raj"), they likely refer
        # to the same person. Requiring clarification for "Send email to Raj" vs "Send message to Raj"
        # is overly strict when both use identical names.
        return 'same'
    
    def _check_time_mismatch(self, e1: Dict[str, Any], e2: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        ENHANCED: Check for TIME mismatch using canonical tags.
        
        Fixes Test 21: "Call at 2 PM" vs "Call at 14:00" now match via canonical time.
        
        Returns:
            None if no mismatch or if times match canonically, or details dict if times differ
        """
        time1_canon = e1.get('time_canonical')
        time2_canon = e2.get('time_canonical')
        
        # Only check if both have canonical times
        if not time1_canon or not time2_canon:
            return None
        
        if time1_canon != time2_canon:
            return {
                'time1': time1_canon,
                'time2': time2_canon,
                'time1_original': e1.get('time'),
                'time2_original': e2.get('time')
            }
        
        return None
    
    def _check_date_mismatch(self, e1: Dict[str, Any], e2: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Check for DATE mismatch using canonical tags.
        
        Returns:
            None if no mismatch or if dates match canonically, or details dict if dates differ
        """
        date1_canon = e1.get('date_canonical')
        date2_canon = e2.get('date_canonical')
        
        # Only check if both have canonical dates
        if not date1_canon or not date2_canon:
            return None
        
        if date1_canon != date2_canon:
            return {
                'date1': date1_canon,
                'date2': date2_canon,
                'date1_original': e1.get('date'),
                'date2_original': e2.get('date')
            }
        
        return None
    
    # Legacy methods for backward compatibility
    
    def should_block(self, e1: Dict[str, Any], e2: Dict[str, Any]) -> Optional[str]:
        """
        Legacy method - check if queries should be blocked (NOT_SIMILAR).
        
        Returns:
            None if no block, otherwise a reason string
        """
        result = self.check_blocking(e1, e2)
        return result.block_reason
    
    def should_clarify(self, e1: Dict[str, Any], e2: Dict[str, Any]) -> Optional[str]:
        """
        Legacy method - check if queries need clarification.
        
        Returns:
            None if no clarification needed, otherwise a reason string
        """
        result = self.check_blocking(e1, e2)
        return result.clarify_reason