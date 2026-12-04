"""
Final decision engine combining all signals with PA schema matching.
"""

from typing import Dict, Any, Optional, List, Tuple
import config
from utils.helpers import (
    get_logger, 
    PA_ACTION_CALL, PA_ACTION_MESSAGE, PA_ACTION_EMAIL,
    PA_ACTION_ALARM, PA_ACTION_REMINDER, PA_ACTION_TIMER
)

logger = get_logger(__name__)


class PASchema:
    """Structured Personal Assistant query schema."""
    
    def __init__(self, action: Optional[str] = None, recipient: Optional[str] = None,
                 datetime: Optional[str] = None, content_present: bool = False):
        self.action = action  # ACTION_CALL, ACTION_MESSAGE, etc.
        self.recipient = recipient  # Normalized person name
        self.datetime = datetime  # ISO format datetime
        self.content_present = content_present  # Whether message content is present
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'action': self.action,
            'recipient': self.recipient,
            'datetime': self.datetime,
            'content_present': self.content_present
        }


class DecisionEngine:
    """Make final SIMILAR/NOT_SIMILAR/CLARIFY decisions with PA schema matching."""
    
    def __init__(self):
        pass
    
    def decide(self, 
               score: Optional[float],
               threshold: float,
               block_reason: Optional[str] = None,
               clarify_reason: Optional[str] = None,
               blocking_result: Any = None,
               e1: Optional[Dict[str, Any]] = None,
               e2: Optional[Dict[str, Any]] = None,
               trace: List[str] = None) -> Dict[str, Any]:
        """
        Make final decision based on all signals.
        
        Args:
            score: Semantic similarity score (None if blocked early)
            threshold: Threshold to use
            block_reason: Hard block reason if any
            clarify_reason: Clarification reason if any
            blocking_result: BlockingResult object with mismatch tracking
            e1: Extracted entities from query 1
            e2: Extracted entities from query 2
            trace: List of trace messages
        
        Returns:
            {
                'label': 'SIMILAR' | 'NOT_SIMILAR' | 'CLARIFY',
                'confidence': float,
                'reason': str,
                'trace': List[str],
                'needs_clarification': bool  # NEW
            }
        """
        if trace is None:
            trace = []
        
        # NEW: Check if PA schema matching is enabled and applicable
        if (getattr(config, 'ENABLE_PA_SCHEMA_MATCH', False) and 
            not getattr(config, 'KILL_SWITCH_NEW_LOGIC', False) and
            e1 and e2):
            
            pa_decision = self._check_pa_schema_match(e1, e2, trace)
            if pa_decision:
                return pa_decision
        
        # Priority 1: Clarification needed
        if clarify_reason:
            return {
                'label': 'CLARIFY',
                'confidence': None,
                'reason': clarify_reason,
                'trace': trace + [f"clarify: {clarify_reason}"],
                'needs_clarification': True
            }
        
        # Priority 2: Hard block
        if block_reason:
            return {
                'label': 'NOT_SIMILAR',
                'confidence': None,
                'reason': f"blocked: {block_reason}",
                'trace': trace + [f"blocked: {block_reason}"],
                'needs_clarification': False
            }
        
        # NEW: Priority 2.5: Strict mismatch cap (if enabled)
        if (getattr(config, 'ENABLE_STRICT_MISMATCH_CAP', False) and
            not getattr(config, 'KILL_SWITCH_NEW_LOGIC', False) and
            blocking_result and self._has_strict_mismatch(blocking_result)):
            
            # Cap the score if there are strict entity mismatches
            if score is not None and score > 0.50:
                trace.append(f"strict_mismatch_cap: score {score:.3f} capped to 0.50")
                score = 0.50
                
                return {
                    'label': 'NOT_SIMILAR',
                    'confidence': 1 - score,
                    'reason': f"strict_mismatch_cap (score capped: {score:.3f} < {threshold:.3f})",
                    'trace': trace,
                    'needs_clarification': False
                }
        
        # Priority 3: Semantic similarity
        if score is not None:
            if score >= threshold:
                confidence = min(score, 0.99)  # Cap at 0.99
                return {
                    'label': 'SIMILAR',
                    'confidence': confidence,
                    'reason': f"semantic_match (score: {score:.3f} >= {threshold:.3f})",
                    'trace': trace + [f"score: {score:.3f}", f"threshold: {threshold:.3f}", "decision: SIMILAR"],
                    'needs_clarification': False
                }
            else:
                return {
                    'label': 'NOT_SIMILAR',
                    'confidence': 1 - score,
                    'reason': f"low_similarity (score: {score:.3f} < {threshold:.3f})",
                    'trace': trace + [f"score: {score:.3f}", f"threshold: {threshold:.3f}", "decision: NOT_SIMILAR"],
                    'needs_clarification': False
                }
        
        # Fallback: should not reach here
        logger.error("Decision engine reached fallback state")
        return {
            'label': 'NOT_SIMILAR',
            'confidence': None,
            'reason': "no_score_available",
            'trace': trace + ["error: no_score_available"],
            'needs_clarification': False
        }
    
    def _check_pa_schema_match(self, e1: Dict[str, Any], e2: Dict[str, Any], 
                                trace: List[str]) -> Optional[Dict[str, Any]]:
        """
        Check if both queries are PA-like and apply schema-based matching.
        
        Returns:
            Decision dict if PA matching applies, None otherwise
        """
        # Extract PA schemas
        schema1 = self._pa_schema_from_canonical(e1)
        schema2 = self._pa_schema_from_canonical(e2)
        
        # Only apply if both are valid PA queries
        if not schema1.action or not schema2.action:
            return None
        
        trace.append(f"pa_schema1: {schema1.to_dict()}")
        trace.append(f"pa_schema2: {schema2.to_dict()}")
        
        # Check equivalence
        equiv_result = self._pa_equivalent(schema1, schema2)
        
        if equiv_result == 'equivalent':
            trace.append("pa_schema: equivalent")
            return {
                'label': 'SIMILAR',
                'confidence': 0.95,
                'reason': "pa_schema_match (equivalent actions)",
                'trace': trace,
                'needs_clarification': False
            }
        
        elif equiv_result == 'different_datetime':
            trace.append("pa_schema: different datetime")
            return {
                'label': 'NOT_SIMILAR',
                'confidence': 0.90,
                'reason': "pa_schema_mismatch (same action, different datetime)",
                'trace': trace,
                'needs_clarification': False
            }
        
        elif equiv_result == 'ambiguous_recipient':
            trace.append("pa_schema: ambiguous recipient")
            return {
                'label': 'CLARIFY',
                'confidence': None,
                'reason': f"pa_schema_ambiguous (recipient unclear: {schema1.recipient} vs {schema2.recipient})",
                'trace': trace,
                'needs_clarification': True
            }
        
        elif equiv_result == 'different':
            trace.append("pa_schema: different")
            # Don't force decision, let semantic scorer handle
            return None
        
        return None
    
    def _pa_schema_from_canonical(self, extracted: Dict[str, Any]) -> PASchema:
        """
        Extract PA schema from canonicalized query.
        
        Args:
            extracted: Entity extraction result with canonical forms
            
        Returns:
            PASchema object
        """
        # Action from canonical PA action
        action = extracted.get('pa_action')
        
        # Recipient from longest PERSON entity (normalized)
        recipient = None
        persons = extracted.get('persons', [])
        if persons:
            # Use longest person name as primary recipient
            recipient = max(persons, key=lambda p: len(p['normalized']))['normalized']
        
        # Datetime from canonical date + time
        datetime_iso = None
        date_canon = extracted.get('date_canonical')
        time_canon = extracted.get('time_canonical')
        
        if date_canon and time_canon:
            datetime_iso = f"{date_canon}T{time_canon}"
        elif date_canon:
            datetime_iso = date_canon
        elif time_canon:
            # Time only - use today's date
            from datetime import datetime as dt
            today = dt.now().strftime('%Y-%m-%d')
            datetime_iso = f"{today}T{time_canon}"
        
        # Content present (for message/email)
        content_present = False
        if action in [PA_ACTION_MESSAGE, PA_ACTION_EMAIL]:
            # Check if there's content beyond the action and recipient
            canonical_text = extracted.get('canonical', '')
            # Simple heuristic: if text has > 5 words after removing action/recipient
            words = canonical_text.lower().split()
            if len(words) > 5:
                content_present = True
        
        return PASchema(
            action=action,
            recipient=recipient,
            datetime=datetime_iso,
            content_present=content_present
        )
    
    def _pa_equivalent(self, schema1: PASchema, schema2: PASchema) -> str:
        """
        Compare two PA schemas to determine equivalence.
        
        Returns:
            'equivalent' | 'different_datetime' | 'ambiguous_recipient' | 'different'
        """
        # Different actions → different
        if schema1.action != schema2.action:
            return 'different'
        
        # Communication actions: check recipient
        if schema1.action in [PA_ACTION_CALL, PA_ACTION_MESSAGE, PA_ACTION_EMAIL]:
            recipient1 = schema1.recipient
            recipient2 = schema2.recipient
            
            if recipient1 and recipient2:
                # Use person equivalence logic
                from utils.helpers import split_person_name
                
                parts1 = split_person_name(recipient1)
                parts2 = split_person_name(recipient2)
                
                # Import person_equivalence from blocker
                from core.entity_blocker import EntityBlocker
                blocker = EntityBlocker()
                
                # Create person dicts for comparison
                person1_dict = {
                    'first': parts1['first'],
                    'last': parts1['last'],
                    'normalized': parts1['full']
                }
                person2_dict = {
                    'first': parts2['first'],
                    'last': parts2['last'],
                    'normalized': parts2['full']
                }
                
                equiv = blocker.person_equivalence(person1_dict, person2_dict)
                
                if equiv == 'different':
                    return 'different'
                elif equiv == 'ambiguous':
                    return 'ambiguous_recipient'
                # If 'same', continue checking datetime
        
        # Time-based actions: check datetime
        if schema1.action in [PA_ACTION_ALARM, PA_ACTION_REMINDER, PA_ACTION_TIMER]:
            dt1 = schema1.datetime
            dt2 = schema2.datetime
            
            if dt1 and dt2:
                if dt1 != dt2:
                    return 'different_datetime'
            elif dt1 or dt2:
                # One has datetime, other doesn't → different
                return 'different'
        
        # All checks passed → equivalent
        return 'equivalent'
    
    def _has_strict_mismatch(self, blocking_result: Any) -> bool:
        """
        Check if blocking result contains strict mismatches that should cap score.
        
        Args:
            blocking_result: BlockingResult object
            
        Returns:
            True if strict mismatch exists (PERSON, DATE, TIME, CARDINAL)
        """
        if not blocking_result or not hasattr(blocking_result, 'mismatches'):
            return False
        
        strict_mismatch_types = {
            'person_different',
            'time_different',
            'date_different',
            'duration_different'
        }
        
        for mismatch in blocking_result.mismatches:
            if mismatch['type'] in strict_mismatch_types:
                logger.debug(f"Strict mismatch detected: {mismatch['type']}")
                return True
        
        return False
    
    def format_response(self, result: Dict[str, Any], include_trace: bool = True) -> Dict[str, Any]:
        """
        Format response for output.
        
        Args:
            result: Decision result
            include_trace: Whether to include trace in output
        
        Returns:
            Formatted response dictionary
        """
        response = {
            'label': result['label'],
            'reason': result['reason']
        }
        
        if result.get('confidence') is not None:
            response['confidence'] = result['confidence']
        
        if result.get('needs_clarification'):
            response['needs_clarification'] = True
        
        if include_trace and 'trace' in result:
            response['trace'] = result['trace']
        
        return response