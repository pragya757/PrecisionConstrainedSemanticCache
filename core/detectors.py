"""
Rule-based detectors for aspects, temporal context, routes, negation, and partial names.
"""

import re
from typing import Optional, Tuple, Set
import config
from utils.helpers import (
    normalize_text, detect_route_direction, detect_temporal_context,
    detect_opposite_action, normalize_name, get_logger
)

logger = get_logger(__name__)

class AspectDetector:
    """Detect and compare query aspects (topics)."""
    
    def detect_aspects(self, text: str) -> Set[str]:
        """Detect all aspects present in text."""
        text_lower = normalize_text(text)
        detected = set()
        
        for aspect, keywords in config.ASPECT_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text_lower:
                    detected.add(aspect)
                    break
        
        return detected
    
    def are_mutually_exclusive(self, aspects1: Set[str], aspects2: Set[str]) -> Optional[Tuple[str, str]]:
        """
        Check if two aspect sets contain mutually exclusive aspects.
        Returns: (aspect1, aspect2) if exclusive, else None
        """
        for asp1, asp2 in config.MUTUALLY_EXCLUSIVE_ASPECTS:
            if asp1 in aspects1 and asp2 in aspects2:
                return (asp1, asp2)
            if asp2 in aspects1 and asp1 in aspects2:
                return (asp2, asp1)
        
        return None


class TemporalDetector:
    """Detect and compare temporal contexts."""
    
    def detect(self, text: str) -> Optional[str]:
        """Detect temporal context."""
        return detect_temporal_context(text)
    
    def are_different(self, context1: Optional[str], context2: Optional[str]) -> bool:
        """Check if temporal contexts differ."""
        if context1 is None or context2 is None:
            return False
        
        # Different temporal contexts
        if context1 != context2:
            return True
        
        return False


class RouteDetector:
    """Detect and compare route directions."""
    
    def detect(self, text: str) -> Optional[Tuple[str, str]]:
        """Detect route direction (from, to)."""
        return detect_route_direction(text)
    
    def are_reversed(self, route1: Optional[Tuple[str, str]], route2: Optional[Tuple[str, str]]) -> bool:
        """Check if routes are in opposite directions."""
        if route1 is None or route2 is None:
            return False
        
        from1, to1 = route1
        from2, to2 = route2
        
        # Normalize location names
        from1, to1 = normalize_text(from1), normalize_text(to1)
        from2, to2 = normalize_text(from2), normalize_text(to2)
        
        # Check if reversed
        if from1 == to2 and to1 == from2:
            return True
        
        return False


class NegationDetector:
    """Detect opposite actions and negations."""
    
    def are_opposite(self, text1: str, text2: str) -> bool:
        """
        Check if two texts have opposite meanings.
        
        Covers:
        1. Opposite action verbs: on/off, play/stop, start/stop
        2. Negation words: don't, not, never, can't, won't
        """
        text1_lower = text1.lower()
        text2_lower = text2.lower()
        
        # Check 1: Opposite action verbs (existing logic)
        for op1, op2 in config.OPPOSITE_ACTIONS:
            if (op1 in text1_lower and op2 in text2_lower) or \
               (op2 in text1_lower and op1 in text2_lower):
                return True
        
        # Check 2: Negation detection (NEW - this is the fix!)
        negation_words = ['don\'t', 'dont', 'not', 'never', 'can\'t', 'cant', 
                          'won\'t', 'wont', 'shouldn\'t', 'shouldnt']
        
        has_negation_1 = any(neg in text1_lower for neg in negation_words)
        has_negation_2 = any(neg in text2_lower for neg in negation_words)
        
        # If one has negation and other doesn't, check if rest is similar
        if has_negation_1 != has_negation_2:
            # Remove negation words and compare
            text1_clean = text1_lower
            text2_clean = text2_lower
            
            for neg in negation_words:
                text1_clean = text1_clean.replace(neg, '')
                text2_clean = text2_clean.replace(neg, '')
            
            # Remove extra spaces
            text1_clean = ' '.join(text1_clean.split())
            text2_clean = ' '.join(text2_clean.split())
            
            # If cleaned versions are very similar, they're opposites
            # Simple word overlap check
            words1 = set(text1_clean.split())
            words2 = set(text2_clean.split())
            
            if len(words1) > 2 and len(words2) > 2:  # Ignore very short queries
                overlap = len(words1 & words2) / max(len(words1), len(words2))
                
                if overlap >= 0.7:  # 70% word overlap after removing negation
                    logger.debug(f"Negation mismatch detected: '{text1}' vs '{text2}'")
                    return True
        
        return False


class PartialNameHandler:
    """Handle partial vs full name matching."""
    
    def extract_name(self, text: str) -> Optional[str]:
        """Extract person name from query (simple heuristic)."""
        text_lower = text.lower()
        
        # Look for action verbs followed by name
        patterns = [
            r'call\s+(?:mr\.?\s+|mrs\.?\s+)?([a-z\s]+?)(?:\s+singh|\s+kumar|\s+sharma)?(?:\?|$)',
            r'message\s+([a-z\s]+?)(?:\?|$)',
            r'text\s+([a-z\s]+?)(?:\?|$)',
            r'email\s+([a-z\s]+?)(?:\?|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                name = match.group(1).strip()
                return normalize_name(name)
        
        return None
    
    def is_partial_match(self, name1: Optional[str], name2: Optional[str]) -> bool:
        """
        Check if one name is a partial match of the other.
        E.g., "ramesh" vs "ramesh singh"
        """
        if name1 is None or name2 is None:
            return False
        
        name1 = normalize_name(name1)
        name2 = normalize_name(name2)
        
        parts1 = name1.split()
        parts2 = name2.split()
        
        # If lengths differ by more than 1, likely different people
        if abs(len(parts1) - len(parts2)) > 1:
            # Check if shorter is prefix of longer
            if len(parts1) < len(parts2):
                return all(p in parts2 for p in parts1)
            else:
                return all(p in parts1 for p in parts2)
        
        # One is subset of other
        if set(parts1).issubset(set(parts2)) or set(parts2).issubset(set(parts1)):
            return True
        
        return False
    
    def should_clarify(self, name1: Optional[str], name2: Optional[str], action_type: str) -> bool:
        """
        Determine if clarification is needed.
        For safety-critical actions (call, message), require exact match.
        """
        if name1 is None or name2 is None:
            return False
        
        if not self.is_partial_match(name1, name2):
            return False
        
        # Safety-critical actions require clarification
        safety_critical = ['call', 'message', 'text', 'email']
        
        if any(action in action_type.lower() for action in safety_critical):
            # If partial match, need clarification
            if name1 != name2:
                return True
        
        return False


class PAIntentDetector:
    """Detect and match personal assistant intents."""
    
    def detect_intent(self, text: str) -> Optional[str]:
        """Detect PA intent category."""
        text_lower = normalize_text(text)
        
        for intent, synonyms in config.PA_SYNONYM_GROUPS.items():
            for synonym in synonyms:
                if synonym in text_lower:
                    return intent
        
        return None
    
    def extract_action(self, text: str) -> Optional[str]:
        """Extract the action verb from query."""
        text_lower = normalize_text(text)
        
        actions = ['call', 'message', 'text', 'email', 'remind', 'alarm', 
                   'navigate', 'timer', 'play', 'stop', 'turn', 'set', 
                   'schedule', 'create']
        
        for action in actions:
            if action in text_lower:
                return action
        
        return None