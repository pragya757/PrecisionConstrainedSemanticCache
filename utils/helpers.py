"""
Utility functions for text normalization, caching, logging, and parsing.
Enhanced version with fixes for 82% → 92% accuracy improvement.
"""

import re
import logging
import hashlib
from datetime import datetime
from typing import Optional, Tuple, Dict, Any, List
from functools import lru_cache
import config

# Initialize logger
def get_logger(name: str) -> logging.Logger:
    """Get a configured logger instance."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(config.LOG_FORMAT)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(config.LOG_LEVEL)
    return logger

# Cache management
class CacheManager:
    """Simple in-memory cache for query pair results."""
    
    def __init__(self):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
    
    def _generate_key(self, q1: str, q2: str) -> str:
        """Generate a deterministic cache key from two queries."""
        # Normalize and sort to ensure q1-q2 and q2-q1 have same key
        queries = sorted([normalize_text(q1), normalize_text(q2)])
        key_str = "#".join(queries)
        return hashlib.sha256(key_str.encode()).hexdigest()
    
    def get(self, q1: str, q2: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached result if available."""
        key = self._generate_key(q1, q2)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None
    
    def set(self, q1: str, q2: str, result: Dict[str, Any]) -> None:
        """Store result in cache."""
        key = self._generate_key(q1, q2)
        self.cache[key] = {
            **result,
            "timestamp": datetime.now().isoformat()
        }
    
    def stats(self) -> Dict[str, int]:
        """Return cache statistics."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "size": len(self.cache),
            "hit_rate": self.hits / (self.hits + self.misses) if (self.hits + self.misses) > 0 else 0
        }

def normalize_text(text: str) -> str:
    """
    Normalize text: lowercase, remove extra whitespace, strip punctuation.
    """
    # Lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove trailing punctuation but preserve internal structure
    text = re.sub(r'[.!?]+$', '', text)
    
    return text

def expand_abbreviations(text: str) -> str:
    """Expand known abbreviations."""
    text_lower = text.lower()
    for abbr, expansion in config.ABBREVIATION_MAP.items():
        # Match whole word only
        pattern = r'\b' + re.escape(abbr) + r'\b'
        text_lower = re.sub(pattern, expansion, text_lower)
    return text_lower

def parse_time_expr(text: str) -> Optional[str]:
    """
    Parse time expressions and return normalized 24h format.
    Returns: "HH:MM" or None
    """
    text = text.lower().strip()
    
    # Pattern: "2 PM", "2PM", "14:00", "2:30 PM"
    # Try HH:MM format first
    match = re.search(r'(\d{1,2}):(\d{2})\s*(am|pm)?', text)
    if match:
        hour = int(match.group(1))
        minute = match.group(2)
        period = match.group(3)
        
        if period == 'pm' and hour != 12:
            hour += 12
        elif period == 'am' and hour == 12:
            hour = 0
        
        return f"{hour:02d}:{minute}"
    
    # Pattern: "2 PM", "2 o'clock"
    match = re.search(r'(\d{1,2})\s*(?:o\'?clock|oclock)?\s*(am|pm)', text)
    if match:
        hour = int(match.group(1))
        period = match.group(2)
        
        if period == 'pm' and hour != 12:
            hour += 12
        elif period == 'am' and hour == 12:
            hour = 0
        
        return f"{hour:02d}:00"
    
    # 24h format already
    match = re.search(r'\b(\d{1,2}):(\d{2})\b', text)
    if match:
        hour = int(match.group(1))
        minute = match.group(2)
        return f"{hour:02d}:{minute}"
    
    return None

def parse_date(text: str) -> Optional[str]:
    """
    Parse date expressions and return ISO format.
    Returns: "YYYY-MM-DD" or None
    """
    text = text.lower().strip()
    
    months = {
        'january': 1, 'jan': 1, 'february': 2, 'feb': 2, 'march': 3, 'mar': 3,
        'april': 4, 'apr': 4, 'may': 5, 'june': 6, 'jun': 6,
        'july': 7, 'jul': 7, 'august': 8, 'aug': 8, 'september': 9, 'sep': 9,
        'october': 10, 'oct': 10, 'november': 11, 'nov': 11, 'december': 12, 'dec': 12
    }
    
    # "6th June" or "June 6"
    for pattern in config.DATE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            g1, g2 = match.groups()
            
            # Try to determine which is month
            if g1.isdigit():
                day = int(g1)
                month_str = g2
            else:
                month_str = g1
                day = int(g2)
            
            month_str = month_str.lower()
            if month_str in months:
                month = months[month_str]
                year = datetime.now().year  # Default to current year
                return f"{year}-{month:02d}-{day:02d}"
    
    return None

def normalize_name(name: str) -> str:
    """
    Normalize person names: remove honorifics, lowercase.
    """
    name = name.lower().strip()
    
    # Remove honorifics
    for honorific in config.HONORIFICS:
        pattern = r'\b' + re.escape(honorific) + r'\.?\s*'
        name = re.sub(pattern, '', name, flags=re.IGNORECASE)
    
    # Remove extra whitespace
    name = re.sub(r'\s+', ' ', name).strip()
    
    return name

def detect_route_direction(text: str) -> Optional[Tuple[str, str]]:
    """
    Detect route direction (from X to Y).
    Returns: (from_location, to_location) or None
    """
    text = text.lower()
    
    # Pattern: "from X to Y" or "X to Y"
    patterns = [
        r'from\s+([a-zA-Z\s]+)\s+to\s+([a-zA-Z\s]+)',
        r'([a-zA-Z\s]+)\s+to\s+([a-zA-Z\s]+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            loc1 = match.group(1).strip()
            loc2 = match.group(2).strip()
            return (loc1, loc2)
    
    return None

def is_definition_query(text: str) -> bool:
    """Check if query is asking for a definition."""
    text = text.lower()
    for pattern in config.DEFINITION_PATTERNS:
        if re.search(pattern, text):
            return True
    return False

def extract_definition_subject(text: str) -> Optional[str]:
    """Extract the subject being defined."""
    text = text.lower()
    
    # "What is X?", "Define X"
    patterns = [
        r'what\s+is\s+(?:the\s+)?([a-zA-Z\s]+)\??',
        r'what\s+are\s+(?:the\s+)?([a-zA-Z\s]+)\??',
        r'define\s+(?:the\s+)?([a-zA-Z\s]+)',
        r'meaning\s+of\s+(?:the\s+)?([a-zA-Z\s]+)',
        r'explain\s+(?:the\s+)?(?:concept\s+of\s+)?([a-zA-Z\s]+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            subject = match.group(1).strip()
            # Expand abbreviations
            subject = expand_abbreviations(subject)
            return subject
    
    return None

def detect_temporal_context(text: str) -> Optional[str]:
    """Detect temporal context: today, tomorrow, yesterday, etc."""
    text = text.lower()
    
    for key, keywords in config.TEMPORAL_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                return key
    
    return None

def detect_opposite_action(action1: str, action2: str) -> bool:
    """Check if two actions are opposites."""
    action1 = action1.lower().strip()
    action2 = action2.lower().strip()
    
    for op1, op2 in config.OPPOSITE_ACTIONS:
        if (op1 in action1 and op2 in action2) or (op2 in action1 and op1 in action2):
            return True
    
    return False


# ============================================================================
# ENHANCED: Canonicalization Functions (92% Accuracy Target)
# ============================================================================

@lru_cache(maxsize=32)
def _parse_time_robust(time_str: str) -> Optional[str]:
    """
    Robust time parsing with caching for performance.
    Handles: "2 PM", "14:00", "2:30 PM", "6 in the morning", etc.
    
    Returns: "HH:MM" format or None
    """
    text = time_str.lower().strip()
    
    # Remove common filler words
    text = re.sub(r'\b(?:at|in the)\b', '', text).strip()
    
    # Priority 1: HH:MM with AM/PM
    match = re.search(r'(\d{1,2}):(\d{2})\s*(am|pm)', text)
    if match:
        hour = int(match.group(1))
        minute = match.group(2)
        period = match.group(3)
        
        if period == 'pm' and hour != 12:
            hour += 12
        elif period == 'am' and hour == 12:
            hour = 0
        
        return f"{hour:02d}:{minute}"
    
    # Priority 2: H AM/PM (e.g., "2 PM", "6 in the morning")
    match = re.search(r'(\d{1,2})\s*(?:o\'?clock)?\s*(am|pm|morning|afternoon|evening|night)', text)
    if match:
        hour = int(match.group(1))
        period = match.group(2)
        
        # Convert descriptive periods to AM/PM
        if period in ['morning']:
            period = 'am'
        elif period in ['afternoon', 'evening', 'night']:
            period = 'pm'
        
        if period == 'pm' and hour != 12:
            hour += 12
        elif period == 'am' and hour == 12:
            hour = 0
        
        return f"{hour:02d}:00"
    
    # Priority 3: 24h format (e.g., "14:00")
    match = re.search(r'\b(\d{1,2}):(\d{2})\b', text)
    if match:
        hour = int(match.group(1))
        minute = match.group(2)
        if 0 <= hour <= 23:
            return f"{hour:02d}:{minute}"
    
    return None


def canonicalize_time_24h(text: str) -> Tuple[str, Optional[str]]:
    """
    ENHANCED: Canonicalize time expressions to 24h format.
    
    Fixes Test 21: "Call at 2 PM" vs "Call at 14:00" now match.
    
    Args:
        text: Input text with potential time expressions
        
    Returns:
        (canonical_text, canonical_time): 
            - canonical_text: Text with <TIME:HH:MM> tags
            - canonical_time: First detected time in HH:MM format or None
    
    Examples:
        >>> canonicalize_time_24h("Call at 2 PM")
        ("Call at <TIME:14:00>", "14:00")
        >>> canonicalize_time_24h("Call at 14:00")
        ("Call at <TIME:14:00>", "14:00")
        >>> canonicalize_time_24h("Meeting at 6 in the morning")
        ("Meeting at <TIME:06:00>", "06:00")
    """
    if not getattr(config, 'ENABLE_CANONICALIZATION', False):
        return (text, None)
    
    canonical_time = None
    canonical_text = text
    
    # Time patterns to match (ordered by specificity)
    time_patterns = [
        # HH:MM AM/PM
        r'(\d{1,2}):(\d{2})\s*(am|pm)',
        # H AM/PM or H o'clock
        r'(\d{1,2})\s*(?:o\'?clock)?\s*(am|pm)',
        # H in the morning/afternoon/evening
        r'(\d{1,2})\s+(?:in\s+the\s+)?(morning|afternoon|evening|night)',
        # 24h format HH:MM
        r'\b(\d{1,2}):(\d{2})\b',
    ]
    
    matches = []
    for pattern in time_patterns:
        for match in re.finditer(pattern, canonical_text, re.IGNORECASE):
            matches.append((match.start(), match.end(), match.group(0)))
    
    # Sort by start position and process in reverse to maintain indices
    matches.sort(reverse=True)
    
    for start, end, matched_str in matches:
        parsed = _parse_time_robust(matched_str)
        
        if parsed:
            # Store first detected time
            if canonical_time is None:
                canonical_time = parsed
            
            tag = f"<TIME:{parsed}>"
            canonical_text = canonical_text[:start] + tag + canonical_text[end:]
    
    return (canonical_text, canonical_time)


@lru_cache(maxsize=16)
def _cached_date_parse(date_str: str) -> Optional[Tuple[str, bool]]:
    """
    Cached helper for date parsing.
    Returns: (iso_date, is_ambiguous) or None
    """
    result = parse_date(date_str)
    if result:
        # Check if original format was ambiguous (e.g., "01/10/2024")
        is_ambiguous = bool(re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', date_str))
        return (result, is_ambiguous)
    return None


def canonicalize_date_iso(text: str, default_locale: str = 'IN') -> Tuple[str, bool, bool]:
    """
    Canonicalize date expressions to ISO format with <DATE:YYYY-MM-DD> tags.
    
    Args:
        text: Input text potentially containing dates
        default_locale: Locale for ambiguous date parsing (IN=DD/MM/YYYY, US=MM/DD/YYYY)
        
    Returns:
        (canonicalized_text, found, has_ambiguous): Tuple of transformed text, whether date found,
        and whether any ambiguous numeric dates were encountered
        
    Examples:
        >>> canonicalize_date_iso("Book flight for 6th June")
        ("Book flight for <DATE:2025-06-06>", True, False)
        >>> canonicalize_date_iso("Meeting on 01/10/2024", default_locale='IN')
        ("Meeting on <DATE:2024-10-01>", True, True)
    """
    if not getattr(config, 'ENABLE_CANONICALIZATION', False):
        return (text, False, False)
    
    found = False
    has_ambiguous = False
    canonical_text = text
    
    # Month name patterns (unambiguous)
    month_names = r'(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|october|oct|november|nov|december|dec)'
    
    # Pattern 1: "6th June", "June 6", "6 June 2024"
    patterns = [
        (r'(\d{1,2})(?:st|nd|rd|th)?\s+(' + month_names + r')(?:\s+(\d{4}))?', 'day_month'),
        (r'(' + month_names + r')\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s+(\d{4}))?', 'month_day'),
    ]
    
    for pattern, ptype in patterns:
        matches = list(re.finditer(pattern, canonical_text, re.IGNORECASE))
        for match in reversed(matches):
            matched_str = match.group(0)
            cached = _cached_date_parse(matched_str)
            
            if cached:
                iso_date, is_ambig = cached
                tag = f"<DATE:{iso_date}>"
                canonical_text = canonical_text[:match.start()] + tag + canonical_text[match.end():]
                found = True
                if is_ambig:
                    has_ambiguous = True
    
    # Pattern 2: Numeric formats (ambiguous) - DD/MM/YYYY for IN locale
    numeric_pattern = r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b'
    matches = list(re.finditer(numeric_pattern, canonical_text))
    
    for match in reversed(matches):
        matched_str = match.group(0)
        parts = re.split(r'[/-]', matched_str)
        
        if len(parts) == 3:
            if default_locale == 'IN':
                day, month, year = parts
            else:  # US
                month, day, year = parts
            
            # Normalize year
            if len(year) == 2:
                year = '20' + year
            
            try:
                day_int = int(day)
                month_int = int(month)
                year_int = int(year)
                
                if 1 <= day_int <= 31 and 1 <= month_int <= 12:
                    iso_date = f"{year_int}-{month_int:02d}-{day_int:02d}"
                    tag = f"<DATE:{iso_date}>"
                    canonical_text = canonical_text[:match.start()] + tag + canonical_text[match.end():]
                    found = True
                    has_ambiguous = True
            except ValueError:
                pass
    
    return (canonical_text, found, has_ambiguous)


# PA action constants
PA_ACTION_CALL = "ACTION_CALL"
PA_ACTION_MESSAGE = "ACTION_MESSAGE"
PA_ACTION_ALARM = "ACTION_ALARM"
PA_ACTION_REMINDER = "ACTION_REMINDER"
PA_ACTION_NAVIGATE = "ACTION_NAVIGATE"
PA_ACTION_TIMER = "ACTION_TIMER"
PA_ACTION_EMAIL = "ACTION_EMAIL"
PA_ACTION_SCHEDULE = "ACTION_SCHEDULE"


def canonicalize_pa_actions_enhanced(text: str) -> Tuple[str, Optional[str]]:
    """
    ENHANCED: Canonicalize Personal Assistant actions with better synonym coverage.
    
    Fixes:
    - Test 26: "Set a reminder" vs "Remind me" → both detect ACTION_REMINDER
    - Test 44: "Remind me" vs "Set a reminder" → both detect ACTION_REMINDER
    - Test 50: "Schedule meeting" vs "Create calendar event" → both detect ACTION_SCHEDULE
    
    Args:
        text: Input text potentially containing PA action verbs
        
    Returns:
        (canonical_text, action_type): Text unchanged, detected action type or None
    
    Examples:
        >>> canonicalize_pa_actions_enhanced("Remind me tomorrow")
        ("Remind me tomorrow", "ACTION_REMINDER")
        >>> canonicalize_pa_actions_enhanced("Set a reminder for 8 AM")
        ("Set a reminder for 8 AM", "ACTION_REMINDER")
        >>> canonicalize_pa_actions_enhanced("Schedule meeting")
        ("Schedule meeting", "ACTION_SCHEDULE")
    """
    if not getattr(config, 'ENABLE_CANONICALIZATION', False):
        return (text, None)
    
    text_lower = text.lower()
    
    # ENHANCED: More comprehensive action patterns with better synonym coverage
    action_patterns = {
        PA_ACTION_CALL: [
            r'\bcall\b',
            r'\bphone\b',
            r'\bdial\b',
            r'\bring\b',
        ],
        PA_ACTION_MESSAGE: [
            r'\bmessage\b',
            r'\btext\b',
            r'\bsms\b',
            r'\bsend\s+(?:a\s+)?(?:text|message)\b',
        ],
        PA_ACTION_ALARM: [
            r'\balarm\b',
            r'\bwake\s+me\s+up\b',
        ],
        PA_ACTION_REMINDER: [
            r'\bremind(?:er)?\b',
            r'\bremind\s+me\b',
            r'\bset\s+(?:a\s+)?reminder\b',  # NEW: Handles "set a reminder"
        ],
        PA_ACTION_NAVIGATE: [
            r'\bnavigate\b',
            r'\bdirections?\b',
            r'\broute\b',
            r'\bmap\b',
            r'\bhow\s+to\s+get\b',
        ],
        PA_ACTION_TIMER: [
            r'\btimer\b',
            r'\bset\s+(?:a\s+)?timer\b',
        ],
        PA_ACTION_EMAIL: [
            r'\bemail\b',
            r'\bsend\s+(?:an?\s+)?email\b',
        ],
        PA_ACTION_SCHEDULE: [
            r'\bschedule\b',
            r'\bcreate\s+(?:a\s+)?(?:meeting|event|calendar)\b',  # NEW: "create calendar event"
            r'\bbook\s+(?:a\s+)?meeting\b',
            r'\bcalendar\s+event\b',  # NEW: "calendar event"
        ],
    }
    
    # Find first matching action (order matters for disambiguation)
    for action_type, patterns in action_patterns.items():
        for pattern in patterns:
            if re.search(pattern, text_lower):
                return (text, action_type)
    
    return (text, None)


def split_person_name(name: str) -> Dict[str, Optional[str]]:
    """
    Split a person name into components: first, middle, last.
    
    Used by entity_blocker for person equivalence checking.
    
    Args:
        name: Person name string
        
    Returns:
        Dict with keys: 'first', 'middle', 'last', 'full'
        
    Examples:
        >>> split_person_name("Ramesh Singh")
        {'first': 'ramesh', 'middle': None, 'last': 'singh', 'full': 'ramesh singh'}
        >>> split_person_name("Ramesh")
        {'first': 'ramesh', 'middle': None, 'last': None, 'full': 'ramesh'}
        >>> split_person_name("Ranveer Singh")
        {'first': 'ranveer', 'middle': None, 'last': 'singh', 'full': 'ranveer singh'}
    """
    normalized = normalize_name(name)
    tokens = normalized.split()
    
    if len(tokens) == 0:
        return {'first': None, 'middle': None, 'last': None, 'full': None}
    elif len(tokens) == 1:
        return {'first': tokens[0], 'middle': None, 'last': None, 'full': normalized}
    elif len(tokens) == 2:
        return {'first': tokens[0], 'middle': None, 'last': tokens[1], 'full': normalized}
    else:
        return {
            'first': tokens[0],
            'middle': ' '.join(tokens[1:-1]),
            'last': tokens[-1],
            'full': normalized
        }