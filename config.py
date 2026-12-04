"""
Unified configuration for the similarity pipeline.
All thresholds, models, rules, and feature flags are defined here.
"""

# ============================================================================
# FEATURE FLAGS - Control new logic rollout
# ============================================================================

# MASTER KILL SWITCH - Set to True to instantly disable ALL new logic
KILL_SWITCH_NEW_LOGIC = False

# Individual feature flags (all default to False for safe rollout)
ENABLE_CANONICALIZATION = True  # Time/date/PA action normalization
ENABLE_STRICT_MISMATCH_CAP = False  # Hard cap scores when entities conflict
ENABLE_PA_SCHEMA_MATCH = False  # PA intent structure matching
ENABLE_ENTITY_EXTRACTION_CONSERVATIVE = False  # Stricter entity filtering
ENABLE_SAFE_CV_BOOSTS = False  # Context validator boosts for high entity overlap
ENABLE_DEF_CONCEPT_KEYS = False  # Definition query caching keys
ENABLE_CROSS_ENCODER_FUZZY = True  # Use cross-encoder in fuzzy zone (existing feature)
ENABLE_CACHE = True  # Query result caching (existing feature)

# Performance budget
PERF_BUDGET_MS_P95 = 100 # Max allowed p95 latency increase in milliseconds

# ============================================================================
# Feature Flag Presets (for easy rollout)
# ============================================================================

# Preset 1: Conservative (only canonicalization)
PRESET_CONSERVATIVE = {
    'ENABLE_CANONICALIZATION': True,
    'ENABLE_STRICT_MISMATCH_CAP': False,
    'ENABLE_PA_SCHEMA_MATCH': False,
    'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE': False,
    'ENABLE_SAFE_CV_BOOSTS': False,
}

# Preset 2: Balanced (canon + strict caps)
PRESET_BALANCED = {
    'ENABLE_CANONICALIZATION': True,
    'ENABLE_STRICT_MISMATCH_CAP': True,
    'ENABLE_PA_SCHEMA_MATCH': False,
    'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE': False,
    'ENABLE_SAFE_CV_BOOSTS': False,
}

# Preset 3: Aggressive (all features)
PRESET_AGGRESSIVE = {
    'ENABLE_CANONICALIZATION': True,
    'ENABLE_STRICT_MISMATCH_CAP': True,
    'ENABLE_PA_SCHEMA_MATCH': True,
    'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE': True,
    'ENABLE_SAFE_CV_BOOSTS': True,
}

# Preset 4: Production recommended (canon + strict + safe boosts)
PRESET_PRODUCTION = {
    'ENABLE_CANONICALIZATION': True,
    'ENABLE_STRICT_MISMATCH_CAP': True,
    'ENABLE_PA_SCHEMA_MATCH': True,
    'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE': False,
    'ENABLE_SAFE_CV_BOOSTS': True,
}


def apply_preset(preset_name: str):
    """
    Apply a feature flag preset.
    
    Args:
        preset_name: 'conservative', 'balanced', 'aggressive', or 'production'
    """
    presets = {
        'conservative': PRESET_CONSERVATIVE,
        'balanced': PRESET_BALANCED,
        'aggressive': PRESET_AGGRESSIVE,
        'production': PRESET_PRODUCTION,
    }
    
    if preset_name not in presets:
        raise ValueError(f"Unknown preset: {preset_name}. Choose from: {list(presets.keys())}")
    
    preset = presets[preset_name]
    globals().update(preset)
    
    return preset


def get_active_features():
    """
    Get dictionary of currently active features.
    Respects KILL_SWITCH_NEW_LOGIC.
    
    Returns:
        Dict of feature names and their enabled status
    """
    if KILL_SWITCH_NEW_LOGIC:
        return {
            'KILL_SWITCH_ACTIVE': True,
            'all_features_disabled': True
        }
    
    return {
        'KILL_SWITCH_ACTIVE': False,
        'ENABLE_CANONICALIZATION': ENABLE_CANONICALIZATION,
        'ENABLE_STRICT_MISMATCH_CAP': ENABLE_STRICT_MISMATCH_CAP,
        'ENABLE_PA_SCHEMA_MATCH': ENABLE_PA_SCHEMA_MATCH,
        'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE': ENABLE_ENTITY_EXTRACTION_CONSERVATIVE,
        'ENABLE_SAFE_CV_BOOSTS': ENABLE_SAFE_CV_BOOSTS,
        'ENABLE_DEF_CONCEPT_KEYS': ENABLE_DEF_CONCEPT_KEYS,
        'ENABLE_CROSS_ENCODER_FUZZY': ENABLE_CROSS_ENCODER_FUZZY,
        'ENABLE_CACHE': ENABLE_CACHE,
    }


# ============================================================================
# MODEL CONFIGURATIONS
# ============================================================================

NER_MODEL = "dslim/bert-base-NER"
EMBEDDING_MODEL = "all-mpnet-base-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"

# ============================================================================
# SIMILARITY THRESHOLDS
# ============================================================================

SIMILARITY_THRESHOLD = 0.74  # Standard threshold for semantic similarity
FUZZY_ZONE = (0.64, 0.76)  # Score range requiring cross-encoder refinement
DEFINITION_STRICT_THRESHOLD = 0.85  # Higher threshold for definition queries

# Threshold adjustments based on context
THRESHOLD_ADJUSTMENTS = {
    'definition_same_subject': 0.85,
    'definition_different_subject': 0.90,
    'pa_intent': 0.74,
    'temporal_query': 0.74,
    'person_query': 0.70,  # Lower threshold for person queries (more lenient)
}

# ============================================================================
# CACHE CONFIGURATION
# ============================================================================

CACHE_TTL = None  # No expiry (set to seconds for TTL)
CACHE_MAX_SIZE = 10000  # Maximum number of cached query pairs

# ============================================================================
# ENTITY DETECTION RULES
# ============================================================================

# Aspect keywords for detection
ASPECT_KEYWORDS = {
    "population": ["population", "inhabitants", "residents", "people"],
    "area": ["area", "size", "square", "km²", "sq km"],
    "cost": ["cost", "price", "fee", "charge", "budget", "expensive"],
    "duration": ["duration", "length", "time", "period", "how long"],
    "hotels": ["hotel", "accommodation", "stay", "lodging"],
    "restaurants": ["restaurant", "dining", "food", "eat"],
    "sunrise": ["sunrise", "dawn"],
    "sunset": ["sunset", "dusk"],
    "distance": ["distance", "how far", "miles", "kilometers"],
    "route": ["route", "directions", "navigate", "way to"],
    "energy": ["energy"],
    "power": ["power"],
    "cpu": ["cpu", "processor", "central processing"],
    "gpu": ["gpu", "graphics card", "graphics processing"],
}

# Mutually exclusive aspects (queries asking about different aspects are NOT similar)
MUTUALLY_EXCLUSIVE_ASPECTS = [
    ("population", "area"),
    ("sunrise", "sunset"),
    ("cost", "duration"),
    ("hotels", "restaurants"),
    ("energy", "power"),
    ("cpu", "gpu"),
]

# ============================================================================
# PERSONAL ASSISTANT (PA) CONFIGURATIONS
# ============================================================================

# PA synonym groups (actions that mean the same thing)
PA_SYNONYM_GROUPS = {
    "alarm": ["set alarm", "wake me up", "alarm"],
    "message": ["message", "send text", "send message", "text"],
    "reminder": ["remind me", "set reminder", "reminder"],
    "call": ["call", "phone", "ring", "dial"],
    "email": ["email", "send email", "mail"],
    "navigate": ["navigate", "directions", "route to", "way to"],
    "timer": ["timer", "set timer"],
    "music": ["play music", "music"],
    "wifi": ["wifi", "wi-fi"],
    "bluetooth": ["bluetooth"],
    "meeting": ["schedule meeting", "create calendar event", "meeting", "book meeting"],
}

# PA action opposites (conflicting actions)
PA_OPPOSITE_ACTIONS = [
    ("turn on", "turn off"),
    ("enable", "disable"),
    ("start", "stop"),
    ("play", "pause"),
    ("play", "stop"),
    ("open", "close"),
]

# ============================================================================
# TEXT NORMALIZATION
# ============================================================================

# Abbreviation mappings (acronym -> expansion)
ABBREVIATION_MAP = {
    "llm": "large language model",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "ai": "artificial intelligence",
    "pm": "prime minister",
    "nyc": "new york city",
    "la": "los angeles",
    "usa": "united states",
    "uk": "united kingdom",
}

# Honorifics for name normalization
HONORIFICS = ["mr", "mrs", "ms", "dr", "prof", "sir", "madam"]

# ============================================================================
# QUERY PATTERN DETECTION
# ============================================================================

# Definition patterns (regex patterns for detecting definition queries)
DEFINITION_PATTERNS = [
    r"what\s+is\s+(?:a\s+|an\s+|the\s+)?",
    r"what\s+are\s+(?:the\s+)?",
    r"define\s+(?:a\s+|an\s+|the\s+)?",
    r"meaning\s+of\s+(?:a\s+|an\s+|the\s+)?",
    r"explain\s+(?:a\s+|an\s+|the\s+)?(?:concept\s+of\s+)?",
    r"definition\s+of\s+(?:a\s+|an\s+|the\s+)?",
    r"what\s+does\s+.+\s+mean",
]

# Temporal keywords (detecting time context)
TEMPORAL_KEYWORDS = {
    "today": ["today"],
    "tomorrow": ["tomorrow"],
    "yesterday": ["yesterday"],
    "now": ["now", "current", "currently"],
    "this_week": ["this week", "this weekend"],
    "next_week": ["next week"],
    "last_week": ["last week"],
}

# Action opposites (general, not PA-specific)
OPPOSITE_ACTIONS = [
    ("turn on", "turn off"),
    ("enable", "disable"),
    ("start", "stop"),
    ("play", "pause"),
    ("play", "stop"),
    ("open", "close"),
    ("lock", "unlock"),
    ("mute", "unmute"),
]

# ============================================================================
# TIME AND DATE PARSING
# ============================================================================

# Time patterns for normalization
TIME_PATTERNS = [
    r"(\d{1,2})\s*(?:o'clock|oclock)",
    r"(\d{1,2}):(\d{2})\s*(am|pm)?",
    r"(\d{1,2})\s*(am|pm)",
]

# Date patterns
DATE_PATTERNS = [
    r"(\d{1,2})(?:st|nd|rd|th)?\s+(\w+)",  # "6th June"
    r"(\w+)\s+(\d{1,2})(?:st|nd|rd|th)?",  # "June 6"
]

# Default locale for ambiguous date parsing
DATE_LOCALE = "IN"  # IN=DD/MM/YYYY, US=MM/DD/YYYY

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Enable detailed trace logging for debugging
ENABLE_TRACE_LOGGING = False

# ============================================================================
# SCORING ADJUSTMENTS
# ============================================================================

# Entity overlap boost (when high entity overlap detected)
ENTITY_OVERLAP_BOOST_THRESHOLD = 0.4  # Minimum overlap for boost
ENTITY_OVERLAP_BOOST_AMOUNT = 0.05  # Boost amount per overlap unit

# Paraphrase boost (for queries with same entities and structure)
PARAPHRASE_BOOST = 0.05

# Person partial match penalty
PERSON_PARTIAL_PENALTY = 0.05

# Definition same subject boost
DEFINITION_SAME_SUBJECT_BOOST = 0.10

# Acronym expansion match boost
ACRONYM_MATCH_BOOST = 0.08

# Score caps for entity conflicts
PERSON_SURNAME_MISMATCH_CAP = 0.50
DEFINITION_DIFFERENT_SUBJECT_CAP = 0.60
PA_ACTION_MISMATCH_CAP = 0.55

# ============================================================================
# VALIDATION AND SANITY CHECKS
# ============================================================================

def validate_config():
    """
    Validate configuration for consistency.
    Raises ValueError if configuration is invalid.
    """
    # Check thresholds are in valid range
    if not 0.0 <= SIMILARITY_THRESHOLD <= 1.0:
        raise ValueError(f"SIMILARITY_THRESHOLD must be in [0, 1], got {SIMILARITY_THRESHOLD}")
    
    if not 0.0 <= DEFINITION_STRICT_THRESHOLD <= 1.0:
        raise ValueError(f"DEFINITION_STRICT_THRESHOLD must be in [0, 1], got {DEFINITION_STRICT_THRESHOLD}")
    
    # Check fuzzy zone is valid
    low, high = FUZZY_ZONE
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(f"FUZZY_ZONE must be (low, high) with 0 <= low < high <= 1, got {FUZZY_ZONE}")
    
    # Check performance budget is positive
    if PERF_BUDGET_MS_P95 <= 0:
        raise ValueError(f"PERF_BUDGET_MS_P95 must be positive, got {PERF_BUDGET_MS_P95}")
    
    return True


# Run validation on import
validate_config()