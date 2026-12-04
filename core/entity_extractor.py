"""
Entity extraction and normalization module with enhanced canonicalization integration.
Enhanced version for 92% accuracy target.
"""

from typing import Dict, Any, List, Optional, Set
from models.ner_model import NERModel
from core.detectors import (
    AspectDetector, TemporalDetector, RouteDetector, 
    PartialNameHandler, PAIntentDetector
)
from utils.helpers import (
    normalize_text, expand_abbreviations, parse_time_expr, 
    parse_date, normalize_name, is_definition_query, 
    extract_definition_subject, get_logger,
    # ENHANCED: Use enhanced canonicalization functions
    canonicalize_time_24h, canonicalize_date_iso, 
    canonicalize_pa_actions_enhanced,  # CHANGED: Use enhanced version
    split_person_name
)
import config
import re

logger = get_logger(__name__)

class EntityExtractor:
    """Extract and normalize entities from queries with enhanced canonicalization."""
    
    def __init__(self):
        self.ner_model = NERModel()
        self.aspect_detector = AspectDetector()
        self.temporal_detector = TemporalDetector()
        self.route_detector = RouteDetector()
        self.name_handler = PartialNameHandler()
        self.pa_detector = PAIntentDetector()
    
    def extract(self, text: str, enable_conservative: bool = None) -> Dict[str, Any]:
        """
        ENHANCED: Extract all entities with improved canonicalization.
        
        Args:
            text: Input query text
            enable_conservative: Override for ENABLE_ENTITY_EXTRACTION_CONSERVATIVE flag
        
        Returns:
            {
                'original': str,
                'normalized': str,
                'expanded': str,
                'canonical': str,  # Canonicalized form with <TIME:>, <DATE:> tags
                'entities': List[Dict],  # Structured entities
                'aspects': Set[str],
                'temporal_context': Optional[str],
                'route': Optional[Tuple[str, str]],
                'time': Optional[str],  # Raw parsed time
                'time_canonical': Optional[str],  # ENHANCED: 24h format HH:MM
                'date': Optional[str],  # Raw parsed date
                'date_canonical': Optional[str],  # ENHANCED: ISO format YYYY-MM-DD
                'date_ambiguous': bool,  # Whether date parsing was ambiguous
                'name': Optional[str],
                'persons': List[Dict],  # Structured PERSON entities with name components
                'pa_intent': Optional[str],
                'pa_action': Optional[str],  # ENHANCED: Canonical ACTION_* type
                'action': Optional[str],  # Raw action text
                'is_definition': bool,
                'definition_subject': Optional[str],
                'acronym_expansions': Dict[str, str],  # Map acronym -> expansion
            }
        """
        # Determine if conservative mode is active
        if enable_conservative is None:
            enable_conservative = getattr(config, 'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE', False)
        
        # Text normalization
        normalized = normalize_text(text)
        expanded = expand_abbreviations(normalized)
        
        # ENHANCED: Canonicalization using improved functions
        canonical_text = text
        canonical_time = None
        canonical_date = None
        date_ambiguous = False
        pa_action_type = None
        
        if getattr(config, 'ENABLE_CANONICALIZATION', False):
            # ENHANCED: Use improved canonicalize_time_24h that returns (text, time) tuple
            canonical_text, canonical_time = canonicalize_time_24h(canonical_text)
            
            # Canonicalize date
            canonical_text, date_found, date_ambiguous = canonicalize_date_iso(canonical_text)
            if date_found:
                canonical_date = self._extract_canonical_date(canonical_text)
            
            # ENHANCED: Use canonicalize_pa_actions_enhanced for better PA action detection
            canonical_text, pa_action_type = canonicalize_pa_actions_enhanced(canonical_text)
        
        # Named entities (NER model)
        ner_entities = self.ner_model.extract_entities(text)
        
        # Conservative entity extraction
        if enable_conservative:
            entities = self._conservative_entity_extraction(text, canonical_text, ner_entities)
        else:
            entities = ner_entities
        
        # ENHANCED: Extract structured PERSON entities
        persons = self._extract_person_entities(entities)
        
        # Aspects
        aspects = self.aspect_detector.detect_aspects(text)
        
        # Temporal context
        temporal_context = self.temporal_detector.detect(text)
        
        # Route detection
        route = self.route_detector.detect(text)
        
        # Time and date parsing (original/legacy)
        time = parse_time_expr(text)
        date = parse_date(text)
        
        # Name extraction
        name = self.name_handler.extract_name(text)
        
        # PA intent
        pa_intent = self.pa_detector.detect_intent(text)
        action = self.pa_detector.extract_action(text)
        
        # Definition detection
        is_def = is_definition_query(text)
        def_subject = extract_definition_subject(expanded) if is_def else None
        
        # Acronym expansion tracking
        acronym_expansions = self._track_acronym_expansions(text, expanded)
        
        result = {
            'original': text,
            'normalized': normalized,
            'expanded': expanded,
            'canonical': canonical_text,
            'entities': entities,
            'aspects': aspects,
            'temporal_context': temporal_context,
            'route': route,
            'time': time,
            'time_canonical': canonical_time,  # ENHANCED: Direct from canonicalize_time_24h
            'date': date,
            'date_canonical': canonical_date,  # ENHANCED: Extracted from canonical tag
            'date_ambiguous': date_ambiguous,
            'name': name,
            'persons': persons,  # ENHANCED: Structured person entities
            'pa_intent': pa_intent,
            'pa_action': pa_action_type,  # ENHANCED: ACTION_* constant
            'action': action,
            'is_definition': is_def,
            'definition_subject': def_subject,
            'acronym_expansions': acronym_expansions,
        }
        
        logger.debug(f"Extracted: persons={len(persons)}, time_canonical={canonical_time}, pa_action={pa_action_type}")
        return result
    
    def _conservative_entity_extraction(
        self, 
        original_text: str, 
        canonical_text: str, 
        ner_entities: List[Dict]
    ) -> List[Dict]:
        """
        Conservative entity extraction: only PERSON from NER, multi-word Titlecase proper nouns,
        and canonical tags (<TIME:>, <DATE:>, <exp:>).
        
        Args:
            original_text: Original query text
            canonical_text: Canonicalized text with tags
            ner_entities: Entities from NER model
            
        Returns:
            Filtered and enhanced entity list
        """
        conservative_entities = []
        
        # 1. Keep only PERSON entities from NER
        for entity in ner_entities:
            if entity['type'] == 'PERSON':
                conservative_entities.append(entity)
        
        # 2. Extract multi-word Titlecase proper nouns (not already captured by NER)
        # Pattern: Two or more consecutive titlecase words
        titlecase_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b'
        for match in re.finditer(titlecase_pattern, original_text):
            matched_text = match.group(1)
            
            # Check if already captured by NER
            already_captured = any(
                e['text'].lower() == matched_text.lower() 
                for e in conservative_entities
            )
            
            if not already_captured:
                conservative_entities.append({
                    'text': matched_text,
                    'type': 'PROPER_NOUN',
                    'start': match.start(),
                    'end': match.end()
                })
        
        # 3. Extract canonical tags as entities
        # <TIME:HH:MM>
        for match in re.finditer(r'<TIME:(\d{2}:\d{2})>', canonical_text):
            conservative_entities.append({
                'text': match.group(1),
                'type': 'TIME_CANONICAL',
                'start': match.start(),
                'end': match.end(),
                'canonical_tag': match.group(0)
            })
        
        # <DATE:YYYY-MM-DD>
        for match in re.finditer(r'<DATE:(\d{4}-\d{2}-\d{2})>', canonical_text):
            conservative_entities.append({
                'text': match.group(1),
                'type': 'DATE_CANONICAL',
                'start': match.start(),
                'end': match.end(),
                'canonical_tag': match.group(0)
            })
        
        # <exp:expansion> (acronym expansions)
        for match in re.finditer(r'<exp:([^>]+)>', canonical_text):
            conservative_entities.append({
                'text': match.group(1),
                'type': 'EXPANSION',
                'start': match.start(),
                'end': match.end(),
                'canonical_tag': match.group(0)
            })
        
        return conservative_entities
    
    def _extract_canonical_time(self, canonical_text: str) -> Optional[str]:
        """Extract time value from <TIME:HH:MM> tag."""
        match = re.search(r'<TIME:(\d{2}:\d{2})>', canonical_text)
        return match.group(1) if match else None
    
    def _extract_canonical_date(self, canonical_text: str) -> Optional[str]:
        """Extract date value from <DATE:YYYY-MM-DD> tag."""
        match = re.search(r'<DATE:(\d{4}-\d{2}-\d{2})>', canonical_text)
        return match.group(1) if match else None
    
    def _extract_person_entities(self, entities: List[Dict]) -> List[Dict]:
        """
        ENHANCED: Extract and structure PERSON entities with name component analysis.
        
        Uses split_person_name() to properly analyze first/last names for equivalence checking.
        
        Args:
            entities: List of extracted entities
            
        Returns:
            List of structured person entities with name components
        """
        persons = []
        
        for entity in entities:
            if entity['type'] == 'PERSON':
                name_parts = split_person_name(entity['text'])
                persons.append({
                    'text': entity['text'],
                    'normalized': name_parts['full'],
                    'first': name_parts['first'],
                    'middle': name_parts['middle'],
                    'last': name_parts['last'],
                    'start': entity.get('start'),
                    'end': entity.get('end')
                })
        
        return persons
    
    def _track_acronym_expansions(self, original: str, expanded: str) -> Dict[str, str]:
        """
        Track which acronyms were expanded.
        
        Args:
            original: Original text
            expanded: Expanded text
            
        Returns:
            Dictionary mapping acronym -> expansion
        """
        expansions = {}
        
        # Compare original and expanded to find differences
        original_lower = original.lower()
        
        for abbr, expansion in config.ABBREVIATION_MAP.items():
            # Check if abbreviation exists in original
            if re.search(r'\b' + re.escape(abbr) + r'\b', original_lower):
                expansions[abbr.upper()] = expansion
        
        return expansions
    
    # Helper methods for accessing extracted data
    
    def get_persons(self, extracted: Dict[str, Any]) -> List[str]:
        """Get all PERSON entity texts."""
        return [p['text'] for p in extracted.get('persons', [])]
    
    def get_person_normalized(self, extracted: Dict[str, Any]) -> List[str]:
        """Get all normalized PERSON names."""
        return [p['normalized'] for p in extracted.get('persons', [])]
    
    def get_locations(self, extracted: Dict[str, Any]) -> List[str]:
        """Get all LOCATION entities."""
        return [e['text'] for e in extracted['entities'] if e['type'] == 'LOCATION']
    
    def get_organizations(self, extracted: Dict[str, Any]) -> List[str]:
        """Get all ORG entities."""
        return [e['text'] for e in extracted['entities'] if e['type'] == 'ORG']
    
    def get_canonical_time(self, extracted: Dict[str, Any]) -> Optional[str]:
        """Get canonical time in HH:MM format."""
        return extracted.get('time_canonical')
    
    def get_canonical_date(self, extracted: Dict[str, Any]) -> Optional[str]:
        """Get canonical date in YYYY-MM-DD format."""
        return extracted.get('date_canonical')
    
    def has_canonical_tags(self, extracted: Dict[str, Any]) -> bool:
        """Check if extraction produced any canonical tags."""
        return bool(
            extracted.get('time_canonical') or 
            extracted.get('date_canonical') or 
            extracted.get('pa_action')
        )