"""
models/ner_model.py - FIXED VERSION

Fixes:
1. Case-insensitive NER with smart capitalization fallback
2. Proper entity merging for broken subword tokens
3. Context-aware name capitalization
"""

from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import config
from utils.helpers import get_logger
import re

logger = get_logger(__name__)

class NERModel:
    """Wrapper for BERT-based NER model with case-insensitive support."""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.pipeline = None
    
    def _lazy_load(self):
        """Lazy load model on first use."""
        if self.pipeline is None:
            logger.info(f"Loading NER model: {config.NER_MODEL}")
            self.tokenizer = AutoTokenizer.from_pretrained(config.NER_MODEL)
            self.model = AutoModelForTokenClassification.from_pretrained(config.NER_MODEL)
            
            # Use "max" aggregation strategy for better token merging
            self.pipeline = pipeline(
                "ner",
                model=self.model,
                tokenizer=self.tokenizer,
                aggregation_strategy="max"
            )
            logger.info("NER model loaded successfully")
    
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract named entities with case-insensitive fallback.
        
        Process:
        1. Try original text first
        2. If no PERSON entities found, try smart capitalization
        3. Merge broken subword tokens
        4. Normalize entity types
        """
        self._lazy_load()
        
        try:
            # Try original text first
            results = self.pipeline(text)
            
            # CRITICAL FIX: If no PERSON entities found, try with proper capitalization
            has_persons = any(e['entity_group'] in ['PER', 'PERSON'] for e in results)
            
            if not has_persons:
                logger.warning(f"⚠️  NER found no PERSON entities, trying fallback detection for: '{text}'")
                
                # Smart capitalization: capitalize after "call", "who is", etc.
                text_capitalized = self._smart_capitalize_for_ner(text)
                
                if text_capitalized != text:
                    results_retry = self.pipeline(text_capitalized)
                    
                    # If we found persons in capitalized version, use those results
                    if any(e['entity_group'] in ['PER', 'PERSON'] for e in results_retry):
                        logger.info(f"✓ Fallback found persons in: '{text_capitalized}'")
                        results = results_retry
                    else:
                        logger.warning(f"❌ Fallback also found no persons in: '{text_capitalized}'")
            
            # Merge broken entities
            merged_results = self._merge_broken_entities(results, text)
            
            # Normalize entity types
            entities = []
            for entity in merged_results:
                entity_type = entity['entity_group'].upper()
                
                if entity_type in ['PER', 'PERSON']:
                    entity_type = 'PERSON'
                elif entity_type in ['LOC', 'LOCATION', 'GPE']:
                    entity_type = 'LOCATION'
                elif entity_type in ['ORG', 'ORGANIZATION']:
                    entity_type = 'ORG'
                elif entity_type in ['TIME', 'DATE']:
                    entity_type = 'TIME'
                
                entities.append({
                    'type': entity_type,
                    'text': entity['word'],
                    'score': entity['score'],
                    'start': entity.get('start'),
                    'end': entity.get('end')
                })
            
            logger.debug(f"Extracted {len(entities)} entities: {[e['text'] for e in entities]}")
            return entities
        
        except Exception as e:
            logger.error(f"NER extraction failed: {e}")
            return []
    
    def _smart_capitalize_for_ner(self, text: str) -> str:
        """
        Smart capitalization for NER - capitalizes words likely to be names.
        
        Examples:
            "call ramesh singh" → "call Ramesh Singh"
            "who is ranveer kapoor?" → "who is Ranveer Kapoor?"
            "set alarm for 10 AM" → "set alarm for 10 AM" (no change)
        """
        # Patterns that typically precede person names
        name_patterns = [
            (r'\bcall\s+([a-z\s]+?)(?:\s+at|\s+for|$)', 'call'),      # "call ramesh"
            (r'\bwho\s+is\s+([a-z\s]+?)(?:\?|$)', 'who_is'),         # "who is ranveer"
            (r'\bmessage\s+([a-z\s]+?)(?:\s+at|$)', 'message'),      # "message priya"
            (r'\bemail\s+(?:to\s+)?([a-z\s]+?)(?:\s+about|$)', 'email'), # "email raj"
            (r'\btext\s+([a-z\s]+?)(?:$)', 'text'),                  # "text john"
        ]
        
        result = text
        
        for pattern, context in name_patterns:
            match = re.search(pattern, result, re.IGNORECASE)
            if match:
                name_part = match.group(1).strip()
                
                # Capitalize each word in the name
                capitalized_name = ' '.join(word.capitalize() for word in name_part.split())
                
                # Replace in original text
                result = result[:match.start(1)] + capitalized_name + result[match.end(1):]
                
                logger.debug(f"Capitalized name: '{name_part}' → '{capitalized_name}'")
                break  # Only process first match
        
        return result
    
    def _merge_broken_entities(self, entities: List[Dict], original_text: str) -> List[Dict]:
        """
        Merge entities that were incorrectly split by tokenization.
        
        Problem:
            Input: "Call Ramesh"
            NER Output: [{'word': 'Ram'}, {'word': '##esh'}]  ← BROKEN!
        
        Solution:
            1. Detect consecutive entities of same type
            2. Check if they're separated by whitespace in original text
            3. Merge if they form a continuous word/phrase
        
        Examples:
            ['Ram', '##esh'] → ['Ramesh']
            ['Ra', '##nve', '##er'] → ['Ranveer']
            ['Ramesh', 'Singh'] → ['Ramesh Singh'] (if consecutive)
        """
        if not entities:
            return entities
        
        merged = []
        i = 0
        
        while i < len(entities):
            current = entities[i]
            entity_type = current['entity_group']
            
            # Start building merged entity
            merged_word = current['word'].replace('##', '')  # Remove subword marker
            start_pos = current.get('start', 0)
            end_pos = current.get('end', len(merged_word))
            score = current['score']
            
            # Look ahead for consecutive entities of same type
            j = i + 1
            while j < len(entities):
                next_entity = entities[j]
                
                # Stop if different entity type
                if next_entity['entity_group'] != entity_type:
                    break
                
                next_word = next_entity['word'].replace('##', '')
                next_start = next_entity.get('start', 0)
                
                # Check if entities are adjacent in original text
                # Allow small gaps (1-2 chars) for spaces or punctuation
                gap = next_start - end_pos
                
                if gap <= 2:  # Adjacent or separated by space
                    # Check what's between them in original text
                    between = original_text[end_pos:next_start] if end_pos < next_start else ''
                    
                    # Merge if:
                    # 1. No gap (subword continuation like ##esh)
                    # 2. Single space (multi-word name like "Ramesh Singh")
                    if gap == 0:
                        # Direct continuation (##esh case)
                        merged_word += next_word
                    elif between.strip() == '':
                        # Whitespace only - multi-word name
                        merged_word += ' ' + next_word
                    else:
                        # Something else between - stop merging
                        break
                    
                    end_pos = next_entity.get('end', end_pos + len(next_word))
                    score = max(score, next_entity['score'])  # Keep highest score
                    j += 1
                else:
                    # Gap too large - not adjacent
                    break
            
            # Add merged entity
            merged.append({
                'entity_group': entity_type,
                'word': merged_word,
                'score': score,
                'start': start_pos,
                'end': end_pos
            })
            
            # Move to next unprocessed entity
            i = j
        
        # Debug logging
        if len(merged) != len(entities):
            logger.debug(f"Merged {len(entities)} entities → {len(merged)} entities")
            logger.debug(f"  Original: {[e['word'] for e in entities]}")
            logger.debug(f"  Merged: {[e['word'] for e in merged]}")
        
        return merged
    
    def get_entities_by_type(self, text: str, entity_type: str) -> List[str]:
        """Get all entities of a specific type."""
        entities = self.extract_entities(text)
        return [e['text'] for e in entities if e['type'] == entity_type]