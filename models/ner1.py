"""
FIXED: models/ner_model.py

Problem: aggregation_strategy="simple" is not merging subword tokens properly.
Solution: Use "max" or "first" strategy, OR post-process to merge broken entities.
"""

from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import config
from utils.helpers import get_logger
import re

logger = get_logger(__name__)

class NERModel:
    """Wrapper for BERT-based NER model with proper entity merging."""
    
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
            
            # CRITICAL FIX: Use "max" aggregation strategy for better token merging
            self.pipeline = pipeline(
                "ner",
                model=self.model,
                tokenizer=self.tokenizer,
                aggregation_strategy="max"  # CHANGED from "simple"
            )
            logger.info("NER model loaded successfully")
    
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract named entities from text with PROPER token merging.
        
        CRITICAL FIX: Post-process to merge entities that were split by tokenization.
        """
        self._lazy_load()
        
        try:
            results = self.pipeline(text)
            
            # CRITICAL FIX: Merge broken entities before normalization
            merged_results = self._merge_broken_entities(results, text)
            
            # Normalize entity types
            entities = []
            for entity in merged_results:
                entity_type = entity['entity_group'].upper()
                
                # Map to standard types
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
    
    def _merge_broken_entities(self, entities: List[Dict], original_text: str) -> List[Dict]:
        """
        CRITICAL FIX: Merge entities that were incorrectly split by tokenization.
        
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