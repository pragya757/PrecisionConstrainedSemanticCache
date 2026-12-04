"""
Enhanced pipeline orchestrator with canonicalization, pattern matching, and feature flag support.
"""

from typing import Dict, Any, Optional
import time
import re
import config
from core.entity_extractor import EntityExtractor
from core.entity_blocker import EntityBlocker
from core.semantic_scorer import SemanticScorer
from core.decision_engine import DecisionEngine
from utils.helpers import CacheManager, get_logger, expand_abbreviations

logger = get_logger(__name__)


class SimilarityPipeline:
    """
    Enhanced 5-stage similarity pipeline with pattern matching:
    
    1. Entity Extraction & Canonicalization
    2a. Clarification Check
    2b. Hard Blocking (time/date/person/PA conflicts)
    2c. Pre-Semantic Pattern Matching (NEW - catches obvious equivalences)
    3. Semantic Scoring (multi-stage with entity awareness)
    4. Decision Engine (context-aware thresholding)
    
    Feature Flags:
    - ENABLE_CANONICALIZATION: Time/date/PA action normalization
    - ENABLE_ENTITY_EXTRACTION_CONSERVATIVE: Stricter entity filtering
    - ENABLE_PATTERN_MATCHING: Pre-semantic pattern matching (NEW)
    - ENABLE_STRICT_MISMATCH_CAP: Hard score caps on entity conflicts
    - ENABLE_SAFE_CV_BOOSTS: Entity overlap boosts
    - KILL_SWITCH_NEW_LOGIC: Emergency disable of all new features
    """
    
    def __init__(self, enable_cache: bool = None):
        """
        Initialize pipeline with feature flag awareness.
        
        Args:
            enable_cache: Override config cache setting
        """
        # Check kill switch first
        self.kill_switch_active = getattr(config, 'KILL_SWITCH_NEW_LOGIC', False)
        
        if self.kill_switch_active:
            logger.warning("⚠️  KILL_SWITCH_NEW_LOGIC is ACTIVE - all new features disabled")
        
        # Initialize components
        self.extractor = EntityExtractor()
        self.blocker = EntityBlocker()
        self.scorer = SemanticScorer()
        self.decision = DecisionEngine()
        
        # Cache configuration
        self.enable_cache = enable_cache if enable_cache is not None else config.ENABLE_CACHE
        self.cache = CacheManager() if self.enable_cache else None
        
        # Feature flags (respecting kill switch)
        self.enable_canonicalization = (
            getattr(config, 'ENABLE_CANONICALIZATION', False) and not self.kill_switch_active
        )
        self.enable_conservative_extraction = (
            getattr(config, 'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE', False) and not self.kill_switch_active
        )
        self.enable_pattern_matching = (
            getattr(config, 'ENABLE_PATTERN_MATCHING', True) and not self.kill_switch_active
        )
        
        # Performance tracking
        self.perf_budget_ms = getattr(config, 'PERF_BUDGET_MS_P95', 30)
        
        logger.info(
            f"SimilarityPipeline initialized - "
            f"cache={self.enable_cache}, "
            f"canonicalization={self.enable_canonicalization}, "
            f"conservative={self.enable_conservative_extraction}, "
            f"pattern_matching={self.enable_pattern_matching}, "
            f"kill_switch={self.kill_switch_active}"
        )
    
    def _check_query_pattern_match(self, e1: Dict[str, Any], e2: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        CRITICAL: Pre-semantic pattern matching for obvious query equivalences.
        
        This catches cases where phrasing differs but intent is identical,
        preventing false negatives that would cause duplicate LLM calls.
        
        Fixes:
        - Test 2: "What is power in physics?" vs "Explain the concept of power"
        - Test 28: "What's the time now?" vs "Tell me the current time"
        - Test 50: "Schedule meeting tomorrow" vs "Create calendar event for tomorrow"
        
        Returns:
            Dict with 'confidence' and 'reason' if pattern matches, else None
        """
        if not self.enable_pattern_matching:
            return None
        
        q1_lower = e1['normalized'].lower()
        q2_lower = e2['normalized'].lower()
        
        # ========================================================================
        # Pattern 1: Definition/Information Queries
        # ========================================================================
        # "What is X?" ≈ "Define X" ≈ "Explain X" ≈ "What does X mean?"
        
        def extract_def_subject(text: str) -> Optional[str]:
            """Extract subject from definition-style query."""
            patterns = [
                r'what\s+(?:is|are|does|do)\s+(?:the\s+)?(.+?)(?:\?|$)',
                r'define\s+(?:the\s+)?(.+?)(?:\?|$)',
                r'explain\s+(?:the\s+)?(?:concept\s+of\s+)?(.+?)(?:\?|$)',
                r'what\s+does\s+(.+?)\s+mean(?:\?|$)',
                r'meaning\s+of\s+(?:the\s+)?(.+?)(?:\?|$)',
            ]
            
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    subject = match.group(1).strip()
                    # Clean up subject
                    subject = re.sub(r'\b(the|a|an|in|of|for)\b', '', subject)
                    subject = re.sub(r'\s+', ' ', subject).strip()
                    return subject
            return None
        
        subj1 = extract_def_subject(q1_lower)
        subj2 = extract_def_subject(q2_lower)
        
        if subj1 and subj2:
            # Expand abbreviations for better comparison
            subj1_exp = expand_abbreviations(subj1)
            subj2_exp = expand_abbreviations(subj2)
            
            # Compare subjects with word overlap
            words1 = set(subj1_exp.split())
            words2 = set(subj2_exp.split())
            
            if words1 and words2:
                overlap = len(words1 & words2) / max(len(words1), len(words2))
                
                # High overlap = same topic being queried
                if overlap >= 0.50:
                    logger.debug(f"✓ Definition pattern: '{subj1}' ≈ '{subj2}' (overlap: {overlap:.2f})")
                    return {
                        'confidence': 0.90,
                        'reason': f'definition_pattern: {subj1_exp} ≈ {subj2_exp}'
                    }
        
        # ========================================================================
        # Pattern 2: Time Queries
        # ========================================================================
        # "What's the time?" ≈ "Tell me the time" ≈ "Current time?"
        
        time_query_patterns = [
            r'(?:what(?:\'?s)?|tell\s+me)\s+(?:the\s+)?(?:current\s+)?time',
            r'time\s+(?:right\s+)?now',
            r'current\s+time',
        ]
        
        is_time1 = any(re.search(p, q1_lower) for p in time_query_patterns)
        is_time2 = any(re.search(p, q2_lower) for p in time_query_patterns)
        
        if is_time1 and is_time2:
            logger.debug("✓ Time query pattern match")
            return {
                'confidence': 0.95,
                'reason': 'time_query_pattern: both asking current time'
            }
        
        # ========================================================================
        # Pattern 3: PA Intent Equivalence with Temporal Alignment
        # ========================================================================
        # "Schedule meeting tomorrow" ≈ "Create calendar event for tomorrow"
        # "Remind me at 9 AM" ≈ "Set a reminder for 9 AM"
        
        pa1 = e1.get('pa_action')
        pa2 = e2.get('pa_action')
        
        if pa1 and pa2 and pa1 == pa2:
            # Same PA action detected - check temporal alignment
            temp1 = e1.get('temporal_context')
            temp2 = e2.get('temporal_context')
            
            # Only match if temporal contexts are compatible
            if temp1 == temp2:
                action_name = pa1.replace('ACTION_', '').lower()
                logger.debug(f"✓ PA intent pattern: {action_name} (temporal: {temp1})")
                return {
                    'confidence': 0.85,
                    'reason': f'pa_intent_pattern: both {action_name} actions'
                }
        
        return None
    
    def compare(
        self, 
        query1: str, 
        query2: str, 
        include_trace: bool = True,
        include_diagnostics: bool = False
    ) -> Dict[str, Any]:
        """
        Compare two queries and return similarity decision.
        
        Args:
            query1: First query string
            query2: Second query string
            include_trace: Include decision trace for debugging
            include_diagnostics: Include detailed score breakdown
        
        Returns:
            {
                'label': 'SIMILAR' | 'NOT_SIMILAR' | 'CLARIFY',
                'confidence': float (0.0-1.0),
                'reason': str,
                'score': float (optional),
                'threshold': float (optional),
                'trace': List[str] (optional),
                'diagnostics': Dict (optional, if include_diagnostics=True)
            }
        """
        import time
        start_time = time.time()
        
        # Check cache first
        if self.enable_cache:
            cached = self._check_cache(query1, query2, include_trace)
            if cached:
                return cached
        
        trace = []
        diagnostics = {}
        
        # ====================================================================
        # Stage 1: Entity Extraction & Canonicalization
        # ====================================================================
        logger.debug("Stage 1: Entity extraction with canonicalization")
        
        e1 = self.extractor.extract(
            query1, 
            enable_conservative=self.enable_conservative_extraction
        )
        e2 = self.extractor.extract(
            query2,
            enable_conservative=self.enable_conservative_extraction
        )
        
        # Log canonical forms if enabled
        if self.enable_canonicalization:
            trace.append(f"canonical_q1: {e1.get('canonical', e1['normalized'])}")
            trace.append(f"canonical_q2: {e2.get('canonical', e2['normalized'])}")
            
            if include_diagnostics:
                diagnostics['canonicalization'] = {
                    'q1': {
                        'original': query1,
                        'canonical': e1.get('canonical'),
                        'time_found': bool(e1.get('time_canonical')),
                        'date_found': bool(e1.get('date_canonical')),
                        'pa_action': e1.get('pa_action')
                    },
                    'q2': {
                        'original': query2,
                        'canonical': e2.get('canonical'),
                        'time_found': bool(e2.get('time_canonical')),
                        'date_found': bool(e2.get('date_canonical')),
                        'pa_action': e2.get('pa_action')
                    }
                }
        else:
            trace.append(f"normalized_q1: {e1['normalized']}")
            trace.append(f"normalized_q2: {e2['normalized']}")
        
        # Log extracted entities
        trace.append(f"entities_q1: persons={len(e1.get('persons', []))}, total={len(e1.get('entities', []))}")
        trace.append(f"entities_q2: persons={len(e2.get('persons', []))}, total={len(e2.get('entities', []))}")
        
        # ====================================================================
        # Stage 2a: Clarification Check
        # ====================================================================
        logger.debug("Stage 2a: Checking for clarification needs")
        
        clarify_reason = self.blocker.should_clarify(e1, e2)
        if clarify_reason:
            trace.append(f"clarification_needed: {clarify_reason}")
            
            result = self._make_decision(
                score=None,
                threshold=None,
                block_reason=None,
                clarify_reason=clarify_reason,
                e1=e1,
                e2=e2,
                trace=trace,
                include_trace=include_trace,
                include_diagnostics=include_diagnostics,
                diagnostics=diagnostics
            )
            
            self._log_performance(start_time, result)
            self._cache_result(query1, query2, result)
            return result
        
        # ====================================================================
        # Stage 2b: Hard Blocking Check
        # ====================================================================
        logger.debug("Stage 2b: Checking hard blocking rules")
        
        block_reason = self.blocker.should_block(e1, e2)
        if block_reason:
            trace.append(f"blocked: {block_reason}")
            
            # Log blocking details
            if include_diagnostics:
                diagnostics['blocking'] = {
                    'reason': block_reason,
                    'time_mismatch': e1.get('time_canonical') != e2.get('time_canonical') 
                                    if (e1.get('time_canonical') and e2.get('time_canonical')) else False,
                    'date_mismatch': e1.get('date_canonical') != e2.get('date_canonical')
                                    if (e1.get('date_canonical') and e2.get('date_canonical')) else False,
                }
            
            result = self._make_decision(
                score=None,
                threshold=None,
                block_reason=block_reason,
                clarify_reason=None,
                e1=e1,
                e2=e2,
                trace=trace,
                include_trace=include_trace,
                include_diagnostics=include_diagnostics,
                diagnostics=diagnostics
            )
            
            self._log_performance(start_time, result)
            self._cache_result(query1, query2, result)
            return result
        
        trace.append("no_block_or_clarify")
        
        # ====================================================================
        # Stage 2c: Pre-Semantic Pattern Matching (NEW)
        # ====================================================================
        logger.debug("Stage 2c: Checking query pattern equivalence")
        
        pattern_match = self._check_query_pattern_match(e1, e2)
        if pattern_match:
            confidence = pattern_match['confidence']
            reason = pattern_match['reason']
            
            trace.append(f"pattern_match: {reason}")
            
            logger.info(f"✓ Pattern match: {reason} (confidence: {confidence:.3f})")
            
            # Create result directly for pattern match
            result = {
                'label': 'SIMILAR',
                'confidence': confidence,
                'reason': reason,
                'score': confidence,
                'threshold': 0.70,
            }
            
            if include_trace:
                result['trace'] = trace
            
            if include_diagnostics:
                result['diagnostics'] = diagnostics
            
            # Add metadata
            result['_metadata'] = {
                'q1_is_definition': e1.get('is_definition', False),
                'q2_is_definition': e2.get('is_definition', False),
                'q1_def_subject': e1.get('definition_subject'),
                'q2_def_subject': e2.get('definition_subject'),
                'q1_pa_intent': e1.get('pa_intent'),
                'q2_pa_intent': e2.get('pa_intent'),
                'q1_persons': [p['text'] for p in e1.get('persons', [])],
                'q2_persons': [p['text'] for p in e2.get('persons', [])],
                'pattern_matched': True,
            }
            
            self._log_performance(start_time, result)
            self._cache_result(query1, query2, result)
            return result
        
        trace.append("no_pattern_match")
        
        # ====================================================================
        # Stage 3: Semantic Scoring
        # ====================================================================
        logger.debug("Stage 3: Computing semantic similarity")
        
        score = self.scorer.score(e1, e2)
        threshold = self.scorer.get_threshold(e1, e2)
        
        trace.append(f"semantic_score: {score:.3f}")
        trace.append(f"threshold: {threshold:.3f}")
        
        # Generate score explanation if diagnostics requested
        if include_diagnostics:
            diagnostics['scoring'] = self.scorer.explain_score(e1, e2, score)
        
        # ====================================================================
        # Stage 4: Final Decision
        # ====================================================================
        logger.debug("Stage 4: Making final decision")
        
        result = self._make_decision(
            score=score,
            threshold=threshold,
            block_reason=None,
            clarify_reason=None,
            e1=e1,
            e2=e2,
            trace=trace,
            include_trace=include_trace,
            include_diagnostics=include_diagnostics,
            diagnostics=diagnostics
        )
        
        # Performance logging
        self._log_performance(start_time, result)
        
        # Cache result
        self._cache_result(query1, query2, result)
        
        logger.info(
            f"Decision: {result['label']} - {result['reason']} "
            f"(score={score:.3f}, threshold={threshold:.3f})"
        )
        
        return result
    
    def _check_cache(
        self, 
        query1: str, 
        query2: str, 
        include_trace: bool
    ) -> Optional[Dict[str, Any]]:
        """Check cache and return result if found."""
        cached = self.cache.get(query1, query2)
        if cached:
            logger.info(f"Cache HIT for: '{query1}' vs '{query2}'")
            if include_trace:
                cached['trace'] = ['cache_hit'] + cached.get('trace', [])
            return cached
        
        logger.info(f"Cache MISS for: '{query1}' vs '{query2}'")
        return None
    
    def _make_decision(
        self,
        score: Optional[float],
        threshold: Optional[float],
        block_reason: Optional[str],
        clarify_reason: Optional[str],
        e1: Dict[str, Any],
        e2: Dict[str, Any],
        trace: list,
        include_trace: bool,
        include_diagnostics: bool,
        diagnostics: dict
    ) -> Dict[str, Any]:
        """
        Make final decision using decision engine.
        """
        result = self.decision.decide(
            score=score,
            threshold=threshold,
            block_reason=block_reason,
            clarify_reason=clarify_reason,
            trace=trace
        )
        
        # Format response
        result = self.decision.format_response(result, include_trace)
        
        # Add diagnostics if requested
        if include_diagnostics:
            result['diagnostics'] = diagnostics
        
        # Add entity info for downstream processing
        result['_metadata'] = {
            'q1_is_definition': e1.get('is_definition', False),
            'q2_is_definition': e2.get('is_definition', False),
            'q1_def_subject': e1.get('definition_subject'),
            'q2_def_subject': e2.get('definition_subject'),
            'q1_pa_intent': e1.get('pa_intent'),
            'q2_pa_intent': e2.get('pa_intent'),
            'q1_persons': [p['text'] for p in e1.get('persons', [])],
            'q2_persons': [p['text'] for p in e2.get('persons', [])],
        }
        
        return result
    
    def _cache_result(self, query1: str, query2: str, result: Dict[str, Any]):
        """Store result in cache."""
        if self.enable_cache:
            # Remove internal metadata before caching
            cached_result = {k: v for k, v in result.items() if not k.startswith('_')}
            self.cache.set(query1, query2, cached_result)
    
    def _log_performance(self, start_time: float, result: Dict[str, Any]):
        """Log performance metrics and check against budget."""
        elapsed_ms = (time.time() - start_time) * 1000
        
        # Add latency to result metadata
        if '_metadata' not in result:
            result['_metadata'] = {}
        result['_metadata']['latency_ms'] = elapsed_ms
        
        # Check against performance budget
        if elapsed_ms > self.perf_budget_ms:
            logger.warning(
                f"⚠️  Performance budget exceeded: {elapsed_ms:.1f}ms > {self.perf_budget_ms}ms"
            )
        else:
            logger.debug(f"Latency: {elapsed_ms:.1f}ms (budget: {self.perf_budget_ms}ms)")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            {
                'enabled': bool,
                'hits': int,
                'misses': int,
                'size': int,
                'hit_rate': float
            }
        """
        if self.cache:
            return self.cache.stats()
        return {"enabled": False}
    
    def clear_cache(self):
        """Clear all cached results."""
        if self.cache:
            self.cache.cache.clear()
            self.cache.hits = 0
            self.cache.misses = 0
            logger.info("Cache cleared")
    
    def get_feature_status(self) -> Dict[str, bool]:
        """
        Get current status of all feature flags.
        
        Returns:
            Dictionary of feature names and their enabled status
        """
        if self.kill_switch_active:
            return {
                'KILL_SWITCH_ACTIVE': True,
                'all_features_disabled': True
            }
        
        return {
            'KILL_SWITCH_ACTIVE': False,
            'ENABLE_CANONICALIZATION': getattr(config, 'ENABLE_CANONICALIZATION', False),
            'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE': getattr(config, 'ENABLE_ENTITY_EXTRACTION_CONSERVATIVE', False),
            'ENABLE_PATTERN_MATCHING': getattr(config, 'ENABLE_PATTERN_MATCHING', True),
            'ENABLE_STRICT_MISMATCH_CAP': getattr(config, 'ENABLE_STRICT_MISMATCH_CAP', False),
            'ENABLE_SAFE_CV_BOOSTS': getattr(config, 'ENABLE_SAFE_CV_BOOSTS', False),
            'ENABLE_PA_SCHEMA_MATCH': getattr(config, 'ENABLE_PA_SCHEMA_MATCH', False),
            'ENABLE_DEF_CONCEPT_KEYS': getattr(config, 'ENABLE_DEF_CONCEPT_KEYS', False),
            'ENABLE_CACHE': self.enable_cache,
        }
    
    def run_diagnostics(self, query1: str, query2: str) -> Dict[str, Any]:
        """
        Run comprehensive diagnostics on a query pair.
        Returns detailed breakdown of all pipeline stages.
        
        Args:
            query1: First query
            query2: Second query
            
        Returns:
            Detailed diagnostic report with all stage outputs
        """
        logger.info(f"Running diagnostics for: '{query1}' vs '{query2}'")
        
        result = self.compare(
            query1, 
            query2, 
            include_trace=True, 
            include_diagnostics=True
        )
        
        # Add feature flag status
        result['feature_flags'] = self.get_feature_status()
        
        # Add cache stats
        result['cache_stats'] = self.get_cache_stats()
        
        return result
    
    def batch_compare(
        self, 
        query_pairs: list, 
        show_progress: bool = True
    ) -> list:
        """
        Compare multiple query pairs in batch.
        
        Args:
            query_pairs: List of (query1, query2, expected_label) tuples
            show_progress: Show progress indicator
            
        Returns:
            List of results with accuracy metrics
        """
        results = []
        correct = 0
        total = len(query_pairs)
        
        for i, (q1, q2, expected) in enumerate(query_pairs, 1):
            if show_progress:
                print(f"Processing {i}/{total}...", end='\r')
            
            result = self.compare(q1, q2, include_trace=False)
            result['expected'] = expected
            result['correct'] = result['label'] == expected
            
            if result['correct']:
                correct += 1
            
            results.append(result)
        
        accuracy = correct / total if total > 0 else 0.0
        
        if show_progress:
            print(f"\nAccuracy: {accuracy:.1%} ({correct}/{total})")
        
        return {
            'results': results,
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'feature_flags': self.get_feature_status()
        }


# Convenience function for simple comparisons
def compare_queries(query1: str, query2: str) -> str:
    """
    Simple comparison function returning just the label.
    
    Args:
        query1: First query
        query2: Second query
        
    Returns:
        'SIMILAR', 'NOT_SIMILAR', or 'CLARIFY'
    """
    pipeline = SimilarityPipeline()
    result = pipeline.compare(query1, query2, include_trace=False)
    return result['label']