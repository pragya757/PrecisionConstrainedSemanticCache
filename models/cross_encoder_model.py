"""
Cross-encoder model for refined similarity scoring.
"""

from sentence_transformers import CrossEncoder
import config
from utils.helpers import get_logger

logger = get_logger(__name__)

class CrossEncoderModel:
    """Wrapper for cross-encoder model (more accurate but slower)."""
    
    def __init__(self):
        self.model = None
    
    def _lazy_load(self):
        """Lazy load model on first use."""
        if self.model is None:
            logger.info(f"Loading cross-encoder: {config.CROSS_ENCODER_MODEL}")
            self.model = CrossEncoder(config.CROSS_ENCODER_MODEL)
            logger.info("Cross-encoder loaded successfully")
    
    def score(self, text1: str, text2: str) -> float:
        """
        Score similarity between two texts.
        Returns: float score (higher = more similar)
        """
        self._lazy_load()
        
        try:
            score = self.model.predict([(text1, text2)])[0]
            # Normalize to 0-1 range (cross-encoder outputs can vary)
            # MS-MARCO model outputs roughly -10 to 10, we'll sigmoid it
            import math
            normalized_score = 1 / (1 + math.exp(-score))
            return float(normalized_score)
        
        except Exception as e:
            logger.error(f"Cross-encoder scoring failed: {e}")
            return 0.5  # Return neutral score on error