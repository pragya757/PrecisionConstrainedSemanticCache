"""
Sentence embedding model wrapper for semantic similarity.
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
import config
from utils.helpers import get_logger

logger = get_logger(__name__)

class EmbeddingModel:
    """Wrapper for sentence transformer embeddings."""
    
    def __init__(self):
        self.model = None
        self._embedding_cache = {}
    
    def _lazy_load(self):
        """Lazy load model on first use."""
        if self.model is None:
            logger.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
            self.model = SentenceTransformer(config.EMBEDDING_MODEL)
            logger.info("Embedding model loaded successfully")
    
    def encode(self, text: str) -> np.ndarray:
        """
        Encode text to embedding vector with caching.
        """
        self._lazy_load()
        
        # Check cache
        if text in self._embedding_cache:
            return self._embedding_cache[text]
        
        # Encode
        embedding = self.model.encode(text, convert_to_numpy=True)
        
        # Cache result
        self._embedding_cache[text] = embedding
        
        return embedding
    
    def cosine_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate cosine similarity between two texts.
        Returns: float between -1 and 1 (typically 0 to 1 for similar texts)
        """
        emb1 = self.encode(text1)
        emb2 = self.encode(text2)
        
        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        
        return float(similarity)
    
    def batch_encode(self, texts: List[str]) -> np.ndarray:
        """Encode multiple texts efficiently."""
        self._lazy_load()
        return self.model.encode(texts, convert_to_numpy=True)
    
    def clear_cache(self):
        """Clear embedding cache."""
        self._embedding_cache.clear()
        logger.info("Embedding cache cleared")