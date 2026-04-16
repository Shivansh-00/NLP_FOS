"""
ML model manager — handles loading and lifecycle of ML models.
"""

import logging
from nlp_pipeline.ml_detector import MLDetector
from nlp_pipeline.semantic_analyzer import SemanticAnalyzer
from config import get_settings

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages lifecycle of all ML models."""

    def __init__(self):
        self.ml_detector = MLDetector()
        self.semantic_analyzer = SemanticAnalyzer()
        self._ml_loaded = False
        self._semantic_loaded = False

    async def load_all(self):
        """Load all available models during startup."""
        settings = get_settings()

        # Load ML classifier if enabled and available
        if settings.ml_enabled:
            self._ml_loaded = self.ml_detector.load()
            if self._ml_loaded:
                logger.info("ML classifier loaded successfully")
            else:
                logger.info("ML classifier not available — using rule-based detection only")

        # Try loading semantic analyzer
        try:
            self._semantic_loaded = self.semantic_analyzer.load()
        except Exception as e:
            logger.info(f"Semantic analyzer not available: {e}")

    @property
    def ml_available(self) -> bool:
        return self._ml_loaded

    @property
    def semantic_available(self) -> bool:
        return self._semantic_loaded
