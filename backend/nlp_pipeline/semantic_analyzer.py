"""
Semantic analyzer using Sentence Transformers.
Detects metaphors through embedding deviation analysis:
when the meaning of a phrase deviates significantly from its literal interpretation.
"""

import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


class SemanticAnalyzer:
    """
    Uses sentence embeddings to detect figurative language
    by measuring semantic deviation from literal meaning.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model = None
        self._model_name = model_name
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> bool:
        """Load sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            self._loaded = True
            logger.info(f"Sentence Transformer '{self._model_name}' loaded")
            return True
        except Exception as e:
            logger.warning(f"Could not load Sentence Transformer: {e}. Semantic analysis disabled.")
            self._loaded = False
            return False

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts."""
        if not self._loaded:
            return 0.0

        embeddings = self._model.encode([text1, text2])
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(similarity)

    def detect_metaphor_by_deviation(self, sentence: str, subject: str, predicate: str) -> dict:
        """
        Detect if a statement is metaphorical by comparing:
        1. The sentence embedding
        2. A literal interpretation of subject + predicate

        High deviation suggests figurative language.
        """
        if not self._loaded:
            return {"is_metaphor": False, "deviation": 0.0, "confidence": 0.0}

        # Create literal interpretation
        literal = f"The {subject} literally {predicate}"

        similarity = self.compute_similarity(sentence, literal)
        deviation = 1.0 - similarity

        # Threshold: deviation > 0.4 suggests metaphorical usage
        is_metaphor = deviation > 0.4
        confidence = min(deviation / 0.6, 1.0) if is_metaphor else deviation / 0.4 * 0.5

        return {
            "is_metaphor": is_metaphor,
            "deviation": round(deviation, 4),
            "confidence": round(confidence, 4),
            "similarity": round(similarity, 4),
        }

    def find_semantic_clusters(self, sentences: list[str]) -> list[list[int]]:
        """
        Cluster sentences by semantic similarity.
        Useful for grouping thematically similar figurative expressions.
        """
        if not self._loaded or len(sentences) < 2:
            return [[i] for i in range(len(sentences))]

        embeddings = self._model.encode(sentences)

        # Simple agglomerative clustering using cosine similarity
        n = len(sentences)
        similarity_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                similarity_matrix[i][j] = np.dot(embeddings[i], embeddings[j]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                )

        # Group sentences with similarity > 0.7
        clusters = []
        assigned = set()
        for i in range(n):
            if i in assigned:
                continue
            cluster = [i]
            assigned.add(i)
            for j in range(i + 1, n):
                if j not in assigned and similarity_matrix[i][j] > 0.7:
                    cluster.append(j)
                    assigned.add(j)
            clusters.append(cluster)

        return clusters

    def get_embedding(self, text: str) -> Optional[list[float]]:
        """Get embedding vector for text."""
        if not self._loaded:
            return None
        return self._model.encode(text).tolist()
