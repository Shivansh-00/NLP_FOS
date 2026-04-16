"""
ML-based figure of speech detector using fine-tuned DistilBERT.
Multi-label classification with attention-based explainability.
Falls back to rule-based engine if model is not available.
"""

import logging
import os
from typing import Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Label mapping for the multi-label classifier
LABEL_NAMES = [
    "Simile", "Metaphor", "Personification", "Alliteration",
    "Anaphora", "Hyperbole", "Oxymoron", "Irony",
    "Onomatopoeia", "Assonance"
]
NUM_LABELS = len(LABEL_NAMES)


@dataclass
class MLPrediction:
    """ML model prediction for a sentence."""
    labels: list[str]
    confidences: dict[str, float]
    attention_weights: Optional[list] = None


class MLDetector:
    """
    Multi-label classifier for figure of speech detection.
    Uses fine-tuned DistilBERT.
    """

    def __init__(self, model_path: str = "saved_models/classifier"):
        self._model = None
        self._tokenizer = None
        self._model_path = model_path
        self._loaded = False
        self._device = "cpu"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> bool:
        """
        Load the fine-tuned model from disk.
        Returns True if successful, False otherwise.
        """
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            if not os.path.exists(self._model_path):
                logger.warning(f"ML model not found at '{self._model_path}'. ML detection disabled.")
                return False

            self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self._model_path,
                num_labels=NUM_LABELS,
                problem_type="multi_label_classification",
            )

            # Determine device
            if torch.cuda.is_available():
                self._device = "cuda"
            self._model = self._model.to(self._device)
            self._model.eval()

            self._loaded = True
            logger.info(f"ML model loaded from '{self._model_path}' on {self._device}")
            return True

        except Exception as e:
            logger.error(f"Failed to load ML model: {e}")
            self._loaded = False
            return False

    def predict(self, text: str, threshold: float = 0.5) -> MLPrediction:
        """
        Predict figures of speech in text.

        Args:
            text: Input sentence/text
            threshold: Confidence threshold for label activation

        Returns:
            MLPrediction with labels and confidence scores
        """
        if not self._loaded:
            return MLPrediction(labels=[], confidences={})

        try:
            import torch

            # Tokenize
            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                max_length=256,
                truncation=True,
                padding=True,
            ).to(self._device)

            # Inference
            with torch.no_grad():
                outputs = self._model(**inputs, output_attentions=True)
                logits = outputs.logits
                probs = torch.sigmoid(logits).squeeze().cpu().numpy()

                # Extract attention weights for explainability
                attention = outputs.attentions[-1].squeeze().cpu().numpy()  # last layer

            # Build predictions
            confidences = {}
            labels = []
            for i, label_name in enumerate(LABEL_NAMES):
                conf = float(probs[i]) if probs.ndim > 0 else float(probs)
                confidences[label_name] = conf
                if conf >= threshold:
                    labels.append(label_name)

            return MLPrediction(
                labels=labels,
                confidences=confidences,
                attention_weights=attention.tolist() if attention is not None else None,
            )

        except Exception as e:
            logger.error(f"ML prediction failed: {e}")
            return MLPrediction(labels=[], confidences={})

    def predict_batch(self, texts: list[str], threshold: float = 0.5) -> list[MLPrediction]:
        """Predict for multiple texts in a batch."""
        if not self._loaded:
            return [MLPrediction(labels=[], confidences={}) for _ in texts]

        try:
            import torch

            inputs = self._tokenizer(
                texts,
                return_tensors="pt",
                max_length=256,
                truncation=True,
                padding=True,
            ).to(self._device)

            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits
                probs = torch.sigmoid(logits).cpu().numpy()

            results = []
            for row in probs:
                confidences = {}
                labels = []
                for i, label_name in enumerate(LABEL_NAMES):
                    conf = float(row[i])
                    confidences[label_name] = conf
                    if conf >= threshold:
                        labels.append(label_name)
                results.append(MLPrediction(labels=labels, confidences=confidences))

            return results

        except Exception as e:
            logger.error(f"Batch ML prediction failed: {e}")
            return [MLPrediction(labels=[], confidences={}) for _ in texts]

    def get_attention_explanation(self, text: str) -> dict:
        """
        Get attention-based explanation for predictions.
        Returns token-level attention weights showing which words influenced the prediction.
        """
        if not self._loaded:
            return {"tokens": [], "weights": []}

        try:
            import torch

            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                max_length=256,
                truncation=True,
                padding=True,
            ).to(self._device)

            with torch.no_grad():
                outputs = self._model(**inputs, output_attentions=True)

                # Average attention across heads from last layer
                attention = outputs.attentions[-1].mean(dim=1).squeeze().cpu().numpy()

                # Get CLS token attention to all other tokens
                cls_attention = attention[0]  # attention from CLS token

            # Map back to tokens
            tokens = self._tokenizer.convert_ids_to_tokens(inputs["input_ids"].squeeze().cpu().tolist())

            return {
                "tokens": tokens,
                "weights": cls_attention.tolist(),
            }

        except Exception as e:
            logger.error(f"Attention extraction failed: {e}")
            return {"tokens": [], "weights": []}
