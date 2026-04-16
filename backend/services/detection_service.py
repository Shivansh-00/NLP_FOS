"""
Detection service — orchestrates the full detection pipeline.
Combines rule-based, ML-based, and semantic analysis with deduplication and merging.
"""

import time
import logging
from typing import Optional
from nlp_pipeline.preprocessor import TextPreprocessor, ProcessedText
from nlp_pipeline.rule_engine import RuleBasedDetector, DetectedFigure
from nlp_pipeline.ml_detector import MLDetector, MLPrediction
from nlp_pipeline.semantic_analyzer import SemanticAnalyzer
from api.schemas import DetectResponse, DetectedDevice, DetectionMode

logger = logging.getLogger(__name__)


class DetectionService:
    """
    Orchestrates the complete figure of speech detection pipeline.

    Pipeline: Input → Preprocessing → ML Model → Rule Engine → Semantic → Merge → Dedup → Output
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        rule_detector: RuleBasedDetector,
        ml_detector: Optional[MLDetector] = None,
        semantic_analyzer: Optional[SemanticAnalyzer] = None,
    ):
        self.preprocessor = preprocessor
        self.rule_detector = rule_detector
        self.ml_detector = ml_detector
        self.semantic_analyzer = semantic_analyzer

    async def detect(self, text: str, mode: DetectionMode = DetectionMode.HYBRID) -> DetectResponse:
        """
        Run the full detection pipeline.

        Args:
            text: Input text to analyze
            mode: Detection mode (rule_based, ml_based, hybrid)

        Returns:
            DetectResponse with all detected figures of speech
        """
        start_time = time.time()
        all_detections: list[DetectedFigure] = []

        # Step 1: Preprocess
        processed = self.preprocessor.process(text)

        # Step 2: Run detectors based on mode
        if mode in (DetectionMode.RULE_BASED, DetectionMode.HYBRID):
            rule_results = self.rule_detector.detect_all(processed)
            all_detections.extend(rule_results)
            logger.info(f"Rule engine found {len(rule_results)} figures")

        if mode in (DetectionMode.ML_BASED, DetectionMode.HYBRID):
            ml_results = await self._run_ml_detection(processed)
            all_detections.extend(ml_results)
            logger.info(f"ML engine found {len(ml_results)} figures")

        if mode == DetectionMode.HYBRID and self.semantic_analyzer and self.semantic_analyzer.is_loaded:
            semantic_results = self._run_semantic_detection(processed)
            all_detections.extend(semantic_results)
            logger.info(f"Semantic engine found {len(semantic_results)} figures")

        # Step 3: Merge and deduplicate
        merged = self._merge_detections(all_detections)

        # Step 4: Build response
        devices = [
            DetectedDevice(
                type=d.type,
                text=d.text,
                span=d.span,
                confidence=round(d.confidence, 3),
                explanation=d.explanation,
                source=d.source,
            )
            for d in merged
        ]

        processing_time = (time.time() - start_time) * 1000

        return DetectResponse(
            text=text,
            devices=devices,
            mode_used=mode.value,
            processing_time_ms=round(processing_time, 2),
        )

    async def _run_ml_detection(self, processed: ProcessedText) -> list[DetectedFigure]:
        """Run ML-based detection on each sentence."""
        if not self.ml_detector or not self.ml_detector.is_loaded:
            return []

        results = []
        sentences_text = [s.text for s in processed.sentences]

        predictions = self.ml_detector.predict_batch(sentences_text)

        for sent, pred in zip(processed.sentences, predictions):
            for label in pred.labels:
                confidence = pred.confidences.get(label, 0.0)
                results.append(DetectedFigure(
                    type=label,
                    text=sent.text,
                    span=[sent.start_char, sent.end_char],
                    confidence=confidence,
                    explanation=f"ML model detected {label} with {confidence:.1%} confidence",
                    source="ml",
                ))

        return results

    def _run_semantic_detection(self, processed: ProcessedText) -> list[DetectedFigure]:
        """Run semantic deviation analysis for metaphor detection."""
        if not self.semantic_analyzer or not self.semantic_analyzer.is_loaded:
            return []

        results = []
        for sent in processed.sentences:
            # Find subject-predicate pairs
            subjects = [t for t in sent.tokens if t.dep in {"nsubj", "nsubjpass"}]
            for subj_token in subjects:
                result = self.semantic_analyzer.detect_metaphor_by_deviation(
                    sent.text, subj_token.text, subj_token.head_text
                )
                if result["is_metaphor"]:
                    results.append(DetectedFigure(
                        type="Metaphor",
                        text=sent.text,
                        span=[sent.start_char, sent.end_char],
                        confidence=result["confidence"],
                        explanation=f"Semantic deviation {result['deviation']:.2f} between literal and figurative meaning of '{subj_token.text} {subj_token.head_text}'",
                        source="semantic",
                    ))

        return results

    def _merge_detections(self, detections: list[DetectedFigure]) -> list[DetectedFigure]:
        """
        Merge detections from multiple sources.
        When the same figure type is detected in the same span by multiple sources,
        keep the one with highest confidence, but boost confidence for cross-source agreement.
        """
        if not detections:
            return []

        # Group by (type, approximate span)
        groups: dict[tuple, list[DetectedFigure]] = {}
        for d in detections:
            # Group by type and overlapping spans
            key = None
            for existing_key, existing_group in groups.items():
                if existing_key[0] == d.type and self._spans_overlap(
                    existing_group[0].span, d.span
                ):
                    key = existing_key
                    break

            if key is None:
                key = (d.type, tuple(d.span))
                groups[key] = []

            groups[key].append(d)

        # Merge each group
        merged = []
        for key, group in groups.items():
            if len(group) == 1:
                merged.append(group[0])
            else:
                # Multiple sources agree — boost confidence
                best = max(group, key=lambda x: x.confidence)
                sources = set(d.source for d in group)
                confidence_boost = min(0.15 * (len(sources) - 1), 0.3)
                best.confidence = min(best.confidence + confidence_boost, 1.0)
                best.explanation += f" (confirmed by {', '.join(sources)})"
                best.source = "+".join(sorted(sources))
                merged.append(best)

        return sorted(merged, key=lambda x: x.confidence, reverse=True)

    def _spans_overlap(self, span1: list[int], span2: list[int]) -> bool:
        """Check if two character spans overlap."""
        if not span1 or not span2 or len(span1) < 2 or len(span2) < 2:
            return True  # Default to overlap if spans are missing
        return span1[0] < span2[1] and span2[0] < span1[1]
