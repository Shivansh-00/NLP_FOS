"""
Pydantic schemas for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class DetectionMode(str, Enum):
    RULE_BASED = "rule_based"
    ML_BASED = "ml_based"
    HYBRID = "hybrid"


class FigureOfSpeechType(str, Enum):
    SIMILE = "Simile"
    METAPHOR = "Metaphor"
    PERSONIFICATION = "Personification"
    ALLITERATION = "Alliteration"
    ANAPHORA = "Anaphora"
    HYPERBOLE = "Hyperbole"
    OXYMORON = "Oxymoron"
    IRONY = "Irony"
    ONOMATOPOEIA = "Onomatopoeia"
    ASSONANCE = "Assonance"


# ─── Detection ────────────────────────────────────────────

class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to analyze for figures of speech")
    mode: DetectionMode = Field(default=DetectionMode.HYBRID, description="Detection mode")

    model_config = {"json_schema_extra": {"examples": [{"text": "She is as brave as a lion", "mode": "hybrid"}]}}


class DetectedDevice(BaseModel):
    type: str = Field(..., description="Type of figure of speech")
    text: str = Field(..., description="The matched text span")
    span: list[int] = Field(default_factory=list, description="Character offsets [start, end]")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    explanation: str = Field(default="", description="Why this figure was detected")
    source: str = Field(default="rule_based", description="Detection source: rule_based, ml, semantic")


class DetectResponse(BaseModel):
    text: str
    devices: list[DetectedDevice]
    mode_used: str
    processing_time_ms: float


# ─── Generation ───────────────────────────────────────────

class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Prose text to transform into poetry")
    style: str = Field(default="free_verse", description="Poetry style: free_verse, haiku, sonnet, lyrical")
    preserve_meaning: bool = Field(default=True, description="Whether to preserve original meaning")

    model_config = {"json_schema_extra": {"examples": [{"text": "The sun was setting and the sky turned beautiful colors", "style": "free_verse"}]}}


class GenerateResponse(BaseModel):
    original_text: str
    poem: str
    devices_used: list[str]
    style: str
    processing_time_ms: float


# ─── Feedback ─────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    input_text: str
    output_type: str = Field(..., description="'detection' or 'generation'")
    rating: int = Field(..., ge=1, le=5, description="User rating 1-5")
    correct_labels: Optional[list[str]] = None
    comment: Optional[str] = None


class FeedbackResponse(BaseModel):
    status: str = "received"
    message: str = "Thank you for your feedback"


# ─── Health ───────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    ml_model_loaded: bool
    mongodb_connected: bool
    redis_connected: bool
