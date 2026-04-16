"""
API route definitions.
All endpoints are async with proper error handling.
"""

import logging
from fastapi import APIRouter, HTTPException, Request
from api.schemas import (
    DetectRequest, DetectResponse,
    GenerateRequest, GenerateResponse,
    FeedbackRequest, FeedbackResponse,
    HealthResponse,
)
from config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["api"])


@router.post("/detect", response_model=DetectResponse, summary="Detect figures of speech")
async def detect_figures(request: Request, body: DetectRequest):
    """
    Analyze text for figures of speech.

    Supports three detection modes:
    - **rule_based**: Pattern matching and linguistic analysis
    - **ml_based**: DistilBERT multi-label classifier
    - **hybrid**: Combines both for best results
    """
    try:
        # Check cache first
        cache = request.app.state.cache
        if cache:
            cached = await cache.get_detection(body.text, body.mode.value)
            if cached:
                logger.info("Returning cached detection result")
                return DetectResponse(**cached)

        # Run detection
        detection_service = request.app.state.detection_service
        result = await detection_service.detect(body.text, body.mode)

        # Save to database
        db = request.app.state.db
        if db:
            await db.save_analysis(
                text=body.text,
                devices=[d.model_dump() for d in result.devices],
                mode=result.mode_used,
                processing_time=result.processing_time_ms,
            )

        # Cache result
        if cache:
            await cache.set_detection(body.text, body.mode.value, result.model_dump())

        return result

    except Exception as e:
        logger.error(f"Detection error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


@router.post("/generate", response_model=GenerateResponse, summary="Generate poetry from prose")
async def generate_poem(request: Request, body: GenerateRequest):
    """
    Transform prose text into poetry.

    Supports multiple styles:
    - **free_verse**: Natural rhythm, varied lines
    - **haiku**: 5-7-5 syllable structure
    - **sonnet**: 14-line structure with volta
    - **lyrical**: Song-like with stanzas
    """
    try:
        # Check cache
        cache = request.app.state.cache
        if cache:
            cached = await cache.get_poem(body.text, body.style)
            if cached:
                logger.info("Returning cached poem")
                return GenerateResponse(**cached)

        # Generate
        generation_service = request.app.state.generation_service
        result = await generation_service.generate(
            text=body.text,
            style=body.style,
            preserve_meaning=body.preserve_meaning,
        )

        # Save to database
        db = request.app.state.db
        if db:
            await db.save_poem(
                original_text=body.text,
                poem=result.poem,
                devices_used=result.devices_used,
                style=result.style,
            )

        # Cache
        if cache:
            await cache.set_poem(body.text, body.style, result.model_dump())

        return result

    except Exception as e:
        logger.error(f"Generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@router.post("/feedback", response_model=FeedbackResponse, summary="Submit user feedback")
async def submit_feedback(request: Request, body: FeedbackRequest):
    """Submit feedback to improve the system."""
    try:
        db = request.app.state.db
        if db:
            await db.save_feedback(body.model_dump())

        return FeedbackResponse(
            status="received",
            message="Thank you for your feedback! It helps improve our models."
        )

    except Exception as e:
        logger.error(f"Feedback error: {e}")
        raise HTTPException(status_code=500, detail=f"Feedback submission failed: {str(e)}")


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check(request: Request):
    """Check system health and component status."""
    settings = get_settings()

    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        ml_model_loaded=getattr(request.app.state, 'model_manager', None) is not None and request.app.state.model_manager.ml_available,
        mongodb_connected=getattr(request.app.state, 'db', None) is not None and request.app.state.db.is_connected,
        redis_connected=getattr(request.app.state, 'cache', None) is not None and request.app.state.cache.is_connected,
    )
