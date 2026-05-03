"""
FastAPI application entry point.
Handles startup/shutdown lifecycle, model loading, and middleware.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from api.routes import router
from nlp_pipeline.preprocessor import TextPreprocessor
from nlp_pipeline.rule_engine import RuleBasedDetector
from models.database import Database
from models.ml_models import ModelManager
from services.detection_service import DetectionService
from services.generation_service import GenerationService
from utils.cache import CacheManager
from fastapi.openapi.docs import get_swagger_ui_html
import threading

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — handles startup and shutdown."""
    settings = get_settings()
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")

    # ─── Startup ──────────────────────────────────────────

    # 1. Load NLP preprocessor (SpaCy)
    preprocessor = TextPreprocessor(model_name=settings.spacy_model)
    preprocessor.load()
    app.state.preprocessor = preprocessor
    logger.info("✓ SpaCy preprocessor loaded")

    # 2. Initialize rule-based detector
    rule_detector = RuleBasedDetector()
    app.state.rule_detector = rule_detector
    logger.info("✓ Rule-based detector initialized")

    # 3. Load ML models
    model_manager = ModelManager()
    await model_manager.load_all()
    app.state.model_manager = model_manager
    logger.info(f"✓ Model manager ready (ML: {model_manager.ml_available}, Semantic: {model_manager.semantic_available})")

    # 4. Connect database
    db = Database()
    await db.connect()
    app.state.db = db
    logger.info(f"✓ Database ready (MongoDB: {db.is_connected})")

    # 5. Connect cache
    cache = CacheManager()
    await cache.connect()
    app.state.cache = cache
    logger.info(f"✓ Cache ready (Redis: {cache.is_connected})")

    # 6. Build services
    detection_service = DetectionService(
        preprocessor=preprocessor,
        rule_detector=rule_detector,
        ml_detector=model_manager.ml_detector if model_manager.ml_available else None,
        semantic_analyzer=model_manager.semantic_analyzer if model_manager.semantic_available else None,
    )
    app.state.detection_service = detection_service

    generation_service = GenerationService(preprocessor=preprocessor)
    app.state.generation_service = generation_service

    logger.info("✓ All services initialized")
    logger.info(f"🚀 {settings.app_name} is ready!")

    yield

    # ─── Shutdown ─────────────────────────────────────────
    logger.info("Shutting down...")
    await db.disconnect()
    await cache.disconnect()
    logger.info("Goodbye!")


# Create FastAPI app
app = FastAPI(
    title="Figure of Speech Detector & Poetic Generator",
    description=(
        "A production-grade NLP system that detects figures of speech "
        "(Simile, Metaphor, Personification, Alliteration, etc.) and "
        "transforms prose into poetry."
    ),
    version=get_settings().app_version,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)

# API Docs App (running on a separate port)
docs_app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

@docs_app.get("/docs", include_in_schema=False)
async def get_docs():
    settings_local = get_settings()
    host = "127.0.0.1" if settings_local.host == "0.0.0.0" else settings_local.host
    return get_swagger_ui_html(
        openapi_url=f"http://{host}:{settings_local.port}/openapi.json",
        title="Figure of Speech Detector - Docs"
    )

@docs_app.get("/", include_in_schema=False)
async def docs_root():
    return {"message": "Visit /docs for the API documentation"}

# CORS middleware
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API router
app.include_router(router)


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    return {
        "name": "Figure of Speech Detector & Poetic Generator",
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn
    import time
    import subprocess
    import sys
    
    settings_main = get_settings()

    # Start docs app in a background subprocess to avoid thread signal errors
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:docs_app", "--host", settings_main.host, "--port", str(settings_main.port + 1), "--log-level", "warning"]
    )
    
    # Needs a tiny delay so logs interleave cleanly
    time.sleep(0.5)
    
    # Run main app in main thread
    uvicorn.run("main:app", host=settings_main.host, port=settings_main.port, reload=settings_main.debug)
