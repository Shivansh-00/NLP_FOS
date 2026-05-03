"""
Application configuration using Pydantic Settings.
Loads from environment variables and .env file.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # App
    app_name: str = "Figure of Speech Detector & Poetic Generator"
    app_version: str = "1.0.0"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000

    # CORS
    cors_origins: list[str] = [
        "http://localhost:5173", 
        "http://localhost:3000", 
        "http://127.0.0.1:5173",
        "http://localhost:8001",
        "http://127.0.0.1:8001"
    ]

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "figure_of_speech_db"
    mongodb_enabled: bool = False  # Fallback to in-memory if False

    # Redis
    redis_uri: str = "redis://localhost:6379"
    redis_enabled: bool = False  # Fallback to in-memory LRU cache

    # SpaCy
    spacy_model: str = "en_core_web_sm"

    # ML Models
    ml_model_path: str = "saved_models/classifier"
    sequence_model_path: str = "saved_models/sequence_tagger"
    ml_enabled: bool = False  # Enable ML-based detection (requires trained model)

    # LLM API (optional)
    openai_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    llm_provider: str = "none"  # "openai", "gemini", "none"
    llm_model: str = "gpt-3.5-turbo"
    llm_temperature: float = 0.8
    llm_max_tokens: int = 500

    # Feature Flags
    enable_cache: bool = True
    enable_feedback: bool = True
    cache_ttl_seconds: int = 3600

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
