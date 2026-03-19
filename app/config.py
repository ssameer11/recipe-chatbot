"""
config.py — Central configuration.
All settings read from environment variables.
Never hardcode keys in source code.

Usage:
    from app.config import settings
    print(settings.LLM_MODEL)
"""

import os
import torch
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── API Keys ──────────────────────────────────────────────────────────────
    GROQ_API_KEY    : str
    PINECONE_API_KEY: str
    SERPER_API_KEY : str = ""

    # ── Pinecone ──────────────────────────────────────────────────────────────
    PINECONE_INDEX  : str = "recipes"

    # ── Redis ─────────────────────────────────────────────────────────────────
    REDIS_URL         : str = "redis://localhost:6379"
    REDIS_SESSION_TTL : int = 86400    # 24 hours
    REDIS_FAV_TTL     : int = 2592000  # 30 days

    # ── Model ─────────────────────────────────────────────────────────────────
    LLM_MODEL       : str = "llama-3.3-70b-versatile"
    EMBEDDING_MODEL : str = "all-MiniLM-L6-v2"  # 384 dims

    # ── Retrieval ─────────────────────────────────────────────────────────────
    TOP_K          : int = 3
    FETCH_K        : int = 30
    MAX_HISTORY    : int = 10
    MAX_FAVOURITES : int = 50

    # ── Data ──────────────────────────────────────────────────────────────────
    CSV_PATH    : str = "data/Cleaned_Indian_Food_Dataset.csv"
    MAX_RECIPES : int = 100

    # ── Computed ──────────────────────────────────────────────────────────────
    @property
    def DEVICE(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    class Config:
        # Reads from .env file if present
        env_file = ".env"
        extra    = "ignore"


# Single instance used across the entire application
settings = Settings()
