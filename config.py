"""Application configuration.

All environment-specific values come from environment variables
(12-factor). ``Config`` holds shared defaults; subclasses override
per environment.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


class Config:
    """Shared configuration defaults."""

    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-only-insecure-key")
    SQLALCHEMY_DATABASE_URI: str = os.environ.get(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'dev.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False
    WTF_CSRF_ENABLED: bool = True

    # ML artifact locations (shared by training and inference).
    MODEL_ARTIFACT_DIR: Path = BASE_DIR / "ml" / "models" / "artifacts"
    MODEL_PLOT_DIR: Path = BASE_DIR / "app" / "static" / "img" / "model_plots"


class DevelopmentConfig(Config):
    DEBUG: bool = True


class TestingConfig(Config):
    TESTING: bool = True
    SQLALCHEMY_DATABASE_URI: str = "sqlite://"  # in-memory
    WTF_CSRF_ENABLED: bool = False


class ProductionConfig(Config):
    DEBUG: bool = False


CONFIG_BY_NAME: dict[str, type[Config]] = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(name: str | None = None) -> type[Config]:
    """Resolve a config class from a name or the FLASK_ENV variable."""
    return CONFIG_BY_NAME[name or os.environ.get("FLASK_ENV", "development")]
