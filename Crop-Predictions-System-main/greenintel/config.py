"""Environment-driven configuration with fail-fast validation."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class Config:
    ENV = os.environ.get("APP_ENV", "development").strip().lower()
    DEBUG = _bool("FLASK_DEBUG", False)
    TESTING = False

    SECRET_KEY = os.environ.get("SECRET_KEY")

    # Artifacts
    MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "artifacts" / "crop_model.joblib"))
    LEGACY_MODEL_PATH = Path(os.environ.get("LEGACY_MODEL_PATH", BASE_DIR / "model.pkl"))
    METRICS_PATH = Path(os.environ.get("METRICS_PATH", BASE_DIR / "artifacts" / "metrics.json"))

    # Uploads
    MAX_CONTENT_LENGTH = _int("MAX_UPLOAD_BYTES", 4 * 1024 * 1024)  # 4 MB
    UPLOAD_MAX_ROWS = _int("UPLOAD_MAX_ROWS", 5_000)
    ALLOWED_EXTENSIONS = {".csv"}

    # Inference policy
    MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", "0.40"))
    TOP_K = _int("TOP_K", 3)

    # Prediction store. instance/ is the conventional Flask location for
    # per-deployment data and is gitignored.
    DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", BASE_DIR / "instance" / "greenintel.sqlite3"))
    STORE_PREDICTIONS = _bool("STORE_PREDICTIONS", True)

    # The research manuscript sits outside the application tree so the paper
    # and the app stay separately versioned; the app reads it, never copies it.
    PAPER_DIR = Path(os.environ.get("PAPER_DIR", BASE_DIR.parent / "research-paper"))

    # Guards /admin. Without it the dashboard is open to anyone who can reach
    # the host, so production refuses to start unless it is set.
    ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN")

    # Rate limiting. memory:// is per-process: with >1 gunicorn worker the real
    # limit is N x the configured value. Point this at Redis in production.
    RATELIMIT_STORAGE_URI = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
    RATELIMIT_DEFAULT = os.environ.get("RATELIMIT_DEFAULT", "200 per day;50 per hour")

    # Logging
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
    LOG_JSON = _bool("LOG_JSON", False)

    # Security headers / cookies
    SESSION_COOKIE_SECURE = _bool("SESSION_COOKIE_SECURE", ENV == "production")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    WTF_CSRF_TIME_LIMIT = _int("CSRF_TIME_LIMIT", 3600)


class TestConfig(Config):
    ENV = "testing"
    TESTING = True
    SECRET_KEY = "test-secret-not-for-production"
    WTF_CSRF_ENABLED = False
    RATELIMIT_ENABLED = False
    SESSION_COOKIE_SECURE = False
    # A per-run file, so tests never read or clobber real alpha data.
    DATABASE_PATH = BASE_DIR / "instance" / "test-greenintel.sqlite3"
    ADMIN_TOKEN = "test-admin-token"


class ConfigError(RuntimeError):
    pass


def validate(config: type[Config]) -> None:
    """
    Refuse to start a production process that is silently misconfigured.

    A random per-process SECRET_KEY looks harmless in development and breaks in
    production: every gunicorn worker generates a different one, so CSRF tokens
    and sessions issued by worker A are rejected by worker B at random.
    """
    if config.ENV == "production":
        if not config.SECRET_KEY:
            raise ConfigError(
                "SECRET_KEY must be set when APP_ENV=production. "
                "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\""
            )
        if config.DEBUG:
            raise ConfigError(
                "FLASK_DEBUG must be false in production: the Werkzeug debugger "
                "exposes an interactive console that is remote code execution."
            )
        if not config.ADMIN_TOKEN:
            raise ConfigError(
                "ADMIN_TOKEN must be set when APP_ENV=production, otherwise /admin "
                "exposes every stored prediction to anyone who can reach the host. "
                "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\""
            )
        if config.RATELIMIT_STORAGE_URI.startswith("memory://"):
            # A warning, not a hard failure: single-worker deploys are still correct.
            import warnings

            warnings.warn(
                "RATELIMIT_STORAGE_URI=memory:// is per-process; rate limits will not "
                "be enforced correctly across multiple gunicorn workers.",
                RuntimeWarning,
                stacklevel=2,
            )
    elif not config.SECRET_KEY:
        config.SECRET_KEY = "dev-only-insecure-key"
