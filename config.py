"""Application configuration, secret loading, and startup validation."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

from nutrismart.errors import ConfigError


def _read_colab_secret(name: str) -> str | None:
    """Attempt to read a secret from Google Colab userdata if running in Colab."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(name)
        return str(val).strip() if val else None
    except Exception:
        return None


def _get_secret_env(name: str) -> str:
    """Read a secret from environment variables first, falling back to Colab userdata."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    colab_val = _read_colab_secret(name)
    if colab_val:
        os.environ[name] = colab_val
        return colab_val
    return ""


class CautionThresholds(BaseModel):
    """Configurable rule-based thresholds (per serving, informed by front-of-pack guidance)."""

    high_sugar_g: float = 22.5       # UK NHS/FSA high sugar (>22.5g per 100g or per serving)
    high_sodium_mg: float = 600.0    # ~1.5 g salt / 600 mg sodium
    high_saturated_fat_g: float = 5.0
    high_potassium_mg: float = 500.0
    basis: Literal["per_serving", "per_100g"] = "per_serving"


class Settings(BaseModel):
    """Application settings with SecretStr protection for API credentials."""

    gemini_api_key: SecretStr = SecretStr("")
    fdc_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    nutrition_provider_order: list[str] = Field(default_factory=lambda: ["fdc", "off"])
    off_user_agent: str = "NutriSmartAI/1.0 (contact@example.com)"
    demo_password: SecretStr = SecretStr("")

    http_timeout_seconds: float = 10.0
    max_retries: int = 3
    cache_ttl_seconds: int = 86400  # 24 hours
    match_score_threshold: float = 0.5
    max_quantity_grams: float = 5000.0
    max_food_name_chars: int = 200
    max_chat_chars: int = 500
    chat_history_turns: int = 6
    rate_limit_per_minute: int = 20

    caution_thresholds: CautionThresholds = Field(default_factory=CautionThresholds)

    def __repr__(self) -> str:
        return (
            f"Settings(gemini_model={self.gemini_model!r}, "
            f"nutrition_provider_order={self.nutrition_provider_order!r}, "
            f"gemini_api_key='***', fdc_api_key='***')"
        )

    def __str__(self) -> str:
        return self.__repr__()


def load_settings(*, load_dotenv_file: bool = True) -> Settings:
    """Load settings from .env (if present), environment variables, or Colab Secrets."""
    if load_dotenv_file:
        load_dotenv(override=False)

    provider_order_raw = os.environ.get("NUTRITION_PROVIDER_ORDER", "fdc,off")
    provider_order = [
        p.strip().lower() for p in provider_order_raw.split(",") if p.strip()
    ] or ["fdc", "off"]

    return Settings(
        gemini_api_key=SecretStr(_get_secret_env("GEMINI_API_KEY")),
        fdc_api_key=SecretStr(_get_secret_env("FDC_API_KEY")),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        nutrition_provider_order=provider_order,
        off_user_agent=os.environ.get(
            "OFF_USER_AGENT", "NutriSmartAI/1.0 (contact@example.com)"
        ).strip(),
        demo_password=SecretStr(_get_secret_env("DEMO_PASSWORD")),
    )


def validate_startup(settings: Settings, *, require_fdc: bool = True) -> None:
    """Fail-fast check for required API keys without ever revealing secret values."""
    missing: list[str] = []
    if not settings.gemini_api_key.get_secret_value().strip():
        missing.append("GEMINI_API_KEY")
    if require_fdc and "fdc" in settings.nutrition_provider_order:
        if not settings.fdc_api_key.get_secret_value().strip():
            missing.append("FDC_API_KEY")

    if missing:
        raise ConfigError(
            "API key not configured. See setup. Missing required secret(s): "
            + ", ".join(missing)
            + ". Set them in Colab Secrets or environment variables (.env).",
            detail=f"Missing configuration keys: {', '.join(missing)}",
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor."""
    return load_settings()
