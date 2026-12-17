"""Custom exception taxonomy for NutriSmart AI."""


class NutriSmartError(Exception):
    """Base exception carrying a safe, user-facing message."""

    def __init__(self, user_message: str, detail: str | None = None) -> None:
        self.user_message = user_message
        self.detail = detail or user_message
        super().__init__(self.detail)


class InvalidInputError(NutriSmartError):
    """Raised when user inputs fail validation."""


class InvalidImageError(NutriSmartError):
    """Raised when an uploaded image is unsupported, oversized, or corrupted."""


class NotFoodError(NutriSmartError):
    """Raised when Gemini determines the input is not food."""


class QuantityAmbiguousError(NutriSmartError):
    """Raised when quantity cannot be resolved unambiguously to grams."""

    def __init__(self, user_message: str, quantity_raw: str | None = None) -> None:
        super().__init__(user_message)
        self.quantity_raw = quantity_raw


class NutritionNotFoundError(NutriSmartError):
    """Raised when no acceptable nutrition record is found in any provider."""


class ProviderUnavailableError(NutriSmartError):
    """Raised when a nutrition database provider is unreachable or failing."""


class LLMError(NutriSmartError):
    """Raised on general LLM service failures."""


class LLMSchemaError(LLMError):
    """Raised when LLM output fails Pydantic schema validation or numeric guard."""


class RateLimitError(NutriSmartError):
    """Raised when session or upstream API rate limits are exceeded."""


class ConfigError(NutriSmartError):
    """Raised when required configuration or API secrets are missing/invalid."""
