"""Redacting logger configuration to prevent API keys or secrets from leaking."""

from __future__ import annotations

import logging
import re

_REDACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Google API keys (AIza...)
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    # Query parameters like ?api_key=..., &key=...
    (
        re.compile(r"([?&](?:api_key|apikey|key|token|secret|password)=)[^&\s'\"]+", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    # Header / key-value strings like X-Api-Key: ..., Authorization: Bearer ...
    (
        re.compile(
            r"((?:x-api-key|authorization|api_key|gemini_api_key|fdc_api_key|demo_password)\s*[:=]\s*(?:Bearer\s+)?)[^\s,'\";\)]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    # Bearer tokens standalone
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.=]+", re.IGNORECASE), r"\1[REDACTED]"),
]


def redact_secrets(text: str) -> str:
    """Replace any API keys, tokens, or auth headers in a string with [REDACTED]."""
    result = text
    for pattern, replacement in _REDACT_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from log messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            record.msg = redact_secrets(rendered)
            record.args = None
        except Exception:
            if isinstance(record.msg, str):
                record.msg = redact_secrets(record.msg)
        return True


def get_logger(name: str = "nutrismart", level: int = logging.INFO) -> logging.Logger:
    """Return a logger configured with the redacting filter."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(RedactingFilter())
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        handler.addFilter(RedactingFilter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
