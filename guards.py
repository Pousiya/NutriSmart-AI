"""Post-processing numeric and safety guards for LLM outputs."""

from __future__ import annotations

import re
from typing import Any

from nutrismart.models import ExplanationLLM

# Vitamin / chemical identifiers whose trailing digits are names, not quantities
_BENIGN_NUMBER_LABELS = re.compile(
    r"\b(?:vitamin\s*[a-z]?|vit\.?\s*[a-z]?|b|d|k|omega|e)\s*[\-]?\s*\d+\b",
    re.IGNORECASE,
)
_NUMBER_TOKEN = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_])")

_UNSAFE_PHRASES = [
    re.compile(r"\bsafe\b", re.IGNORECASE),
    re.compile(r"\ballergy[\s\-]*free\b", re.IGNORECASE),
    re.compile(r"\bfree\s+from\b", re.IGNORECASE),
    re.compile(r"\bokay\s+(?:for\s+you\s+)?to\s+eat\b", re.IGNORECASE),
]


def _collect_allowed_numbers(obj: Any, out: set[str]) -> None:
    """Recursively collect numeric values and their display-rounded forms from verified facts."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        out.add(f"{val:g}")
        out.add(f"{val:.0f}")
        out.add(f"{val:.1f}")
        out.add(f"{val:.2f}")
        out.add(str(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers(v, out)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_allowed_numbers(item, out)
    elif isinstance(obj, str):
        for m in _NUMBER_TOKEN.findall(obj):
            out.add(m)


def find_ungrounded_numbers(explanation: ExplanationLLM, verified_facts: dict) -> list[str]:
    """
    Scan explanation text fields for numeric tokens not present in verified_facts.

    Returns a list of ungrounded numeric tokens (empty list means all numbers are grounded).
    """
    allowed: set[str] = {"100"}  # per-100g reference basis is always grounded
    _collect_allowed_numbers(verified_facts, allowed)

    # Also allow canonical float values matching numeric strings in allowed
    allowed_floats: set[float] = set()
    for token in list(allowed):
        try:
            allowed_floats.add(round(float(token), 4))
        except ValueError:
            pass

    text_parts = [
        explanation.summary,
        *explanation.nutrition_highlights,
        *explanation.general_health_info,
        *explanation.who_should_be_cautious_notes,
        *explanation.limitations,
    ]
    combined = " ".join(text_parts)
    # Strip benign vitamin labels like "Vitamin B12", "Vitamin D3", "Omega-3"
    scrubbed = _BENIGN_NUMBER_LABELS.sub(" ", combined)

    ungrounded: list[str] = []
    for match in _NUMBER_TOKEN.findall(scrubbed):
        if match in allowed:
            continue
        try:
            num = float(match)
            if any(abs(num - af) < 1e-3 for af in allowed_floats):
                continue
        except ValueError:
            pass
        ungrounded.append(match)
    return ungrounded


def contains_unsafe_allergy_claim(text: str) -> bool:
    """Return True if text contains forbidden allergy-safety claims like 'safe' or 'allergy-free'."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _UNSAFE_PHRASES)


def validate_explanation_guards(
    explanation: ExplanationLLM, verified_facts: dict
) -> list[str]:
    """Return list of guardrail violation descriptions (empty if valid)."""
    violations: list[str] = []
    ungrounded = find_ungrounded_numbers(explanation, verified_facts)
    if ungrounded:
        violations.append(f"Ungrounded numeric tokens: {', '.join(ungrounded)}")

    all_text = " ".join(
        [
            explanation.summary,
            *explanation.nutrition_highlights,
            *explanation.general_health_info,
            *explanation.who_should_be_cautious_notes,
            *explanation.limitations,
        ]
    )
    if contains_unsafe_allergy_claim(all_text):
        violations.append("Forbidden allergy-safety phrasing detected.")
    return violations
