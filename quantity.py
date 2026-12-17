"""Deterministic quantity parsing and unit-to-gram conversion."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from nutrismart.errors import InvalidInputError, QuantityAmbiguousError
from nutrismart.models import NutritionRecord, Portion

_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "unit_conversions.json"

_WORD_NUMBERS: dict[str, float] = {
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "half": 0.5,
    "quarter": 0.25,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
}

_QTY_PATTERN = re.compile(
    r"^\s*(?P<num>\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?|\d+\s+\d+/\d+|a|an|one|half|quarter|two|three|four|five|six|seven|eight|nine|ten)"
    r"(?:\s*(?P<unit>[a-zA-Z][a-zA-Z\s\-\.]*))?\s*$",
    re.IGNORECASE,
)


class QuantityResult(BaseModel):
    """Parsed quantity resolved to grams with provenance metadata."""

    grams: float
    note: str | None = None
    is_approx: bool = False
    unit_matched: str | None = None


@lru_cache(maxsize=1)
def _load_conversions() -> dict:
    with _DATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_number(token: str) -> float:
    token = token.strip().lower()
    if token in _WORD_NUMBERS:
        return _WORD_NUMBERS[token]
    if " " in token and "/" in token:
        whole_str, frac_str = token.split(None, 1)
        num_str, den_str = frac_str.split("/", 1)
        den = float(den_str)
        if den == 0:
            raise InvalidInputError("Enter a positive quantity.")
        return float(whole_str) + float(num_str) / den
    if "/" in token:
        num_str, den_str = token.split("/", 1)
        den = float(den_str)
        if den == 0:
            raise InvalidInputError("Enter a positive quantity.")
        return float(num_str) / den
    return float(token)


def _match_db_portion(unit_norm: str, portions: list[Portion]) -> Portion | None:
    """Find the best matching portion from a database NutritionRecord."""
    if not portions or not unit_norm:
        return None
    unit_singular = unit_norm.rstrip("s") if len(unit_norm) > 2 else unit_norm
    candidates = [unit_norm, unit_singular]
    for portion in portions:
        desc_lower = portion.description.lower()
        tokens = set(re.findall(r"[a-z]+", desc_lower))
        for cand in candidates:
            if cand in tokens or cand == desc_lower.strip():
                return portion
    return None


def parse_quantity(
    quantity_raw: str | None,
    record: NutritionRecord | None = None,
    *,
    max_grams: float = 5000.0,
) -> QuantityResult:
    """
    Parse user quantity string into grams deterministically.

    Rules:
    - Empty/None -> default 100 g with explanatory note.
    - <= 0 or > max_grams or invalid text -> InvalidInputError.
    - Ambiguous units ("1 plate", "a bowl", "some") -> QuantityAmbiguousError.
    - Volume ("ml", "l") -> exact if DB basis is per_100ml or matching DB portion; else QuantityAmbiguousError.
    - Household units ("cup", "slice", "pieces") -> DB portions first, else data/unit_conversions.json (approx).
    """
    if quantity_raw is None or not quantity_raw.strip():
        return QuantityResult(
            grams=100.0,
            note="Showing values per 100 g (no quantity entered).",
            is_approx=False,
            unit_matched="g",
        )

    cleaned = quantity_raw.strip()
    conversions = _load_conversions()
    ambiguous_units = set(conversions["ambiguous_units"])

    # Direct check for pure ambiguous words like "some", "handful", "a bowl"
    lowered = re.sub(r"\s+", " ", cleaned.lower()).strip()
    if lowered in ambiguous_units:
        raise QuantityAmbiguousError(
            "Please give weight (g) or a standard unit (cups, pieces).",
            quantity_raw=quantity_raw,
        )

    match = _QTY_PATTERN.match(cleaned)
    if not match:
        raise InvalidInputError("Enter a positive quantity.")

    num_raw = match.group("num")
    unit_raw = (match.group("unit") or "").strip().lower().rstrip(".")
    unit_norm = re.sub(r"\s+", " ", unit_raw)

    try:
        amount = _parse_number(num_raw)
    except ValueError as exc:
        raise InvalidInputError("Enter a positive quantity.") from exc

    if amount <= 0:
        raise InvalidInputError("Enter a positive quantity.")

    # No unit specified -> treat bare positive number as grams with note
    if not unit_norm:
        if amount > max_grams:
            raise InvalidInputError(
                f"Quantity ({amount:.1f} g) exceeds the maximum limit of {max_grams:.0f} g."
            )
        return QuantityResult(
            grams=amount,
            note=f"Interpreted bare number as {amount:g} g.",
            is_approx=False,
            unit_matched="g",
        )

    # Check ambiguous units (e.g. "1 plate", "a bowl")
    if unit_norm in ambiguous_units or unit_norm.rstrip("s") in ambiguous_units:
        raise QuantityAmbiguousError(
            "Please give weight (g) or a standard unit (cups, pieces).",
            quantity_raw=quantity_raw,
        )

    # 1. Mass units
    mass_map: dict[str, float] = conversions["mass_units_to_grams"]
    if unit_norm in mass_map:
        grams = amount * mass_map[unit_norm]
        if grams > max_grams:
            raise InvalidInputError(
                f"Quantity ({grams:.1f} g) exceeds the maximum limit of {max_grams:.0f} g."
            )
        return QuantityResult(grams=grams, note=None, is_approx=False, unit_matched=unit_norm)

    # 2. Volume units (ml, l)
    volume_map: dict[str, float] = conversions["volume_units_to_ml"]
    if unit_norm in volume_map:
        ml = amount * volume_map[unit_norm]
        if record is not None and record.basis == "per_100ml":
            if ml > max_grams:
                raise InvalidInputError(
                    f"Quantity ({ml:.1f} ml) exceeds the maximum limit of {max_grams:.0f} ml."
                )
            return QuantityResult(
                grams=ml,
                note="Matched against per-100 ml database basis.",
                is_approx=False,
                unit_matched=unit_norm,
            )
        if record is not None:
            portion = _match_db_portion(unit_norm, record.portions)
            if portion is not None:
                grams = amount * portion.gram_weight
                if grams > max_grams:
                    raise InvalidInputError(
                        f"Quantity ({grams:.1f} g) exceeds the maximum limit of {max_grams:.0f} g."
                    )
                return QuantityResult(
                    grams=grams,
                    note=f"Using database portion weight: {portion.description} ({portion.gram_weight:g} g).",
                    is_approx=False,
                    unit_matched=unit_norm,
                )
        raise QuantityAmbiguousError(
            "Volume unit requires a liquid database basis or known density. Please give weight in grams (g).",
            quantity_raw=quantity_raw,
        )

    # 3. Database portions first for household units ("2 pieces", "1 cup", "1 slice")
    if record is not None:
        portion = _match_db_portion(unit_norm, record.portions)
        if portion is not None:
            grams = amount * portion.gram_weight
            if grams > max_grams:
                raise InvalidInputError(
                    f"Quantity ({grams:.1f} g) exceeds the maximum limit of {max_grams:.0f} g."
                )
            return QuantityResult(
                grams=grams,
                note=f"Using database portion: {portion.description} ({portion.gram_weight:g} g).",
                is_approx=False,
                unit_matched=unit_norm,
            )

    # 4. Generic unit conversions fallback (approx)
    approx_map: dict[str, float] = conversions["approx_household_units_to_grams"]
    if unit_norm in approx_map:
        grams = amount * approx_map[unit_norm]
        if grams > max_grams:
            raise InvalidInputError(
                f"Quantity ({grams:.1f} g) exceeds the maximum limit of {max_grams:.0f} g."
            )
        return QuantityResult(
            grams=grams,
            note=f"computed (approx unit): '{unit_norm}' converted using standard ~{approx_map[unit_norm]:g} g/unit.",
            is_approx=True,
            unit_matched=unit_norm,
        )

    # Unrecognised unit -> ask for grams or standard unit
    raise QuantityAmbiguousError(
        "Please give weight (g) or a standard unit (cups, pieces).",
        quantity_raw=quantity_raw,
    )
