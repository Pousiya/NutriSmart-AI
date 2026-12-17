"""Deterministic nutrition scaling from per-100g database records."""

from __future__ import annotations

from nutrismart.models import NUTRIENT_KEYS, NUTRIENT_METADATA, NutrientValue, NutritionRecord


def scale_value(value_per_100g: float | None, grams: float) -> float | None:
    """
    Scale a per-100g nutrient value to `grams` without intermediate rounding.

    Returns None when the database value is unavailable (never returns 0 as placeholder).
    """
    if value_per_100g is None:
        return None
    return value_per_100g * (grams / 100.0)


def scale_nutrition(
    record: NutritionRecord, grams: float
) -> tuple[dict[str, NutrientValue], list[str]]:
    """
    Scale all canonical nutrients in a NutritionRecord to the target gram weight.

    Returns (scaled_nutrients, missing_nutrient_keys).
    """
    scaled: dict[str, NutrientValue] = {}
    missing: list[str] = []

    for key in NUTRIENT_KEYS:
        _, default_unit = NUTRIENT_METADATA[key]
        base = record.nutrients.get(key)
        if base is None or base.value is None:
            scaled[key] = NutrientValue(value=None, unit=default_unit, source="computed")
            missing.append(key)
        else:
            scaled[key] = NutrientValue(
                value=scale_value(base.value, grams),
                unit=base.unit or default_unit,
                source="computed",
            )

    return scaled, missing


def format_nutrient_display(key: str, value: float | None, unit: str | None = None) -> str:
    """
    Format a nutrient value for UI/report display ONLY.

    Energy is rounded to 0 decimals; g, mg, and µg to 1 decimal.
    Unavailable values always display as 'Not available'.
    """
    if value is None:
        return "Not available"
    resolved_unit = unit or NUTRIENT_METADATA.get(key, ("", ""))[1]
    if key == "energy_kcal" or resolved_unit == "kcal":
        return f"{value:.0f} {resolved_unit}".strip()
    return f"{value:.1f} {resolved_unit}".strip()
