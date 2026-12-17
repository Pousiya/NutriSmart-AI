"""Nutrient ID, number, and unit conversion tables for FDC and Open Food Facts."""

from __future__ import annotations

from nutrismart.models import NUTRIENT_KEYS, NUTRIENT_METADATA, NutrientValue

# Mapping from FDC nutrient numbers (strings like "208", "1008") to canonical keys
FDC_NUMBER_TO_KEY: dict[str, str] = {
    "208": "energy_kcal",
    "1008": "energy_kcal",
    "203": "protein_g",
    "1003": "protein_g",
    "204": "fat_g",
    "1004": "fat_g",
    "205": "carbohydrate_g",
    "1005": "carbohydrate_g",
    "291": "fiber_g",
    "1079": "fiber_g",
    "269": "sugars_g",
    "2000": "sugars_g",
    "606": "saturated_fat_g",
    "1258": "saturated_fat_g",
    "601": "cholesterol_mg",
    "1253": "cholesterol_mg",
    "307": "sodium_mg",
    "1093": "sodium_mg",
    "301": "calcium_mg",
    "1087": "calcium_mg",
    "303": "iron_mg",
    "1089": "iron_mg",
    "304": "magnesium_mg",
    "1090": "magnesium_mg",
    "306": "potassium_mg",
    "1092": "potassium_mg",
    "309": "zinc_mg",
    "1095": "zinc_mg",
    "320": "vitamin_a_ug",
    "1106": "vitamin_a_ug",
    "401": "vitamin_c_mg",
    "1162": "vitamin_c_mg",
    "328": "vitamin_d_ug",
    "1114": "vitamin_d_ug",
    "323": "vitamin_e_mg",
    "1109": "vitamin_e_mg",
    "430": "vitamin_k_ug",
    "1185": "vitamin_k_ug",
    "418": "vitamin_b12_ug",
    "1178": "vitamin_b12_ug",
    "435": "folate_ug",
    "1190": "folate_ug",
}

# Fallback name matching (lowercase substrings -> canonical key)
FDC_NAME_FALLBACK: list[tuple[str, str]] = [
    ("energy", "energy_kcal"),
    ("protein", "protein_g"),
    ("carbohydrate, by difference", "carbohydrate_g"),
    ("total lipid (fat)", "fat_g"),
    ("fiber, total dietary", "fiber_g"),
    ("sugars, total", "sugars_g"),
    ("total sugars", "sugars_g"),
    ("fatty acids, total saturated", "saturated_fat_g"),
    ("cholesterol", "cholesterol_mg"),
    ("sodium, na", "sodium_mg"),
    ("calcium, ca", "calcium_mg"),
    ("iron, fe", "iron_mg"),
    ("magnesium, mg", "magnesium_mg"),
    ("potassium, k", "potassium_mg"),
    ("zinc, zn", "zinc_mg"),
    ("vitamin a, rae", "vitamin_a_ug"),
    ("vitamin c, total ascorbic acid", "vitamin_c_mg"),
    ("vitamin d (d2 + d3)", "vitamin_d_ug"),
    ("vitamin e (alpha-tocopherol)", "vitamin_e_mg"),
    ("vitamin k (phylloquinone)", "vitamin_k_ug"),
    ("vitamin b-12", "vitamin_b12_ug"),
    ("folate, dfe", "folate_ug"),
]

# OFF nutrient keys -> (canonical_key, default_source_unit)
OFF_FIELD_MAP: dict[str, tuple[str, str]] = {
    "energy-kcal_100g": ("energy_kcal", "kcal"),
    "proteins_100g": ("protein_g", "g"),
    "carbohydrates_100g": ("carbohydrate_g", "g"),
    "sugars_100g": ("sugars_g", "g"),
    "fat_100g": ("fat_g", "g"),
    "saturated-fat_100g": ("saturated_fat_g", "g"),
    "fiber_100g": ("fiber_g", "g"),
    "cholesterol_100g": ("cholesterol_mg", "g"),
    "sodium_100g": ("sodium_mg", "g"),
    "calcium_100g": ("calcium_mg", "g"),
    "iron_100g": ("iron_mg", "g"),
    "magnesium_100g": ("magnesium_mg", "g"),
    "potassium_100g": ("potassium_mg", "g"),
    "zinc_100g": ("zinc_mg", "g"),
    "vitamin-a_100g": ("vitamin_a_ug", "g"),
    "vitamin-c_100g": ("vitamin_c_mg", "g"),
    "vitamin-d_100g": ("vitamin_d_ug", "g"),
    "vitamin-e_100g": ("vitamin_e_mg", "g"),
    "vitamin-k_100g": ("vitamin_k_ug", "g"),
    "vitamin-b12_100g": ("vitamin_b12_ug", "g"),
    "folates_100g": ("folate_ug", "g"),
}


def convert_unit(value: float, from_unit: str, to_unit: str) -> float | None:
    """
    Explicitly convert numeric nutrient values between known units.

    Returns None if the unit is unrecognised or incompatible (never guesses).
    """
    f_u = from_unit.strip().lower().replace("μ", "µ")
    t_u = to_unit.strip().lower().replace("μ", "µ")

    # Normalize microgram aliases
    if f_u in {"ug", "mcg", "µg"}:
        f_u = "µg"
    if t_u in {"ug", "mcg", "µg"}:
        t_u = "µg"

    if f_u == t_u:
        return float(value)

    # Energy conversions
    if f_u == "kj" and t_u == "kcal":
        return float(value) / 4.184
    if f_u == "kcal" and t_u == "kj":
        return float(value) * 4.184

    # Mass conversions (g, mg, µg)
    mass_to_g = {"kg": 1000.0, "g": 1.0, "mg": 1e-3, "µg": 1e-6}
    if f_u in mass_to_g and t_u in mass_to_g:
        grams = float(value) * mass_to_g[f_u]
        return grams / mass_to_g[t_u]

    return None


def empty_nutrients_dict() -> dict[str, NutrientValue]:
    """Initialize all canonical nutrients with value=None (never 0)."""
    return {
        key: NutrientValue(value=None, unit=NUTRIENT_METADATA[key][1], source="database")
        for key in NUTRIENT_KEYS
    }


def map_fdc_nutrients(food_nutrients: list[dict]) -> dict[str, NutrientValue]:
    """Normalise FDC search or detail `foodNutrients` list into canonical NutrientValue map."""
    result = empty_nutrients_dict()

    for item in food_nutrients:
        # Handle both /foods/search (flat) and /food/{id} (nested nutrient object)
        nutrient_obj = item.get("nutrient") if isinstance(item.get("nutrient"), dict) else {}
        number = str(
            item.get("nutrientNumber")
            or nutrient_obj.get("number")
            or item.get("nutrientId")
            or nutrient_obj.get("id")
            or ""
        ).strip()
        name = str(
            item.get("nutrientName") or nutrient_obj.get("name") or ""
        ).strip().lower()
        unit = str(
            item.get("unitName") or nutrient_obj.get("unitName") or ""
        ).strip()

        raw_val = item.get("value")
        if raw_val is None:
            raw_val = item.get("amount")
        if raw_val is None:
            continue

        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            continue

        canonical_key = FDC_NUMBER_TO_KEY.get(number)
        if canonical_key is None and item.get("nutrientId") is not None:
            canonical_key = FDC_NUMBER_TO_KEY.get(str(item.get("nutrientId")))
        if canonical_key is None and nutrient_obj.get("id") is not None:
            canonical_key = FDC_NUMBER_TO_KEY.get(str(nutrient_obj.get("id")))
        if canonical_key is None and name:
            for substr, key in FDC_NAME_FALLBACK:
                if substr in name:
                    canonical_key = key
                    break

        if canonical_key is None:
            continue

        # Skip if already populated with kcal and this one is kJ
        existing = result[canonical_key]
        if existing.value is not None and unit.lower() == "kj":
            continue

        target_unit = NUTRIENT_METADATA[canonical_key][1]
        converted = convert_unit(numeric_val, unit, target_unit)
        if converted is None:
            # Unrecognised unit: store None per spec
            continue

        result[canonical_key] = NutrientValue(
            value=converted, unit=target_unit, source="database"
        )

    return result


def map_off_nutriments(nutriments: dict) -> dict[str, NutrientValue]:
    """Normalise Open Food Facts `nutriments` dict into canonical NutrientValue map."""
    result = empty_nutrients_dict()
    if not isinstance(nutriments, dict):
        return result

    for off_key, (canonical_key, default_unit) in OFF_FIELD_MAP.items():
        raw_val = nutriments.get(off_key)
        if raw_val is None:
            continue
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            continue

        base_name = off_key.replace("_100g", "")
        source_unit = str(nutriments.get(f"{base_name}_unit") or default_unit).strip()
        target_unit = NUTRIENT_METADATA[canonical_key][1]
        converted = convert_unit(numeric_val, source_unit, target_unit)
        if converted is not None:
            result[canonical_key] = NutrientValue(
                value=converted, unit=target_unit, source="database"
            )

    # Fallback: if energy-kcal_100g absent, try energy_100g (typically kJ)
    if result["energy_kcal"].value is None and nutriments.get("energy_100g") is not None:
        try:
            e_val = float(nutriments["energy_100g"])
            e_unit = str(nutriments.get("energy_unit") or "kJ").strip()
            converted_e = convert_unit(e_val, e_unit, "kcal")
            if converted_e is not None:
                result["energy_kcal"] = NutrientValue(
                    value=converted_e, unit="kcal", source="database"
                )
        except (TypeError, ValueError):
            pass

    return result
