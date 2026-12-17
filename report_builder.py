"""Report assembly, verified-facts serialization, disclaimers, and template fallback."""

from __future__ import annotations

from nutrismart.domain.scaler import format_nutrient_display
from nutrismart.models import (
    AllergenAssessment,
    AnalysisReport,
    CautionItem,
    ExplanationJSON,
    FoodIdentification,
    NutrientValue,
    NutritionMatchInfo,
    ReportInputSummary,
)


def build_disclaimers(provider: str | None = None) -> list[str]:
    """Build the four mandatory disclaimers for every report."""
    if provider == "fdc":
        provider_label = "USDA FoodData Central"
    elif provider == "off":
        provider_label = "Open Food Facts (community-contributed)"
    else:
        provider_label = "FoodData Central / Open Food Facts"

    return [
        "NutriSmart AI provides general information only and is not medical advice, diagnosis or treatment.",
        f"Nutrition values come from {provider_label} and may vary by brand, recipe and preparation.",
        "AI-identified foods and ingredients are estimates and may be wrong.",
        "A photo or food name cannot confirm the absence of allergens or cross-contact. Always read the physical label and consult a healthcare professional about allergies.",
    ]


def build_verified_facts(
    *,
    input_summary: ReportInputSummary,
    identification: FoodIdentification | None,
    nutrition_match: NutritionMatchInfo | None,
    nutrition_found: bool,
    nutrition_per_100g: dict[str, NutrientValue],
    nutrition_for_quantity: dict[str, NutrientValue],
    missing_nutrients: list[str],
    allergens: AllergenAssessment | None,
    cautions: list[CautionItem],
) -> dict:
    """Construct a strict JSON-serializable VERIFIED_FACTS payload for Gemini explain."""
    food_name = (
        identification.primary_food.name
        if identification and identification.primary_food
        else (input_summary.food_name or "Unknown food")
    )
    per_100g_vals = {
        k: (round(v.value, 2) if v.value is not None else None)
        for k, v in nutrition_per_100g.items()
    }
    scaled_vals = {
        k: (round(v.value, 2) if v.value is not None else None)
        for k, v in nutrition_for_quantity.items()
    }
    allergen_summary = []
    if allergens is not None:
        allergen_summary = [
            {
                "allergen": f.allergen,
                "status": f.status,
                "matches_user_allergy": f.matches_user_allergy,
            }
            for f in allergens.findings
            if f.status != "not_detected" or f.matches_user_allergy
        ]

    return {
        "food_name": food_name,
        "likely_ingredients_ai_inferred": (
            identification.likely_ingredients if identification else []
        ),
        "uncertain_ingredients_ai_inferred": (
            identification.uncertain_ingredients if identification else []
        ),
        "quantity_grams": input_summary.quantity_grams,
        "quantity_note": input_summary.quantity_note,
        "nutrition_found": nutrition_found,
        "database_provider": nutrition_match.provider if nutrition_match else None,
        "database_description": (
            nutrition_match.database_description if nutrition_match else None
        ),
        "nutrients_per_100g": per_100g_vals,
        "nutrients_for_quantity": scaled_vals,
        "missing_nutrients": missing_nutrients,
        "allergen_findings": allergen_summary,
        "image_only_limitation": (
            allergens.image_only_limitation if allergens else True
        ),
        "cautions": [{"group": c.group, "reason": c.reason} for c in cautions],
    }


def build_template_fallback_explanation(
    *,
    food_name: str,
    quantity_grams: float,
    nutrition_found: bool,
    nutrition_for_quantity: dict[str, NutrientValue],
    allergens: AllergenAssessment | None,
    cautions: list[CautionItem],
) -> ExplanationJSON:
    """
    Deterministic fallback summary used when Gemini is unavailable or fails the numeric guard.

    Only inserts verified numbers directly from computed database values.
    """
    if not nutrition_found:
        summary = (
            f"Nutrition data for '{food_name}' was not found in the nutrition database. "
            "Allergen and cautionary notes below are derived from available ingredient clues and rules."
        )
        highlights = ["Nutrition values could not be retrieved from the database."]
        referenced: list[str] = []
    else:
        energy_nv = nutrition_for_quantity.get("energy_kcal")
        protein_nv = nutrition_for_quantity.get("protein_g")
        carbs_nv = nutrition_for_quantity.get("carbohydrate_g")
        fat_nv = nutrition_for_quantity.get("fat_g")

        energy_str = format_nutrient_display(
            "energy_kcal", energy_nv.value if energy_nv else None, "kcal"
        )
        protein_str = format_nutrient_display(
            "protein_g", protein_nv.value if protein_nv else None, "g"
        )
        summary = (
            f"Per the database, {food_name} ({quantity_grams:g} g) provides "
            f"{energy_str} energy and {protein_str} protein. See the nutrition table for full details."
        )
        highlights = [
            f"Energy: {energy_str}",
            f"Protein: {protein_str}",
            f"Carbohydrates: {format_nutrient_display('carbohydrate_g', carbs_nv.value if carbs_nv else None, 'g')}",
            f"Total Fat: {format_nutrient_display('fat_g', fat_nv.value if fat_nv else None, 'g')}",
        ]
        referenced = ["energy_kcal", "protein_g", "carbohydrate_g", "fat_g"]

    caution_notes = [f"{c.group}: {c.reason}" for c in cautions[:3]]
    limitations = [
        "This summary was generated deterministically from database and rule-engine facts."
    ]
    if allergens and allergens.image_only_limitation:
        limitations.append(
            "Allergens cannot be reliably determined from a photo or name alone."
        )

    return ExplanationJSON(
        summary=summary,
        nutrition_highlights=highlights,
        general_health_info=[
            "Consider overall portion size and dietary balance alongside other meals.",
            "Consult a registered dietitian or clinician for personalised nutrition guidance.",
        ],
        who_should_be_cautious_notes=caution_notes,
        limitations=limitations,
        referenced_fields=referenced,
        source="template_fallback",
    )


class ReportBuilder:
    """Assembles the final AnalysisReport with full provenance and disclaimers."""

    @staticmethod
    def assemble(
        *,
        input_summary: ReportInputSummary,
        identification: FoodIdentification | None,
        nutrition_match: NutritionMatchInfo | None,
        nutrition_found: bool,
        nutrition_per_100g: dict[str, NutrientValue],
        nutrition_for_quantity: dict[str, NutrientValue],
        missing_nutrients: list[str],
        allergens: AllergenAssessment,
        cautions: list[CautionItem],
        explanation: ExplanationJSON,
        warnings: list[str] | None = None,
    ) -> AnalysisReport:
        provider = nutrition_match.provider if nutrition_match else None
        disclaimers = build_disclaimers(provider)
        return AnalysisReport(
            status="complete",
            input=input_summary,
            identification=identification,
            nutrition_match=nutrition_match,
            nutrition_found=nutrition_found,
            nutrition_per_100g=nutrition_per_100g,
            nutrition_for_quantity=nutrition_for_quantity,
            missing_nutrients=missing_nutrients,
            allergens=allergens,
            cautions=cautions,
            ai_explanation=explanation,
            disclaimers=disclaimers,
            warnings=warnings or [],
        )
