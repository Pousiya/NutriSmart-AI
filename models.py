"""Single-source-of-truth Pydantic v2 schemas and nutrient constants."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

ProvenanceSource = Literal[
    "database",
    "computed",
    "ai_inferred",
    "rule_based",
    "user_input",
    "ai_generated",
    "template_fallback",
]

NUTRIENT_KEYS: list[str] = [
    "energy_kcal",
    "protein_g",
    "carbohydrate_g",
    "fat_g",
    "fiber_g",
    "sugars_g",
    "saturated_fat_g",
    "sodium_mg",
    "cholesterol_mg",
    # minerals
    "calcium_mg",
    "iron_mg",
    "magnesium_mg",
    "potassium_mg",
    "zinc_mg",
    # vitamins
    "vitamin_a_ug",
    "vitamin_c_mg",
    "vitamin_d_ug",
    "vitamin_e_mg",
    "vitamin_k_ug",
    "vitamin_b12_ug",
    "folate_ug",
]

NUTRIENT_METADATA: dict[str, tuple[str, str]] = {
    "energy_kcal": ("Energy", "kcal"),
    "protein_g": ("Protein", "g"),
    "carbohydrate_g": ("Carbohydrates", "g"),
    "fat_g": ("Total Fat", "g"),
    "fiber_g": ("Dietary Fibre", "g"),
    "sugars_g": ("Sugars", "g"),
    "saturated_fat_g": ("Saturated Fat", "g"),
    "sodium_mg": ("Sodium", "mg"),
    "cholesterol_mg": ("Cholesterol", "mg"),
    "calcium_mg": ("Calcium", "mg"),
    "iron_mg": ("Iron", "mg"),
    "magnesium_mg": ("Magnesium", "mg"),
    "potassium_mg": ("Potassium", "mg"),
    "zinc_mg": ("Zinc", "mg"),
    "vitamin_a_ug": ("Vitamin A (RAE)", "µg"),
    "vitamin_c_mg": ("Vitamin C", "mg"),
    "vitamin_d_ug": ("Vitamin D", "µg"),
    "vitamin_e_mg": ("Vitamin E", "mg"),
    "vitamin_k_ug": ("Vitamin K", "µg"),
    "vitamin_b12_ug": ("Vitamin B12", "µg"),
    "folate_ug": ("Folate (DFE)", "µg"),
}


class NutrientValue(BaseModel):
    """Single nutrient measurement with provenance tag. None means unavailable."""

    value: float | None = None
    unit: str
    source: Literal["database", "computed"] = "database"


class Portion(BaseModel):
    """Household serving measure mapped to gram weight."""

    description: str
    gram_weight: float = Field(gt=0)


class NutritionRecord(BaseModel):
    """Normalised nutrition record per 100 g (or per 100 ml for liquids)."""

    provider: Literal["fdc", "off"]
    record_id: str
    description: str
    data_type: str | None = None
    data_quality: Literal["authoritative", "branded", "community"] = "authoritative"
    basis: Literal["per_100g", "per_100ml"] = "per_100g"
    nutrients: dict[str, NutrientValue]
    ingredients_text: str | None = None
    allergen_tags: list[str] = Field(default_factory=list)
    traces_tags: list[str] = Field(default_factory=list)
    portions: list[Portion] = Field(default_factory=list)
    match_score: float | None = None
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source_url: str | None = None


class NutritionCandidate(BaseModel):
    """Candidate match returned by a NutritionProvider search."""

    provider: Literal["fdc", "off"]
    record_id: str
    description: str
    data_type: str | None = None
    match_score: float = 0.0
    brand_owner: str | None = None
    record: NutritionRecord | None = None


class PrimaryFood(BaseModel):
    """Structured primary food details inferred by the LLM."""

    name: str
    local_name: str | None = None
    cuisine: str | None = None
    search_query: str
    alternate_queries: list[str] = Field(default_factory=list)
    category: str = "other"
    is_packaged: bool = False
    contains_alcohol: bool = False
    contains_caffeine: bool = False


class FoodIdentificationLLM(BaseModel):
    """Strict schema returned by the LLM for food identification (no numbers)."""

    is_food: bool
    primary_food: PrimaryFood | None = None
    other_foods_detected: list[str] = Field(default_factory=list)
    likely_ingredients: list[str] = Field(default_factory=list)
    uncertain_ingredients: list[str] = Field(default_factory=list)
    preparation_notes: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    text_image_mismatch: bool = False
    clarifying_question: str | None = None


class FoodIdentification(FoodIdentificationLLM):
    """Internal food identification with provenance tag."""

    source: Literal["ai_inferred"] = "ai_inferred"


class AllergenFinding(BaseModel):
    """Rule-based assessment for one allergen group."""

    allergen: str
    status: Literal["detected", "possible", "may_contain", "not_detected"]
    evidence: list[str] = Field(default_factory=list)
    evidence_source: Literal["database", "ai_inferred", "rule_based"] = "rule_based"
    matches_user_allergy: bool = False
    note: str | None = None


class AllergenAssessment(BaseModel):
    """Complete deterministic allergen assessment."""

    findings: list[AllergenFinding] = Field(default_factory=list)
    user_allergy_alerts: list[str] = Field(default_factory=list)
    image_only_limitation: bool = False
    disclaimer: str
    emergency_guidance: str
    source: Literal["rule_based"] = "rule_based"


class CautionItem(BaseModel):
    """Rule-based cautionary group guidance."""

    group: str
    reason: str
    rule_id: str | None = None
    source: Literal["rule_based"] = "rule_based"


class ExplanationLLM(BaseModel):
    """Strict schema returned by the LLM for grounded explanations."""

    summary: str
    nutrition_highlights: list[str] = Field(default_factory=list)
    general_health_info: list[str] = Field(default_factory=list)
    who_should_be_cautious_notes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    referenced_fields: list[str] = Field(default_factory=list)


class ExplanationJSON(ExplanationLLM):
    """Explanation with provenance tag (ai_generated or template_fallback)."""

    source: Literal["ai_generated", "template_fallback"] = "ai_generated"


class AnalysisRequest(BaseModel):
    """Validated user request passed to AnalysisService."""

    food_name: str | None = None
    image_bytes: bytes | None = None
    quantity_raw: str | None = None
    user_allergies: list[str] = Field(default_factory=list)
    confirmed_food_name: str | None = None
    confirmed_record_id: str | None = None
    confirmed_provider: Literal["fdc", "off"] | None = None


class ReportInputSummary(BaseModel):
    """User inputs reflected in the final report."""

    food_name: str | None = None
    image_provided: bool = False
    quantity_raw: str | None = None
    quantity_grams: float
    quantity_note: str | None = None
    quantity_is_approx: bool = False
    user_allergies: list[str] = Field(default_factory=list)
    source: Literal["user_input"] = "user_input"


class NutritionMatchInfo(BaseModel):
    """Database match metadata."""

    provider: Literal["fdc", "off"] | None = None
    record_id: str | None = None
    database_description: str | None = None
    data_type: str | None = None
    data_quality: str | None = None
    is_closest_match: bool = False
    source_url: str | None = None
    source: Literal["database"] = "database"


class AnalysisReport(BaseModel):
    """Complete NutriSmart AI analysis report with full provenance."""

    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["complete", "needs_confirmation", "needs_quantity_clarification"] = "complete"
    confirmation_candidates: list[str] = Field(default_factory=list)
    nutrition_candidates: list[NutritionCandidate] = Field(default_factory=list)
    clarification_message: str | None = None
    input: ReportInputSummary
    identification: FoodIdentification | None = None
    nutrition_match: NutritionMatchInfo | None = None
    nutrition_found: bool = False
    nutrition_per_100g: dict[str, NutrientValue] = Field(default_factory=dict)
    nutrition_for_quantity: dict[str, NutrientValue] = Field(default_factory=dict)
    missing_nutrients: list[str] = Field(default_factory=list)
    allergens: AllergenAssessment | None = None
    cautions: list[CautionItem] = Field(default_factory=list)
    ai_explanation: ExplanationJSON | None = None
    disclaimers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
