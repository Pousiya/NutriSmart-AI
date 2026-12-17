"""Rule-based cautionary group engine grounded on database nutrients and allergen findings."""

from __future__ import annotations

from nutrismart.config import CautionThresholds
from nutrismart.models import (
    AllergenAssessment,
    CautionItem,
    FoodIdentification,
    NutrientValue,
)


def evaluate_cautions(
    *,
    nutrition_per_100g: dict[str, NutrientValue],
    nutrition_for_quantity: dict[str, NutrientValue],
    allergens: AllergenAssessment | None = None,
    identification: FoodIdentification | None = None,
    thresholds: CautionThresholds | None = None,
) -> list[CautionItem]:
    """
    Determine who should be cautious using configurable thresholds and rule-based logic.

    Avoids medical claims; uses phrasing like 'may need to be cautious' and
    'consult a healthcare professional'.
    """
    cfg = thresholds or CautionThresholds()
    source_map = (
        nutrition_for_quantity if cfg.basis == "per_serving" else nutrition_per_100g
    )

    cautions: list[CautionItem] = []

    def _val(key: str) -> float | None:
        nv = source_map.get(key)
        return nv.value if nv is not None else None

    sugars = _val("sugars_g")
    if sugars is not None and sugars > cfg.high_sugar_g:
        cautions.append(
            CautionItem(
                rule_id="high_sugar",
                group="People managing blood sugar or diabetes",
                reason=(
                    f"Sugars ({sugars:.1f} g) exceed the {cfg.high_sugar_g:g} g threshold; "
                    "individuals managing blood sugar may need to be cautious and consult a healthcare professional."
                ),
                source="rule_based",
            )
        )

    sodium = _val("sodium_mg")
    if sodium is not None and sodium > cfg.high_sodium_mg:
        cautions.append(
            CautionItem(
                rule_id="high_sodium",
                group="People managing high blood pressure or kidney conditions",
                reason=(
                    f"Sodium ({sodium:.1f} mg) exceeds the {cfg.high_sodium_mg:g} mg threshold; "
                    "individuals managing blood pressure or kidney conditions may need to be cautious and consult a healthcare professional."
                ),
                source="rule_based",
            )
        )

    sat_fat = _val("saturated_fat_g")
    if sat_fat is not None and sat_fat > cfg.high_saturated_fat_g:
        cautions.append(
            CautionItem(
                rule_id="high_saturated_fat",
                group="People managing cholesterol or heart conditions",
                reason=(
                    f"Saturated fat ({sat_fat:.1f} g) exceeds the {cfg.high_saturated_fat_g:g} g threshold; "
                    "individuals managing cholesterol or cardiovascular health may need to be cautious and consult a healthcare professional."
                ),
                source="rule_based",
            )
        )

    potassium = _val("potassium_mg")
    if potassium is not None and potassium > cfg.high_potassium_mg:
        cautions.append(
            CautionItem(
                rule_id="high_potassium",
                group="People with certain kidney conditions",
                reason=(
                    f"Potassium ({potassium:.1f} mg) exceeds the {cfg.high_potassium_mg:g} mg threshold; "
                    "individuals with kidney conditions that restrict potassium may need to be cautious and consult a healthcare professional."
                ),
                source="rule_based",
            )
        )

    if allergens is not None:
        flagged = [f for f in allergens.findings if f.status != "not_detected"]
        if flagged:
            names = ", ".join(f.allergen.replace("_", " ") for f in flagged)
            cautions.append(
                CautionItem(
                    rule_id="allergen_risk",
                    group=f"People with allergies to: {names}",
                    reason=(
                        f"Potential or detected allergen signals ({names}). "
                        "Verify physical labels or ask the food preparer before consuming."
                    ),
                    source="rule_based",
                )
            )

    if identification is not None and identification.primary_food is not None:
        pf = identification.primary_food
        if pf.contains_alcohol or pf.contains_caffeine:
            items = []
            if pf.contains_alcohol:
                items.append("alcohol")
            if pf.contains_caffeine:
                items.append("caffeine")
            cautions.append(
                CautionItem(
                    rule_id="alcohol_caffeine",
                    group="Pregnant individuals, children, and sensitive individuals",
                    reason=(
                        f"This item may contain {' and '.join(items)}; "
                        "pregnant individuals, children, and those advised to limit intake may need to be cautious and consult a healthcare professional."
                    ),
                    source="rule_based",
                )
            )

    cautions.append(
        CautionItem(
            rule_id="general_guidance",
            group="Infants, pregnant individuals, and older adults with medical conditions",
            reason=(
                "Individuals with specific medical or dietary needs should check with a "
                "clinician or registered dietitian."
            ),
            source="rule_based",
        )
    )

    return cautions
