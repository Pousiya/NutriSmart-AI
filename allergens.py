"""Deterministic rule-based food allergen detection engine."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from nutrismart.models import (
    AllergenAssessment,
    AllergenFinding,
    FoodIdentification,
    NutritionRecord,
)

_ONTOLOGY_PATH = Path(__file__).resolve().parents[2] / "data" / "allergen_ontology.json"

MANDATORY_ALLERGY_DISCLAIMER = (
    "Allergens cannot be reliably determined from a photo or name alone. "
    "Ingredients, recipes and cross-contact can vary. Always check the physical label or ask the food preparer."
)
IMAGE_ONLY_LIMITATION_TEXT = (
    "Allergens cannot be reliably determined from a photo or name. "
    "Hidden ingredients and cross-contact are not visible."
)
EMERGENCY_GUIDANCE = (
    "If you experience symptoms of a severe allergic reaction "
    "(difficulty breathing, swelling, dizziness), seek emergency medical help immediately."
)

_SEVERITY_RANK = {
    "not_detected": 0,
    "may_contain": 1,
    "possible": 2,
    "detected": 3,
}


@lru_cache(maxsize=1)
def load_allergen_ontology() -> dict[str, dict]:
    """Load the data-driven allergen ontology from data/allergen_ontology.json."""
    with _ONTOLOGY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_supported_allergens() -> list[str]:
    """Return the canonical list of supported allergen group keys."""
    return list(load_allergen_ontology().keys())


def _normalize_text(text: str) -> str:
    """Lowercase, normalize punctuation to spaces, collapse whitespace."""
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s\-]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _strip_exclusions(text: str, exclude_phrases: list[str]) -> str:
    """Remove excluded false-positive phrases from normalized text."""
    result = text
    for phrase in sorted(exclude_phrases, key=len, reverse=True):
        norm_phrase = _normalize_text(phrase)
        if norm_phrase:
            result = re.sub(rf"\b{re.escape(norm_phrase)}\b", " ", result)
    return re.sub(r"\s+", " ", result).strip()


def _find_matching_keywords(text: str, keywords: list[str]) -> list[str]:
    """Match keywords with whole-word boundaries (supporting simple plural -s/-es)."""
    if not text or not keywords:
        return []
    matched: list[str] = []
    for kw in keywords:
        norm_kw = _normalize_text(kw)
        if not norm_kw:
            continue
        pattern = rf"\b{re.escape(norm_kw)}(?:e?s)?\b"
        if re.search(pattern, text):
            matched.append(kw)
    return matched


def _resolve_user_allergies(
    user_allergies: list[str], ontology: dict[str, dict]
) -> tuple[set[str], list[str]]:
    """
    Map user-supplied allergy strings to canonical ontology keys and custom terms.

    Returns (matched_canonical_keys, unmatched_custom_terms).
    """
    alias_to_key: dict[str, str] = {}
    for key, spec in ontology.items():
        alias_to_key[_normalize_text(key)] = key
        for alias in spec.get("user_aliases", []):
            alias_to_key[_normalize_text(alias)] = key

    canonical_matches: set[str] = set()
    custom_terms: list[str] = []

    for raw in user_allergies:
        norm = _normalize_text(raw)
        if not norm:
            continue
        if norm in alias_to_key:
            canonical_matches.add(alias_to_key[norm])
        else:
            # Check substring alias match (e.g. "peanuts allergy")
            found = False
            for alias, key in alias_to_key.items():
                if re.search(rf"\b{re.escape(alias)}\b", norm):
                    canonical_matches.add(key)
                    found = True
            if not found:
                custom_terms.append(raw.strip())

    return canonical_matches, custom_terms


def detect_allergens(
    identification: FoodIdentification | None = None,
    record: NutritionRecord | None = None,
    user_allergies: list[str] | None = None,
) -> AllergenAssessment:
    """
    Deterministically detect allergen risks from database tags/ingredients and AI-inferred ingredients.

    Never claims a food is allergy-safe. Always includes mandatory safety disclaimers.
    """
    ontology = load_allergen_ontology()
    user_allergies = user_allergies or []
    user_canonical, custom_user_terms = _resolve_user_allergies(user_allergies, ontology)

    db_ingredients_norm = _normalize_text(record.ingredients_text) if (record and record.ingredients_text) else ""
    db_allergen_tags = {t.lower().strip() for t in (record.allergen_tags if record else [])}
    db_traces_tags = {t.lower().strip() for t in (record.traces_tags if record else [])}

    inferred_items: list[str] = []
    if identification is not None:
        inferred_items.extend(identification.likely_ingredients)
        inferred_items.extend(identification.uncertain_ingredients)
        if identification.primary_food is not None:
            inferred_items.append(identification.primary_food.name)
    inferred_norm = _normalize_text(" ".join(inferred_items))

    has_db_ingredient_evidence = bool(
        record and (record.ingredients_text or record.allergen_tags)
    )
    image_only_limitation = not has_db_ingredient_evidence

    findings: list[AllergenFinding] = []
    user_allergy_alerts: list[str] = []

    for allergen_key, spec in ontology.items():
        keywords: list[str] = spec.get("keywords", [])
        ambiguous_keywords: list[str] = spec.get("ambiguous_keywords", [])
        exclude_phrases: list[str] = spec.get("exclude_phrases", [])
        off_tags = {t.lower().strip() for t in spec.get("off_tags", [])}
        note: str | None = spec.get("note")

        status: str = "not_detected"
        evidence: list[str] = []
        evidence_source: str = "rule_based"

        # 1. Database OFF allergen_tags
        matched_off_tags = sorted(db_allergen_tags & off_tags)
        if matched_off_tags:
            status = "detected"
            evidence_source = "database"
            evidence.append(f"Database allergen tag: {', '.join(matched_off_tags)}")

        # 2. Database ingredients_text (definitive keywords)
        if db_ingredients_norm:
            db_clean = _strip_exclusions(db_ingredients_norm, exclude_phrases)
            db_kw = _find_matching_keywords(db_clean, keywords)
            if db_kw:
                status = "detected"
                evidence_source = "database"
                evidence.append(
                    f"Database ingredient text matches: {', '.join(db_kw)}"
                )
            else:
                db_ambig = _find_matching_keywords(db_clean, ambiguous_keywords)
                if db_ambig and _SEVERITY_RANK["possible"] > _SEVERITY_RANK[status]:
                    status = "possible"
                    evidence_source = "database"
                    evidence.append(
                        f"Ambiguous database ingredient term(s): {', '.join(db_ambig)} (verify source)"
                    )

        # 3. AI-inferred ingredients (always 'possible', never definitive 'detected')
        if inferred_norm:
            inf_clean = _strip_exclusions(inferred_norm, exclude_phrases)
            inf_kw = _find_matching_keywords(inf_clean, keywords + ambiguous_keywords)
            if inf_kw:
                if _SEVERITY_RANK["possible"] > _SEVERITY_RANK[status]:
                    status = "possible"
                    evidence_source = "ai_inferred"
                evidence.append(
                    f"Keyword(s) in AI-inferred ingredients: {', '.join(inf_kw)}"
                )

        # 4. Database OFF traces_tags ("may contain")
        matched_traces = sorted(db_traces_tags & off_tags)
        if matched_traces:
            if _SEVERITY_RANK["may_contain"] > _SEVERITY_RANK[status]:
                status = "may_contain"
                evidence_source = "database"
            evidence.append(
                f"Database trace / cross-contact tag: {', '.join(matched_traces)}"
            )

        matches_user = allergen_key in user_canonical
        if status == "not_detected":
            evidence.append(
                f"No {allergen_key} was detected in the available information. "
                "This is not a guarantee. Ingredients, recipes and cross-contact can vary. "
                "Always check the physical label or ask the food preparer."
            )

        finding = AllergenFinding(
            allergen=allergen_key,
            status=status,  # type: ignore[arg-type]
            evidence=evidence,
            evidence_source=evidence_source,  # type: ignore[arg-type]
            matches_user_allergy=matches_user,
            note=note,
        )
        findings.append(finding)

        if matches_user:
            display = spec.get("display_name", allergen_key)
            if status in ("detected", "possible", "may_contain"):
                user_allergy_alerts.append(
                    f"WARNING — {display.upper()} ({status.replace('_', ' ').upper()}): "
                    f"{'; '.join(evidence)}. Avoid unless verified with the label or preparer."
                )
            else:
                user_allergy_alerts.append(
                    f"NOTICE — {display}: No {allergen_key} was detected in the available information. "
                    "This is not a guarantee. Ingredients, recipes and cross-contact can vary. "
                    "Always check the physical label or ask the food preparer."
                )

    # Custom user-entered allergies outside the 15 canonical groups
    for custom in custom_user_terms:
        norm_custom = _normalize_text(custom)
        matched_db = _find_matching_keywords(db_ingredients_norm, [norm_custom])
        matched_inf = _find_matching_keywords(inferred_norm, [norm_custom])
        if matched_db:
            status = "detected"
            src = "database"
            ev = [f"Database ingredient text matches '{custom}'"]
        elif matched_inf:
            status = "possible"
            src = "ai_inferred"
            ev = [f"AI-inferred ingredients mention '{custom}'"]
        else:
            status = "not_detected"
            src = "rule_based"
            ev = [
                f"No {custom} was detected in the available information. "
                "This is not a guarantee. Ingredients, recipes and cross-contact can vary. "
                "Always check the physical label or ask the food preparer."
            ]

        findings.append(
            AllergenFinding(
                allergen=custom.lower(),
                status=status,  # type: ignore[arg-type]
                evidence=ev,
                evidence_source=src,  # type: ignore[arg-type]
                matches_user_allergy=True,
            )
        )
        if status in ("detected", "possible"):
            user_allergy_alerts.append(
                f"WARNING — {custom.upper()} ({status.upper()}): {'; '.join(ev)}. "
                "Avoid unless verified with the label or preparer."
            )
        else:
            user_allergy_alerts.append(
                f"NOTICE — {custom}: {ev[0]}"
            )

    disclaimer = MANDATORY_ALLERGY_DISCLAIMER
    if image_only_limitation:
        disclaimer = f"{IMAGE_ONLY_LIMITATION_TEXT} {MANDATORY_ALLERGY_DISCLAIMER}"

    return AllergenAssessment(
        findings=findings,
        user_allergy_alerts=user_allergy_alerts,
        image_only_limitation=image_only_limitation,
        disclaimer=disclaimer,
        emergency_guidance=EMERGENCY_GUIDANCE,
        source="rule_based",
    )
