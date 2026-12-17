"""USDA FoodData Central (FDC) NutritionProvider adapter."""

from __future__ import annotations

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from nutrismart.errors import NutritionNotFoundError, ProviderUnavailableError, RateLimitError
from nutrismart.logging_utils import get_logger
from nutrismart.models import NutritionCandidate, NutritionRecord, Portion
from nutrismart.nutrition.base import NutritionProvider, score_match
from nutrismart.nutrition.cache import TTLCache
from nutrismart.nutrition.nutrient_map import map_fdc_nutrients

logger = get_logger(__name__)

_FDC_BASE_URL = "https://api.nal.usda.gov/fdc/v1"


class _RetryableHTTP(Exception):
    """Internal marker for transient 429/5xx HTTP errors."""


class FDCProvider(NutritionProvider):
    """USDA FoodData Central provider using X-Api-Key header auth."""

    name = "fdc"

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 10.0,
        match_threshold: float = 0.5,
        cache: TTLCache | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._match_threshold = match_threshold
        self._cache = cache or TTLCache()
        self._session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        return {"X-Api-Key": self._api_key, "Accept": "application/json"}

    @retry(
        retry=retry_if_exception_type((_RetryableHTTP, requests.RequestException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    def _get(self, path: str, params: dict | None = None) -> dict:
        url = f"{_FDC_BASE_URL}{path}"
        resp = self._session.get(
            url, headers=self._headers(), params=params, timeout=self._timeout
        )
        if resp.status_code == 429:
            raise _RetryableHTTP("FDC rate limited (429)")
        if resp.status_code >= 500:
            raise _RetryableHTTP(f"FDC server error ({resp.status_code})")
        if resp.status_code == 404:
            raise NutritionNotFoundError("Nutrition record not found in FoodData Central.")
        if resp.status_code in (401, 403):
            raise ProviderUnavailableError(
                "FoodData Central API authentication failed. Check FDC_API_KEY."
            )
        resp.raise_for_status()
        return resp.json()

    def _safe_get(self, path: str, params: dict | None = None) -> dict:
        try:
            return self._get(path, params=params)
        except _RetryableHTTP as exc:
            if "429" in str(exc):
                raise RateLimitError(
                    "FoodData Central rate limit reached. Please try again shortly."
                ) from exc
            raise ProviderUnavailableError(
                "FoodData Central service is temporarily unavailable."
            ) from exc
        except requests.RequestException as exc:
            raise ProviderUnavailableError(
                "Could not reach FoodData Central API."
            ) from exc

    def search(
        self,
        query: str,
        alternates: list[str] | None = None,
        prefer_branded: bool = False,
    ) -> list[NutritionCandidate]:
        queries = [query.strip()] + [a.strip() for a in (alternates or []) if a.strip()]
        seen_queries: list[str] = []
        for q in queries:
            if q and q.lower() not in {x.lower() for x in seen_queries}:
                seen_queries.append(q)

        data_types = (
            "Branded,Foundation,SR Legacy"
            if prefer_branded
            else "Foundation,SR Legacy,Branded"
        )

        for q in seen_queries:
            cache_key = f"search:{prefer_branded}:{q}"
            cached = self._cache.get(self.name, cache_key)
            if cached is not None:
                if cached:
                    return cached
                continue

            payload = self._safe_get(
                "/foods/search",
                params={"query": q, "dataType": data_types, "pageSize": 10},
            )
            foods = payload.get("foods", [])
            candidates: list[NutritionCandidate] = []
            for food in foods:
                desc = str(food.get("description") or "").strip()
                fdc_id = str(food.get("fdcId") or "").strip()
                if not desc or not fdc_id:
                    continue
                data_type = food.get("dataType")
                score = score_match(q, desc)
                # Slight tie-break boost for preferred data types
                if not prefer_branded and data_type in ("Foundation", "SR Legacy"):
                    score = min(1.0, score + 0.05)
                elif prefer_branded and data_type == "Branded":
                    score = min(1.0, score + 0.05)

                if score >= self._match_threshold:
                    candidates.append(
                        NutritionCandidate(
                            provider="fdc",
                            record_id=fdc_id,
                            description=desc,
                            data_type=data_type,
                            match_score=round(score, 4),
                            brand_owner=food.get("brandOwner"),
                        )
                    )

            candidates.sort(key=lambda c: c.match_score, reverse=True)
            self._cache.set(self.name, cache_key, candidates)
            if candidates:
                logger.info("FDC search matched %d candidates for query=%r", len(candidates), q)
                return candidates

        return []

    def get_record(self, record_id: str) -> NutritionRecord:
        cache_key = f"record:{record_id}"
        cached = self._cache.get(self.name, cache_key)
        if cached is not None:
            return cached

        data = self._safe_get(f"/food/{record_id}")
        fdc_id = str(data.get("fdcId") or record_id)
        description = str(data.get("description") or "").strip()
        data_type = data.get("dataType")
        data_quality = "branded" if data_type == "Branded" else "authoritative"

        portions: list[Portion] = []
        for p in data.get("foodPortions", []) or []:
            gram_weight = p.get("gramWeight")
            if not gram_weight or float(gram_weight) <= 0:
                continue
            portion_desc = (
                p.get("portionDescription")
                or p.get("modifier")
                or (p.get("measureUnit") or {}).get("name")
                or "serving"
            )
            portions.append(
                Portion(description=str(portion_desc).strip(), gram_weight=float(gram_weight))
            )

        nutrients = map_fdc_nutrients(data.get("foodNutrients", []) or [])
        ingredients_text = data.get("ingredients")

        serving_unit = str(data.get("servingSizeUnit") or "").lower()
        basis = "per_100ml" if serving_unit == "ml" and data_type == "Branded" else "per_100g"

        record = NutritionRecord(
            provider="fdc",
            record_id=fdc_id,
            description=description,
            data_type=data_type,
            data_quality=data_quality,  # type: ignore[arg-type]
            basis=basis,  # type: ignore[arg-type]
            nutrients=nutrients,
            ingredients_text=ingredients_text,
            allergen_tags=[],
            traces_tags=[],
            portions=portions,
            source_url=f"https://fdc.nal.usda.gov/fdc-app.html#/food-details/{fdc_id}/nutrients",
        )
        self._cache.set(self.name, cache_key, record)
        return record
