"""Open Food Facts (OFF) NutritionProvider adapter."""

from __future__ import annotations

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from nutrismart.errors import NutritionNotFoundError, ProviderUnavailableError, RateLimitError
from nutrismart.logging_utils import get_logger
from nutrismart.models import NutritionCandidate, NutritionRecord, Portion
from nutrismart.nutrition.base import NutritionProvider, score_match
from nutrismart.nutrition.cache import TTLCache
from nutrismart.nutrition.nutrient_map import map_off_nutriments

logger = get_logger(__name__)

_OFF_SEARCH_URL = "https://world.openfoodfacts.org/cgi/search.pl"
_OFF_PRODUCT_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}.json"


class _RetryableHTTP(Exception):
    """Internal marker for transient 429/5xx HTTP errors."""


class OFFProvider(NutritionProvider):
    """Open Food Facts secondary/packaged-food provider."""

    name = "off"

    def __init__(
        self,
        user_agent: str = "NutriSmartAI/1.0 (contact@example.com)",
        *,
        timeout: float = 10.0,
        match_threshold: float = 0.5,
        cache: TTLCache | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._user_agent = user_agent
        self._timeout = timeout
        self._match_threshold = match_threshold
        self._cache = cache or TTLCache()
        self._session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self._user_agent, "Accept": "application/json"}

    @retry(
        retry=retry_if_exception_type((_RetryableHTTP, requests.RequestException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    def _get(self, url: str, params: dict | None = None) -> dict:
        resp = self._session.get(
            url, headers=self._headers(), params=params, timeout=self._timeout
        )
        if resp.status_code == 429:
            raise _RetryableHTTP("OFF rate limited (429)")
        if resp.status_code >= 500:
            raise _RetryableHTTP(f"OFF server error ({resp.status_code})")
        if resp.status_code == 404:
            raise NutritionNotFoundError("Product not found in Open Food Facts.")
        resp.raise_for_status()
        return resp.json()

    def _safe_get(self, url: str, params: dict | None = None) -> dict:
        try:
            return self._get(url, params=params)
        except _RetryableHTTP as exc:
            if "429" in str(exc):
                raise RateLimitError(
                    "Open Food Facts rate limit reached. Please try again shortly."
                ) from exc
            raise ProviderUnavailableError(
                "Open Food Facts service is temporarily unavailable."
            ) from exc
        except requests.RequestException as exc:
            raise ProviderUnavailableError(
                "Could not reach Open Food Facts API."
            ) from exc

    @staticmethod
    def _product_to_record(product: dict, match_score: float | None = None) -> NutritionRecord:
        code = str(product.get("code") or "").strip()
        name = str(product.get("product_name") or "Unknown Product").strip()
        nutriments = product.get("nutriments") or {}
        nutrients = map_off_nutriments(nutriments)

        portions: list[Portion] = []
        serving_qty = product.get("serving_quantity")
        serving_size = product.get("serving_size")
        if serving_qty is not None:
            try:
                qty_float = float(serving_qty)
                if qty_float > 0:
                    portions.append(
                        Portion(
                            description=str(serving_size or "1 serving"),
                            gram_weight=qty_float,
                        )
                    )
            except (TypeError, ValueError):
                pass

        nutrition_data_per = str(product.get("nutrition_data_per") or "100g").lower()
        basis = "per_100ml" if "100ml" in nutrition_data_per else "per_100g"

        return NutritionRecord(
            provider="off",
            record_id=code,
            description=name,
            data_type="Packaged (Community)",
            data_quality="community",
            basis=basis,  # type: ignore[arg-type]
            nutrients=nutrients,
            ingredients_text=product.get("ingredients_text"),
            allergen_tags=list(product.get("allergens_tags") or []),
            traces_tags=list(product.get("traces_tags") or []),
            portions=portions,
            match_score=match_score,
            source_url=f"https://world.openfoodfacts.org/product/{code}" if code else None,
        )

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

        for q in seen_queries:
            cache_key = f"search:{q}"
            cached = self._cache.get(self.name, cache_key)
            if cached is not None:
                if cached:
                    return cached
                continue

            payload = self._safe_get(
                _OFF_SEARCH_URL,
                params={
                    "search_terms": q,
                    "search_simple": 1,
                    "action": "process",
                    "json": 1,
                    "page_size": 10,
                    "fields": (
                        "code,product_name,ingredients_text,allergens_tags,"
                        "traces_tags,nutriments,serving_size,serving_quantity,nutrition_data_per"
                    ),
                },
            )
            products = payload.get("products", []) or []
            candidates: list[NutritionCandidate] = []
            for prod in products:
                code = str(prod.get("code") or "").strip()
                name = str(prod.get("product_name") or "").strip()
                if not code or not name:
                    continue
                score = score_match(q, name)
                if score >= self._match_threshold:
                    record = self._product_to_record(prod, match_score=score)
                    self._cache.set(self.name, f"record:{code}", record)
                    candidates.append(
                        NutritionCandidate(
                            provider="off",
                            record_id=code,
                            description=name,
                            data_type="Packaged (Community)",
                            match_score=score,
                            record=record,
                        )
                    )

            candidates.sort(key=lambda c: c.match_score, reverse=True)
            self._cache.set(self.name, cache_key, candidates)
            if candidates:
                logger.info("OFF search matched %d candidates for query=%r", len(candidates), q)
                return candidates

        return []

    def get_record(self, record_id: str) -> NutritionRecord:
        cache_key = f"record:{record_id}"
        cached = self._cache.get(self.name, cache_key)
        if cached is not None:
            return cached

        payload = self._safe_get(_OFF_PRODUCT_URL.format(barcode=record_id))
        if payload.get("status") == 0 or not payload.get("product"):
            raise NutritionNotFoundError(
                f"Product '{record_id}' was not found in Open Food Facts."
            )
        record = self._product_to_record(payload["product"])
        self._cache.set(self.name, cache_key, record)
        return record
