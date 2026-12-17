"""Google Gemini LLMClient implementation using the google-genai SDK."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from nutrismart.errors import LLMError, LLMSchemaError
from nutrismart.llm.base import LLMClient
from nutrismart.llm.guards import contains_unsafe_allergy_claim, validate_explanation_guards
from nutrismart.llm.prompts import (
    CHAT_SYSTEM_PROMPT,
    EXPLAIN_SYSTEM_PROMPT,
    IDENTIFY_SYSTEM_PROMPT,
    build_chat_contents,
    build_explain_user_text,
    build_identify_user_text,
)
from nutrismart.logging_utils import get_logger
from nutrismart.models import (
    ExplanationJSON,
    ExplanationLLM,
    FoodIdentification,
    FoodIdentificationLLM,
)

logger = get_logger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


class _RetryableGeminiError(Exception):
    """Internal marker for transient Gemini 429/5xx/timeout errors."""


def _is_transient_gemini_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (429, 500, 502, 503, 504):
            return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "503", "500", "timeout", "unavailable", "temporarily"))


class GeminiClient(LLMClient):
    """Gemini API client with structured JSON output, repair retry, and safety/numeric guards."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        *,
        timeout_seconds: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._timeout = timeout_seconds
        if client is not None:
            self._client = client
        else:
            http_opts = types.HttpOptions(timeout=int(timeout_seconds * 1000))
            self._client = genai.Client(api_key=api_key, http_options=http_opts)

    @retry(
        retry=retry_if_exception_type(_RetryableGeminiError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    def _call_generate(
        self,
        contents: Any,
        *,
        system_instruction: str,
        temperature: float,
        response_schema: type[BaseModel] | None = None,
    ) -> str:
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": temperature,
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            if _is_transient_gemini_error(exc):
                raise _RetryableGeminiError(str(exc)) from exc
            raise LLMError("AI service could not complete the request.", detail=str(exc)) from exc

        # Detect safety block
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            finish_reason = str(getattr(candidates[0], "finish_reason", "") or "").upper()
            if "SAFETY" in finish_reason or "BLOCK" in finish_reason:
                raise LLMError("The AI could not process this image/text.")

        text = getattr(response, "text", None)
        if not text or not str(text).strip():
            raise LLMError("The AI could not process this image/text.")
        return str(text).strip()

    def _safe_generate(self, *args: Any, **kwargs: Any) -> str:
        try:
            return self._call_generate(*args, **kwargs)
        except _RetryableGeminiError as exc:
            raise LLMError(
                "AI service temporarily unavailable.", detail=str(exc)
            ) from exc

    def _parse_with_repair(
        self,
        contents: Any,
        *,
        system_instruction: str,
        schema: type[TModel],
        extra_validator: Callable[[TModel], list[str]] | None = None,
    ) -> TModel:
        raw_text = self._safe_generate(
            contents,
            system_instruction=system_instruction,
            temperature=0.1,
            response_schema=schema,
        )

        last_error = ""
        for attempt in range(2):
            try:
                parsed = schema.model_validate_json(raw_text)
                if extra_validator is not None:
                    violations = extra_validator(parsed)
                    if violations:
                        raise ValueError("; ".join(violations))
                return parsed
            except (ValidationError, ValueError) as exc:
                last_error = str(exc)
                if attempt == 1:
                    break
                logger.warning("LLM output failed validation/guard; retrying repair once.")
                repair_prompt = (
                    "Your previous JSON output failed validation with this error:\n"
                    f"{last_error}\n\n"
                    "Return corrected valid JSON strictly following all rules and schema. "
                    "Do NOT invent numbers and NEVER use the words 'safe' or 'allergy-free'."
                )
                repair_contents = (
                    list(contents) + [repair_prompt]
                    if isinstance(contents, list)
                    else f"{contents}\n\n{repair_prompt}"
                )
                raw_text = self._safe_generate(
                    repair_contents,
                    system_instruction=system_instruction,
                    temperature=0.0,
                    response_schema=schema,
                )

        raise LLMSchemaError(
            "AI response could not be validated.", detail=last_error
        )

    def identify_food(
        self, food_name: str | None = None, image_bytes: bytes | None = None
    ) -> FoodIdentification:
        contents: list[Any] = []
        if image_bytes is not None:
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))
        contents.append(build_identify_user_text(food_name))

        def _validate_safety(model: FoodIdentificationLLM) -> list[str]:
            text = " ".join(
                filter(
                    None,
                    [
                        model.preparation_notes,
                        model.clarifying_question,
                        *(model.likely_ingredients or []),
                        *(model.uncertain_ingredients or []),
                    ],
                )
            )
            if contains_unsafe_allergy_claim(text):
                return ["Output must never claim food is safe or allergy-free."]
            return []

        parsed = self._parse_with_repair(
            contents,
            system_instruction=IDENTIFY_SYSTEM_PROMPT,
            schema=FoodIdentificationLLM,
            extra_validator=_validate_safety,
        )
        return FoodIdentification(**parsed.model_dump(), source="ai_inferred")

    def explain(self, verified_facts: dict) -> ExplanationJSON:
        prompt = build_explain_user_text(verified_facts)

        def _validate_explain(model: ExplanationLLM) -> list[str]:
            return validate_explanation_guards(model, verified_facts)

        parsed = self._parse_with_repair(
            prompt,
            system_instruction=EXPLAIN_SYSTEM_PROMPT,
            schema=ExplanationLLM,
            extra_validator=_validate_explain,
        )
        return ExplanationJSON(**parsed.model_dump(), source="ai_generated")

    def chat(
        self,
        question: str,
        report_context: dict,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        prompt = build_chat_contents(question, report_context, history=history)
        answer = self._safe_generate(
            prompt,
            system_instruction=CHAT_SYSTEM_PROMPT,
            temperature=0.2,
            response_schema=None,
        )
        if contains_unsafe_allergy_claim(answer):
            return (
                "I cannot declare any food allergy-safe. Based on the analysis report, "
                "please review the allergen section and always verify ingredients on the "
                "physical label or with the food preparer."
            )
        return answer
