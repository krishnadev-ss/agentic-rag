from __future__ import annotations

from typing import Any, Dict, Optional, Type, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.llm.base import LLMProvider, StructuredLLMResult, TextLLMResult
from app.schemas.llm import UsageRecord

ModelT = TypeVar("ModelT", bound=BaseModel)


class OpenAIProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AsyncOpenAI(api_key=settings.effective_openai_key)

    async def healthcheck(self) -> bool:
        return bool(self.settings.effective_openai_key)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def generate_structured(
        self,
        schema: Type[ModelT],
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
    ) -> StructuredLLMResult[ModelT]:
        response = await self.client.responses.create(
            model=model or self.settings.openai_model,
            input=self._build_input(system_prompt, user_prompt),
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__.lower(),
                    "schema": schema.model_json_schema(),
                    "strict": True,
                }
            },
        )
        raw_text = getattr(response, "output_text", "") or ""
        parsed = schema.model_validate_json(raw_text)
        return StructuredLLMResult(
            parsed=parsed,
            usage=self._extract_usage(response, model or self.settings.openai_model),
            raw_text=raw_text,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
    ) -> TextLLMResult:
        response = await self.client.responses.create(
            model=model or self.settings.openai_model,
            input=self._build_input(system_prompt, user_prompt),
            text={"format": {"type": "text"}, "verbosity": "low"},
        )
        text = getattr(response, "output_text", "") or ""
        return TextLLMResult(
            text=text.strip(),
            usage=self._extract_usage(response, model or self.settings.openai_model),
        )

    def _build_input(self, system_prompt: str, user_prompt: str) -> Any:
        return [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": system_prompt}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_prompt}],
            },
        ]

    def _extract_usage(self, response: Any, model: str) -> UsageRecord:
        usage_obj: Any = getattr(response, "usage", None)
        if usage_obj is None:
            usage = {}
        elif isinstance(usage_obj, dict):
            usage = usage_obj
        else:
            usage = {
                "input_tokens": getattr(usage_obj, "input_tokens", 0),
                "output_tokens": getattr(usage_obj, "output_tokens", 0),
                "total_tokens": getattr(usage_obj, "total_tokens", 0),
            }
        return UsageRecord(
            model=model,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
        )
