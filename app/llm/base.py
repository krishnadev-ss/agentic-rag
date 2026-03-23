from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Optional, Protocol, Type, TypeVar

from pydantic import BaseModel

from app.schemas.llm import UsageRecord

ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass
class StructuredLLMResult(Generic[ModelT]):
    parsed: ModelT
    usage: UsageRecord
    raw_text: str


@dataclass
class TextLLMResult:
    text: str
    usage: UsageRecord


class LLMProvider(Protocol):
    async def generate_structured(
        self,
        schema: Type[ModelT],
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
    ) -> StructuredLLMResult[ModelT]:
        ...

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
    ) -> TextLLMResult:
        ...

    async def healthcheck(self) -> bool:
        ...
