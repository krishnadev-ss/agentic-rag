from __future__ import annotations

import re
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from app.llm.base import LLMProvider, StructuredLLMResult, TextLLMResult
from app.schemas.llm import (
    FinalAnswerResult,
    IntentClassification,
    PlanResult,
    QueryRewriteResult,
    ReasonerDecision,
    UsageRecord,
    VerificationResult,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


class MockLLMProvider(LLMProvider):
    async def healthcheck(self) -> bool:
        return True

    async def generate_structured(
        self,
        schema: Type[ModelT],
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
    ) -> StructuredLLMResult[ModelT]:
        parsed = self._dispatch(schema, user_prompt)
        return StructuredLLMResult(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            usage=UsageRecord(model=model or "mock", input_tokens=0, output_tokens=0, total_tokens=0),
        )

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
    ) -> TextLLMResult:
        return TextLLMResult(
            text=user_prompt.split("Question:")[-1].strip()[:1000] or "No answer generated.",
            usage=UsageRecord(model=model or "mock", input_tokens=0, output_tokens=0, total_tokens=0),
        )

    def _dispatch(self, schema: Type[ModelT], prompt: str) -> ModelT:
        lowered = prompt.lower()
        if schema is IntentClassification:
            if re.search(r"\b(sum|calculate|multiply|divide|\d+\s*[\+\-\*\/])", lowered):
                return schema.model_validate(
                    {
                        "intent": "calculation",
                        "should_retrieve": False,
                        "likely_tools": ["calculator"],
                        "confidence": 0.92,
                        "rationale": "Math expression detected.",
                    }
                )
            if "order" in lowered or "tracking" in lowered:
                return schema.model_validate(
                    {
                        "intent": "operational",
                        "should_retrieve": False,
                        "likely_tools": ["database_query", "external_api_mock"],
                        "confidence": 0.86,
                        "rationale": "Operational support signal detected.",
                    }
                )
            if "?" in lowered:
                return schema.model_validate(
                    {
                        "intent": "knowledge_lookup",
                        "should_retrieve": True,
                        "likely_tools": [],
                        "confidence": 0.81,
                        "rationale": "Default to retrieval for open-domain knowledge requests.",
                    }
                )
            return schema.model_validate(
                {
                    "intent": "direct_answer",
                    "should_retrieve": False,
                    "likely_tools": [],
                    "confidence": 0.6,
                    "rationale": "Fallback direct response.",
                }
            )

        if schema is PlanResult:
            needs_tools = "order" in lowered or "tracking" in lowered or "calculate" in lowered
            needs_retrieval = not needs_tools
            return schema.model_validate(
                {
                    "needs_retrieval": needs_retrieval,
                    "needs_tools": needs_tools,
                    "multi_step": True,
                    "reasoning_depth": "medium",
                    "steps": [
                        {
                            "step": "Gather context",
                            "requires_retrieval": needs_retrieval,
                            "requires_tool": False,
                        },
                        {
                            "step": "Use tools if needed",
                            "requires_retrieval": False,
                            "requires_tool": needs_tools,
                        },
                        {
                            "step": "Draft and verify answer",
                            "requires_retrieval": needs_retrieval,
                            "requires_tool": False,
                        },
                    ],
                }
            )

        if schema is QueryRewriteResult:
            query = prompt.split("Query:")[-1].strip().splitlines()[0]
            tokens = [token for token in re.split(r"[^a-zA-Z0-9]+", query.lower()) if token]
            return schema.model_validate(
                {
                    "rewritten_queries": [query, " ".join(tokens[:6])],
                    "keywords": tokens[:10],
                }
            )

        if schema is ReasonerDecision:
            if re.search(r"\d+\s*[\+\-\*\/]\s*\d+", lowered):
                return schema.model_validate(
                    {
                        "action": "tool",
                        "rationale": "Expression can be delegated to calculator.",
                        "tool_call": {
                            "tool_name": "calculator",
                            "expression": re.search(
                                r"(\d+\s*[\+\-\*\/]\s*\d+(?:\s*[\+\-\*\/]\s*\d+)*)",
                                prompt,
                            ).group(1),
                            "precision": 4,
                        },
                    }
                )
            if "order" in lowered or "tracking" in lowered:
                identifier_match = re.search(r"(ord-\d+|trk-[a-z0-9\-]+)", prompt, re.IGNORECASE)
                identifier = identifier_match.group(1) if identifier_match else "ORD-1002"
                return schema.model_validate(
                    {
                        "action": "tool",
                        "rationale": "Operational data should come from tools.",
                        "tool_call": {
                            "tool_name": "database_query",
                            "table": "customer_orders",
                            "columns": ["order_id", "customer_id", "status", "tracking_id", "total_amount"],
                            "filters": [{"column": "order_id", "operator": "eq", "value": identifier.upper()}],
                            "sort": [],
                            "limit": 1,
                        },
                    }
                )
            if "clarify" in lowered:
                return schema.model_validate(
                    {
                        "action": "clarify",
                        "rationale": "Explicit clarification request present.",
                        "clarification_question": "Could you clarify the exact entity or timeframe you want?",
                    }
                )
            return schema.model_validate(
                {
                    "action": "answer",
                    "rationale": "Enough context is available to answer directly.",
                    "answer": "Based on the available context, here is the best grounded answer.",
                    "cited_chunk_ids": [],
                }
            )

        if schema is VerificationResult:
            grounded = "no retrieval results" not in lowered
            return schema.model_validate(
                {
                    "grounded": grounded,
                    "hallucination_risk": "low" if grounded else "medium",
                    "confidence": 0.82 if grounded else 0.44,
                    "missing_facts": [] if grounded else ["More evidence is needed."],
                    "recommended_action": "answer" if grounded else "retry_retrieval",
                    "rationale": "Heuristic verification completed.",
                }
            )

        if schema is FinalAnswerResult:
            return schema.model_validate(
                {
                    "answer": "Here is the synthesized answer based on the retrieved context and tool outputs.",
                    "follow_up": None,
                    "cited_chunk_ids": [],
                }
            )

        raise ValueError("Unsupported schema for mock provider: {name}".format(name=schema.__name__))

