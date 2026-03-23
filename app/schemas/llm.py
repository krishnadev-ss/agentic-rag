from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Annotated


class UsageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class IntentClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal[
        "knowledge_lookup",
        "operational",
        "analytics",
        "calculation",
        "direct_answer",
        "ambiguous",
    ]
    should_retrieve: bool
    likely_tools: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: str
    requires_retrieval: bool = False
    requires_tool: bool = False


class PlanResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    needs_retrieval: bool
    needs_tools: bool
    multi_step: bool
    reasoning_depth: Literal["low", "medium", "high"]
    steps: List[PlanStep]


class QueryRewriteResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rewritten_queries: List[str] = Field(default_factory=list, max_length=4)
    keywords: List[str] = Field(default_factory=list, max_length=12)


class DatabaseFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    operator: Literal["eq", "neq", "gt", "gte", "lt", "lte", "ilike", "in"]
    value: Any


class DatabaseSort(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    direction: Literal["asc", "desc"] = "asc"


class CalculatorToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: Literal["calculator"]
    expression: str = Field(min_length=1, max_length=500)
    precision: int = Field(default=4, ge=0, le=10)


class DatabaseQueryToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: Literal["database_query"]
    table: Literal["customer_orders", "memory_records", "document_records", "query_runs"]
    columns: List[str] = Field(default_factory=list, max_length=12)
    filters: List[DatabaseFilter] = Field(default_factory=list, max_length=8)
    sort: List[DatabaseSort] = Field(default_factory=list, max_length=4)
    limit: int = Field(default=10, ge=1, le=100)


class ExternalApiMockToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: Literal["external_api_mock"]
    endpoint: Literal["shipping_status", "weather_lookup", "account_profile"]
    identifier: str = Field(min_length=1, max_length=128)
    include_history: bool = False


ToolCall = Annotated[
    Union[CalculatorToolCall, DatabaseQueryToolCall, ExternalApiMockToolCall],
    Field(discriminator="tool_name"),
]


class ReasonerDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["answer", "tool", "retrieve", "clarify"]
    rationale: str
    answer: Optional[str] = None
    tool_call: Optional[ToolCall] = None
    clarification_question: Optional[str] = None
    cited_chunk_ids: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_action_payload(self) -> "ReasonerDecision":
        if self.action == "tool" and self.tool_call is None:
            raise ValueError("tool_call is required when action=tool")
        if self.action == "answer" and not self.answer:
            raise ValueError("answer is required when action=answer")
        if self.action == "clarify" and not self.clarification_question:
            raise ValueError("clarification_question is required when action=clarify")
        return self


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grounded: bool
    hallucination_risk: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0.0, le=1.0)
    missing_facts: List[str] = Field(default_factory=list)
    recommended_action: Literal["answer", "retry_retrieval", "clarify"]
    rationale: str


class FinalAnswerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    follow_up: Optional[str] = None
    cited_chunk_ids: List[str] = Field(default_factory=list)
