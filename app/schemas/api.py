from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source: str
    title: Optional[str] = None
    score: float
    snippet: str


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: Dict[str, Any]
    output: Dict[str, Any]
    latency_ms: float


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: str
    status: Literal["started", "completed", "failed", "skipped"]
    latency_ms: float = 0.0
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=5000)
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    stream: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    session_id: str
    intent: str
    route: str
    response: str
    confidence: float
    citations: List[Citation] = Field(default_factory=list)
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    trace: List[TraceEvent] = Field(default_factory=list)
    cached: bool = False
    latency_ms: float
    token_usage: Dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingested_documents: int
    created_chunks: int
    skipped_documents: int
    sources: List[str]


class DependencyStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    healthy: bool
    detail: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    vector_store_backend: str
    dependencies: List[DependencyStatus]

