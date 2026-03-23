from __future__ import annotations

import operator
from typing import Any, Dict, List, Optional

from typing_extensions import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    query_id: str
    session_id: str
    user_id: Optional[str]
    user_query: str
    normalized_query: str
    request_metadata: Dict[str, Any]
    session_context: List[str]
    long_term_context: Dict[str, Any]

    intent: str
    intent_confidence: float
    should_retrieve: bool
    likely_tools: List[str]
    plan: Dict[str, Any]
    route: str

    rewritten_queries: List[str]
    retrieval_keywords: List[str]
    raw_hits: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]

    reasoner_decision: Dict[str, Any]
    answer_draft: str
    clarification_question: str
    cited_chunk_ids: List[str]
    verification: Dict[str, Any]
    final_answer: str
    confidence: float

    reasoning_steps: int
    retrieval_attempts: int
    cached: bool
    latency_ms: float
    started_at: float

    tool_calls: Annotated[List[Dict[str, Any]], operator.add]
    trace: Annotated[List[Dict[str, Any]], operator.add]
    usage_records: Annotated[List[Dict[str, Any]], operator.add]
