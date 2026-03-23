from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, List
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from app.agent.prompts import (
    FINAL_ANSWER_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    PLAN_SYSTEM_PROMPT,
    REASON_SYSTEM_PROMPT,
    build_final_answer_prompt,
    build_intent_prompt,
    build_plan_prompt,
    build_reason_prompt,
)
from app.agent.state import AgentState
from app.core.utils import normalize_query
from app.db.repositories import Repository
from app.db.session import DatabaseManager
from app.evaluation.service import EvaluationService
from app.llm.base import LLMProvider
from app.memory.long_term import LongTermMemoryService
from app.memory.session import SessionMemoryService
from app.observability.tracing import aggregate_usage, build_trace_event, elapsed_ms, start_timer
from app.retrieval.pipeline import RetrievalService
from app.schemas.api import Citation, QueryRequest, QueryResponse, ToolCallRecord
from app.schemas.llm import (
    FinalAnswerResult,
    IntentClassification,
    PlanResult,
    ReasonerDecision,
)
from app.tools.base import ToolContext
from app.tools.registry import ToolRegistry


class AgentWorkflow:
    def __init__(
        self,
        settings: Any,
        db_manager: DatabaseManager,
        llm_provider: LLMProvider,
        retrieval_service: RetrievalService,
        evaluation_service: EvaluationService,
        session_memory: SessionMemoryService,
        long_term_memory: LongTermMemoryService,
        tool_registry: ToolRegistry,
    ) -> None:
        self.settings = settings
        self.db_manager = db_manager
        self.llm_provider = llm_provider
        self.retrieval_service = retrieval_service
        self.evaluation_service = evaluation_service
        self.session_memory = session_memory
        self.long_term_memory = long_term_memory
        self.tool_registry = tool_registry
        self.graph = self._build_graph()

    async def build_initial_state(self, request: QueryRequest) -> AgentState:
        session_id = request.session_id or str(uuid4())
        async with self.db_manager.session() as session:
            repository = Repository(session)
            long_term_context = await self.long_term_memory.fetch_context(
                repository=repository,
                session_id=session_id,
                query=request.query,
            )
        session_context = await self.session_memory.get_recent_context(session_id)
        started = perf_counter()
        return AgentState(
            query_id=str(uuid4()),
            session_id=session_id,
            user_id=request.user_id,
            user_query=request.query,
            normalized_query=normalize_query(request.query),
            request_metadata=request.metadata,
            session_context=session_context,
            long_term_context=long_term_context,
            route="start",
            rewritten_queries=[],
            retrieval_keywords=[],
            raw_hits=[],
            retrieved_chunks=[],
            tool_calls=[],
            trace=[],
            usage_records=[],
            reasoning_steps=0,
            retrieval_attempts=0,
            cached=False,
            latency_ms=0.0,
            confidence=0.0,
            started_at=started,  # type: ignore[arg-type]
        )

    async def run(self, initial_state: AgentState) -> AgentState:
        return await self.graph.ainvoke(initial_state)

    async def stream(self, initial_state: AgentState):
        async for chunk in self.graph.astream(
            initial_state,
            stream_mode=["updates", "values"],
        ):
            yield chunk

    def build_response(self, state: AgentState) -> QueryResponse:
        citations = self._build_citations(state)
        usage = aggregate_usage(
            [
                item if hasattr(item, "model") else self._usage_from_dict(item)
                for item in state.get("usage_records", [])
            ]
        )
        return QueryResponse(
            query_id=state["query_id"],
            session_id=state["session_id"],
            intent=state.get("intent", "unknown"),
            route=state.get("route", "unknown"),
            response=state.get("final_answer", state.get("answer_draft", "")),
            confidence=state.get("confidence", 0.0),
            citations=citations,
            tool_calls=[ToolCallRecord.model_validate(item) for item in state.get("tool_calls", [])],
            trace=[item for item in state.get("trace", [])],
            cached=state.get("cached", False),
            latency_ms=state.get("latency_ms", 0.0),
            token_usage=usage,
        )

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("classify_intent", self.classify_intent)
        workflow.add_node("plan", self.plan)
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("reason", self.reason)
        workflow.add_node("act", self.act)
        workflow.add_node("verify", self.verify)
        workflow.add_node("respond", self.respond)

        workflow.add_edge(START, "classify_intent")
        workflow.add_edge("classify_intent", "plan")
        workflow.add_conditional_edges(
            "plan",
            self.route_after_plan,
            {"retrieve": "retrieve", "reason": "reason"},
        )
        workflow.add_edge("retrieve", "reason")
        workflow.add_conditional_edges(
            "reason",
            self.route_after_reason,
            {
                "act": "act",
                "retrieve": "retrieve",
                "verify": "verify",
                "respond": "respond",
            },
        )
        workflow.add_edge("act", "reason")
        workflow.add_conditional_edges(
            "verify",
            self.route_after_verify,
            {"retrieve": "retrieve", "respond": "respond"},
        )
        workflow.add_edge("respond", END)
        return workflow.compile()

    async def classify_intent(self, state: AgentState) -> Dict[str, Any]:
        timer = start_timer()
        result = await self.llm_provider.generate_structured(
            IntentClassification,
            system_prompt=INTENT_SYSTEM_PROMPT,
            user_prompt=build_intent_prompt(state["user_query"], state.get("session_context", [])),
        )
        return {
            "intent": result.parsed.intent,
            "intent_confidence": result.parsed.confidence,
            "should_retrieve": result.parsed.should_retrieve,
            "likely_tools": result.parsed.likely_tools,
            "usage_records": [result.usage.model_dump()],
            "trace": [
                build_trace_event(
                    "classify_intent",
                    "completed",
                    elapsed_ms(timer),
                    {
                        "intent": result.parsed.intent,
                        "should_retrieve": result.parsed.should_retrieve,
                    },
                )
            ],
        }

    async def plan(self, state: AgentState) -> Dict[str, Any]:
        timer = start_timer()
        result = await self.llm_provider.generate_structured(
            PlanResult,
            system_prompt=PLAN_SYSTEM_PROMPT,
            user_prompt=build_plan_prompt(
                query=state["user_query"],
                intent=state.get("intent", "unknown"),
                should_retrieve=state.get("should_retrieve", False),
                likely_tools=state.get("likely_tools", []),
                session_context=state.get("session_context", []),
                long_term_context=state.get("long_term_context", {}),
            ),
        )
        return {
            "plan": result.parsed.model_dump(),
            "route": "planned",
            "usage_records": [result.usage.model_dump()],
            "trace": [
                build_trace_event(
                    "plan",
                    "completed",
                    elapsed_ms(timer),
                    {
                        "needs_retrieval": result.parsed.needs_retrieval,
                        "needs_tools": result.parsed.needs_tools,
                    },
                )
            ],
        }

    async def retrieve(self, state: AgentState) -> Dict[str, Any]:
        timer = start_timer()
        long_term_items = self._flatten_long_term_context(state.get("long_term_context", {}))
        retrieval_result, usage = await self.retrieval_service.retrieve(
            query=state["user_query"],
            session_context=state.get("session_context", []),
            long_term_context=long_term_items,
        )
        return {
            "rewritten_queries": retrieval_result["rewritten_queries"],
            "retrieval_keywords": retrieval_result["keywords"],
            "raw_hits": retrieval_result["raw_hits"],
            "retrieved_chunks": retrieval_result["top_chunks"],
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            "route": "retrieval",
            "usage_records": [usage.model_dump()],
            "trace": [
                build_trace_event(
                    "retrieve",
                    "completed",
                    elapsed_ms(timer),
                    {
                        "query_variants": retrieval_result["rewritten_queries"],
                        "top_chunk_count": len(retrieval_result["top_chunks"]),
                    },
                )
            ],
        }

    async def reason(self, state: AgentState) -> Dict[str, Any]:
        timer = start_timer()
        result = await self.llm_provider.generate_structured(
            ReasonerDecision,
            system_prompt=REASON_SYSTEM_PROMPT,
            user_prompt=build_reason_prompt(
                query=state["user_query"],
                plan=state.get("plan", {}),
                retrieved_chunks=state.get("retrieved_chunks", []),
                tool_calls=state.get("tool_calls", []),
                session_context=state.get("session_context", []),
                long_term_context=state.get("long_term_context", {}),
                tool_descriptions=self.tool_registry.describe_tools(),
            ),
        )
        response: Dict[str, Any] = {
            "reasoner_decision": result.parsed.model_dump(),
            "reasoning_steps": state.get("reasoning_steps", 0) + 1,
            "route": "reason:{action}".format(action=result.parsed.action),
            "usage_records": [result.usage.model_dump()],
            "trace": [
                build_trace_event(
                    "reason",
                    "completed",
                    elapsed_ms(timer),
                    {
                        "action": result.parsed.action,
                        "rationale": result.parsed.rationale,
                    },
                )
            ],
        }
        if result.parsed.action == "answer":
            response["answer_draft"] = result.parsed.answer
            response["cited_chunk_ids"] = result.parsed.cited_chunk_ids
        if result.parsed.action == "clarify":
            response["clarification_question"] = result.parsed.clarification_question
        return response

    async def act(self, state: AgentState) -> Dict[str, Any]:
        decision = state.get("reasoner_decision", {})
        tool_call = decision.get("tool_call", {})
        timer = start_timer()
        async with self.db_manager.session() as session:
            record = await self.tool_registry.execute(
                tool_name=tool_call["tool_name"],
                arguments=tool_call,
                context=ToolContext(repository=Repository(session)),
            )
        return {
            "tool_calls": [record.model_dump()],
            "trace": [
                build_trace_event(
                    "act",
                    "completed",
                    elapsed_ms(timer),
                    {
                        "tool_name": record.name,
                        "arguments": record.arguments,
                    },
                )
            ],
        }

    async def verify(self, state: AgentState) -> Dict[str, Any]:
        timer = start_timer()
        tool_call_models = [
            ToolCallRecord.model_validate(item) for item in state.get("tool_calls", [])
        ]
        verification_result, usage = await self.evaluation_service.verify(
            query=state["user_query"],
            answer=state.get("answer_draft", ""),
            cited_chunk_ids=state.get("cited_chunk_ids", []),
            retrieved_chunks=state.get("retrieved_chunks", []),
            tool_calls=tool_call_models,
        )
        return {
            "verification": verification_result.model_dump(),
            "confidence": verification_result.confidence,
            "route": "verified",
            "usage_records": [usage.model_dump()],
            "trace": [
                build_trace_event(
                    "verify",
                    "completed",
                    elapsed_ms(timer),
                    {
                        "grounded": verification_result.grounded,
                        "confidence": verification_result.confidence,
                        "recommended_action": verification_result.recommended_action,
                    },
                )
            ],
        }

    async def respond(self, state: AgentState) -> Dict[str, Any]:
        timer = start_timer()
        answer_text = state.get("clarification_question") or state.get("answer_draft", "")
        cited_chunk_ids = state.get("cited_chunk_ids", [])
        usage_records: List[Dict[str, Any]] = []
        if not state.get("clarification_question"):
            try:
                final_result = await self.llm_provider.generate_structured(
                    FinalAnswerResult,
                    system_prompt=FINAL_ANSWER_SYSTEM_PROMPT,
                    user_prompt=build_final_answer_prompt(
                        query=state["user_query"],
                        answer_draft=state.get("answer_draft", ""),
                        retrieved_chunks=state.get("retrieved_chunks", []),
                        tool_calls=state.get("tool_calls", []),
                    ),
                )
                answer_text = final_result.parsed.answer
                cited_chunk_ids = final_result.parsed.cited_chunk_ids or cited_chunk_ids
                usage_records.append(final_result.usage.model_dump())
            except Exception:
                pass

        latency_ms = round((perf_counter() - state["started_at"]) * 1000, 2)
        citations = [citation.model_dump() for citation in self._build_citations_from_ids(state, cited_chunk_ids)]
        final_route = "responded"

        async with self.db_manager.session() as session:
            repository = Repository(session)
            await repository.add_query_run(
                query_id=state["query_id"],
                session_id=state["session_id"],
                user_query=state["user_query"],
                intent=state.get("intent", "unknown"),
                route=final_route,
                final_answer=answer_text,
                confidence=state.get("confidence", 0.0),
                latency_ms=latency_ms,
                token_usage_json={"usage_records": state.get("usage_records", []) + usage_records},
                trace_json={"trace": state.get("trace", [])},
            )
            await self.long_term_memory.persist_answer(
                repository=repository,
                session_id=state["session_id"],
                query=state["user_query"],
                answer_summary=answer_text[:1200],
                citations=citations,
                metadata={"intent": state.get("intent", "unknown")},
            )

        await self.session_memory.append_turn(state["session_id"], "user", state["user_query"])
        await self.session_memory.append_turn(state["session_id"], "assistant", answer_text)

        return {
            "final_answer": answer_text,
            "cited_chunk_ids": cited_chunk_ids,
            "latency_ms": latency_ms,
            "route": final_route,
            "usage_records": usage_records,
            "trace": [
                build_trace_event(
                    "respond",
                    "completed",
                    elapsed_ms(timer),
                    {
                        "latency_ms_total": latency_ms,
                        "citation_count": len(citations),
                    },
                )
            ],
        }

    def route_after_plan(self, state: AgentState) -> str:
        plan = state.get("plan", {})
        if plan.get("needs_retrieval"):
            return "retrieve"
        return "reason"

    def route_after_reason(self, state: AgentState) -> str:
        decision = state.get("reasoner_decision", {})
        action = decision.get("action", "answer")
        if (
            action == "tool"
            and state.get("reasoning_steps", 0) < self.settings.max_reasoning_steps
        ):
            return "act"
        if (
            action == "retrieve"
            and state.get("retrieval_attempts", 0) < (1 + self.settings.max_retrieval_retries)
        ):
            return "retrieve"
        if action == "answer":
            return "verify"
        return "respond"

    def route_after_verify(self, state: AgentState) -> str:
        verification = state.get("verification", {})
        if (
            verification.get("recommended_action") == "retry_retrieval"
            and state.get("retrieval_attempts", 0) < (1 + self.settings.max_retrieval_retries)
        ):
            return "retrieve"
        return "respond"

    def _flatten_long_term_context(self, context: Dict[str, Any]) -> List[str]:
        items = []
        for recent in context.get("recent", []):
            items.append(
                "Recent memory - query: {query}; answer: {answer}".format(
                    query=recent["query"],
                    answer=recent["answer_summary"],
                )
            )
        for similar in context.get("similar", []):
            items.append(
                "Similar memory - query: {query}; answer: {answer}; score={score}".format(
                    query=similar["query"],
                    answer=similar["answer_summary"],
                    score=similar["score"],
                )
            )
        return items

    def _build_citations(self, state: AgentState) -> List[Citation]:
        return self._build_citations_from_ids(state, state.get("cited_chunk_ids", []))

    def _build_citations_from_ids(self, state: AgentState, cited_chunk_ids: List[str]) -> List[Citation]:
        chunks = state.get("retrieved_chunks", [])
        if not cited_chunk_ids:
            chunks = chunks[:3]
        else:
            chunks = [chunk for chunk in chunks if chunk["chunk_id"] in cited_chunk_ids]
        return [
            Citation(
                chunk_id=chunk["chunk_id"],
                source=chunk.get("source", "unknown"),
                title=chunk.get("title"),
                score=float(chunk.get("score", 0.0)),
                snippet=chunk.get("text", "")[:240],
            )
            for chunk in chunks
        ]

    def _usage_from_dict(self, payload: Dict[str, Any]):
        from app.schemas.llm import UsageRecord

        return UsageRecord.model_validate(payload)
