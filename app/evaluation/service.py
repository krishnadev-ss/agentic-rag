from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from app.llm.base import LLMProvider
from app.observability.tracing import confidence_from_signals
from app.schemas.api import ToolCallRecord
from app.schemas.llm import UsageRecord, VerificationResult


class EvaluationService:
    def __init__(self, settings: Any, llm_provider: LLMProvider) -> None:
        self.settings = settings
        self.llm_provider = llm_provider

    async def verify(
        self,
        query: str,
        answer: str,
        cited_chunk_ids: Sequence[str],
        retrieved_chunks: Sequence[Dict[str, Any]],
        tool_calls: Sequence[ToolCallRecord],
    ) -> Tuple[VerificationResult, UsageRecord]:
        heuristic = self._heuristic_verification(
            answer=answer,
            cited_chunk_ids=cited_chunk_ids,
            retrieved_chunks=retrieved_chunks,
            tool_calls=tool_calls,
        )
        try:
            llm_result = await self.llm_provider.generate_structured(
                VerificationResult,
                model=self.settings.verifier_model,
                system_prompt=(
                    "You are an answer verifier for an enterprise RAG agent. "
                    "Assess grounding, hallucination risk, and confidence based only on the provided evidence."
                ),
                user_prompt=self._build_verification_prompt(
                    query=query,
                    answer=answer,
                    cited_chunk_ids=cited_chunk_ids,
                    retrieved_chunks=retrieved_chunks,
                    tool_calls=tool_calls,
                ),
            )
            merged = VerificationResult(
                grounded=heuristic.grounded and llm_result.parsed.grounded,
                hallucination_risk=self._max_risk(
                    heuristic.hallucination_risk,
                    llm_result.parsed.hallucination_risk,
                ),
                confidence=confidence_from_signals(
                    heuristic.confidence,
                    llm_result.parsed.confidence,
                ),
                missing_facts=list(
                    dict.fromkeys(heuristic.missing_facts + llm_result.parsed.missing_facts)
                ),
                recommended_action=self._choose_action(heuristic, llm_result.parsed),
                rationale="{heuristic} | {llm}".format(
                    heuristic=heuristic.rationale,
                    llm=llm_result.parsed.rationale,
                ),
            )
            return merged, llm_result.usage
        except Exception:
            return heuristic, UsageRecord(
                model="verification-heuristic",
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            )

    def _heuristic_verification(
        self,
        answer: str,
        cited_chunk_ids: Sequence[str],
        retrieved_chunks: Sequence[Dict[str, Any]],
        tool_calls: Sequence[ToolCallRecord],
    ) -> VerificationResult:
        available_chunk_ids = {chunk["chunk_id"] for chunk in retrieved_chunks}
        citation_match_ratio = 0.0
        if cited_chunk_ids:
            matched = len([chunk_id for chunk_id in cited_chunk_ids if chunk_id in available_chunk_ids])
            citation_match_ratio = matched / max(len(cited_chunk_ids), 1)
        evidence_signal = 0.0
        if retrieved_chunks:
            evidence_signal += 0.45
        if tool_calls:
            evidence_signal += 0.35
        evidence_signal += 0.2 * citation_match_ratio
        grounded = evidence_signal >= 0.5
        confidence = confidence_from_signals(evidence_signal, min(len(answer.split()) / 120.0, 1.0))
        if confidence >= 0.72:
            action = "answer"
        elif retrieved_chunks:
            action = "retry_retrieval"
        else:
            action = "clarify"
        return VerificationResult(
            grounded=grounded,
            hallucination_risk="low" if confidence >= 0.72 else "medium" if confidence >= 0.45 else "high",
            confidence=confidence,
            missing_facts=[] if grounded else ["Answer needs stronger grounding or fresher evidence."],
            recommended_action=action,
            rationale="Heuristic grounding based on evidence presence, citations, and tool outputs.",
        )

    def _build_verification_prompt(
        self,
        query: str,
        answer: str,
        cited_chunk_ids: Sequence[str],
        retrieved_chunks: Sequence[Dict[str, Any]],
        tool_calls: Sequence[ToolCallRecord],
    ) -> str:
        chunks_block = "\n".join(
            [
                "[{chunk_id}] {title}: {text}".format(
                    chunk_id=chunk["chunk_id"],
                    title=chunk.get("title") or chunk.get("source"),
                    text=chunk.get("text", "")[:800],
                )
                for chunk in retrieved_chunks[:5]
            ]
        )
        tool_block = "\n".join(
            [
                "{name}: {output}".format(name=call.name, output=call.output)
                for call in tool_calls
            ]
        ) or "None"
        return (
            "Query: {query}\n"
            "Answer: {answer}\n"
            "Cited chunk ids: {chunk_ids}\n"
            "Retrieved evidence:\n{chunks}\n"
            "Tool outputs:\n{tools}"
        ).format(
            query=query,
            answer=answer,
            chunk_ids=", ".join(cited_chunk_ids) or "None",
            chunks=chunks_block or "None",
            tools=tool_block,
        )

    def _max_risk(self, left: str, right: str) -> str:
        ordering = {"low": 0, "medium": 1, "high": 2}
        return max((left, right), key=lambda item: ordering[item])

    def _choose_action(
        self,
        heuristic: VerificationResult,
        llm_result: VerificationResult,
    ) -> str:
        if "clarify" in {heuristic.recommended_action, llm_result.recommended_action}:
            return "clarify"
        if "retry_retrieval" in {heuristic.recommended_action, llm_result.recommended_action}:
            return "retry_retrieval"
        return "answer"
