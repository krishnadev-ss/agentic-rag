from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Sequence


INTENT_SYSTEM_PROMPT = (
    "You classify enterprise user requests for an agentic RAG system. "
    "Decide whether retrieval or tools are likely required."
)

PLAN_SYSTEM_PROMPT = (
    "You create concise execution plans for a LangGraph agent. "
    "Prefer the minimal reliable set of steps."
)

REASON_SYSTEM_PROMPT = (
    "You are the decision-making node in a production agent. "
    "Use retrieved evidence and tool outputs when available. "
    "If facts are missing, ask for retrieval or clarification instead of guessing."
)

FINAL_ANSWER_SYSTEM_PROMPT = (
    "You generate the final response for a production RAG system. "
    "Stay grounded, concise, and actionable."
)


def build_intent_prompt(query: str, session_context: Sequence[str]) -> str:
    return (
        "User query: {query}\n"
        "Recent session context:\n{session_context}"
    ).format(
        query=query,
        session_context="\n".join(session_context[-6:]) or "None",
    )


def build_plan_prompt(
    query: str,
    intent: str,
    should_retrieve: bool,
    likely_tools: Sequence[str],
    session_context: Sequence[str],
    long_term_context: Dict[str, Any],
) -> str:
    return (
        "Query: {query}\n"
        "Intent: {intent}\n"
        "Classifier said retrieval likely: {should_retrieve}\n"
        "Likely tools: {likely_tools}\n"
        "Recent session context:\n{session_context}\n"
        "Long-term memory:\n{long_term_context}\n"
        "Create a concise plan."
    ).format(
        query=query,
        intent=intent,
        should_retrieve=should_retrieve,
        likely_tools=", ".join(likely_tools) or "None",
        session_context="\n".join(session_context[-6:]) or "None",
        long_term_context=json.dumps(long_term_context, indent=2),
    )


def build_reason_prompt(
    query: str,
    plan: Dict[str, Any],
    retrieved_chunks: Sequence[Dict[str, Any]],
    tool_calls: Sequence[Dict[str, Any]],
    session_context: Sequence[str],
    long_term_context: Dict[str, Any],
    tool_descriptions: Sequence[Dict[str, Any]],
) -> str:
    retrieval_block = "\n".join(
        [
            "[{chunk_id}] {title} ({source}) score={score}\n{text}".format(
                chunk_id=chunk["chunk_id"],
                title=chunk.get("title") or "Untitled",
                source=chunk.get("source") or "unknown",
                score=chunk.get("score", 0.0),
                text=chunk.get("text", "")[:800],
            )
            for chunk in retrieved_chunks[:5]
        ]
    ) or "No retrieval results."
    tool_block = json.dumps(tool_calls, indent=2) if tool_calls else "No tool results yet."
    return (
        "Query: {query}\n"
        "Plan:\n{plan}\n"
        "Retrieved evidence:\n{retrieval_block}\n"
        "Tool call history:\n{tool_block}\n"
        "Recent session context:\n{session_context}\n"
        "Long-term memory:\n{long_term_context}\n"
        "Available tools:\n{tools}\n"
        "Return the next best action."
    ).format(
        query=query,
        plan=json.dumps(plan, indent=2),
        retrieval_block=retrieval_block,
        tool_block=tool_block,
        session_context="\n".join(session_context[-6:]) or "None",
        long_term_context=json.dumps(long_term_context, indent=2),
        tools=json.dumps(tool_descriptions, indent=2),
    )


def build_final_answer_prompt(
    query: str,
    answer_draft: str,
    retrieved_chunks: Sequence[Dict[str, Any]],
    tool_calls: Sequence[Dict[str, Any]],
) -> str:
    evidence = "\n".join(
        [
            "[{chunk_id}] {text}".format(
                chunk_id=chunk["chunk_id"],
                text=chunk.get("text", "")[:500],
            )
            for chunk in retrieved_chunks[:5]
        ]
    ) or "No retrieved evidence."
    return (
        "Question: {query}\n"
        "Draft answer: {answer_draft}\n"
        "Retrieved evidence:\n{evidence}\n"
        "Tool outputs:\n{tool_calls}\n"
        "Return the final answer and cite only chunk ids that are truly used."
    ).format(
        query=query,
        answer_draft=answer_draft,
        evidence=evidence,
        tool_calls=json.dumps(tool_calls, indent=2) if tool_calls else "None",
    )

