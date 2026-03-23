from __future__ import annotations

from typing import Any, Dict, List

from app.db.repositories import Repository


class LongTermMemoryService:
    async def fetch_context(self, repository: Repository, session_id: str, query: str) -> Dict[str, Any]:
        recent = await repository.fetch_recent_memories(session_id=session_id, limit=5)
        similar = await repository.search_similar_memories(query=query, limit=3)
        return {
            "recent": [
                {
                    "query": record.query_text,
                    "answer_summary": record.answer_summary,
                }
                for record in recent
            ],
            "similar": [
                {
                    "query": record.query_text,
                    "answer_summary": record.answer_summary,
                    "score": round(score, 3),
                }
                for record, score in similar
            ],
        }

    async def persist_answer(
        self,
        repository: Repository,
        session_id: str,
        query: str,
        answer_summary: str,
        citations: List[Dict[str, Any]],
        metadata: Dict[str, Any],
    ) -> None:
        await repository.add_memory_record(
            session_id=session_id,
            query_text=query,
            answer_summary=answer_summary,
            citations_json={"citations": citations},
            metadata_json=metadata,
        )
