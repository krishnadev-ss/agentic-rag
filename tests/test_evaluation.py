from __future__ import annotations

import pytest

from app.evaluation.service import EvaluationService
from app.llm.mock_provider import MockLLMProvider
from app.schemas.api import ToolCallRecord


class SettingsStub:
    verifier_model = "mock"


@pytest.mark.asyncio
async def test_evaluation_service_prefers_grounded_answers():
    service = EvaluationService(SettingsStub(), MockLLMProvider())
    verification, usage = await service.verify(
        query="What is the enterprise P1 response target?",
        answer="Enterprise customers have a 1 hour response target for P1 incidents.",
        cited_chunk_ids=["chunk-1"],
        retrieved_chunks=[
            {
                "chunk_id": "chunk-1",
                "source": "data/sample_docs/company_handbook.md",
                "title": "company_handbook.md",
                "score": 0.87,
                "text": "Enterprise: 24x7 support and a 1 hour response target for P1 incidents.",
            }
        ],
        tool_calls=[],
    )
    assert verification.grounded is True
    assert verification.confidence >= 0.7
    assert usage.model in {"mock", "verification-heuristic"}

