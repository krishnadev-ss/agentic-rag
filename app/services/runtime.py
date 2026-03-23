from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import redis.asyncio as redis

from app.agent.workflow import AgentWorkflow
from app.core.config import Settings
from app.core.logging import get_logger
from app.core.utils import normalize_query, stable_hash
from app.db.repositories import Repository
from app.db.session import DatabaseManager
from app.evaluation.service import EvaluationService
from app.llm.factory import build_llm_provider
from app.memory.long_term import LongTermMemoryService
from app.memory.session import SessionMemoryService
from app.retrieval.pipeline import RetrievalService
from app.retrieval.vector_store import VectorStoreManager
from app.schemas.api import DependencyStatus, HealthResponse, IngestResponse, QueryRequest, QueryResponse
from app.tools.registry import ToolRegistry


class AppRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.logger = get_logger(__name__)
        self.db_manager = DatabaseManager(settings.postgres_dsn)
        self.redis = redis.from_url(settings.redis_url, decode_responses=True)
        self.session_memory = SessionMemoryService(self.redis, settings.session_ttl_seconds)
        self.long_term_memory = LongTermMemoryService()
        self.llm_provider = build_llm_provider(settings)
        self.vector_store = VectorStoreManager(settings)
        self.retrieval_service = RetrievalService(settings, self.llm_provider, self.vector_store)
        self.evaluation_service = EvaluationService(settings, self.llm_provider)
        self.tool_registry = ToolRegistry()
        self.workflow = AgentWorkflow(
            settings=settings,
            db_manager=self.db_manager,
            llm_provider=self.llm_provider,
            retrieval_service=self.retrieval_service,
            evaluation_service=self.evaluation_service,
            session_memory=self.session_memory,
            long_term_memory=self.long_term_memory,
            tool_registry=self.tool_registry,
        )

    async def startup(self) -> None:
        await self.db_manager.create_schema()
        async with self.db_manager.session() as session:
            await Repository(session).seed_orders()
        await self.vector_store.initialize()
        if self.settings.auto_ingest_sample_data:
            sample_dir = Path("data/sample_docs")
            if sample_dir.exists():
                await self.ingest_paths(list(sample_dir.glob("*.*")))

    async def shutdown(self) -> None:
        close_method = getattr(self.redis, "aclose", None) or getattr(self.redis, "close")
        await close_method()
        await self.db_manager.shutdown()

    async def query(self, request: QueryRequest) -> QueryResponse:
        cache_key = self._cache_key(request.query, request.session_id)
        cached_response = await self.session_memory.get_cached_response(cache_key) if cache_key else None
        if cached_response:
            cached_response["cached"] = True
            return QueryResponse.model_validate(cached_response)

        initial_state = await self.workflow.build_initial_state(request)
        final_state = await self.workflow.run(initial_state)
        response = self.workflow.build_response(final_state)
        if cache_key:
            await self.session_memory.cache_response(
                cache_key,
                response.model_dump(mode="json"),
                ttl_seconds=self.settings.cache_ttl_seconds,
            )
        return response

    async def stream_query(self, request: QueryRequest):
        cache_key = self._cache_key(request.query, request.session_id)
        cached_response = await self.session_memory.get_cached_response(cache_key) if cache_key else None
        if cached_response:
            yield self._sse("final", cached_response)
            return

        initial_state = await self.workflow.build_initial_state(request)
        final_values: Optional[Dict[str, Any]] = None
        async for chunk in self.workflow.stream(initial_state):
            if isinstance(chunk, tuple):
                mode, payload = chunk
            else:
                mode, payload = "updates", chunk
            if mode == "updates":
                yield self._sse("step", payload)
            elif mode == "values":
                final_values = payload

        if final_values is None:
            raise RuntimeError("Streaming execution finished without a final state.")

        response = self.workflow.build_response(final_values)
        if cache_key:
            await self.session_memory.cache_response(
                cache_key,
                response.model_dump(mode="json"),
                ttl_seconds=self.settings.cache_ttl_seconds,
            )
        yield self._sse("final", response.model_dump(mode="json"))

    async def ingest_paths(self, paths: Sequence[Path]) -> IngestResponse:
        async with self.db_manager.session() as session:
            repository = Repository(session)
            result = await self.retrieval_service.ingest_paths(paths, repository)
        await self.session_memory.clear_response_cache()
        return IngestResponse.model_validate(result)

    async def health(self) -> HealthResponse:
        dependencies: List[DependencyStatus] = []
        postgres_ok = await self._safe_check(self.db_manager.healthcheck)
        redis_ok = await self._safe_check(self.session_memory.healthcheck)
        llm_ok = await self._safe_check(self.llm_provider.healthcheck)

        dependencies.append(
            DependencyStatus(name="postgres", healthy=postgres_ok, detail="async SQLAlchemy store")
        )
        dependencies.append(
            DependencyStatus(name="redis", healthy=redis_ok, detail="session memory and cache")
        )
        dependencies.append(
            DependencyStatus(
                name="llm_provider",
                healthy=llm_ok,
                detail=self.settings.llm_provider,
            )
        )
        dependencies.append(
            DependencyStatus(
                name="vector_store",
                healthy=True,
                detail=self.settings.vector_store_backend,
            )
        )

        return HealthResponse(
            status="ok" if all(item.healthy for item in dependencies) else "degraded",
            app_name=self.settings.app_name,
            environment=self.settings.app_env,
            vector_store_backend=self.settings.vector_store_backend,
            dependencies=dependencies,
        )

    async def _safe_check(self, operation) -> bool:
        try:
            return bool(await operation())
        except Exception:
            return False

    def _cache_key(self, query: str, session_id: Optional[str]) -> Optional[str]:
        if not session_id:
            return None
        return stable_hash(normalize_query(query), session_id)

    def _sse(self, event: str, payload: Dict[str, Any]) -> str:
        return "event: {event}\ndata: {payload}\n\n".format(
            event=event,
            payload=json.dumps(payload, default=str),
        )
