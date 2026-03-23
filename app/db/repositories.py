from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Type

from sqlalchemy import Select, and_, asc, desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.utils import normalize_query
from app.db.models import CustomerOrder, DocumentRecord, MemoryRecord, QueryRun
from app.schemas.llm import DatabaseFilter, DatabaseSort


MODEL_BY_TABLE: Mapping[str, Type[Any]] = {
    "customer_orders": CustomerOrder,
    "document_records": DocumentRecord,
    "memory_records": MemoryRecord,
    "query_runs": QueryRun,
}


class Repository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def seed_orders(self) -> None:
        existing = await self.session.scalar(select(CustomerOrder.id).limit(1))
        if existing is not None:
            return

        self.session.add_all(
            [
                CustomerOrder(
                    order_id="ORD-1001",
                    customer_id="CUST-ALPHA",
                    status="delivered",
                    total_amount=3499.0,
                    tracking_id="TRK-ALPHA-01",
                ),
                CustomerOrder(
                    order_id="ORD-1002",
                    customer_id="CUST-BETA",
                    status="in_transit",
                    total_amount=1299.0,
                    tracking_id="TRK-BETA-44",
                ),
                CustomerOrder(
                    order_id="ORD-1003",
                    customer_id="CUST-GAMMA",
                    status="awaiting_dispatch",
                    total_amount=799.0,
                    tracking_id=None,
                ),
            ]
        )

    async def get_document_by_checksum(self, checksum: str) -> Optional[DocumentRecord]:
        return await self.session.scalar(
            select(DocumentRecord).where(DocumentRecord.checksum == checksum)
        )

    async def add_document(
        self,
        source_path: str,
        title: str,
        checksum: str,
        chunk_count: int,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> DocumentRecord:
        record = DocumentRecord(
            source_path=source_path,
            title=title,
            checksum=checksum,
            chunk_count=chunk_count,
            metadata_json=metadata_json or {},
        )
        self.session.add(record)
        await self.session.flush()
        return record

    async def list_documents(self) -> List[DocumentRecord]:
        result = await self.session.scalars(select(DocumentRecord).order_by(DocumentRecord.created_at))
        return list(result.all())

    async def add_query_run(
        self,
        query_id: str,
        session_id: str,
        user_query: str,
        intent: str,
        route: str,
        final_answer: str,
        confidence: float,
        latency_ms: float,
        token_usage_json: Dict[str, Any],
        trace_json: Dict[str, Any],
    ) -> QueryRun:
        query_run = QueryRun(
            id=query_id,
            session_id=session_id,
            user_query=user_query,
            intent=intent,
            route=route,
            final_answer=final_answer,
            confidence=confidence,
            latency_ms=latency_ms,
            token_usage_json=token_usage_json,
            trace_json=trace_json,
        )
        self.session.add(query_run)
        await self.session.flush()
        return query_run

    async def add_memory_record(
        self,
        session_id: str,
        query_text: str,
        answer_summary: str,
        citations_json: Optional[Dict[str, Any]] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> MemoryRecord:
        record = MemoryRecord(
            session_id=session_id,
            query_text=query_text,
            normalized_query=normalize_query(query_text),
            answer_summary=answer_summary,
            citations_json=citations_json or {},
            metadata_json=metadata_json or {},
        )
        self.session.add(record)
        await self.session.flush()
        return record

    async def fetch_recent_memories(self, session_id: str, limit: int = 5) -> List[MemoryRecord]:
        result = await self.session.scalars(
            select(MemoryRecord)
            .where(MemoryRecord.session_id == session_id)
            .order_by(desc(MemoryRecord.created_at))
            .limit(limit)
        )
        return list(result.all())

    async def search_similar_memories(
        self,
        query: str,
        limit: int = 3,
    ) -> List[Tuple[MemoryRecord, float]]:
        records = list(
            (
                await self.session.scalars(
                    select(MemoryRecord).order_by(desc(MemoryRecord.created_at)).limit(100)
                )
            ).all()
        )
        query_terms = set(normalize_query(query).split())
        scored = []
        for record in records:
            memory_terms = set(record.normalized_query.split())
            overlap = len(query_terms & memory_terms)
            score = overlap / max(len(query_terms), 1)
            if score > 0:
                scored.append((record, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    async def query_table(
        self,
        table: str,
        columns: Sequence[str],
        filters: Sequence[DatabaseFilter],
        sort: Sequence[DatabaseSort],
        limit: int,
    ) -> List[Dict[str, Any]]:
        model = MODEL_BY_TABLE[table]
        selected_columns = self._resolve_columns(model, columns)
        stmt: Select[Any] = select(*selected_columns)
        where_clauses = self._build_filters(model, filters)
        if where_clauses:
            stmt = stmt.where(and_(*where_clauses))
        for sort_item in sort:
            column = getattr(model, sort_item.column)
            stmt = stmt.order_by(asc(column) if sort_item.direction == "asc" else desc(column))
        stmt = stmt.limit(limit)

        result = await self.session.execute(stmt)
        rows = result.all()
        serialized_rows = []
        for row in rows:
            mapping = row._mapping
            serialized_rows.append(dict(mapping))
        return serialized_rows

    def _resolve_columns(self, model: Type[Any], requested: Sequence[str]) -> List[Any]:
        if not requested:
            return list(model.__table__.columns)
        return [getattr(model, column_name) for column_name in requested]

    def _build_filters(
        self,
        model: Type[Any],
        filters: Sequence[DatabaseFilter],
    ) -> List[Any]:
        clauses = []
        for filter_item in filters:
            column = getattr(model, filter_item.column)
            operator = filter_item.operator
            value = filter_item.value
            if operator == "eq":
                clauses.append(column == value)
            elif operator == "neq":
                clauses.append(column != value)
            elif operator == "gt":
                clauses.append(column > value)
            elif operator == "gte":
                clauses.append(column >= value)
            elif operator == "lt":
                clauses.append(column < value)
            elif operator == "lte":
                clauses.append(column <= value)
            elif operator == "ilike":
                clauses.append(column.ilike(str(value)))
            elif operator == "in":
                if isinstance(value, (list, tuple, set)):
                    clauses.append(column.in_(list(value)))
                else:
                    clauses.append(column.in_([value]))
        return clauses
