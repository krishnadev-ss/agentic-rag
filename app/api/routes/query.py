from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.dependencies import get_runtime
from app.schemas.api import QueryRequest, QueryResponse
from app.services.runtime import AppRuntime

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    runtime: AppRuntime = Depends(get_runtime),
):
    if request.stream:
        return StreamingResponse(
            runtime.stream_query(request),
            media_type="text/event-stream",
        )
    return await runtime.query(request)

