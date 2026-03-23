from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.dependencies import get_runtime
from app.schemas.api import HealthResponse
from app.services.runtime import AppRuntime

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_endpoint(runtime: AppRuntime = Depends(get_runtime)) -> HealthResponse:
    return await runtime.health()

