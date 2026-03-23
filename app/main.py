from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.api.routes.ingest import router as ingest_router
from app.api.routes.query import router as query_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.runtime import AppRuntime


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    runtime = AppRuntime(settings)
    await runtime.startup()
    app.state.runtime = runtime
    try:
        yield
    finally:
        await runtime.shutdown()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.include_router(health_router)
    app.include_router(ingest_router)
    app.include_router(query_router)
    return app


app = create_app()
