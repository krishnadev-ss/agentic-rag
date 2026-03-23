from __future__ import annotations

from pathlib import Path
from typing import List
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.core.dependencies import get_runtime
from app.schemas.api import IngestResponse
from app.services.runtime import AppRuntime

router = APIRouter(tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(
    files: List[UploadFile] = File(...),
    runtime: AppRuntime = Depends(get_runtime),
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")

    upload_dir = Path("data/uploads") / str(uuid4())
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_paths = []
    for file in files:
        destination = upload_dir / file.filename
        payload = await file.read()
        destination.write_bytes(payload)
        stored_paths.append(destination)

    return await runtime.ingest_paths(stored_paths)

