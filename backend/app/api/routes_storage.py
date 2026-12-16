from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query, Request

from ..models import RecordingOut, StorageSettingsUpdate, StorageStats

router = APIRouter(prefix="/api/storage", tags=["storage"])


@router.get("/stats", response_model=StorageStats)
async def get_storage_stats(request: Request) -> StorageStats:
    rt = request.app.state.runtime
    return rt.storage.get_stats()


@router.patch("/settings", response_model=StorageStats)
async def update_storage_settings(payload: StorageSettingsUpdate, request: Request) -> StorageStats:
    rt = request.app.state.runtime
    await rt.storage.update_settings(
        max_storage_gb=payload.max_storage_gb,
        retention_days=payload.retention_days,
    )
    return rt.storage.get_stats()


@router.post("/cleanup")
async def run_storage_cleanup(request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    await rt.storage.sync_recordings_index()
    res = await rt.storage.enforce_retention()
    return {**res, "stats": rt.storage.get_stats().model_dump()}


@router.get("/recordings", response_model=List[RecordingOut])
async def list_recordings(
    request: Request,
    camera_id: Optional[str] = None,
    kind: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=300),
) -> List[Dict[str, Any]]:
    rt = request.app.state.runtime
    await rt.storage.sync_recordings_index()
    cams = {c["id"]: c["name"] for c in await rt.db.list_cameras()}
    rows = await rt.db.list_recordings(camera_id=camera_id, kind=kind, limit=limit)
    return [
        {
            "id": r["id"],
            "camera_id": r["camera_id"],
            "camera_name": cams.get(r["camera_id"], r["camera_id"]),
            "kind": r["kind"],
            "file_path": r["file_path"],
            "url": f"/media/{r['file_path']}",
            "size_bytes": r["size_bytes"],
            "duration_seconds": r["duration_seconds"],
            "started_at": r["started_at"],
        }
        for r in rows
    ]
