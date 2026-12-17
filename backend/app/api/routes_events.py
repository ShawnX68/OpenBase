from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from ..models import EventOut

router = APIRouter(prefix="/api/events", tags=["events"])


@router.get("", response_model=List[EventOut])
async def list_events(
    request: Request,
    camera_id: Optional[str] = None,
    event_type: Optional[str] = None,
    face_id: Optional[str] = None,
    include_false_positives: bool = False,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> List[Dict[str, Any]]:
    rt = request.app.state.runtime
    cams = {c["id"]: c for c in await rt.db.list_cameras()}
    rows = await rt.db.list_events(
        camera_id=camera_id,
        event_type=event_type,
        face_id=face_id,
        include_false_positives=include_false_positives,
        limit=limit,
        offset=offset,
    )
    return [await rt.format_event(r, cams.get(r["camera_id"])) for r in rows]


@router.get("/{event_id}", response_model=EventOut)
async def get_event(event_id: str, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    ev = await rt.db.get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found")
    return await rt.format_event(ev)


@router.post("/{event_id}/false-positive", response_model=EventOut)
async def toggle_false_positive(event_id: str, request: Request, value: bool = True) -> Dict[str, Any]:
    rt = request.app.state.runtime
    updated = await rt.db.update_event(event_id, is_false_positive=value)
    if not updated:
        raise HTTPException(status_code=404, detail="Event not found")
    return await rt.format_event(updated)


@router.delete("/{event_id}")
async def delete_event(event_id: str, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    ev = await rt.db.delete_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found")

    meta = ev.get("metadata") or {}
    for rel in (ev.get("snapshot_file"), ev.get("clip_file"), meta.get("raw_snapshot_file")):
        if rel:
            fpath = rt.settings.data_dir / rel
            fpath.unlink(missing_ok=True)
            await rt.db.delete_recording_by_path(rel)

    return {"deleted": True, "id": event_id}
