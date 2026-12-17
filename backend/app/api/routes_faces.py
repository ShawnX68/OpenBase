from __future__ import annotations

import asyncio
import uuid
from typing import Any, Dict, List

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from ..models import FaceCreate, FaceOut, FaceRename

router = APIRouter(prefix="/api/faces", tags=["faces"])


def _format_face(face: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": face["id"],
        "name": face["name"],
        "notes": face.get("notes", ""),
        "sample_count": face.get("sample_count", 0),
        "avatar_url": f"/media/{face['avatar_file']}" if face.get("avatar_file") else None,
        "created_at": face["created_at"],
        "last_seen_at": face.get("last_seen_at"),
    }


@router.get("", response_model=List[FaceOut])
async def list_faces(request: Request) -> List[Dict[str, Any]]:
    rt = request.app.state.runtime
    return [_format_face(f) for f in await rt.db.list_faces()]


@router.post("", response_model=FaceOut, status_code=201)
async def create_face_profile(payload: FaceCreate, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    face = await rt.db.create_face(name=payload.name, notes=payload.notes)
    return _format_face(face)


@router.post("/enroll", response_model=FaceOut, status_code=201)
async def enroll_face_photo(
    request: Request,
    name: str = Form(...),
    notes: str = Form(""),
    face_id: str = Form(""),
    photo: UploadFile = File(...),
) -> Dict[str, Any]:
    """
    Create a Familiar Face (or add another photo sample to an existing face_id),
    extract its 128-d SFace embedding, and immediately refresh the live AI gallery.
    """
    rt = request.app.state.runtime
    raw_bytes = await photo.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

    target_face = None
    if face_id:
        target_face = await rt.db.get_face(face_id)
        if not target_face:
            raise HTTPException(status_code=404, detail="Face profile not found")
    else:
        target_face = await rt.db.create_face(name=name, notes=notes)

    sample_file = f"faces/{target_face['id']}_{uuid.uuid4().hex[:8]}.jpg"
    sample_path = rt.settings.data_dir / sample_file
    sample_path.parent.mkdir(parents=True, exist_ok=True)

    if rt.ai.faces.is_ready:
        extracted = await asyncio.to_thread(rt.ai.faces.extract_primary_face, img)
        if extracted is None:
            if not face_id:
                await rt.db.delete_face(target_face["id"])
            raise HTTPException(
                status_code=422,
                detail="No clear face detected in this photo. Try a well-lit front-facing photo.",
            )
        aligned_crop, embedding = extracted
        await asyncio.to_thread(cv2.imwrite, str(sample_path), aligned_crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        await rt.db.add_face_embedding(target_face["id"], embedding, image_file=sample_file)
        await rt.ai.reload_face_gallery()
    else:
        # Save avatar even if ONNX models have not finished downloading yet
        await asyncio.to_thread(cv2.imwrite, str(sample_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        await rt.db.conn.execute(
            "UPDATE faces SET avatar_file = COALESCE(avatar_file, ?) WHERE id = ?",
            (sample_file, target_face["id"]),
        )
        await rt.db.conn.commit()

    refreshed = await rt.db.get_face(target_face["id"])
    assert refreshed is not None
    return _format_face(refreshed)


@router.post("/enroll-from-event/{event_id}", response_model=FaceOut)
async def enroll_face_from_event(
    event_id: str,
    request: Request,
    name: str = Form(...),
    face_id: str = Form(""),
) -> Dict[str, Any]:
    """Tag an unknown person directly from an AI Event snapshot (just like HomeBase BionicMind)."""
    rt = request.app.state.runtime
    ev = await rt.db.get_event(event_id)
    if not ev or not ev.get("snapshot_file"):
        raise HTTPException(status_code=404, detail="Event snapshot not found")

    meta = ev.get("metadata") or {}
    raw_rel = meta.get("raw_snapshot_file")
    snap_path = (rt.settings.data_dir / raw_rel) if raw_rel and (rt.settings.data_dir / raw_rel).exists() else (rt.settings.data_dir / ev["snapshot_file"])
    if not snap_path.exists():
        raise HTTPException(status_code=404, detail="Snapshot file missing on disk")

    img = cv2.imread(str(snap_path))
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode event snapshot")

    if not rt.ai.faces.is_ready:
        raise HTTPException(status_code=503, detail="Face recognition ONNX models are not loaded yet")

    person_bboxes = [
        d.get("bbox", [])
        for d in (meta.get("detections") or [])
        if isinstance(d, dict) and d.get("label") == "person" and len(d.get("bbox", [])) == 4
    ]
    extracted = await asyncio.to_thread(rt.ai.faces.extract_primary_face, img, person_bboxes or None)
    if extracted is None:
        raise HTTPException(status_code=422, detail="No clear face found in that event snapshot")

    aligned_crop, embedding = extracted
    if face_id:
        target = await rt.db.get_face(face_id)
        if not target:
            raise HTTPException(status_code=404, detail="Face profile not found")
    else:
        target = await rt.db.create_face(name=name)

    sample_file = f"faces/{target['id']}_{uuid.uuid4().hex[:8]}.jpg"
    sample_path = rt.settings.data_dir / sample_file
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(cv2.imwrite, str(sample_path), aligned_crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    await rt.db.add_face_embedding(target["id"], embedding, image_file=sample_file)
    await rt.ai.reload_face_gallery()

    await rt.db.update_event(event_id, face_id=target["id"], face_name=target["name"], face_similarity=1.0)
    refreshed = await rt.db.get_face(target["id"])
    assert refreshed is not None
    return _format_face(refreshed)


@router.patch("/{face_id}", response_model=FaceOut)
async def rename_face(face_id: str, payload: FaceRename, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    updated = await rt.db.rename_face(face_id, payload.name, payload.notes)
    if not updated:
        raise HTTPException(status_code=404, detail="Face profile not found")
    await rt.ai.reload_face_gallery()
    return _format_face(updated)


@router.delete("/{face_id}")
async def delete_face(face_id: str, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    ok = await rt.db.delete_face(face_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Face profile not found")
    await rt.ai.reload_face_gallery()
    return {"deleted": True, "id": face_id}
