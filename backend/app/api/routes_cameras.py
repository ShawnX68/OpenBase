from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request, Response

from ..models import CameraCreate, CameraOut, CameraUpdate, PTZRequest

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


@router.get("", response_model=List[CameraOut])
async def list_cameras(request: Request) -> List[Dict[str, Any]]:
    rt = request.app.state.runtime
    cams = await rt.db.list_cameras()
    return [rt.format_camera(c) for c in cams]


@router.get("/eufy/discovered")
async def list_discovered_eufy(request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    devices = await rt.eufy.refresh_devices()
    return {
        "bridge_connected": rt.eufy.ws_connected,
        "driver_connected": rt.eufy.driver_connected,
        "devices": devices,
    }


@router.post("", response_model=CameraOut, status_code=201)
async def create_camera(payload: CameraCreate, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    saved = await rt.db.upsert_camera(payload.model_dump())
    if saved["source_type"] == "rtsp" and rt.start_background_services:
        await rt.nvr.start_camera(saved)
    return rt.format_camera(saved)


@router.patch("/{camera_id}", response_model=CameraOut)
async def update_camera(camera_id: str, payload: CameraUpdate, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    existing = await rt.db.get_camera(camera_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Camera not found")

    merged = {**existing, **payload.model_dump(exclude_none=True)}
    saved = await rt.db.upsert_camera(merged)

    if rt.start_background_services:
        if saved["source_type"] == "rtsp" and saved["enabled"] and saved["rtsp_url"]:
            await rt.nvr.start_camera(saved)
        else:
            await rt.nvr.stop_camera(camera_id)

    return rt.format_camera(saved)


@router.delete("/{camera_id}")
async def delete_camera(camera_id: str, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    await rt.nvr.stop_camera(camera_id)
    deleted = await rt.db.delete_camera(camera_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"deleted": True, "id": camera_id}


@router.get("/{camera_id}/snapshot")
async def get_camera_snapshot(camera_id: str, request: Request) -> Response:
    rt = request.app.state.runtime
    cam = await rt.db.get_camera(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    jpeg = None
    if cam["source_type"] == "rtsp":
        jpeg = rt.nvr.get_latest_snapshot(camera_id)
    elif cam.get("eufy_serial"):
        jpeg = rt.eufy.get_latest_snapshot(cam["eufy_serial"])

    # Fallback to most recent event snapshot for this camera
    if jpeg is None:
        recent = await rt.db.list_events(camera_id=camera_id, limit=1)
        if recent and recent[0].get("snapshot_file"):
            fpath = rt.settings.data_dir / recent[0]["snapshot_file"]
            if fpath.exists():
                jpeg = fpath.read_bytes()

    if jpeg is None:
        raise HTTPException(status_code=404, detail="No snapshot available yet")

    return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/{camera_id}/live/start")
async def start_p2p_live(camera_id: str, request: Request, duration: int = 60) -> Dict[str, Any]:
    """Wake a battery Eufy device (e.g., Video Doorbell C30) for on-demand live streaming."""
    rt = request.app.state.runtime
    cam = await rt.db.get_camera(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if cam["source_type"] != "eufy_p2p":
        return {"started": True, "hls_url": f"/media/hls/{camera_id}/index.m3u8"}
    if not cam.get("eufy_serial"):
        raise HTTPException(status_code=400, detail="Bind the Eufy serial number for this doorbell first")

    ok = await rt.eufy.start_p2p_stream(
        serial=cam["eufy_serial"],
        camera_id=camera_id,
        duration_seconds=max(10, min(duration, 180)),
    )
    if not ok:
        raise HTTPException(status_code=503, detail="Unable to wake Eufy P2P stream (check bridge connection)")
    return {"started": True, "camera_id": camera_id, "hls_url": f"/media/hls/{camera_id}/index.m3u8"}


@router.post("/{camera_id}/live/stop")
async def stop_p2p_live(camera_id: str, request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    cam = await rt.db.get_camera(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if cam.get("eufy_serial"):
        await rt.eufy.stop_p2p_stream(cam["eufy_serial"])
    return {"stopped": True, "camera_id": camera_id}


@router.post("/{camera_id}/ptz")
async def control_ptz(camera_id: str, payload: PTZRequest, request: Request) -> Dict[str, Any]:
    """Pan & Tilt control for Indoor Cam Pan & Tilt 2K via Eufy bridge."""
    rt = request.app.state.runtime
    cam = await rt.db.get_camera(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if not cam.get("ptz_capable"):
        raise HTTPException(status_code=400, detail="Camera is not marked as Pan & Tilt capable")
    if not cam.get("eufy_serial"):
        raise HTTPException(status_code=400, detail="Set this camera's Eufy serial number to enable Pan & Tilt")
    try:
        await rt.eufy.pan_and_tilt(cam["eufy_serial"], payload.direction)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PTZ command failed: {exc}")
    return {"ok": True, "direction": payload.direction}
