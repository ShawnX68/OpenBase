from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request

from ..models import (
    EufyAuthVerifyRequest,
    NotificationSettingsOut,
    NotificationSettingsUpdate,
    SystemStatus,
)

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@router.get("/status", response_model=SystemStatus)
async def get_system_status(request: Request) -> SystemStatus:
    rt = request.app.state.runtime
    cams = await rt.db.list_cameras()
    formatted = [rt.format_camera(c) for c in cams]
    active = sum(1 for c in formatted if c["status"] in ("online", "recording", "streaming", "standby"))

    today_start = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z")
    events_today = await rt.db.count_events_since(today_start)
    faces = await rt.db.list_faces()

    return SystemStatus(
        hardware_profile=rt.settings.hardware_profile,
        ai_enabled=rt.settings.ai_enabled,
        ai_object_model_ready=rt.ai.detector.is_ready,
        ai_face_model_ready=rt.ai.faces.is_ready,
        eufy_bridge_connected=rt.eufy.ws_connected,
        eufy_driver_connected=rt.eufy.driver_connected,
        eufy_auth_required=rt.eufy.auth_required,
        eufy_captcha_id=rt.eufy.captcha_id,
        eufy_captcha_image=rt.eufy.captcha_image,
        eufy_discovered_count=len(rt.eufy.discovered_devices),
        cameras_total=len(cams),
        cameras_active=active,
        events_today=events_today,
        faces_enrolled=len(faces),
        server_time=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


@router.post("/eufy/verify-code")
async def submit_eufy_verify_code(payload: EufyAuthVerifyRequest, request: Request) -> Dict[str, Any]:
    """Submit user-entered Eufy email 2FA code to eufy-security-ws."""
    rt = request.app.state.runtime
    try:
        await rt.eufy.submit_verify_code(payload.code)
        return {"submitted": True}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/eufy/captcha")
async def submit_eufy_captcha(payload: EufyAuthVerifyRequest, request: Request) -> Dict[str, Any]:
    """Submit user-entered Eufy CAPTCHA answer to eufy-security-ws."""
    rt = request.app.state.runtime
    try:
        await rt.eufy.submit_captcha(payload.code, payload.captcha_id)
        return {"submitted": True}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/notifications", response_model=NotificationSettingsOut)
async def get_notification_settings(request: Request) -> NotificationSettingsOut:
    rt = request.app.state.runtime
    return rt.notifications.get_public_settings()


@router.patch("/notifications", response_model=NotificationSettingsOut)
async def update_notification_settings(
    payload: NotificationSettingsUpdate,
    request: Request,
) -> NotificationSettingsOut:
    rt = request.app.state.runtime
    return await rt.notifications.update_settings(payload)


@router.post("/notifications/test")
async def test_notifications(request: Request) -> Dict[str, Any]:
    rt = request.app.state.runtime
    channels = await rt.notifications.send_test()
    return {"sent_channels": channels}
