from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import WebSocket

from .ai.pipeline import AIPipeline, build_event_summary
from .config import Settings, default_eufy_five_pack, load_seed_cameras
from .database import Database
from .eufy.ws_client import EufyBridgeClient
from .notifications import NotificationManager
from .nvr.manager import NVRManager
from .storage import StorageManager

logger = logging.getLogger("openbase.runtime")


class OpenBaseRuntime:
    """Central service container tying together DB, NVR, Eufy Bridge, Local AI, Storage, and Alerts."""

    def __init__(self, settings: Settings, start_background_services: bool = True) -> None:
        self.settings = settings
        self.start_background_services = start_background_services

        self.db = Database(settings.db_path)
        self.storage = StorageManager(settings, self.db)
        self.notifications = NotificationManager(settings, self.db)
        self.ai = AIPipeline(
            settings=settings,
            db=self.db,
            on_event_created=self._handle_ai_event_created,
            on_request_rtsp_clip=self._handle_rtsp_clip_request,
        )
        self.nvr = NVRManager(
            settings=settings,
            db=self.db,
            on_frame=self._handle_rtsp_frame,
        )
        self.eufy = EufyBridgeClient(
            settings=settings,
            db=self.db,
            on_eufy_event=self._handle_eufy_trigger,
            on_p2p_frame=self._handle_p2p_frame,
            on_clip_saved=self._handle_p2p_clip_saved,
        )
        self.eufy.on_stream_error = self._handle_stream_error
        self.eufy.on_device_updated = self._handle_device_updated

        self._ws_clients: Set[WebSocket] = set()

    async def start(self) -> None:
        self.settings.ensure_dirs()
        await self.db.connect()
        await self.notifications.load_persisted_settings()
        await self._seed_cameras_if_empty()

        if self.start_background_services:
            await self.storage.start()
            await self.ai.start()
            await self.nvr.start_all()
            await self.eufy.start()
        else:
            await self.storage.load_persisted_settings()
            await self.ai.reload_face_gallery()

    async def stop(self) -> None:
        await self.eufy.stop()
        await self.nvr.stop_all()
        await self.ai.stop()
        await self.storage.stop()
        await self.db.close()

    async def _seed_cameras_if_empty(self) -> None:
        existing = await self.db.list_cameras()
        if existing:
            return
        seeded = load_seed_cameras(self.settings.config_file)
        if not seeded:
            seeded = default_eufy_five_pack()
        for cam in seeded:
            try:
                await self.db.upsert_camera(cam)
            except Exception as exc:
                logger.warning("Failed seeding camera %s: %s", cam.get("id"), exc)

    # ------------------------------------------------------------------
    # Event & Stream Callbacks
    # ------------------------------------------------------------------
    async def _handle_rtsp_frame(self, camera_id: str, jpeg: bytes) -> None:
        await self.ai.enqueue_frame(camera_id, jpeg, force_ai=False)

    async def _handle_p2p_frame(self, camera_id: str, jpeg: bytes) -> None:
        # Doorbell frames are already triggered by Eufy motion/ring, so bypass motion pre-filter
        await self.ai.enqueue_frame(camera_id, jpeg, force_ai=True)

    async def _handle_stream_error(self, camera_id: str, message: str) -> None:
        await self.broadcast_ws({"type": "stream_error", "camera_id": camera_id, "message": message})

    async def _handle_device_updated(self, serial: str, info: Dict[str, Any]) -> None:
        cam = await self.db.get_camera_by_serial(serial)
        if not cam:
            return
        await self.broadcast_ws(
            {
                "type": "device_updated",
                "camera_id": cam["id"],
                "battery": info.get("battery"),
            }
        )

    async def _handle_eufy_trigger(self, payload: Dict[str, Any]) -> None:
        cam = payload["camera"]
        event_id = payload["event_id"]
        event_type = payload["event_type"]
        labels = [event_type] if event_type != "motion" else []

        summary = build_event_summary(cam["name"], event_type, labels, None)
        created = await self.db.create_event(
            {
                "id": event_id,
                "camera_id": cam["id"],
                "event_type": event_type,
                "labels": labels,
                "confidence": 1.0,
                "summary": summary,
                "source": "eufy_p2p",
                "metadata": {"eufy_event": payload.get("raw", {})},
            }
        )
        self.ai.register_p2p_event(cam["id"], event_id, ttl_seconds=float(cam.get("clip_seconds", 30) + 15))
        await self.broadcast_ws({"type": "event", "event": await self.format_event(created)})
        asyncio.create_task(self.notifications.notify_event(created, cam))

    async def _handle_p2p_clip_saved(self, camera_id: str, event_id: str, clip_path: Path, duration: float) -> None:
        rel = clip_path.relative_to(self.settings.data_dir).as_posix()
        size = clip_path.stat().st_size if clip_path.exists() else 0
        await self.db.register_recording(
            camera_id=camera_id,
            kind="clip",
            file_path=rel,
            size_bytes=size,
            duration_seconds=duration,
        )
        updated = await self.db.update_event(event_id, clip_file=rel, duration_seconds=duration)
        if updated:
            await self.broadcast_ws({"type": "event_updated", "event": await self.format_event(updated)})

    async def _handle_rtsp_clip_request(self, camera_id: str, event_id: str) -> None:
        clip_path = self.settings.clips_dir / f"{camera_id}_{event_id}.mp4"
        saved = await self.nvr.export_event_clip(camera_id, clip_path, post_roll_seconds=10)
        if saved and saved.exists():
            rel = saved.relative_to(self.settings.data_dir).as_posix()
            await self.db.register_recording(
                camera_id=camera_id,
                kind="clip",
                file_path=rel,
                size_bytes=saved.stat().st_size,
                duration_seconds=16.0,
            )
            updated = await self.db.update_event(event_id, clip_file=rel, duration_seconds=16.0)
            if updated:
                await self.broadcast_ws({"type": "event_updated", "event": await self.format_event(updated)})

    async def _handle_ai_event_created(self, event: Dict[str, Any]) -> None:
        cam = await self.db.get_camera(event["camera_id"])
        formatted = await self.format_event(event, cam)
        await self.broadcast_ws({"type": "event", "event": formatted})
        if cam:
            asyncio.create_task(self.notifications.notify_event(event, cam))

    # ------------------------------------------------------------------
    # Helpers for Formatting & WebSockets
    # ------------------------------------------------------------------
    async def format_event(self, ev: Dict[str, Any], cam: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if cam is None:
            cam = await self.db.get_camera(ev["camera_id"])
        return {
            "id": ev["id"],
            "camera_id": ev["camera_id"],
            "camera_name": cam["name"] if cam else ev["camera_id"],
            "event_type": ev["event_type"],
            "labels": ev.get("labels", []),
            "confidence": ev.get("confidence", 0.0),
            "face_id": ev.get("face_id"),
            "face_name": ev.get("face_name"),
            "face_similarity": ev.get("face_similarity"),
            "summary": ev.get("summary", ""),
            "snapshot_url": f"/media/{ev['snapshot_file']}" if ev.get("snapshot_file") else None,
            "clip_url": f"/media/{ev['clip_file']}" if ev.get("clip_file") else None,
            "duration_seconds": ev.get("duration_seconds"),
            "source": ev.get("source", "rtsp_ai"),
            "is_false_positive": bool(ev.get("is_false_positive", False)),
            "created_at": ev["created_at"],
            "metadata": ev.get("metadata", {}),
        }

    def format_camera(self, cam: Dict[str, Any]) -> Dict[str, Any]:
        cam_id = cam["id"]
        hls_playlist = self.settings.hls_dir / cam_id / "index.m3u8"
        hls_url = f"/media/hls/{cam_id}/index.m3u8" if hls_playlist.exists() else None

        if cam["source_type"] == "rtsp":
            st = self.nvr.get_status(cam_id)
            status = st["status"] if cam.get("rtsp_url") else "unconfigured"
            last_seen = st["last_seen"]
            battery = None
        else:
            serial = cam.get("eufy_serial", "")
            rt = self.eufy.get_device_runtime(serial) if serial else {"status": "unconfigured", "battery": None, "last_seen": None}
            status = rt["status"]
            last_seen = rt["last_seen"]
            battery = rt["battery"]

        if not cam.get("enabled", True):
            status = "disabled"

        return {
            **cam,
            "status": status,
            "battery": battery,
            "last_seen": last_seen,
            "hls_url": hls_url,
            "snapshot_url": f"/api/cameras/{cam_id}/snapshot",
        }

    async def register_ws(self, ws: WebSocket) -> None:
        await ws.accept()
        self._ws_clients.add(ws)

    def unregister_ws(self, ws: WebSocket) -> None:
        self._ws_clients.discard(ws)

    async def broadcast_ws(self, message: Dict[str, Any]) -> None:
        if not self._ws_clients:
            return
        text = json.dumps(message)
        dead: List[WebSocket] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)
