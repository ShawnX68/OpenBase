from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Dict, Optional

from ..config import Settings
from ..database import Database
from .rtsp_recorder import FrameCallback, RTSPCameraWorker

logger = logging.getLogger("openbase.nvr.manager")


class NVRManager:
    """Manages active RTSP camera workers and coordinates snapshot/clip exports."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        on_frame: Optional[FrameCallback] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.on_frame = on_frame
        self.workers: Dict[str, RTSPCameraWorker] = {}

    async def start_all(self) -> None:
        cameras = await self.db.list_cameras()
        for cam in cameras:
            if cam["source_type"] == "rtsp":
                await self.start_camera(cam)

    async def stop_all(self) -> None:
        await asyncio.gather(*(w.stop() for w in self.workers.values()), return_exceptions=True)
        self.workers.clear()

    async def start_camera(self, cam: Dict) -> None:
        cam_id = cam["id"]
        if cam_id in self.workers:
            await self.workers[cam_id].stop()
            del self.workers[cam_id]

        if cam["source_type"] != "rtsp" or not cam.get("enabled", True):
            return

        worker = RTSPCameraWorker(cam, self.settings, on_frame=self.on_frame)
        self.workers[cam_id] = worker
        await worker.start()

    async def stop_camera(self, cam_id: str) -> None:
        worker = self.workers.pop(cam_id, None)
        if worker:
            await worker.stop()

    def get_worker(self, cam_id: str) -> Optional[RTSPCameraWorker]:
        return self.workers.get(cam_id)

    def get_latest_snapshot(self, cam_id: str) -> Optional[bytes]:
        worker = self.workers.get(cam_id)
        if worker and worker.latest_jpeg:
            return worker.latest_jpeg
        return None

    def get_status(self, cam_id: str) -> Dict[str, Optional[str]]:
        worker = self.workers.get(cam_id)
        if not worker:
            return {"status": "idle", "last_seen": None}
        return {"status": worker.status, "last_seen": worker.last_seen}

    async def export_event_clip(self, cam_id: str, output_path: Path, post_roll_seconds: int = 10) -> Optional[Path]:
        worker = self.workers.get(cam_id)
        if not worker:
            return None
        return await worker.export_event_clip(output_path, post_roll_seconds=post_roll_seconds)
