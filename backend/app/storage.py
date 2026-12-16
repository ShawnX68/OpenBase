from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import Settings
from .database import Database
from .models import StorageStats

logger = logging.getLogger("openbase.storage")


def _dir_size_and_files(root: Path, suffixes: Tuple[str, ...] = ()) -> Tuple[int, List[Tuple[Path, float, int]]]:
    """Return total bytes and list of (path, mtime, size) sorted oldest-first."""
    total = 0
    files: List[Tuple[Path, float, int]] = []
    if not root.exists():
        return 0, []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if suffixes and not fname.lower().endswith(suffixes):
                continue
            fpath = Path(dirpath) / fname
            try:
                st = fpath.stat()
                total += st.st_size
                files.append((fpath, st.st_mtime, st.st_size))
            except OSError:
                continue
    files.sort(key=lambda item: item[1])
    return total, files


class StorageManager:
    """Manages central recordings storage, quota caps, and age-based retention cleanup."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.max_storage_gb: float = settings.max_storage_gb
        self.retention_days: int = settings.retention_days
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    async def load_persisted_settings(self) -> None:
        saved_gb = await self.db.get_setting("max_storage_gb")
        saved_days = await self.db.get_setting("retention_days")
        if saved_gb is not None:
            try:
                self.max_storage_gb = float(saved_gb)
            except ValueError:
                pass
        if saved_days is not None:
            try:
                self.retention_days = int(saved_days)
            except ValueError:
                pass

    async def update_settings(
        self,
        max_storage_gb: Optional[float] = None,
        retention_days: Optional[int] = None,
    ) -> None:
        if max_storage_gb is not None:
            self.max_storage_gb = max_storage_gb
            await self.db.set_setting("max_storage_gb", str(max_storage_gb))
        if retention_days is not None:
            self.retention_days = retention_days
            await self.db.set_setting("retention_days", str(retention_days))

    async def start(self) -> None:
        await self.load_persisted_settings()
        self._stop_event.clear()
        self._task = asyncio.create_task(self._retention_loop(), name="storage-retention")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _retention_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.sync_recordings_index()
                await self.enforce_retention()
            except Exception as exc:
                logger.warning("Storage maintenance error: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=300)
            except asyncio.TimeoutError:
                continue

    def get_stats(self) -> StorageStats:
        rec_bytes, rec_files = _dir_size_and_files(self.settings.recordings_dir, (".mp4", ".mkv", ".ts"))
        clip_bytes, clip_files = _dir_size_and_files(self.settings.clips_dir, (".mp4", ".mkv"))
        snap_bytes, _ = _dir_size_and_files(self.settings.snapshots_dir, (".jpg", ".jpeg", ".png"))
        face_bytes, _ = _dir_size_and_files(self.settings.faces_dir, (".jpg", ".jpeg", ".png"))

        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(self.settings.data_dir)

        return StorageStats(
            recordings_bytes=rec_bytes,
            clips_bytes=clip_bytes,
            snapshots_bytes=snap_bytes,
            faces_bytes=face_bytes,
            total_used_bytes=rec_bytes + clip_bytes + snap_bytes + face_bytes,
            max_storage_bytes=int(self.max_storage_gb * (1024 ** 3)),
            disk_total_bytes=usage.total,
            disk_free_bytes=usage.free,
            retention_days=self.retention_days,
            recording_count=len(rec_files),
            clip_count=len(clip_files),
        )

    async def sync_recordings_index(self) -> int:
        """Scan recordings/ and clips/ directories and register any new MP4 files."""
        added = 0
        for kind, root in (("continuous", self.settings.recordings_dir), ("clip", self.settings.clips_dir)):
            if not root.exists():
                continue
            _, files = _dir_size_and_files(root, (".mp4",))
            for fpath, mtime, size in files:
                if size < 1024:
                    continue
                rel = fpath.relative_to(self.settings.data_dir).as_posix()
                # Infer camera_id from recordings/<camera_id>/<file>.mp4 or clips/<camera_id>_<event>.mp4
                parts = fpath.relative_to(root).parts
                if len(parts) >= 2:
                    cam_id = parts[0]
                else:
                    cam_id = fpath.stem.split("_")[0] if "_" in fpath.stem else "unknown"
                started_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                await self.db.register_recording(
                    camera_id=cam_id,
                    kind=kind,
                    file_path=rel,
                    size_bytes=size,
                    started_at=started_iso,
                )
                added += 1
        return added

    async def enforce_retention(self) -> Dict[str, int]:
        """
        Enforce age retention and disk quota:
        1. Delete continuous segments & clips older than `retention_days`.
        2. If still over `max_storage_gb`, prune oldest continuous 24/7 segments first,
           then oldest event clips (protecting enrolled face images).
        """
        deleted_files = 0
        freed_bytes = 0
        now = time.time()
        cutoff = now - (self.retention_days * 86400)

        rec_bytes, rec_files = _dir_size_and_files(self.settings.recordings_dir, (".mp4", ".mkv", ".ts"))
        clip_bytes, clip_files = _dir_size_and_files(self.settings.clips_dir, (".mp4", ".mkv"))
        snap_bytes, snap_files = _dir_size_and_files(self.settings.snapshots_dir, (".jpg", ".jpeg", ".png"))

        async def _remove(path: Path, size: int) -> None:
            nonlocal deleted_files, freed_bytes
            try:
                rel = path.relative_to(self.settings.data_dir).as_posix()
                path.unlink(missing_ok=True)
                await self.db.delete_recording_by_path(rel)
                deleted_files += 1
                freed_bytes += size
            except OSError:
                pass

        # Pass 1: Age-based deletion
        remaining_recs: List[Tuple[Path, float, int]] = []
        for fpath, mtime, size in rec_files:
            if mtime < cutoff:
                await _remove(fpath, size)
                rec_bytes -= size
            else:
                remaining_recs.append((fpath, mtime, size))

        remaining_clips: List[Tuple[Path, float, int]] = []
        for fpath, mtime, size in clip_files:
            if mtime < cutoff:
                await _remove(fpath, size)
                clip_bytes -= size
            else:
                remaining_clips.append((fpath, mtime, size))

        for fpath, mtime, size in snap_files:
            if mtime < cutoff:
                await _remove(fpath, size)
                snap_bytes -= size

        # Pass 2: Quota-based deletion (continuous segments first, then event clips)
        max_bytes = int(self.max_storage_gb * (1024 ** 3))
        total_bytes = max(0, rec_bytes) + max(0, clip_bytes) + max(0, snap_bytes)

        if total_bytes > max_bytes:
            for fpath, _, size in remaining_recs:
                if total_bytes <= max_bytes:
                    break
                await _remove(fpath, size)
                total_bytes -= size

        if total_bytes > max_bytes:
            for fpath, _, size in remaining_clips:
                if total_bytes <= max_bytes:
                    break
                await _remove(fpath, size)
                total_bytes -= size

        if deleted_files > 0:
            logger.info("Retention pruned %d files (%.1f MB freed)", deleted_files, freed_bytes / (1024 * 1024))

        return {"deleted_files": deleted_files, "freed_bytes": freed_bytes}
