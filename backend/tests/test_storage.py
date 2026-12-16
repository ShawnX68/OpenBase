from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from app.config import Settings
from app.database import Database
from app.storage import StorageManager


@pytest.mark.asyncio
async def test_storage_retention_prunes_old_and_enforces_quota(tmp_path: Path):
    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        config_file=tmp_path / "config" / "cameras.yaml",
        max_storage_gb=0.0005,  # ~524 KB quota
        retention_days=7,
    )
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.connect()

    try:
        storage = StorageManager(cfg, db)

        # Create an expired continuous recording (10 days old)
        rec_dir = cfg.recordings_dir / "kitchen_cam"
        rec_dir.mkdir(parents=True, exist_ok=True)
        old_rec = rec_dir / "old_seg.mp4"
        old_rec.write_bytes(b"0" * 200_000)
        old_ts = time.time() - (10 * 86400)
        os.utime(old_rec, (old_ts, old_ts))

        # Create 2 recent continuous recordings (350 KB each) and 1 recent event clip (300 KB)
        rec1 = rec_dir / "recent_1.mp4"
        rec2 = rec_dir / "recent_2.mp4"
        rec1.write_bytes(b"1" * 350_000)
        rec2.write_bytes(b"2" * 350_000)
        now = time.time()
        os.utime(rec1, (now - 300, now - 300))
        os.utime(rec2, (now - 100, now - 100))

        clip = cfg.clips_dir / "front_doorbell_evt1.mp4"
        clip.write_bytes(b"3" * 300_000)
        os.utime(clip, (now - 60, now - 60))

        # Enrolled face should NEVER be deleted by retention
        face_img = cfg.faces_dir / "family_1.jpg"
        face_img.write_bytes(b"f" * 50_000)

        await storage.sync_recordings_index()
        result = await storage.enforce_retention()

        assert result["deleted_files"] >= 3
        assert not old_rec.exists()
        # Continuous recordings are pruned before event clips to fit under ~524 KB quota
        assert not rec1.exists()
        assert not rec2.exists()
        assert clip.exists()
        assert face_img.exists()

        stats = storage.get_stats()
        assert stats.clip_count == 1
        assert stats.recording_count == 0
    finally:
        await db.close()
