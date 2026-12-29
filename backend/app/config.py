from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OPENBASE_",
        env_file=".env",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8080

    data_dir: Path = Path("./data")
    models_dir: Path = Path("./models")
    config_file: Path = Path("./config/cameras.yaml")

    # Hardware profile: "laptop" or "pi4b"
    hardware_profile: str = "laptop"

    # Eufy SDK bridge (mega-yfue/ha-eufy-sdk-bridge)
    eufy_enabled: bool = True
    eufy_ws_url: str = "ws://eufy-security-ws:3000/ws"
    eufy_poll_interval_seconds: int = 900  # 15 min cloud-only refresh (battery, online status)

    # Storage & recording
    max_storage_gb: float = 100.0
    retention_days: int = 14
    segment_seconds: int = 300
    doorbell_clip_seconds: int = 30

    # AI settings
    ai_enabled: bool = True
    ai_fps: float = 2.0
    ai_confidence: float = 0.45
    ai_threads: int = 0  # 0 = auto
    face_recognition_enabled: bool = True
    face_match_threshold: float = 0.42

    # Notifications
    ntfy_url: str = ""
    ntfy_topic: str = ""
    ntfy_token: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook_url: str = ""
    custom_webhook_url: str = ""
    alert_cooldown_seconds: int = 30

    @property
    def db_path(self) -> Path:
        return self.data_dir / "openbase.db"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def faces_dir(self) -> Path:
        return self.data_dir / "faces"

    @property
    def hls_dir(self) -> Path:
        return self.data_dir / "hls"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.models_dir,
            self.recordings_dir,
            self.clips_dir,
            self.snapshots_dir,
            self.faces_dir,
            self.hls_dir,
            self.config_file.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


def load_seed_cameras(config_file: Path) -> List[dict]:
    """Load camera definitions from cameras.yaml (or cameras.example.yaml fallback)."""
    candidates = [config_file]
    example = config_file.parent / "cameras.example.yaml"
    if example != config_file:
        candidates.append(example)

    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            cams = data.get("cameras", [])
            if isinstance(cams, list):
                return cams
    return []


def default_eufy_five_pack() -> List[dict]:
    """Built-in starter list matching 2x Doorbell C30, 2x Pan&Tilt 2K, 1x Indoor 2K."""
    return [
        {
            "id": "front_doorbell",
            "name": "Front Doorbell C30",
            "model": "Video Doorbell C30",
            "source_type": "eufy_p2p",
            "eufy_serial": "",
            "rtsp_url": "",
            "record_24_7": False,
            "ai_enabled": True,
            "face_recognition": True,
            "ptz_capable": False,
            "clip_seconds": 30,
            "notify_on": ["ring", "person", "package", "vehicle", "pet"],
        },
        {
            "id": "back_doorbell",
            "name": "Back Doorbell C30",
            "model": "Video Doorbell C30",
            "source_type": "eufy_p2p",
            "eufy_serial": "",
            "rtsp_url": "",
            "record_24_7": False,
            "ai_enabled": True,
            "face_recognition": True,
            "ptz_capable": False,
            "clip_seconds": 30,
            "notify_on": ["ring", "person", "package", "pet"],
        },
        {
            "id": "living_room_ptz",
            "name": "Living Room Pan & Tilt",
            "model": "Indoor Cam Pan & Tilt 2K",
            "source_type": "rtsp",
            "rtsp_url": "",
            "eufy_serial": "",
            "record_24_7": True,
            "ai_enabled": True,
            "face_recognition": True,
            "ptz_capable": True,
            "clip_seconds": 25,
            "notify_on": ["person", "pet"],
        },
        {
            "id": "hallway_ptz",
            "name": "Hallway Pan & Tilt",
            "model": "Indoor Cam Pan & Tilt 2K",
            "source_type": "rtsp",
            "rtsp_url": "",
            "eufy_serial": "",
            "record_24_7": True,
            "ai_enabled": True,
            "face_recognition": True,
            "ptz_capable": True,
            "clip_seconds": 25,
            "notify_on": ["person", "pet"],
        },
        {
            "id": "kitchen_cam",
            "name": "Kitchen Indoor Cam",
            "model": "Indoor Cam 2K",
            "source_type": "rtsp",
            "rtsp_url": "",
            "eufy_serial": "",
            "record_24_7": True,
            "ai_enabled": True,
            "face_recognition": True,
            "ptz_capable": False,
            "clip_seconds": 25,
            "notify_on": ["person", "pet"],
        },
    ]
