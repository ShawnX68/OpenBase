from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


SourceType = Literal["rtsp", "eufy_p2p"]
PTZDirection = Literal["left", "right", "up", "down", "360"]


class CameraCreate(BaseModel):
    id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(..., min_length=1, max_length=100)
    model: str = "Eufy Camera"
    source_type: SourceType = "rtsp"
    rtsp_url: str = ""
    eufy_serial: str = ""
    enabled: bool = True
    record_24_7: bool = False
    ai_enabled: bool = True
    face_recognition: bool = True
    ptz_capable: bool = False
    clip_seconds: int = Field(default=30, ge=5, le=180)
    notify_on: List[str] = Field(default_factory=lambda: ["ring", "person", "package", "vehicle", "pet"])


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    model: Optional[str] = None
    source_type: Optional[SourceType] = None
    rtsp_url: Optional[str] = None
    eufy_serial: Optional[str] = None
    enabled: Optional[bool] = None
    record_24_7: Optional[bool] = None
    ai_enabled: Optional[bool] = None
    face_recognition: Optional[bool] = None
    ptz_capable: Optional[bool] = None
    clip_seconds: Optional[int] = Field(default=None, ge=5, le=180)
    notify_on: Optional[List[str]] = None


class CameraOut(CameraCreate):
    status: str = "idle"  # online | recording | streaming | standby | offline | unconfigured
    battery: Optional[int] = None
    last_seen: Optional[str] = None
    hls_url: Optional[str] = None
    snapshot_url: str = ""


class DetectionBox(BaseModel):
    label: str
    raw_label: str = ""
    confidence: float
    bbox: List[int] = Field(default_factory=list)  # [x1, y1, x2, y2]


class FaceMatch(BaseModel):
    face_id: Optional[str] = None
    name: str = "Unknown"
    similarity: float = 0.0
    bbox: List[int] = Field(default_factory=list)


class EventOut(BaseModel):
    id: str
    camera_id: str
    camera_name: str = ""
    event_type: str  # ring | person | vehicle | pet | package | motion | face
    labels: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    face_id: Optional[str] = None
    face_name: Optional[str] = None
    face_similarity: Optional[float] = None
    summary: str = ""
    snapshot_url: Optional[str] = None
    clip_url: Optional[str] = None
    duration_seconds: Optional[float] = None
    source: str = "rtsp_ai"  # rtsp_ai | eufy_p2p
    is_false_positive: bool = False
    created_at: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FaceOut(BaseModel):
    id: str
    name: str
    notes: str = ""
    sample_count: int = 0
    avatar_url: Optional[str] = None
    created_at: str
    last_seen_at: Optional[str] = None


class FaceCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    notes: str = ""


class FaceRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    notes: Optional[str] = None


class RecordingOut(BaseModel):
    id: str
    camera_id: str
    camera_name: str = ""
    kind: str  # continuous | clip
    file_path: str
    url: str
    size_bytes: int
    duration_seconds: Optional[float] = None
    started_at: str


class StorageStats(BaseModel):
    recordings_bytes: int
    clips_bytes: int
    snapshots_bytes: int
    faces_bytes: int
    total_used_bytes: int
    max_storage_bytes: int
    disk_total_bytes: int
    disk_free_bytes: int
    retention_days: int
    recording_count: int
    clip_count: int


class StorageSettingsUpdate(BaseModel):
    max_storage_gb: Optional[float] = Field(default=None, ge=1.0, le=100000.0)
    retention_days: Optional[int] = Field(default=None, ge=1, le=3650)


class EufyAuthVerifyRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=64)
    captcha_id: Optional[str] = None


class PTZRequest(BaseModel):
    direction: PTZDirection


class NotificationSettingsOut(BaseModel):
    ntfy_url: str = ""
    ntfy_topic: str = ""
    ntfy_token_set: bool = False
    telegram_enabled: bool = False
    discord_enabled: bool = False
    custom_webhook_enabled: bool = False
    cooldown_seconds: int = 30


class NotificationSettingsUpdate(BaseModel):
    ntfy_url: Optional[str] = None
    ntfy_topic: Optional[str] = None
    ntfy_token: Optional[str] = None
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    discord_webhook_url: Optional[str] = None
    custom_webhook_url: Optional[str] = None
    cooldown_seconds: Optional[int] = Field(default=None, ge=0, le=3600)


class SystemStatus(BaseModel):
    version: str = "1.0.0"
    hardware_profile: str
    ai_enabled: bool
    ai_object_model_ready: bool
    ai_face_model_ready: bool
    eufy_bridge_connected: bool
    eufy_driver_connected: bool
    eufy_auth_required: Optional[str] = None  # None | "tfa" | "captcha"
    eufy_captcha_id: Optional[str] = None
    eufy_captcha_image: Optional[str] = None  # base64 data URI
    eufy_discovered_count: int = 0
    cameras_total: int = 0
    cameras_active: int = 0
    events_today: int = 0
    faces_enrolled: int = 0
    server_time: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
