from __future__ import annotations

import asyncio
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import Settings
from ..database import Database
from ..models import DetectionBox, FaceMatch
from .detector import ObjectDetector
from .faces import FaceEngine
from .motion import MotionPreFilter, StationaryObjectTracker, box_motion_ratio

logger = logging.getLogger("openbase.ai.pipeline")

EventBroadcastCallback = Callable[[Dict[str, Any]], Awaitable[None]]
ClipRequestCallback = Callable[[str, str], Awaitable[None]]


def draw_annotations(
    frame_bgr: np.ndarray,
    detections: List[DetectionBox],
    faces: List[FaceMatch],
) -> np.ndarray:
    """Draw clean bounding boxes and labels onto a copy of the snapshot for event review."""
    out = frame_bgr.copy()
    colors = {
        "person": (64, 214, 152),   # emerald
        "vehicle": (245, 179, 66),  # amber-blue
        "pet": (235, 160, 82),
        "package": (96, 175, 250),
    }
    for det in detections:
        if len(det.bbox) != 4:
            continue
        x1, y1, x2, y2 = det.bbox
        col = colors.get(det.label, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        tag = f"{det.label} {int(det.confidence * 100)}%"
        cv2.putText(out, tag, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

    for face in faces:
        if len(face.bbox) != 4:
            continue
        x1, y1, x2, y2 = face.bbox
        col = (94, 234, 212) if face.face_id else (120, 140, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        tag = f"{face.name} ({int(face.similarity * 100)}%)" if face.face_id else "Unknown face"
        cv2.putText(out, tag, (x1, min(out.shape[0] - 8, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
    return out


def build_event_summary(
    camera_name: str,
    event_type: str,
    labels: List[str],
    face_name: Optional[str],
) -> str:
    if event_type == "ring":
        if face_name and face_name != "Unknown":
            return f"{face_name} rang {camera_name}"
        return f"Doorbell rung at {camera_name}"
    if face_name and face_name != "Unknown":
        return f"{face_name} spotted on {camera_name}"
    if labels:
        pretty = ", ".join(dict.fromkeys(l.capitalize() for l in labels))
        return f"{pretty} detected on {camera_name}"
    return f"{event_type.capitalize()} detected on {camera_name}"


class AIPipeline:
    """
    Bounded async AI queue that runs motion pre-filtering, ONNX object detection,
    and familiar-face recognition off the event loop (in a thread pool), keeping
    Raspberry Pi 4B responsive even when all 5 cameras are active.
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        on_event_created: Optional[EventBroadcastCallback] = None,
        on_request_rtsp_clip: Optional[ClipRequestCallback] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.on_event_created = on_event_created
        self.on_request_rtsp_clip = on_request_rtsp_clip

        self.motion = MotionPreFilter()
        self.stationary = StationaryObjectTracker()
        self.detector = ObjectDetector(
            models_dir=settings.models_dir,
            confidence_threshold=settings.ai_confidence,
            num_threads=settings.ai_threads,
        )
        self.faces = FaceEngine(
            models_dir=settings.models_dir,
            match_threshold=settings.face_match_threshold,
        )

        # Latest frame queue (drop-oldest if AI thread is busy so latency stays low on Pi 4B)
        self._queue: asyncio.Queue[Tuple[str, bytes, bool]] = asyncio.Queue(maxsize=8)
        self._worker_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._last_event_ts: Dict[str, float] = {}
        self._event_debounce_sec: float = 12.0

        # Active P2P event enrichment map: camera_id -> (event_id, expires_at)
        self._active_p2p_events: Dict[str, Tuple[str, float]] = {}

    async def start(self) -> None:
        await self.reload_face_gallery()
        self._stop_event.clear()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="ai-worker")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def reload_face_gallery(self) -> int:
        entries = await self.db.load_all_face_embeddings()
        self.faces.update_gallery(entries)
        return len(entries)

    def register_p2p_event(self, camera_id: str, event_id: str, ttl_seconds: float = 45.0) -> None:
        """Attach upcoming P2P stream frames to an existing doorbell/motion event for AI enrichment."""
        self._active_p2p_events[camera_id] = (event_id, time.time() + ttl_seconds)

    async def enqueue_frame(self, camera_id: str, jpeg_bytes: bytes, force_ai: bool = False) -> None:
        if not self.settings.ai_enabled:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                pass
        await self._queue.put((camera_id, jpeg_bytes, force_ai))

    async def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                camera_id, jpeg_bytes, force_ai = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise

            try:
                await self._process_frame(camera_id, jpeg_bytes, force_ai)
            except Exception as exc:
                logger.warning("AI frame processing error on %s: %s", camera_id, exc)
            finally:
                self._queue.task_done()

    def _run_inference_sync(
        self,
        camera_id: str,
        jpeg_bytes: bytes,
        force_ai: bool,
        run_faces: bool,
        allowed_labels: Optional[set[str]] = None,
    ) -> Tuple[Optional[np.ndarray], bool, List[DetectionBox], List[FaceMatch]]:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None, False, [], []

        has_motion = True
        motion_mask = None
        if not force_ai:
            has_motion, _, motion_mask = self.motion.check_motion_mask(camera_id, frame)
            if not has_motion:
                return None, False, [], []

        raw_detections = self.detector.detect(frame) if self.detector.is_ready else []

        # Filter out disabled object classes and stationary/parked objects on continuous RTSP streams
        detections: List[DetectionBox] = []
        for det in raw_detections:
            if allowed_labels is not None and det.label not in allowed_labels:
                continue
            if not force_ai and motion_mask is not None:
                # Require actual movement inside the object's bounding box (ignores parked cars
                # when a tree shadow, bug, or person moves elsewhere in the frame)
                min_overlap = 0.03 if det.label == "vehicle" else 0.015
                if box_motion_ratio(motion_mask, frame.shape, det.bbox) < min_overlap:
                    # Still register parked vehicles/packages so later cloud shadows over them are ignored
                    if det.label in ("vehicle", "package"):
                        self.stationary.is_stationary(camera_id, det.label, det.bbox)
                    continue
                if det.label in ("vehicle", "package") and self.stationary.is_stationary(
                    camera_id, det.label, det.bbox
                ):
                    continue
            detections.append(det)

        face_matches: List[FaceMatch] = []

        # Run face recognition only when a person is present (or on forced doorbell frame) to save Pi 4B CPU
        person_bboxes = [d.bbox for d in detections if d.label == "person" and len(d.bbox) == 4]
        should_check_faces = run_faces and self.faces.is_ready and (force_ai or bool(person_bboxes))
        if should_check_faces:
            face_matches = self.faces.recognize(frame, person_bboxes=person_bboxes or None)

        return frame, has_motion, detections, face_matches

    async def _process_frame(self, camera_id: str, jpeg_bytes: bytes, force_ai: bool) -> None:
        cam = await self.db.get_camera(camera_id)
        if not cam or not cam.get("enabled", True) or not cam.get("ai_enabled", True):
            return

        run_faces = bool(self.settings.face_recognition_enabled and cam.get("face_recognition", True))
        notify_on = cam.get("notify_on")
        allowed_labels = set(notify_on) if (not force_ai and isinstance(notify_on, list) and len(notify_on) > 0) else None
        frame, has_motion, detections, face_matches = await asyncio.to_thread(
            self._run_inference_sync, camera_id, jpeg_bytes, force_ai, run_faces, allowed_labels
        )
        if frame is None or not has_motion:
            return

        # Case 1: Enrich an in-flight Eufy P2P doorbell event instead of creating duplicates
        p2p_ref = self._active_p2p_events.get(camera_id)
        if p2p_ref and p2p_ref[1] > time.time():
            event_id = p2p_ref[0]
            await self._enrich_p2p_event(event_id, cam, frame, detections, face_matches)
            return

        # Case 2: Wired RTSP camera AI detection event
        if not detections and not face_matches:
            # If no ONNX detector model is installed yet, skip raw-motion spam unless desired
            return

        now = time.time()
        last_ts = self._last_event_ts.get(camera_id, 0.0)
        if now - last_ts < self._event_debounce_sec:
            return
        self._last_event_ts[camera_id] = now

        labels = list(dict.fromkeys([d.label for d in detections]))
        if face_matches and "person" not in labels:
            labels.insert(0, "person")
        primary_type = labels[0] if labels else "motion"
        top_conf = max((d.confidence for d in detections), default=0.8)

        known_face = next((f for f in face_matches if f.face_id), None)
        face_id = known_face.face_id if known_face else None
        face_name = known_face.name if known_face else ("Unknown" if face_matches else None)
        face_sim = known_face.similarity if known_face else None

        event_id = uuid.uuid4().hex[:16]
        snap_name = f"{camera_id}_{event_id}.jpg"
        raw_snap_name = f"{camera_id}_{event_id}_raw.jpg"
        snap_path = self.settings.snapshots_dir / snap_name
        raw_snap_path = self.settings.snapshots_dir / raw_snap_name
        annotated = draw_annotations(frame, detections, face_matches)
        await asyncio.to_thread(cv2.imwrite, str(snap_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 86])
        await asyncio.to_thread(cv2.imwrite, str(raw_snap_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        summary = build_event_summary(cam["name"], primary_type, labels, face_name)
        created = await self.db.create_event(
            {
                "id": event_id,
                "camera_id": camera_id,
                "event_type": primary_type,
                "labels": labels,
                "confidence": top_conf,
                "face_id": face_id,
                "face_name": face_name,
                "face_similarity": face_sim,
                "summary": summary,
                "snapshot_file": f"snapshots/{snap_name}",
                "source": "rtsp_ai",
                "metadata": {
                    "raw_snapshot_file": f"snapshots/{raw_snap_name}",
                    "detections": [d.model_dump() for d in detections],
                    "faces": [f.model_dump() for f in face_matches],
                },
            }
        )

        if self.on_request_rtsp_clip:
            asyncio.create_task(self.on_request_rtsp_clip(camera_id, event_id))
        if self.on_event_created:
            await self.on_event_created(created)

    async def _enrich_p2p_event(
        self,
        event_id: str,
        cam: Dict[str, Any],
        frame: np.ndarray,
        detections: List[DetectionBox],
        face_matches: List[FaceMatch],
    ) -> None:
        ev = await self.db.get_event(event_id)
        if not ev:
            return

        # Save snapshot if event has none yet, or upgrade snapshot when we get AI detections / known face
        known_face = next((f for f in face_matches if f.face_id), None)
        need_snapshot = (not ev.get("snapshot_file")) or (known_face is not None and not ev.get("face_id")) or (
            len(detections) > 0 and len(ev.get("labels", [])) <= 1
        )
        if not need_snapshot:
            return

        snap_name = f"{cam['id']}_{event_id}.jpg"
        snap_path = self.settings.snapshots_dir / snap_name
        annotated = draw_annotations(frame, detections, face_matches)
        await asyncio.to_thread(cv2.imwrite, str(snap_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])

        merged_labels = list(dict.fromkeys(list(ev.get("labels", [])) + [d.label for d in detections]))
        face_id = known_face.face_id if known_face else ev.get("face_id")
        face_name = known_face.name if known_face else ev.get("face_name")
        face_sim = known_face.similarity if known_face else ev.get("face_similarity")
        summary = build_event_summary(cam["name"], ev["event_type"], merged_labels, face_name)

        updated = await self.db.update_event(
            event_id,
            snapshot_file=f"snapshots/{snap_name}",
            labels=merged_labels,
            face_id=face_id,
            face_name=face_name,
            face_similarity=face_sim,
            summary=summary,
            metadata={
                **ev.get("metadata", {}),
                "detections": [d.model_dump() for d in detections],
                "faces": [f.model_dump() for f in face_matches],
            },
        )
        if updated and self.on_event_created:
            await self.on_event_created(updated)
