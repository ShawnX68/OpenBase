from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def compute_iou(box_a: List[int], box_b: List[int]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def box_motion_ratio(mask: np.ndarray, frame_shape: Tuple[int, ...], bbox: List[int]) -> float:
    """Return fraction [0..1] of pixels inside bbox that are active in the downscaled motion mask."""
    if mask is None or len(bbox) != 4:
        return 1.0
    fh, fw = frame_shape[:2]
    mh, mw = mask.shape[:2]
    if fh <= 0 or fw <= 0:
        return 0.0

    sx = mw / float(fw)
    sy = mh / float(fh)
    x1 = max(0, min(mw - 1, int(bbox[0] * sx)))
    y1 = max(0, min(mh - 1, int(bbox[1] * sy)))
    x2 = max(x1 + 1, min(mw, int(bbox[2] * sx)))
    y2 = max(y1 + 1, min(mh, int(bbox[3] * sy)))

    roi = mask[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return float(cv2.countNonZero(roi)) / float(roi.size)


class MotionPreFilter:
    """
    Ultra-fast per-camera motion detector (<1ms on Raspberry Pi 4B).
    Gates heavy ONNX object & face inference and provides a motion mask so stationary
    objects (such as parked cars) do not trigger false events when motion happens elsewhere.
    """

    def __init__(self, min_area_ratio: float = 0.008, diff_threshold: int = 24, alpha: float = 0.08) -> None:
        self.min_area_ratio = min_area_ratio
        self.diff_threshold = diff_threshold
        self.alpha = alpha
        self._backgrounds: Dict[str, np.ndarray] = {}

    def check_motion_mask(self, camera_id: str, frame_bgr: np.ndarray) -> Tuple[bool, float, Optional[np.ndarray]]:
        """Returns (has_motion, changed_area_ratio, binary_motion_mask_320x180)."""
        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0).astype(np.float32)

        bg = self._backgrounds.get(camera_id)
        if bg is None:
            self._backgrounds[camera_id] = blurred
            return False, 0.0, None

        delta = cv2.absdiff(blurred, bg)
        _, thresh = cv2.threshold(delta, self.diff_threshold, 255, cv2.THRESH_BINARY)
        thresh_u8 = thresh.astype(np.uint8)
        thresh_u8 = cv2.dilate(thresh_u8, None, iterations=2)

        changed_pixels = float(cv2.countNonZero(thresh_u8))
        total_pixels = float(thresh_u8.shape[0] * thresh_u8.shape[1])
        ratio = changed_pixels / max(1.0, total_pixels)

        # Adapt running background model slowly so lighting changes don't cause false triggers
        cv2.accumulateWeighted(blurred, bg, self.alpha)

        return ratio >= self.min_area_ratio, ratio, thresh_u8

    def check_motion(self, camera_id: str, frame_bgr: np.ndarray) -> Tuple[bool, float]:
        """Returns (has_motion, changed_area_ratio)."""
        has_motion, ratio, _ = self.check_motion_mask(camera_id, frame_bgr)
        return has_motion, ratio

    def reset(self, camera_id: str) -> None:
        self._backgrounds.pop(camera_id, None)


class StationaryObjectTracker:
    """
    Remembers stationary objects (e.g. parked cars, left packages) by bounding box per camera.
    Suppresses repeat alerts if an object stays in the same spot (IoU >= iou_threshold),
    even if shadows or cloud lighting briefly flicker across it.
    """

    def __init__(self, iou_threshold: float = 0.70, memory_seconds: float = 1800.0) -> None:
        self.iou_threshold = iou_threshold
        self.memory_seconds = memory_seconds
        # camera_id -> list of (label, bbox, last_seen_ts)
        self._slots: Dict[str, List[Tuple[str, List[int], float]]] = {}

    def is_stationary(self, camera_id: str, label: str, bbox: List[int], now: Optional[float] = None) -> bool:
        """
        Returns True if this (label, bbox) matches an already-parked object on this camera.
        Refreshes the remembered spot when matched; otherwise registers the new spot and returns False.
        """
        ts = now if now is not None else time.time()
        existing = self._slots.get(camera_id, [])
        # Prune expired spots
        fresh = [(lbl, b, t) for (lbl, b, t) in existing if ts - t <= self.memory_seconds]

        for idx, (lbl, prev_box, _) in enumerate(fresh):
            if lbl == label and compute_iou(prev_box, bbox) >= self.iou_threshold:
                # Smoothly update box & refresh timestamp so parked cars stay suppressed indefinitely
                fresh[idx] = (lbl, bbox, ts)
                self._slots[camera_id] = fresh
                return True

        fresh.append((label, bbox, ts))
        # Cap memory per camera
        if len(fresh) > 24:
            fresh = fresh[-24:]
        self._slots[camera_id] = fresh
        return False

    def reset(self, camera_id: str) -> None:
        self._slots.pop(camera_id, None)
