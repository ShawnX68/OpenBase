from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


class MotionPreFilter:
    """
    Ultra-fast per-camera motion detector (<1ms on Raspberry Pi 4B).
    Gates heavy ONNX object & face inference so CPU stays cool when scenes are static.
    """

    def __init__(self, min_area_ratio: float = 0.008, diff_threshold: int = 24, alpha: float = 0.08) -> None:
        self.min_area_ratio = min_area_ratio
        self.diff_threshold = diff_threshold
        self.alpha = alpha
        self._backgrounds: Dict[str, np.ndarray] = {}

    def check_motion(self, camera_id: str, frame_bgr: np.ndarray) -> Tuple[bool, float]:
        """Returns (has_motion, changed_area_ratio)."""
        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0).astype(np.float32)

        bg = self._backgrounds.get(camera_id)
        if bg is None:
            self._backgrounds[camera_id] = blurred
            return False, 0.0

        delta = cv2.absdiff(blurred, bg)
        _, thresh = cv2.threshold(delta, self.diff_threshold, 255, cv2.THRESH_BINARY)
        thresh_u8 = thresh.astype(np.uint8)
        thresh_u8 = cv2.dilate(thresh_u8, None, iterations=2)

        changed_pixels = float(cv2.countNonZero(thresh_u8))
        total_pixels = float(thresh_u8.shape[0] * thresh_u8.shape[1])
        ratio = changed_pixels / max(1.0, total_pixels)

        # Adapt running background model slowly so lighting changes don't cause false triggers
        cv2.accumulateWeighted(blurred, bg, self.alpha)

        return ratio >= self.min_area_ratio, ratio

    def reset(self, camera_id: str) -> None:
        self._backgrounds.pop(camera_id, None)
