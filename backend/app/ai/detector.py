from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..models import DetectionBox

logger = logging.getLogger("openbase.ai.detector")

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Map COCO labels into HomeBase 3 security categories
HOMEBASE_CATEGORY_MAP = {
    "person": "person",
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "dog": "pet",
    "cat": "pet",
    "bird": "pet",
    "horse": "pet",
    "backpack": "package",
    "suitcase": "package",
    "handbag": "package",
}


class ObjectDetector:
    """
    ONNX Runtime object detector tuned for x86 laptops and ARM64 Raspberry Pi 4B.
    Supports both OpenCV Zoo YOLOX (`object_detection_yolox_2022nov.onnx`) and
    Ultralytics YOLOv8n (`yolov8n.onnx`) automatically.
    """

    def __init__(
        self,
        models_dir: Path,
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        num_threads: int = 0,
    ) -> None:
        self.models_dir = models_dir
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.num_threads = num_threads

        self.session = None
        self.input_name: str = ""
        self.input_size: Tuple[int, int] = (640, 640)
        self.model_kind: str = "none"  # "yolox" | "yolov8" | "none"
        self._yolox_grids: Optional[np.ndarray] = None
        self._yolox_strides: Optional[np.ndarray] = None

        self._load_model()

    @property
    def is_ready(self) -> bool:
        return self.session is not None

    def _load_model(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime not installed; object detection disabled")
            return

        candidates = [
            ("yolov8", self.models_dir / "yolov8n.onnx"),
            ("yolox", self.models_dir / "object_detection_yolox_2022nov.onnx"),
        ]
        chosen: Optional[Tuple[str, Path]] = None
        for kind, path in candidates:
            if path.exists() and path.stat().st_size > 10_000:
                chosen = (kind, path)
                break

        if not chosen:
            logger.warning("No ONNX object detection model found in %s", self.models_dir)
            return

        kind, model_path = chosen
        sess_opts = ort.SessionOptions()
        if self.num_threads > 0:
            sess_opts.intra_op_num_threads = self.num_threads
            sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self.input_size = (int(shape[2]), int(shape[3]))
            self.model_kind = kind
            if kind == "yolox":
                self._init_yolox_grids()
            logger.info("Loaded %s object detector from %s (%dx%d)", kind, model_path.name, *self.input_size)
        except Exception as exc:
            logger.error("Failed to load ONNX detector %s: %s", model_path, exc)
            self.session = None
            self.model_kind = "none"

    def _init_yolox_grids(self) -> None:
        h_in, w_in = self.input_size
        grids = []
        expanded_strides = []
        for stride in (8, 16, 32):
            hs = h_in // stride
            ws = w_in // stride
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(np.full((*grid.shape[:2], 1), stride, dtype=np.float32))
        self._yolox_grids = np.concatenate(grids, axis=1).astype(np.float32)
        self._yolox_strides = np.concatenate(expanded_strides, axis=1).astype(np.float32)

    @staticmethod
    def _letterbox(frame_bgr: np.ndarray, target_size: Tuple[int, int]) -> Tuple[np.ndarray, float]:
        th, tw = target_size
        h, w = frame_bgr.shape[:2]
        scale = min(tw / w, th / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = resized
        return canvas, scale

    def detect(self, frame_bgr: np.ndarray) -> List[DetectionBox]:
        if self.session is None or frame_bgr is None or frame_bgr.size == 0:
            return []

        h_orig, w_orig = frame_bgr.shape[:2]
        padded, scale = self._letterbox(frame_bgr, self.input_size)

        if self.model_kind == "yolox":
            # OpenCV Zoo YOLOX expects BGR float32 [0..255], NCHW
            blob = padded.astype(np.float32).transpose(2, 0, 1)[None, ...]
            outputs = self.session.run(None, {self.input_name: blob})[0]
            return self._decode_yolox(outputs, scale, w_orig, h_orig)

        # Ultralytics YOLOv8 expects RGB float32 [0..1], NCHW
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[None, ...]
        outputs = self.session.run(None, {self.input_name: blob})[0]
        return self._decode_yolov8(outputs, scale, w_orig, h_orig)

    def _decode_yolox(
        self,
        outputs: np.ndarray,
        scale: float,
        w_orig: int,
        h_orig: int,
    ) -> List[DetectionBox]:
        if self._yolox_grids is None or self._yolox_strides is None:
            return []
        preds = outputs.copy()
        if preds.ndim == 2:
            preds = preds[None, ...]
        if preds.shape[1] != self._yolox_grids.shape[1]:
            return []

        preds[..., :2] = (preds[..., :2] + self._yolox_grids) * self._yolox_strides
        preds[..., 2:4] = np.exp(np.clip(preds[..., 2:4], -20, 20)) * self._yolox_strides

        det = preds[0]
        obj_conf = det[:, 4:5]
        cls_probs = det[:, 5:] * obj_conf
        cls_ids = np.argmax(cls_probs, axis=1)
        scores = cls_probs[np.arange(len(det)), cls_ids]

        mask = scores >= self.confidence_threshold
        if not np.any(mask):
            return []

        boxes_cxcywh = det[mask, :4] / scale
        scores = scores[mask]
        cls_ids = cls_ids[mask]
        return self._nms_and_filter(boxes_cxcywh, scores, cls_ids, w_orig, h_orig)

    def _decode_yolov8(
        self,
        outputs: np.ndarray,
        scale: float,
        w_orig: int,
        h_orig: int,
    ) -> List[DetectionBox]:
        det = outputs[0]
        if det.shape[0] < det.shape[1]:
            det = det.T  # (8400, 84)
        cls_scores = det[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(det)), cls_ids]

        mask = scores >= self.confidence_threshold
        if not np.any(mask):
            return []

        boxes_cxcywh = det[mask, :4] / scale
        scores = scores[mask]
        cls_ids = cls_ids[mask]
        return self._nms_and_filter(boxes_cxcywh, scores, cls_ids, w_orig, h_orig)

    def _nms_and_filter(
        self,
        boxes_cxcywh: np.ndarray,
        scores: np.ndarray,
        cls_ids: np.ndarray,
        w_orig: int,
        h_orig: int,
    ) -> List[DetectionBox]:
        nms_boxes = []
        kept_meta = []
        for (cx, cy, bw, bh), score, cid in zip(boxes_cxcywh, scores, cls_ids):
            if cid >= len(COCO_CLASSES):
                continue
            raw_label = COCO_CLASSES[int(cid)]
            category = HOMEBASE_CATEGORY_MAP.get(raw_label)
            if not category:
                continue
            x1 = max(0, int(cx - bw / 2))
            y1 = max(0, int(cy - bh / 2))
            x2 = min(w_orig, int(cx + bw / 2))
            y2 = min(h_orig, int(cy + bh / 2))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            nms_boxes.append([x1, y1, x2 - x1, y2 - y1])
            kept_meta.append((category, raw_label, float(score), [x1, y1, x2, y2]))

        if not nms_boxes:
            return []

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            [m[2] for m in kept_meta],
            self.confidence_threshold,
            self.nms_threshold,
        )
        results: List[DetectionBox] = []
        if len(indices) > 0:
            for idx in np.array(indices).flatten():
                cat, raw, conf, bbox = kept_meta[int(idx)]
                results.append(
                    DetectionBox(
                        label=cat,
                        raw_label=raw,
                        confidence=round(conf, 3),
                        bbox=bbox,
                    )
                )
        results.sort(key=lambda d: d.confidence, reverse=True)
        return results
