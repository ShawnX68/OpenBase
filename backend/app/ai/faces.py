from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..models import FaceMatch

logger = logging.getLogger("openbase.ai.faces")


class FaceEngine:
    """
    Familiar-Face recognition engine using OpenCV Zoo YuNet (detection) + SFace (128-d embeddings).
    Runs fast on ARM64 Raspberry Pi 4B CPU with zero dlib/C++ compilation dependencies.

    Uses multi-scale / person-crop detection so faces on wide-angle indoor cameras
    (often 20-40px wide in 640x360/960x540 frames) are detected reliably.
    """

    def __init__(self, models_dir: Path, match_threshold: float = 0.42) -> None:
        self.models_dir = models_dir
        self.match_threshold = match_threshold

        self._lock = threading.Lock()
        self._detector = None
        self._recognizer = None
        self._gallery_ids: List[str] = []
        self._gallery_names: List[str] = []
        self._gallery_matrix: Optional[np.ndarray] = None  # shape (N, D) unit-normalized

        self._load_models()

    @property
    def is_ready(self) -> bool:
        return self._detector is not None and self._recognizer is not None

    def _load_models(self) -> None:
        yunet_path = self.models_dir / "face_detection_yunet_2023mar.onnx"
        sface_path = self.models_dir / "face_recognition_sface_2021dec.onnx"

        if not yunet_path.exists() or not sface_path.exists():
            logger.warning("YuNet/SFace ONNX models missing in %s; face recognition inactive", self.models_dir)
            return

        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (320, 320),
                score_threshold=0.52,
                nms_threshold=0.3,
                top_k=10,
            )
            self._recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
            logger.info("Loaded YuNet + SFace familiar-face engine")
        except Exception as exc:
            logger.error("Failed loading YuNet/SFace models: %s", exc)
            self._detector = None
            self._recognizer = None

    def update_gallery(self, entries: List[Tuple[str, str, np.ndarray]]) -> None:
        """Load enrolled (face_id, face_name, unit_embedding) vectors into fast matrix cache."""
        if not entries:
            self._gallery_ids = []
            self._gallery_names = []
            self._gallery_matrix = None
            return

        ids = []
        names = []
        vecs = []
        for face_id, name, vec in entries:
            arr = np.asarray(vec, dtype=np.float32).flatten()
            norm = float(np.linalg.norm(arr))
            if norm <= 0:
                continue
            ids.append(face_id)
            names.append(name)
            vecs.append(arr / norm)

        if not vecs:
            self._gallery_ids = []
            self._gallery_names = []
            self._gallery_matrix = None
            return

        self._gallery_ids = ids
        self._gallery_names = names
        self._gallery_matrix = np.vstack(vecs).astype(np.float32)

    def match_embedding(self, embedding: np.ndarray) -> Tuple[Optional[str], str, float]:
        """Match a single embedding against the enrolled gallery using cosine similarity."""
        if self._gallery_matrix is None or len(self._gallery_ids) == 0:
            return None, "Unknown", 0.0

        vec = np.asarray(embedding, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vec))
        if norm <= 0:
            return None, "Unknown", 0.0
        vec = vec / norm

        if vec.shape[0] != self._gallery_matrix.shape[1]:
            return None, "Unknown", 0.0

        sims = self._gallery_matrix @ vec
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.match_threshold:
            return self._gallery_ids[best_idx], self._gallery_names[best_idx], round(best_sim, 3)
        return None, "Unknown", round(best_sim, 3)

    def _detect_on_image(
        self,
        image_bgr: np.ndarray,
        score_threshold: float = 0.52,
        min_face_size: int = 18,
    ) -> List[Tuple[List[int], float, np.ndarray, np.ndarray]]:
        """
        Thread-safe YuNet detection + SFace feature extraction on a single BGR image.
        Returns list of (bbox [x1,y1,x2,y2], score, aligned_face_bgr, unit_embedding_128d).
        """
        if not self.is_ready or image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        if h < 16 or w < 16:
            return []

        with self._lock:
            self._detector.setScoreThreshold(score_threshold)
            self._detector.setInputSize((w, h))
            _, faces = self._detector.detect(image_bgr)
            if faces is None or len(faces) == 0:
                return []

            results: List[Tuple[List[int], float, np.ndarray, np.ndarray]] = []
            for face in faces:
                x, y, bw, bh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                score = float(face[14]) if len(face) > 14 else 1.0
                if bw < min_face_size or bh < min_face_size:
                    continue
                aligned = self._recognizer.alignCrop(image_bgr, face)
                feat = self._recognizer.feature(aligned).flatten().astype(np.float32)
                norm = float(np.linalg.norm(feat))
                if norm > 0:
                    feat = feat / norm
                bbox = [max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)]
                results.append((bbox, score, aligned, feat))
            return results

    def _detect_in_person_crops(
        self,
        frame_bgr: np.ndarray,
        person_bboxes: List[List[int]],
        score_threshold: float,
        min_face_size: int,
    ) -> List[Tuple[List[int], np.ndarray, np.ndarray]]:
        """Crop the upper portion of each detected person box, upscale small crops, and detect faces."""
        fh, fw = frame_bgr.shape[:2]
        found: List[Tuple[List[int], np.ndarray, np.ndarray]] = []
        for pb in person_bboxes:
            if len(pb) != 4:
                continue
            px1, py1, px2, py2 = pb
            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            # Focus on upper 65% of person with generous margin around head
            pad_x = int(pw * 0.18)
            pad_top = int(ph * 0.12)
            cx1 = max(0, px1 - pad_x)
            cy1 = max(0, py1 - pad_top)
            cx2 = min(fw, px2 + pad_x)
            cy2 = min(fh, py1 + int(ph * 0.68))
            crop = frame_bgr[cy1:cy2, cx1:cx2]
            if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
                continue

            scale = 2.0 if crop.shape[1] < 260 else 1.0
            work = (
                cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
                if scale > 1.0
                else crop
            )
            dets = self._detect_on_image(work, score_threshold=score_threshold, min_face_size=int(min_face_size * scale))
            for bbox, _, aligned, emb in dets:
                orig_bbox = [
                    max(0, cx1 + int(bbox[0] / scale)),
                    max(0, cy1 + int(bbox[1] / scale)),
                    min(fw, cx1 + int(bbox[2] / scale)),
                    min(fh, cy1 + int(bbox[3] / scale)),
                ]
                found.append((orig_bbox, aligned, emb))
        return found

    def extract_faces(
        self,
        frame_bgr: np.ndarray,
        person_bboxes: Optional[List[List[int]]] = None,
        score_threshold: float = 0.52,
        min_face_size: int = 18,
        allow_upscale: bool = False,
    ) -> List[Tuple[List[int], np.ndarray, np.ndarray]]:
        """
        Detect all faces in a BGR frame.
        Returns list of (bbox [x1,y1,x2,y2], aligned_face_bgr, unit_embedding_128d).
        """
        if not self.is_ready or frame_bgr is None or frame_bgr.size == 0:
            return []

        if person_bboxes:
            crop_faces = self._detect_in_person_crops(
                frame_bgr, person_bboxes, score_threshold=score_threshold, min_face_size=min_face_size
            )
            if crop_faces:
                return crop_faces

        dets = self._detect_on_image(frame_bgr, score_threshold=score_threshold, min_face_size=min_face_size)
        if dets:
            return [(b, aligned, emb) for (b, _, aligned, emb) in dets]

        # Multi-scale fallback for small faces on wide-angle security cameras
        if allow_upscale:
            h, w = frame_bgr.shape[:2]
            if w < 1200:
                up = cv2.resize(frame_bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                up_dets = self._detect_on_image(
                    up, score_threshold=score_threshold, min_face_size=max(24, min_face_size * 2)
                )
                return [
                    ([b[0] // 2, b[1] // 2, b[2] // 2, b[3] // 2], aligned, emb)
                    for (b, _, aligned, emb) in up_dets
                ]
        return []

    def recognize(
        self,
        frame_bgr: np.ndarray,
        person_bboxes: Optional[List[List[int]]] = None,
    ) -> List[FaceMatch]:
        """Detect & match all faces in a frame against enrolled familiar faces."""
        matches: List[FaceMatch] = []
        faces = self.extract_faces(
            frame_bgr,
            person_bboxes=person_bboxes,
            score_threshold=0.52,
            min_face_size=16,
            allow_upscale=bool(not person_bboxes and frame_bgr.shape[1] <= 960),
        )
        for bbox, _, emb in faces:
            face_id, name, sim = self.match_embedding(emb)
            matches.append(FaceMatch(face_id=face_id, name=name, similarity=sim, bbox=bbox))
        matches.sort(key=lambda m: (m.face_id is not None, m.similarity), reverse=True)
        return matches

    def extract_primary_face(
        self,
        image_bgr: np.ndarray,
        person_bboxes: Optional[List[List[int]]] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Extract the largest clear face (aligned_crop_bgr, unit_embedding) from an enrollment
        photo or event snapshot. Uses person-crop + 2x upscale fallback for wide-angle cameras.
        """
        faces = self.extract_faces(
            image_bgr,
            person_bboxes=person_bboxes,
            score_threshold=0.42,
            min_face_size=14,
            allow_upscale=True,
        )
        if not faces:
            return None
        # Pick largest bounding box (avoids tiny distant faces or framed photos)
        faces.sort(key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), reverse=True)
        _, aligned, emb = faces[0]
        return aligned, emb
