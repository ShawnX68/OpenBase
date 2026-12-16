from __future__ import annotations

import logging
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
    """

    def __init__(self, models_dir: Path, match_threshold: float = 0.42) -> None:
        self.models_dir = models_dir
        self.match_threshold = match_threshold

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
                score_threshold=0.72,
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

    def extract_faces(self, frame_bgr: np.ndarray) -> List[Tuple[List[int], np.ndarray, np.ndarray]]:
        """
        Detect all faces in a BGR frame.
        Returns list of (bbox [x1,y1,x2,y2], aligned_face_bgr, unit_embedding_128d).
        """
        if not self.is_ready or frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return []

        results: List[Tuple[List[int], np.ndarray, np.ndarray]] = []
        for face in faces:
            x, y, bw, bh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
            if bw < 24 or bh < 24:
                continue
            aligned = self._recognizer.alignCrop(frame_bgr, face)
            feat = self._recognizer.feature(aligned).flatten().astype(np.float32)
            norm = float(np.linalg.norm(feat))
            if norm > 0:
                feat = feat / norm
            bbox = [max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)]
            results.append((bbox, aligned, feat))
        return results

    def recognize(self, frame_bgr: np.ndarray) -> List[FaceMatch]:
        """Detect & match all faces in a frame against enrolled familiar faces."""
        matches: List[FaceMatch] = []
        for bbox, _, emb in self.extract_faces(frame_bgr):
            face_id, name, sim = self.match_embedding(emb)
            matches.append(FaceMatch(face_id=face_id, name=name, similarity=sim, bbox=bbox))
        matches.sort(key=lambda m: (m.face_id is not None, m.similarity), reverse=True)
        return matches

    def extract_primary_face(self, image_bgr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Extract the largest face (aligned_crop_bgr, unit_embedding) from an enrollment photo.
        Returns None if no face is detected.
        """
        faces = self.extract_faces(image_bgr)
        if not faces:
            return None
        # Pick largest bounding box
        faces.sort(key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), reverse=True)
        _, aligned, emb = faces[0]
        return aligned, emb
