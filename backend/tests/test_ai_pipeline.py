from __future__ import annotations

from pathlib import Path

import numpy as np

from app.ai.faces import FaceEngine
from app.ai.motion import MotionPreFilter
from app.ai.pipeline import build_event_summary, draw_annotations
from app.models import DetectionBox, FaceMatch


def test_motion_prefilter_detects_scene_change():
    mf = MotionPreFilter(min_area_ratio=0.01)
    static_frame = np.full((360, 640, 3), 40, dtype=np.uint8)

    # First frame initializes background
    has_motion, _ = mf.check_motion("cam1", static_frame)
    assert has_motion is False

    # Identical frame has no motion
    has_motion, ratio = mf.check_motion("cam1", static_frame)
    assert has_motion is False
    assert ratio == 0.0

    # Large bright moving rectangle triggers motion
    moving = static_frame.copy()
    moving[80:280, 180:460] = 240
    has_motion, ratio = mf.check_motion("cam1", moving)
    assert has_motion is True
    assert ratio > 0.15


def test_face_embedding_cosine_matching(tmp_path: Path):
    engine = FaceEngine(models_dir=tmp_path, match_threshold=0.5)

    rng = np.random.default_rng(42)
    alice_vec = rng.normal(size=128).astype(np.float32)
    bob_vec = rng.normal(size=128).astype(np.float32)

    engine.update_gallery([
        ("face_alice", "Alice", alice_vec),
        ("face_bob", "Bob", bob_vec),
    ])

    # Slightly noisy Alice embedding should match Alice
    noisy_alice = alice_vec + rng.normal(scale=0.05, size=128).astype(np.float32)
    fid, name, sim = engine.match_embedding(noisy_alice)
    assert fid == "face_alice"
    assert name == "Alice"
    assert sim > 0.9

    # Orthogonal/random stranger should return Unknown
    stranger = rng.normal(size=128).astype(np.float32)
    fid2, name2, _ = engine.match_embedding(stranger)
    assert fid2 is None
    assert name2 == "Unknown"


def test_event_summary_and_annotations():
    assert build_event_summary("Front Doorbell C30", "ring", ["ring"], "Sarah") == "Sarah rang Front Doorbell C30"
    assert build_event_summary("Front Doorbell C30", "ring", ["ring"], None) == "Doorbell rung at Front Doorbell C30"
    assert build_event_summary("Kitchen Cam", "person", ["person", "pet"], None) == "Person, Pet detected on Kitchen Cam"

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = draw_annotations(
        frame,
        [DetectionBox(label="person", raw_label="person", confidence=0.91, bbox=[10, 10, 100, 200])],
        [FaceMatch(face_id="f1", name="Sarah", similarity=0.88, bbox=[30, 20, 80, 80])],
    )
    assert out.shape == frame.shape
    assert out.sum() > 0
