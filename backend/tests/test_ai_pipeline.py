from __future__ import annotations

from pathlib import Path

import numpy as np

from app.ai.faces import FaceEngine
from app.ai.motion import MotionPreFilter, StationaryObjectTracker, box_motion_ratio, compute_iou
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


def test_parked_car_suppressed_by_motion_overlap_and_stationary_tracker():
    # Motion happens only on the left half; parked car is on the right half
    mask = np.zeros((180, 320), dtype=np.uint8)
    mask[40:140, 10:80] = 255  # moving person on left

    parked_car_box = [400, 100, 620, 320]   # right side of 640x360 frame
    moving_person_box = [20, 80, 160, 280]  # left side of 640x360 frame

    assert box_motion_ratio(mask, (360, 640, 3), parked_car_box) == 0.0
    assert box_motion_ratio(mask, (360, 640, 3), moving_person_box) > 0.5

    # Stationary IoU tracker allows a car's first arrival, then suppresses parked repeats
    tracker = StationaryObjectTracker(iou_threshold=0.70, memory_seconds=600.0)
    assert compute_iou([400, 100, 620, 320], [404, 102, 618, 322]) > 0.9
    assert tracker.is_stationary("carport_cam", "vehicle", [400, 100, 620, 320], now=100.0) is False
    assert tracker.is_stationary("carport_cam", "vehicle", [404, 102, 618, 322], now=130.0) is True
    # A new car pulling into a different spot still triggers
    assert tracker.is_stationary("carport_cam", "vehicle", [40, 110, 240, 300], now=150.0) is False
