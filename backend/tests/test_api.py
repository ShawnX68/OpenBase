from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_test_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        config_file=tmp_path / "config" / "cameras.yaml",
        eufy_enabled=False,
    )
    app = create_app(settings=cfg, start_background_services=False)
    return TestClient(app)


def test_default_five_eufy_cameras_seeded_and_crud(tmp_path: Path):
    with make_test_client(tmp_path) as client:
        r = client.get("/api/system/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        cams = client.get("/api/cameras").json()
        assert len(cams) == 5
        ids = {c["id"] for c in cams}
        assert {"front_doorbell", "back_doorbell", "living_room_ptz", "hallway_ptz", "kitchen_cam"} == ids

        # Update camera with RTSP URL and Eufy serial
        upd = client.patch(
            "/api/cameras/living_room_ptz",
            json={"rtsp_url": "rtsp://u:p@192.168.1.50/live0", "eufy_serial": "T8410XYZ"},
        )
        assert upd.status_code == 200
        assert upd.json()["eufy_serial"] == "T8410XYZ"

        # Add a 6th camera and delete it
        created = client.post(
            "/api/cameras",
            json={
                "id": "garage_cam",
                "name": "Garage Cam",
                "model": "Indoor Cam 2K",
                "source_type": "rtsp",
                "rtsp_url": "rtsp://u:p@192.168.1.55/live0",
            },
        )
        assert created.status_code == 201
        assert client.delete("/api/cameras/garage_cam").status_code == 200


def test_faces_storage_notifications_and_frontend_served(tmp_path: Path):
    with make_test_client(tmp_path) as client:
        # Frontend index.html served at /
        home = client.get("/")
        assert home.status_code == 200
        assert "OpenBase" in home.text

        # Faces CRUD
        f = client.post("/api/faces", json={"name": "Alex", "notes": "Family"})
        assert f.status_code == 201
        face_id = f.json()["id"]

        renamed = client.patch(f"/api/faces/{face_id}", json={"name": "Alexander"})
        assert renamed.status_code == 200
        assert renamed.json()["name"] == "Alexander"

        assert len(client.get("/api/faces").json()) == 1
        assert client.delete(f"/api/faces/{face_id}").status_code == 200

        # Storage settings update
        st = client.patch("/api/storage/settings", json={"max_storage_gb": 250, "retention_days": 30})
        assert st.status_code == 200
        assert st.json()["retention_days"] == 30

        # Notification settings update
        notif = client.patch(
            "/api/system/notifications",
            json={"ntfy_url": "https://ntfy.sh", "ntfy_topic": "openbase-test-topic", "cooldown_seconds": 45},
        )
        assert notif.status_code == 200
        assert notif.json()["ntfy_topic"] == "openbase-test-topic"
        assert notif.json()["cooldown_seconds"] == 45

        # System status reports seeded counts
        status = client.get("/api/system/status").json()
        assert status["cameras_total"] == 5
        assert status["faces_enrolled"] == 0
