from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.database import Database
from app.eufy.ws_client import EufyBridgeClient, decode_ws_buffer


def test_decode_ws_buffer_variants():
    assert decode_ws_buffer({"type": "Buffer", "data": [0, 0, 0, 1, 103]}) == b"\x00\x00\x00\x01g"
    assert decode_ws_buffer([65, 66, 67]) == b"ABC"
    assert decode_ws_buffer(b"raw") == b"raw"
    assert decode_ws_buffer(None) is None


@pytest.mark.asyncio
async def test_eufy_bridge_auth_discovery_and_doorbell_ring(tmp_path: Path):
    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        config_file=tmp_path / "config" / "cameras.yaml",
    )
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.connect()

    try:
        await db.upsert_camera(
            {
                "id": "front_doorbell",
                "name": "Front Doorbell C30",
                "model": "Video Doorbell C30",
                "source_type": "eufy_p2p",
                "eufy_serial": "T8224P0011223344",
                "enabled": True,
                "clip_seconds": 30,
            }
        )

        received_events = []
        p2p_started = []

        async def _on_event(payload):
            received_events.append(payload)

        client = EufyBridgeClient(cfg, db, on_eufy_event=_on_event)

        async def _fake_start_stream(serial, camera_id, duration_seconds=30, clip_path=None, event_id=None):
            p2p_started.append((serial, camera_id, duration_seconds))
            return True

        client.start_p2p_stream = _fake_start_stream  # type: ignore[method-assign]

        # 1. Verify interactive 2FA and CAPTCHA state transitions
        await client.handle_message({"type": "event", "event": {"source": "driver", "event": "verify code"}})
        assert client.auth_required == "tfa"

        await client.handle_message(
            {
                "type": "event",
                "event": {
                    "source": "driver",
                    "event": "captcha request",
                    "captchaId": "cap123",
                    "captcha": "data:image/png;base64,AAAA",
                },
            }
        )
        assert client.auth_required == "captcha"
        assert client.captcha_id == "cap123"

        # 2. Driver connected clears auth prompt
        await client.handle_message({"type": "event", "event": {"source": "driver", "event": "connected"}})
        assert client.driver_connected is True
        assert client.auth_required is None

        # 3. Initial state ingestion discovers C30 doorbell + Pan & Tilt cam
        client._ingest_initial_state(
            {
                "state": {
                    "driver": {"connected": True},
                    "devices": [
                        {"serialNumber": "T8224P0011223344", "name": "Front Doorbell C30", "model": "T8224", "battery": 88},
                        {"serialNumber": "T8410P0099887766", "name": "Living Room Pan & Tilt", "model": "T8410"},
                    ],
                }
            }
        )
        assert client.discovered_devices["T8224P0011223344"]["isDoorbell"] is True
        assert client.discovered_devices["T8224P0011223344"]["battery"] == 88
        assert client.discovered_devices["T8410P0099887766"]["isPanAndTilt"] is True

        # 4. Doorbell ring event dispatches trigger & wakes 30s P2P clip capture
        await client.handle_message(
            {
                "type": "event",
                "event": {
                    "source": "device",
                    "event": "rings",
                    "serialNumber": "T8224P0011223344",
                    "state": True,
                },
            }
        )
        assert len(received_events) == 1
        assert received_events[0]["event_type"] == "ring"
        assert p2p_started == [("T8224P0011223344", "front_doorbell", 30)]
    finally:
        await db.close()
