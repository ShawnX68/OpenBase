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


@pytest.mark.asyncio
async def test_eufy_battery_updates_via_property_changed_and_poll_refresh(tmp_path: Path):
    import asyncio

    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        config_file=tmp_path / "config" / "cameras.yaml",
    )
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.connect()

    try:
        client = EufyBridgeClient(cfg, db)
        updates = []

        async def _on_updated(serial: str, info: dict):
            updates.append((serial, info.get("battery")))

        client.on_device_updated = _on_updated

        # 1. Initial discovery sets battery to 52
        client._ingest_initial_state(
            {
                "state": {
                    "driver": {"connected": True},
                    "devices": [
                        {"serialNumber": "T8224FRONT", "name": "Front Door Doorbell", "model": "T8224", "battery": 52},
                    ],
                }
            },
            schedule_fetch=False,
        )
        await asyncio.sleep(0)
        assert client.discovered_devices["T8224FRONT"]["battery"] == 52
        assert updates[-1] == ("T8224FRONT", 52)

        # 2. Partial dict without battery (or battery=None) must NOT clobber existing battery
        client._store_device_info({"serialNumber": "T8224FRONT", "name": "Front Door Doorbell", "battery": None})
        assert client.discovered_devices["T8224FRONT"]["battery"] == 52

        # 3. Live "property changed" updates battery even for a previously unseen serial
        await client.handle_message(
            {
                "type": "event",
                "event": {
                    "source": "device",
                    "event": "property changed",
                    "serialNumber": "T8224GATE",
                    "name": "battery",
                    "value": 41,
                },
            }
        )
        await asyncio.sleep(0)
        assert client.discovered_devices["T8224GATE"]["battery"] == 41
        assert updates[-1] == ("T8224GATE", 41)

        # 4. poll_refresh_devices triggers driver.poll_refresh + device.get_properties even when name is already cached
        sent_commands = []
        client.ws_connected = True

        async def _fake_send(command: str, params=None, timeout: float = 15.0):
            sent_commands.append((command, params))
            if command == "driver.poll_refresh":
                return {}
            if command == "device.get_properties":
                sn = params["serialNumber"]
                return {
                    "serialNumber": sn,
                    "properties": {
                        "name": "Front Door Doorbell" if sn == "T8224FRONT" else "FrontGate Doorbell",
                        "model": "T8224",
                        "battery": 47 if sn == "T8224FRONT" else 39,
                    },
                }
            return {}

        client.send_command = _fake_send  # type: ignore[method-assign]
        await client.poll_refresh_devices(settle_seconds=0)
        await asyncio.sleep(0)

        assert sent_commands[0] == ("driver.poll_refresh", None)
        assert client.discovered_devices["T8224FRONT"]["battery"] == 47
        assert client.discovered_devices["T8224GATE"]["battery"] == 39
        assert ("T8224FRONT", 47) in updates
        assert ("T8224GATE", 39) in updates
    finally:
        await db.close()
