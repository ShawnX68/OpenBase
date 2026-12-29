from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.config import Settings
from app.database import Database
from app.eufy.p2p_recorder import detect_annexb_codec
from app.eufy.ws_client import EufyBridgeClient, decode_ws_buffer, normalize_bridge_urls


def test_decode_ws_buffer_variants():
    assert decode_ws_buffer({"type": "Buffer", "data": [0, 0, 0, 1, 103]}) == b"\x00\x00\x00\x01g"
    assert decode_ws_buffer([65, 66, 67]) == b"ABC"
    assert decode_ws_buffer(b"raw") == b"raw"
    assert decode_ws_buffer(None) is None


def test_normalize_bridge_urls():
    assert normalize_bridge_urls("ws://eufy-security-ws:3000") == (
        "ws://eufy-security-ws:3000/ws",
        "http://eufy-security-ws:3000",
    )
    assert normalize_bridge_urls("ws://eufy-security-ws:3000/ws") == (
        "ws://eufy-security-ws:3000/ws",
        "http://eufy-security-ws:3000",
    )
    assert normalize_bridge_urls("wss://bridge.local:3443/ws") == (
        "wss://bridge.local:3443/ws",
        "https://bridge.local:3443",
    )


def test_detect_annexb_codec():
    h264_sps = b"\x00\x00\x00\x01\x67\x42\x00\x1f"
    assert detect_annexb_codec(h264_sps) == "h264"

    # HEVC VPS (type 32 -> 0x40 0x01) + SPS (type 33 -> 0x42 0x01)
    hevc_vps_sps = b"\x00\x00\x00\x01\x40\x01\x0c\x01\x00\x00\x00\x01\x42\x01\x01\x01"
    assert detect_annexb_codec(hevc_vps_sps) == "hevc"


@pytest.mark.asyncio
async def test_eufy_bridge_auth_discovery_ptz_and_doorbell_ring(tmp_path: Path):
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

        # 1. Verify interactive 2FA and CAPTCHA state transitions from ha-eufy-sdk-bridge
        await client.handle_message(
            {"event": "hello", "schemaVersion": 1, "auth": {"state": "require_2fa", "method": "email"}}
        )
        assert client.auth_required == "tfa"
        assert client.driver_connected is False

        await client.handle_message(
            {
                "event": "auth",
                "state": "require_captcha",
                "image": "data:image/png;base64,AAAA",
                "retry": False,
            }
        )
        assert client.auth_required == "captcha"
        assert client.captcha_image == "data:image/png;base64,AAAA"

        # 2. Ready event clears auth prompt and marks driver connected
        await client.handle_message({"event": "ready", "schemaVersion": 1})
        assert client.driver_connected is True
        assert client.auth_required is None

        # 3. devices.list response discovers C30 doorbell + Pan & Tilt cam
        sent_commands = []
        client.ws_connected = True

        async def _fake_send(command: str, params=None, timeout: float = 20.0):
            sent_commands.append((command, params))
            if command == "devices.list":
                return {
                    "ok": True,
                    "devices": [
                        {
                            "sn": "T8224P0011223344",
                            "name": "Front Doorbell C30",
                            "model": "T8224",
                            "modelName": "Video Doorbell C30",
                            "capabilities": ["video", "snapshot", "motion", "camera", "battery"],
                            "state": {"battery": 100},
                            "stream": "/stream/T8224P0011223344",
                            "power": "battery",
                            "online": True,
                        },
                        {
                            "sn": "T8410P0099887766",
                            "name": "Living Room Pan & Tilt",
                            "model": "T8410",
                            "modelName": "Indoor Cam Pan & Tilt",
                            "capabilities": ["video", "camera", "ptz"],
                            "state": {},
                            "stream": "/stream/T8410P0099887766",
                            "power": "wired",
                            "online": True,
                        },
                    ],
                }
            return {"ok": True}

        client.send_command = _fake_send  # type: ignore[method-assign]
        # Avoid background HTTP snapshot call during unit test
        client._last_snapshots["T8224P0011223344"] = b"fakejpg"
        client._last_snapshots["T8410P0099887766"] = b"fakejpg"

        await client.refresh_devices()
        assert client.discovered_devices["T8224P0011223344"]["isDoorbell"] is True
        assert client.discovered_devices["T8224P0011223344"]["battery"] == 100
        assert client.discovered_devices["T8410P0099887766"]["isPanAndTilt"] is True

        # 4. PTZ sends device.action with direction verb
        ok = await client.pan_and_tilt("T8410P0099887766", "left")
        assert ok is True
        assert ("device.action", {"sn": "T8410P0099887766", "action": "left"}) in sent_commands

        # 5. doorbellPress event dispatches ring trigger & wakes 30s live clip capture
        await client.handle_message({"event": "doorbellPress", "deviceSn": "T8224P0011223344"})
        assert len(received_events) == 1
        assert received_events[0]["event_type"] == "ring"
        assert p2p_started == [("T8224P0011223344", "front_doorbell", 30)]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_eufy_battery_updates_via_events_and_poll(tmp_path: Path):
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
        client.ws_connected = True
        client.driver_connected = True
        updates = []

        async def _on_updated(serial: str, info: dict):
            updates.append((serial, info.get("battery")))

        client.on_device_updated = _on_updated

        # 1. Initial store sets battery to 52
        client._store_device_info(
            {"sn": "T8224FRONT", "name": "Front Door Doorbell", "model": "T8224", "state": {"battery": 52}}
        )
        await asyncio.sleep(0)
        assert client.discovered_devices["T8224FRONT"]["battery"] == 52
        assert updates[-1] == ("T8224FRONT", 52)

        # 2. Partial dict with battery=None must NOT clobber existing battery
        client._store_device_info({"sn": "T8224FRONT", "name": "Front Door Doorbell", "state": {"battery": None}})
        assert client.discovered_devices["T8224FRONT"]["battery"] == 52

        # 3. Live batteryLevel event (string percentage) updates unseen serial
        await client.handle_message({"event": "batteryLevel", "deviceSn": "T8224GATE", "to": "98"})
        await asyncio.sleep(0)
        assert client.discovered_devices["T8224GATE"]["battery"] == 98
        assert updates[-1] == ("T8224GATE", 98)

        # 4. Live propertyChanged event updates battery
        await client.handle_message(
            {"event": "propertyChanged", "deviceSn": "T8224FRONT", "property": "battery", "value": 100}
        )
        await asyncio.sleep(0)
        assert client.discovered_devices["T8224FRONT"]["battery"] == 100
        assert updates[-1] == ("T8224FRONT", 100)

        # 5. poll_refresh_devices reads devices.list and propagates changes
        async def _fake_send(command: str, params=None, timeout: float = 20.0):
            if command == "devices.list":
                return {
                    "ok": True,
                    "devices": [
                        {"sn": "T8224FRONT", "name": "Front Door Doorbell", "model": "T8224", "state": {"battery": 99}},
                        {"sn": "T8224GATE", "name": "FrontGate Doorbell", "model": "T8224", "state": {"battery": 100}},
                    ],
                }
            return {"ok": True}

        client.send_command = _fake_send  # type: ignore[method-assign]
        await client.poll_refresh_devices()
        await asyncio.sleep(0)

        assert client.discovered_devices["T8224FRONT"]["battery"] == 99
        assert client.discovered_devices["T8224GATE"]["battery"] == 100
        assert ("T8224FRONT", 99) in updates
        assert ("T8224GATE", 100) in updates
    finally:
        await db.close()
