from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

import websockets

from ..config import Settings
from ..database import Database
from .p2p_recorder import P2PFrameCallback, P2PStreamRecorder

logger = logging.getLogger("openbase.eufy.ws")

EufyEventCallback = Callable[[Dict[str, Any]], Awaitable[None]]

# bropat/eufy-security-ws PTZ enum mapping
PTZ_DIRECTION_MAP = {
    "360": 0,
    "left": 1,
    "right": 2,
    "up": 3,
    "down": 4,
}

# Device events from eufy-security-ws that indicate security activity
EUFY_TRIGGER_EVENT_MAP = {
    "rings": "ring",
    "motion detected": "motion",
    "person detected": "person",
    "pet detected": "pet",
    "vehicle detected": "vehicle",
    "package delivered": "package",
    "package stranded": "package",
    "package taken": "package",
    "crying detected": "motion",
    "sound detected": "motion",
}


def decode_ws_buffer(payload: Any) -> Optional[bytes]:
    """Decode a Node.js Buffer JSON payload ({type: 'Buffer', data: [..]}) or list of ints."""
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return bytes(payload["data"])
    if isinstance(payload, list):
        return bytes(payload)
    return None


class EufyBridgeClient:
    """
    Async WebSocket client for `bropat/eufy-security-ws` (schema v21).

    Handles:
      - Auto-discovery of all Eufy devices (Video Doorbell C30, Indoor Cam Pan & Tilt 2K, etc.)
      - Interactive 2FA / CAPTCHA status tracking for user verification in the OpenBase UI
      - Real-time doorbell ring, motion, person, pet, vehicle & package events
      - Event-triggered battery-friendly P2P H.264 clip recording for Doorbell C30
      - On-demand Live View wake/sleep for Doorbell C30
      - Remote Pan & Tilt control for Indoor Cam Pan & Tilt 2K
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        on_eufy_event: Optional[EufyEventCallback] = None,
        on_p2p_frame: Optional[P2PFrameCallback] = None,
        on_clip_saved: Optional[Callable[[str, str, Path, float], Awaitable[None]]] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.on_eufy_event = on_eufy_event
        self.on_p2p_frame = on_p2p_frame
        self.on_clip_saved = on_clip_saved

        self.ws_connected: bool = False
        self.driver_connected: bool = False
        self.auth_required: Optional[str] = None  # None | "tfa" | "captcha"
        self.captcha_id: Optional[str] = None
        self.captcha_image: Optional[str] = None

        # Discovered Eufy devices indexed by serialNumber
        self.discovered_devices: Dict[str, Dict[str, Any]] = {}
        # Active P2P stream recorders indexed by serialNumber
        self._recorders: Dict[str, P2PStreamRecorder] = {}
        self._stop_timers: Dict[str, asyncio.Task] = {}
        self._active_event_ids: Dict[str, str] = {}
        self._last_snapshots: Dict[str, bytes] = {}
        self._last_seen: Dict[str, str] = {}
        self._watchdog_tasks: Dict[str, asyncio.Task] = {}
        self.on_stream_error: Optional[Callable[[str, str], Awaitable[None]]] = None
        self.on_device_updated: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None

        self._ws: Any = None
        self._pending: Dict[str, asyncio.Future] = {}
        self._task: Optional[asyncio.Task] = None
        self._poll_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        if not self.settings.eufy_enabled:
            logger.info("Eufy WebSocket bridge disabled by config")
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._connection_loop(), name="eufy-ws-client")
        if self.settings.eufy_poll_interval_seconds > 0:
            self._poll_task = asyncio.create_task(self._poll_loop(), name="eufy-ws-poll")

    async def stop(self) -> None:
        self._stop_event.set()
        for serial in list(self._recorders.keys()):
            await self._finish_p2p_session(serial, send_stop_cmd=False)
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
        for task in (self._poll_task, self._task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._poll_task = None
        self._task = None

    async def _connection_loop(self) -> None:
        backoff = 3.0
        while not self._stop_event.is_set():
            try:
                logger.info("Connecting to eufy-security-ws at %s", self.settings.eufy_ws_url)
                async with websockets.connect(
                    self.settings.eufy_ws_url,
                    max_size=16 * 1024 * 1024,
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    self._ws = ws
                    self.ws_connected = True
                    backoff = 3.0
                    logger.info("Connected to eufy-security-ws")
                    await self._handshake_and_listen(ws)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("eufy-security-ws connection lost: %s", exc)
            finally:
                self.ws_connected = False
                self._ws = None
                for fut in self._pending.values():
                    if not fut.done():
                        fut.set_exception(ConnectionError("eufy-security-ws disconnected"))
                self._pending.clear()

            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                backoff = min(30.0, backoff * 1.5)

    async def _handshake_and_listen(self, ws: Any) -> None:
        # Spawn reader first so send_command can await responses
        reader = asyncio.create_task(self._read_loop(ws))
        try:
            await asyncio.sleep(0.3)
            await self.send_command("set_api_schema", {"schemaVersion": 21})
            state_resp = await self.send_command("start_listening")
            if isinstance(state_resp, dict):
                self._ingest_initial_state(state_resp, force_fetch=True)
            if not self.driver_connected:
                await self.send_command("driver.connect")
            await reader
        finally:
            reader.cancel()
            try:
                await reader
            except asyncio.CancelledError:
                pass

    async def _read_loop(self, ws: Any) -> None:
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            await self.handle_message(msg)

    async def send_command(self, command: str, params: Optional[Dict[str, Any]] = None, timeout: float = 15.0) -> Any:
        if not self._ws or not self.ws_connected:
            raise ConnectionError("eufy-security-ws is not connected")
        msg_id = uuid.uuid4().hex[:12]
        payload: Dict[str, Any] = {"messageId": msg_id, "command": command}
        if params:
            payload.update(params)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[msg_id] = fut
        await self._ws.send(json.dumps(payload))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(msg_id, None)

    def _ingest_initial_state(
        self,
        result: Dict[str, Any],
        *,
        schedule_fetch: bool = True,
        force_fetch: bool = False,
    ) -> None:
        state = result.get("state", result)
        driver = state.get("driver", {})
        self.driver_connected = bool(driver.get("connected", False))
        if self.driver_connected:
            self.auth_required = None
            self.captcha_id = None
            self.captcha_image = None

        devices = state.get("devices", [])
        if isinstance(devices, list):
            for dev in devices:
                if isinstance(dev, str):
                    self.discovered_devices.setdefault(dev, {"serialNumber": dev})
                elif isinstance(dev, dict) and dev.get("serialNumber"):
                    self._store_device_info(dev)

        # Fetch full properties for discovered devices (schema v21 returns serial strings)
        if schedule_fetch and self.ws_connected:
            for serial, info in list(self.discovered_devices.items()):
                if force_fetch or "name" not in info:
                    asyncio.create_task(self._fetch_device_properties(serial))

    async def _fetch_device_properties(self, serial: str) -> None:
        try:
            resp = await self.send_command("device.get_properties", {"serialNumber": serial})
            if isinstance(resp, dict):
                props = resp.get("properties", resp)
                if isinstance(props, dict):
                    self._store_device_info({"serialNumber": serial, **props})
        except Exception as exc:
            logger.debug("Failed fetching properties for %s: %s", serial, exc)

    def _notify_device_updated(self, serial: str) -> None:
        if not self.on_device_updated:
            return
        info = self.discovered_devices.get(serial)
        if not info:
            return
        try:
            asyncio.get_running_loop().create_task(self.on_device_updated(serial, dict(info)))
        except RuntimeError:
            pass

    def _store_device_info(self, raw: Dict[str, Any]) -> None:
        serial = str(raw.get("serialNumber", ""))
        if not serial:
            return
        existing = self.discovered_devices.get(serial, {"serialNumber": serial})
        prev_battery = existing.get("battery")
        prev_online = existing.get("online")

        model = str(raw.get("model") or existing.get("model") or "")
        name = str(raw.get("name") or existing.get("name") or serial)
        is_doorbell = "doorbell" in name.lower() or model.upper().startswith(("T82", "E82"))
        is_ptz = "pan" in name.lower() or "tilt" in name.lower() or model.upper().startswith("T841")

        raw_battery = raw.get("battery")
        if isinstance(raw_battery, (int, float)) and not isinstance(raw_battery, bool):
            battery: Optional[int] = int(round(raw_battery))
        else:
            battery = existing.get("battery")

        online = raw.get("state", existing.get("online", 1)) != 0
        existing.update(
            {
                "serialNumber": serial,
                "name": name,
                "model": model or ("Video Doorbell" if is_doorbell else "Eufy Camera"),
                "battery": battery,
                "isDoorbell": is_doorbell,
                "isPanAndTilt": is_ptz,
                "online": online,
            }
        )
        self.discovered_devices[serial] = existing
        if battery != prev_battery or online != prev_online:
            self._notify_device_updated(serial)

    async def handle_message(self, msg: Dict[str, Any]) -> None:
        msg_type = msg.get("type")

        if msg_type == "result":
            msg_id = msg.get("messageId")
            fut = self._pending.get(msg_id) if msg_id else None
            if fut and not fut.done():
                if msg.get("success", False):
                    fut.set_result(msg.get("result", {}))
                else:
                    fut.set_exception(RuntimeError(msg.get("errorCode", "eufy_command_failed")))
            return

        if msg_type != "event":
            return

        event = msg.get("event", {})
        source = event.get("source")
        ev_name = event.get("event", "")

        if source == "driver":
            await self._handle_driver_event(ev_name, event)
        elif source == "device":
            await self._handle_device_event(ev_name, event)

    async def _handle_driver_event(self, ev_name: str, event: Dict[str, Any]) -> None:
        if ev_name == "connected":
            self.driver_connected = True
            self.auth_required = None
            self.captcha_id = None
            self.captcha_image = None
            logger.info("Eufy driver authenticated and connected")
            asyncio.create_task(self.refresh_devices(poll_cloud=False))
        elif ev_name == "disconnected":
            self.driver_connected = False
        elif ev_name == "verify code":
            self.auth_required = "tfa"
            logger.warning("Eufy account requires 2FA verification code — enter it in OpenBase Settings")
        elif ev_name == "captcha request":
            self.auth_required = "captcha"
            self.captcha_id = event.get("captchaId")
            self.captcha_image = event.get("captcha")
            logger.warning("Eufy account requires user CAPTCHA — open OpenBase Settings to complete")

    async def _handle_device_event(self, ev_name: str, event: Dict[str, Any]) -> None:
        serial = str(event.get("serialNumber", ""))
        if not serial:
            return

        self._last_seen[serial] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Raw livestream H.264 video chunks
        if ev_name == "livestream video data":
            recorder = self._recorders.get(serial)
            if recorder and recorder.active:
                raw_bytes = decode_ws_buffer(event.get("buffer"))
                if raw_bytes:
                    await recorder.feed_video(raw_bytes)
            return

        # 2. Livestream lifecycle notifications
        if ev_name == "livestream stopped":
            if serial in self._recorders:
                await self._finish_p2p_session(serial, send_stop_cmd=False)
            return

        # 3. Device property updates (battery, name, ringing flag, push snapshots, etc.)
        if ev_name == "property changed":
            prop_name = event.get("name")
            prop_val = event.get("value")
            if prop_name:
                info = self.discovered_devices.setdefault(serial, {"serialNumber": serial})
                prev_val = info.get(prop_name)
                if prop_name == "battery" and isinstance(prop_val, (int, float)) and not isinstance(prop_val, bool):
                    prop_val = int(round(prop_val))
                info[prop_name] = prop_val
                if prop_name in ("battery", "state") and prop_val != prev_val:
                    if prop_name == "state":
                        info["online"] = prop_val != 0
                    self._notify_device_updated(serial)
            if prop_name == "ringing" and prop_val is True:
                await self._handle_trigger_event(serial, "ring", event)
            elif prop_name == "picture" and isinstance(prop_val, dict):
                raw_img = decode_ws_buffer(prop_val.get("data"))
                if raw_img and len(raw_img) > 500:
                    await self._ingest_push_snapshot(serial, raw_img)
            return

        # 4. Security trigger events (ring, motion, person, pet, vehicle, package)
        mapped_type = EUFY_TRIGGER_EVENT_MAP.get(ev_name)
        if mapped_type:
            # Only act on rising edge (state=True or state omitted)
            if event.get("state", True) is False:
                return
            await self._handle_trigger_event(serial, mapped_type, event)

    async def _handle_trigger_event(self, serial: str, trigger_type: str, raw_event: Dict[str, Any]) -> None:
        cam = await self.db.get_camera_by_serial(serial)
        if not cam or not cam.get("enabled", True):
            logger.debug("Ignoring Eufy event %s for unbound serial %s", trigger_type, serial)
            return

        event_id = uuid.uuid4().hex[:16]
        logger.info("Eufy P2P event '%s' on %s (%s)", trigger_type, cam["name"], serial)

        if self.on_eufy_event:
            await self.on_eufy_event(
                {
                    "event_id": event_id,
                    "camera": cam,
                    "event_type": trigger_type,
                    "raw": raw_event,
                }
            )

        # For battery P2P devices (Doorbell C30), wake livestream briefly to record local MP4 clip + run AI
        if cam["source_type"] == "eufy_p2p":
            duration = int(cam.get("clip_seconds") or self.settings.doorbell_clip_seconds)
            clip_path = self.settings.clips_dir / f"{cam['id']}_{event_id}.mp4"
            await self.start_p2p_stream(
                serial=serial,
                camera_id=cam["id"],
                duration_seconds=duration,
                clip_path=clip_path,
                event_id=event_id,
            )

    async def start_p2p_stream(
        self,
        serial: str,
        camera_id: str,
        duration_seconds: int = 30,
        clip_path: Optional[Path] = None,
        event_id: Optional[str] = None,
    ) -> bool:
        """Start a time-bounded P2P livestream from a battery Eufy device (e.g., Doorbell C30)."""
        if not serial:
            return False

        # If already streaming, extend the auto-stop timer
        if serial in self._recorders and self._recorders[serial].active:
            self._schedule_auto_stop(serial, duration_seconds)
            return True

        async def _capture_frame(cam_id: str, jpeg: bytes) -> None:
            self._last_snapshots[serial] = jpeg
            if self.on_p2p_frame:
                await self.on_p2p_frame(cam_id, jpeg)

        recorder = P2PStreamRecorder(
            camera_id=camera_id,
            settings=self.settings,
            clip_path=clip_path,
            on_frame=_capture_frame,
        )
        ok = await recorder.start()
        if not ok:
            return False

        self._recorders[serial] = recorder
        if event_id:
            self._active_event_ids[serial] = event_id

        try:
            await self.send_command("device.start_livestream", {"serialNumber": serial})
        except Exception as exc:
            # Handle LivestreamAlreadyRunningError gracefully by keeping recorder listening
            if "already_running" not in str(exc).lower():
                logger.warning("Failed to start P2P livestream for %s: %s", serial, exc)
                await self._finish_p2p_session(serial, send_stop_cmd=False)
                return False

        self._schedule_auto_stop(serial, duration_seconds)
        self._schedule_stream_watchdog(serial, camera_id, timeout_seconds=12)
        return True

    async def _ingest_push_snapshot(self, serial: str, jpeg: bytes) -> None:
        """Process a push-notification snapshot image (works even when C30 WebRTC live P2P is unavailable)."""
        self._last_snapshots[serial] = jpeg
        cam = await self.db.get_camera_by_serial(serial)
        if cam and self.on_p2p_frame:
            try:
                await self.on_p2p_frame(cam["id"], jpeg)
            except Exception as exc:
                logger.debug("Push snapshot AI callback failed for %s: %s", serial, exc)

    def _schedule_stream_watchdog(self, serial: str, camera_id: str, timeout_seconds: int = 12) -> None:
        old = self._watchdog_tasks.pop(serial, None)
        if old:
            old.cancel()

        async def _watch() -> None:
            try:
                await asyncio.sleep(timeout_seconds)
                rec = self._recorders.get(serial)
                if rec and rec.active and rec.bytes_received == 0:
                    logger.warning(
                        "No P2P video received from %s within %ds (device may use Eufy WebRTC instead of legacy P2P)",
                        serial,
                        timeout_seconds,
                    )
                    await self._finish_p2p_session(serial, send_stop_cmd=True)
                    if self.on_stream_error:
                        await self.on_stream_error(
                            camera_id,
                            "Doorbell did not respond to legacy P2P live view (C30 firmware 3.5+ uses Eufy WebRTC; push alerts & snapshots still work).",
                        )
            except asyncio.CancelledError:
                pass

        self._watchdog_tasks[serial] = asyncio.create_task(_watch())

    def _schedule_auto_stop(self, serial: str, seconds: int) -> None:
        old = self._stop_timers.pop(serial, None)
        if old:
            old.cancel()

        async def _timer() -> None:
            try:
                await asyncio.sleep(max(5, seconds))
                await self._finish_p2p_session(serial, send_stop_cmd=True)
            except asyncio.CancelledError:
                pass

        self._stop_timers[serial] = asyncio.create_task(_timer())

    async def stop_p2p_stream(self, serial: str) -> None:
        await self._finish_p2p_session(serial, send_stop_cmd=True)

    async def _finish_p2p_session(self, serial: str, send_stop_cmd: bool) -> None:
        timer = self._stop_timers.pop(serial, None)
        if timer:
            timer.cancel()
        watchdog = self._watchdog_tasks.pop(serial, None)
        if watchdog:
            watchdog.cancel()

        recorder = self._recorders.pop(serial, None)
        event_id = self._active_event_ids.pop(serial, None)

        if send_stop_cmd and self.ws_connected:
            try:
                await self.send_command("device.stop_livestream", {"serialNumber": serial})
            except Exception:
                pass

        if recorder:
            duration = max(0.0, time.time() - recorder.started_at) if recorder.started_at else 0.0
            saved_path = await recorder.stop()
            if saved_path and event_id and self.on_clip_saved:
                await self.on_clip_saved(recorder.camera_id, event_id, saved_path, round(duration, 1))

    async def pan_and_tilt(self, serial: str, direction: str) -> bool:
        if not serial or direction not in PTZ_DIRECTION_MAP:
            return False
        await self.send_command(
            "device.pan_and_tilt",
            {"serialNumber": serial, "direction": PTZ_DIRECTION_MAP[direction]},
        )
        return True

    async def submit_verify_code(self, code: str) -> None:
        await self.send_command("driver.set_verify_code", {"verifyCode": code.strip()})
        self.auth_required = None

    async def submit_captcha(self, captcha_code: str, captcha_id: Optional[str] = None) -> None:
        cid = captcha_id or self.captcha_id or ""
        await self.send_command("driver.set_captcha", {"captchaId": cid, "captcha": captcha_code.strip()})
        self.auth_required = None
        self.captcha_id = None
        self.captcha_image = None

    async def _poll_loop(self) -> None:
        interval = max(60, int(self.settings.eufy_poll_interval_seconds))
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                break
            except asyncio.TimeoutError:
                pass
            if self.ws_connected and self.driver_connected:
                await self.poll_refresh_devices()

    async def poll_refresh_devices(self, settle_seconds: float = 2.0) -> None:
        """Ask eufy-security-ws to refresh Eufy cloud data (battery, status) without waking P2P."""
        if not self.ws_connected:
            return
        try:
            await self.send_command("driver.poll_refresh", timeout=20.0)
        except Exception as exc:
            logger.debug("driver.poll_refresh failed: %s", exc)
        if settle_seconds > 0:
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=settle_seconds)
                return
            except asyncio.TimeoutError:
                pass
        serials = list(self.discovered_devices.keys())
        if serials and self.ws_connected:
            await asyncio.gather(*(self._fetch_device_properties(s) for s in serials), return_exceptions=True)

    async def refresh_devices(self, *, poll_cloud: bool = True, settle_seconds: float = 1.5) -> List[Dict[str, Any]]:
        if not self.ws_connected:
            return list(self.discovered_devices.values())
        try:
            if poll_cloud and self.driver_connected:
                try:
                    await self.send_command("driver.poll_refresh", timeout=15.0)
                    if settle_seconds > 0:
                        await asyncio.sleep(settle_seconds)
                except Exception as exc:
                    logger.debug("refresh_devices poll_refresh skipped: %s", exc)
            resp = await self.send_command("start_listening")
            if isinstance(resp, dict):
                self._ingest_initial_state(resp, schedule_fetch=False)
            serials = list(self.discovered_devices.keys())
            if serials:
                await asyncio.gather(*(self._fetch_device_properties(s) for s in serials), return_exceptions=True)
        except Exception as exc:
            logger.debug("refresh_devices failed: %s", exc)
        return list(self.discovered_devices.values())

    def get_device_runtime(self, serial: str) -> Dict[str, Any]:
        info = self.discovered_devices.get(serial, {})
        rec = self._recorders.get(serial)
        if rec and rec.active:
            status = "streaming" if rec.bytes_received > 0 else "waking"
        elif serial in self.discovered_devices:
            status = "standby"
        else:
            status = "unconfigured"
        return {
            "status": status,
            "battery": info.get("battery"),
            "last_seen": self._last_seen.get(serial),
        }

    def get_latest_snapshot(self, serial: str) -> Optional[bytes]:
        rec = self._recorders.get(serial)
        if rec and rec.latest_jpeg:
            return rec.latest_jpeg
        return self._last_snapshots.get(serial)
