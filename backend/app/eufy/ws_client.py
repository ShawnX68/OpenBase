from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import urlparse, urlunparse

import httpx
import websockets

from ..config import Settings
from ..database import Database
from .p2p_recorder import P2PFrameCallback, P2PStreamRecorder, detect_annexb_codec

logger = logging.getLogger("openbase.eufy.ws")

EufyEventCallback = Callable[[Dict[str, Any]], Awaitable[None]]

# ha-eufy-sdk-bridge `device.action` verbs for PTZ cameras
PTZ_ACTION_MAP = {
    "360": "calibrate",
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
}

# Semantic push events forwarded by ha-eufy-sdk-bridge (schema v1)
BRIDGE_TRIGGER_EVENT_MAP = {
    "doorbellPress": "ring",
    "motion": "motion",
    "personDetected": "person",
    "strangerDetected": "person",
    "petDetection": "pet",
    "dogDetected": "pet",
    "vehicleDetected": "vehicle",
    "packageDelivered": "package",
    "packageStranded": "package",
    "packageTaken": "package",
    "cryingDetected": "motion",
    "soundDetected": "motion",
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


def normalize_bridge_urls(ws_url: str) -> tuple[str, str]:
    """
    Normalize a bridge WebSocket URL into (ws_endpoint, http_base_url).
    Accepts both `ws://host:3000` (legacy) and `ws://host:3000/ws` (ha-eufy-sdk-bridge).
    """
    parsed = urlparse(ws_url.strip())
    scheme = parsed.scheme or "ws"
    netloc = parsed.netloc
    path = parsed.path.rstrip("/")
    if not path.endswith("/ws"):
        ws_path = f"{path}/ws" if path else "/ws"
    else:
        ws_path = path
    base_path = ws_path[: -len("/ws")]
    http_scheme = "https" if scheme == "wss" else "http"
    normalized_ws = urlunparse((scheme, netloc, ws_path, "", "", ""))
    http_base = urlunparse((http_scheme, netloc, base_path, "", "", "")).rstrip("/")
    return normalized_ws, http_base


def _coerce_battery(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    if isinstance(val, str):
        try:
            return int(round(float(val.strip())))
        except ValueError:
            return None
    return None


class EufyBridgeClient:
    """
    Async client for `mega-yfue/ha-eufy-sdk-bridge` (schema v1).

    Handles:
      - Auto-discovery of all Eufy devices (Video Doorbell C30 / T8224, Pan & Tilt 2K / T8410, etc.)
      - Interactive 2FA / CAPTCHA auth over `/ws` (`auth.status`, `auth.submit`)
      - Real-time doorbell ring, motion, person, pet, vehicle & package events + battery updates
      - On-demand & event-triggered live streaming via HTTP `/stream/<sn>` (disconnecting stops the camera)
      - Stored event & last-screen JPEG snapshot fetching via `/event-image/<sn>` and `/snapshot/<sn>?mode=stored`
      - Remote Pan & Tilt control via `device.action`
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

        self._ws_url, self._http_base_url = normalize_bridge_urls(settings.eufy_ws_url)

        self.ws_connected: bool = False
        self.driver_connected: bool = False
        self.auth_required: Optional[str] = None  # None | "tfa" | "captcha"
        self.captcha_id: Optional[str] = None
        self.captcha_image: Optional[str] = None

        # Discovered Eufy devices indexed by serialNumber
        self.discovered_devices: Dict[str, Dict[str, Any]] = {}
        # Active live stream recorders & HTTP pull tasks indexed by serialNumber
        self._recorders: Dict[str, P2PStreamRecorder] = {}
        self._stream_tasks: Dict[str, asyncio.Task] = {}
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
            logger.info("Eufy SDK bridge disabled by config")
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._connection_loop(), name="eufy-bridge-ws")
        if self.settings.eufy_poll_interval_seconds > 0:
            self._poll_task = asyncio.create_task(self._poll_loop(), name="eufy-bridge-poll")

    async def stop(self) -> None:
        self._stop_event.set()
        for serial in list(set(self._recorders.keys()) | set(self._stream_tasks.keys())):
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
                logger.info("Connecting to ha-eufy-sdk-bridge at %s", self._ws_url)
                async with websockets.connect(
                    self._ws_url,
                    max_size=16 * 1024 * 1024,
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    self._ws = ws
                    self.ws_connected = True
                    backoff = 3.0
                    logger.info("Connected to ha-eufy-sdk-bridge")
                    await self._handshake_and_listen(ws)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("ha-eufy-sdk-bridge connection lost: %s", exc)
            finally:
                self.ws_connected = False
                self._ws = None
                for fut in self._pending.values():
                    if not fut.done():
                        fut.set_exception(ConnectionError("ha-eufy-sdk-bridge disconnected"))
                self._pending.clear()

            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                backoff = min(30.0, backoff * 1.5)

    async def _handshake_and_listen(self, ws: Any) -> None:
        reader = asyncio.create_task(self._read_loop(ws))
        try:
            await asyncio.sleep(0.2)
            resp = await self.send_command("auth.status")
            if isinstance(resp, dict) and isinstance(resp.get("auth"), dict):
                self._apply_auth_state(resp["auth"])
            if self.driver_connected:
                await self.refresh_devices()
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

    async def send_command(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: float = 20.0,
    ) -> Any:
        if not self._ws or not self.ws_connected:
            raise ConnectionError("ha-eufy-sdk-bridge is not connected")
        msg_id = uuid.uuid4().hex[:12]
        payload: Dict[str, Any] = {"id": msg_id, "cmd": command}
        if params:
            payload.update(params)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[msg_id] = fut
        await self._ws.send(json.dumps(payload))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(msg_id, None)

    def _apply_auth_state(self, auth: Dict[str, Any]) -> None:
        state = str(auth.get("state") or "")
        was_connected = self.driver_connected
        if state == "ok":
            self.driver_connected = True
            self.auth_required = None
            self.captcha_id = None
            self.captcha_image = None
            if not was_connected and self.ws_connected:
                logger.info("Eufy SDK bridge authenticated and ready")
                try:
                    asyncio.get_running_loop().create_task(self.refresh_devices())
                except RuntimeError:
                    pass
        elif state == "require_2fa":
            self.driver_connected = False
            self.auth_required = "tfa"
            self.captcha_id = None
            self.captcha_image = None
            logger.warning("Eufy account requires 2FA verification code — enter it in OpenBase Settings")
        elif state == "require_captcha":
            self.driver_connected = False
            self.auth_required = "captcha"
            self.captcha_id = "bridge"
            self.captcha_image = auth.get("image")
            logger.warning("Eufy account requires user CAPTCHA — open OpenBase Settings to complete")
        elif state in ("pending", "reauth"):
            self.driver_connected = False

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
        serial = str(raw.get("sn") or raw.get("serialNumber") or "")
        if not serial or raw.get("error"):
            return
        existing = self.discovered_devices.get(serial, {"serialNumber": serial})
        prev_battery = existing.get("battery")
        prev_online = existing.get("online")

        state_map = raw.get("state") if isinstance(raw.get("state"), dict) else {}
        caps = raw.get("capabilities") if isinstance(raw.get("capabilities"), list) else existing.get("capabilities", [])

        model = str(raw.get("model") or existing.get("model") or "")
        model_name = str(raw.get("modelName") or existing.get("modelName") or "")
        name = str(raw.get("name") or existing.get("name") or model_name or serial)

        lower_name = f"{name} {model_name}".lower()
        is_doorbell = (
            "doorbell" in lower_name
            or "doorbell" in caps
            or model.upper().startswith(("T82", "E82"))
        )
        is_ptz = (
            "ptz" in caps
            or "pan" in lower_name
            or "tilt" in lower_name
            or model.upper().startswith("T841")
        )

        raw_battery = (
            state_map.get("battery")
            if "battery" in state_map
            else state_map.get("batteryLevel", raw.get("battery"))
        )
        parsed_battery = _coerce_battery(raw_battery)
        battery = parsed_battery if parsed_battery is not None else existing.get("battery")

        online = raw.get("online")
        if online is None:
            online = existing.get("online", True)
        online = bool(online)

        existing.update(
            {
                "serialNumber": serial,
                "name": name,
                "model": model or model_name or ("Video Doorbell" if is_doorbell else "Eufy Camera"),
                "modelName": model_name or existing.get("modelName") or "",
                "battery": battery,
                "isDoorbell": is_doorbell,
                "isPanAndTilt": is_ptz,
                "online": online,
                "capabilities": list(caps),
                "stream": raw.get("stream", existing.get("stream")),
                "power": raw.get("power", existing.get("power")),
            }
        )
        self.discovered_devices[serial] = existing
        if battery != prev_battery or online != prev_online:
            self._notify_device_updated(serial)

    async def handle_message(self, msg: Dict[str, Any]) -> None:
        # 1. Command replies carry `id` + `ok`
        if "id" in msg:
            msg_id = str(msg["id"])
            fut = self._pending.get(msg_id)
            if fut and not fut.done():
                if msg.get("ok", False):
                    fut.set_result(msg)
                else:
                    fut.set_exception(RuntimeError(msg.get("error", "eufy_command_failed")))
            return

        # 2. Unsolicited bridge events carry `event`
        ev_name = str(msg.get("event") or "")
        if not ev_name:
            return

        if ev_name == "hello":
            auth = msg.get("auth")
            if isinstance(auth, dict):
                self._apply_auth_state(auth)
            return

        if ev_name == "auth":
            self._apply_auth_state(msg)
            return

        if ev_name == "ready":
            self._apply_auth_state({"state": "ok"})
            return

        serial = str(msg.get("deviceSn") or msg.get("serialNumber") or "")
        if not serial:
            return

        self._last_seen[serial] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        if ev_name == "propertyChanged":
            prop_name = msg.get("property") or msg.get("name")
            prop_val = msg.get("value")
            if prop_name in ("battery", "batteryLevel"):
                parsed = _coerce_battery(prop_val)
                if parsed is not None:
                    info = self.discovered_devices.setdefault(serial, {"serialNumber": serial})
                    prev = info.get("battery")
                    info["battery"] = parsed
                    if parsed != prev:
                        self._notify_device_updated(serial)
                elif self.ws_connected:
                    asyncio.create_task(self._fetch_device_state(serial))
            elif prop_name and serial in self.discovered_devices and prop_val is not None:
                self.discovered_devices[serial][prop_name] = prop_val
            return

        if ev_name == "batteryLevel":
            raw_val = msg.get("to") if msg.get("to") is not None else msg.get("value")
            parsed = _coerce_battery(raw_val)
            if parsed is not None:
                info = self.discovered_devices.setdefault(serial, {"serialNumber": serial})
                prev = info.get("battery")
                info["battery"] = parsed
                if parsed != prev:
                    self._notify_device_updated(serial)
            return

        if ev_name == "batteryAlert":
            if self.ws_connected:
                asyncio.create_task(self._fetch_device_state(serial))
            return

        if ev_name in ("eventImageUpdated", "lastScreenUpdated"):
            endpoint = f"/event-image/{serial}" if ev_name == "eventImageUpdated" else f"/last-screen/{serial}"
            asyncio.create_task(self._fetch_and_ingest_snapshot(serial, endpoint, run_ai=(ev_name == "eventImageUpdated")))
            return

        if ev_name == "streamState":
            return

        mapped_type = BRIDGE_TRIGGER_EVENT_MAP.get(ev_name)
        if mapped_type:
            await self._handle_trigger_event(serial, mapped_type, msg)

    async def _fetch_device_state(self, serial: str) -> None:
        if not self.ws_connected or not self.driver_connected:
            return
        try:
            resp = await self.send_command("device.state", {"sn": serial})
            if isinstance(resp, dict) and isinstance(resp.get("device"), dict):
                self._store_device_info(resp["device"])
        except Exception as exc:
            logger.debug("device.state failed for %s: %s", serial, exc)

    async def _fetch_and_ingest_snapshot(self, serial: str, path: str, *, run_ai: bool = False) -> Optional[bytes]:
        if not self.driver_connected:
            return None
        url = f"{self._http_base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(url)
                if r.status_code == 200 and len(r.content) > 500:
                    self._last_snapshots[serial] = r.content
                    if run_ai:
                        await self._ingest_push_snapshot(serial, r.content)
                    return r.content
        except Exception as exc:
            logger.debug("Snapshot fetch failed for %s (%s): %s", serial, path, exc)
        return None

    async def _handle_trigger_event(self, serial: str, trigger_type: str, raw_event: Dict[str, Any]) -> None:
        cam = await self.db.get_camera_by_serial(serial)
        if not cam or not cam.get("enabled", True):
            logger.debug("Ignoring Eufy event %s for unbound serial %s", trigger_type, serial)
            return

        event_id = uuid.uuid4().hex[:16]
        logger.info("Eufy event '%s' on %s (%s)", trigger_type, cam["name"], serial)

        if self.on_eufy_event:
            await self.on_eufy_event(
                {
                    "event_id": event_id,
                    "camera": cam,
                    "event_type": trigger_type,
                    "raw": raw_event,
                }
            )

        # Fetch stored event thumbnail (non-blocking, doesn't wake battery) for quick AI snapshot
        asyncio.create_task(self._fetch_and_ingest_snapshot(serial, f"/snapshot/{serial}?mode=stored", run_ai=True))

        # For battery P2P devices (Doorbell C30), open live stream briefly to record local MP4 clip + run AI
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
        """Open a time-bounded live video stream from ha-eufy-sdk-bridge (`/stream/<sn>`)."""
        if not serial or not self.driver_connected:
            return False

        # If already streaming or waking, extend the auto-stop timer
        existing_task = self._stream_tasks.get(serial)
        if existing_task and not existing_task.done():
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
        self._recorders[serial] = recorder
        if event_id:
            self._active_event_ids[serial] = event_id

        stream_task = asyncio.create_task(
            self._http_stream_worker(serial, camera_id, recorder),
            name=f"eufy-stream-{camera_id}",
        )
        self._stream_tasks[serial] = stream_task
        self._schedule_auto_stop(serial, duration_seconds)
        # C30 (T8224) standalone RTC live sessions typically wake in 7.5–13s; allow up to 25s
        self._schedule_stream_watchdog(serial, camera_id, timeout_seconds=25)
        return True

    async def _http_stream_worker(self, serial: str, camera_id: str, recorder: P2PStreamRecorder) -> None:
        url = f"{self._http_base_url}/stream/{serial}"
        error_msg: Optional[str] = None
        try:
            timeout = httpx.Timeout(connect=10.0, read=35.0, write=10.0, pool=10.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode("utf-8", errors="ignore")
                        try:
                            detail = json.loads(body).get("error") or body
                        except Exception:
                            detail = body or f"HTTP {resp.status_code}"
                        error_msg = f"Bridge could not open stream ({resp.status_code}): {detail}"
                        logger.warning("Stream open failed for %s: %s", serial, error_msg)
                        return

                    started = False
                    async for chunk in resp.aiter_bytes(chunk_size=32768):
                        if not chunk:
                            continue
                        if not started:
                            codec = detect_annexb_codec(chunk)
                            logger.info("Live stream started for %s (%s, codec=%s)", camera_id, serial, codec)
                            ok = await recorder.start(codec=codec)
                            if not ok:
                                error_msg = "Failed to start local FFmpeg stream recorder"
                                return
                            started = True
                        await recorder.feed_video(chunk)
                        if not recorder.active:
                            break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_msg = f"Live stream error: {exc}"
            logger.warning("HTTP stream error for %s: %s", serial, exc)
        finally:
            if error_msg and recorder.bytes_received == 0 and self.on_stream_error:
                try:
                    await self.on_stream_error(camera_id, error_msg)
                except Exception:
                    pass
            # If the worker ended on its own (error or camera closed stream), clean up session state
            if self._stream_tasks.get(serial) is asyncio.current_task():
                asyncio.create_task(self._finish_p2p_session(serial, send_stop_cmd=False))

    async def _ingest_push_snapshot(self, serial: str, jpeg: bytes) -> None:
        """Process a stored/push snapshot image through the local AI pipeline."""
        self._last_snapshots[serial] = jpeg
        cam = await self.db.get_camera_by_serial(serial)
        if cam and self.on_p2p_frame:
            try:
                await self.on_p2p_frame(cam["id"], jpeg)
            except Exception as exc:
                logger.debug("Push snapshot AI callback failed for %s: %s", serial, exc)

    def _schedule_stream_watchdog(self, serial: str, camera_id: str, timeout_seconds: int = 25) -> None:
        old = self._watchdog_tasks.pop(serial, None)
        if old:
            old.cancel()

        async def _watch() -> None:
            try:
                await asyncio.sleep(timeout_seconds)
                rec = self._recorders.get(serial)
                if rec and rec.bytes_received == 0:
                    logger.warning("No live video received from %s within %ds", serial, timeout_seconds)
                    await self._finish_p2p_session(serial, send_stop_cmd=True)
                    if self.on_stream_error:
                        await self.on_stream_error(
                            camera_id,
                            f"Camera did not deliver video within {timeout_seconds}s. Check bridge logs or try again.",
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

        stream_task = self._stream_tasks.pop(serial, None)
        if stream_task and stream_task is not asyncio.current_task() and not stream_task.done():
            stream_task.cancel()
            try:
                await stream_task
            except asyncio.CancelledError:
                pass

        recorder = self._recorders.pop(serial, None)
        event_id = self._active_event_ids.pop(serial, None)

        if send_stop_cmd and self.ws_connected and self.driver_connected:
            try:
                await self.send_command("stream.stop", {"sn": serial}, timeout=5.0)
            except Exception:
                pass

        if recorder:
            duration = max(0.0, time.time() - recorder.started_at) if recorder.started_at else 0.0
            saved_path = await recorder.stop()
            if saved_path and event_id and self.on_clip_saved:
                await self.on_clip_saved(recorder.camera_id, event_id, saved_path, round(duration, 1))

    async def pan_and_tilt(self, serial: str, direction: str) -> bool:
        action = PTZ_ACTION_MAP.get(direction)
        if not serial or not action:
            return False
        await self.send_command("device.action", {"sn": serial, "action": action})
        return True

    async def submit_verify_code(self, code: str) -> None:
        resp = await self.send_command("auth.submit", {"code": code.strip()}, timeout=30.0)
        if isinstance(resp, dict) and isinstance(resp.get("auth"), dict):
            self._apply_auth_state(resp["auth"])
        else:
            self.auth_required = None

    async def submit_captcha(self, captcha_code: str, captcha_id: Optional[str] = None) -> None:
        resp = await self.send_command("auth.submit", {"captcha": captcha_code.strip()}, timeout=30.0)
        if isinstance(resp, dict) and isinstance(resp.get("auth"), dict):
            self._apply_auth_state(resp["auth"])
        else:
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

    async def poll_refresh_devices(self) -> None:
        """Re-read device state (battery, online) from ha-eufy-sdk-bridge without waking battery cameras."""
        if not self.ws_connected or not self.driver_connected:
            return
        try:
            resp = await self.send_command("devices.list", timeout=25.0)
            if isinstance(resp, dict) and isinstance(resp.get("devices"), list):
                for dev in resp["devices"]:
                    if isinstance(dev, dict):
                        self._store_device_info(dev)
        except Exception as exc:
            logger.debug("poll_refresh_devices failed: %s", exc)

    async def refresh_devices(self) -> List[Dict[str, Any]]:
        if not self.ws_connected or not self.driver_connected:
            return list(self.discovered_devices.values())
        try:
            resp = await self.send_command("devices.list", timeout=25.0)
            if isinstance(resp, dict) and isinstance(resp.get("devices"), list):
                for dev in resp["devices"]:
                    if isinstance(dev, dict):
                        self._store_device_info(dev)
                        sn = str(dev.get("sn") or "")
                        if sn and dev.get("stream") and sn not in self._last_snapshots:
                            asyncio.create_task(
                                self._fetch_and_ingest_snapshot(sn, f"/snapshot/{sn}?mode=stored", run_ai=False)
                            )
        except Exception as exc:
            logger.debug("refresh_devices failed: %s", exc)
        return list(self.discovered_devices.values())

    def get_device_runtime(self, serial: str) -> Dict[str, Any]:
        info = self.discovered_devices.get(serial, {})
        rec = self._recorders.get(serial)
        task = self._stream_tasks.get(serial)
        if rec and rec.active and rec.bytes_received > 0:
            status = "streaming"
        elif (task and not task.done()) or (rec and rec.active):
            status = "waking"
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
