from __future__ import annotations

import asyncio
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable, Dict, Optional

from ..config import Settings

logger = logging.getLogger("openbase.nvr.rtsp")

FrameCallback = Callable[[str, bytes], Awaitable[None]]


class RTSPCameraWorker:
    """
    Single-connection FFmpeg pipeline for wired Eufy RTSP cameras (e.g. Indoor Cam 2K,
    Indoor Cam Pan & Tilt 2K).

    Opens ONE TCP RTSP session per camera and simultaneously outputs:
      1. 24/7 continuous MP4 segments (stream copy, zero video re-encoding)
      2. Low-latency HLS playlist for browser live view + pre-roll clip stitching
      3. Low-FPS scaled MJPEG frames over stdout pipe for live snapshots & local AI
    """

    def __init__(
        self,
        camera: Dict,
        settings: Settings,
        on_frame: Optional[FrameCallback] = None,
    ) -> None:
        self.camera = camera
        self.camera_id: str = camera["id"]
        self.settings = settings
        self.on_frame = on_frame

        self.status: str = "unconfigured" if not camera.get("rtsp_url") else "starting"
        self.last_seen: Optional[str] = None
        self.latest_jpeg: Optional[bytes] = None
        self.latest_frame_ts: float = 0.0

        self._proc: Optional[asyncio.subprocess.Process] = None
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    @property
    def hls_dir(self) -> Path:
        return self.settings.hls_dir / self.camera_id

    @property
    def rec_dir(self) -> Path:
        return self.settings.recordings_dir / self.camera_id

    def build_ffmpeg_command(self) -> list[str]:
        rtsp_url = self.camera["rtsp_url"]
        self.hls_dir.mkdir(parents=True, exist_ok=True)
        self.rec_dir.mkdir(parents=True, exist_ok=True)

        ai_fps = max(0.5, float(self.settings.ai_fps))
        seg_seconds = max(30, int(self.settings.segment_seconds))

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-rtsp_transport",
            "tcp",
            "-fflags",
            "+genpts+discardcorrupt",
            "-timeout",
            "10000000",
            "-i",
            rtsp_url,
        ]

        # Output 1: 24/7 continuous segmented MP4 (direct copy -> near-zero CPU on Pi 4B)
        if self.camera.get("record_24_7", True):
            seg_pattern = str(self.rec_dir / "%Y%m%d_%H%M%S.mp4")
            cmd.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "64k",
                    "-f",
                    "segment",
                    "-segment_time",
                    str(seg_seconds),
                    "-segment_format",
                    "mp4",
                    "-segment_format_options",
                    "movflags=+frag_keyframe+empty_moov",
                    "-reset_timestamps",
                    "1",
                    "-strftime",
                    "1",
                    seg_pattern,
                ]
            )

        # Output 2: Rolling HLS playlist (also acts as a ~16s pre-roll ring buffer for event clips)
        hls_playlist = str(self.hls_dir / "index.m3u8")
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-f",
                "hls",
                "-hls_time",
                "1",
                "-hls_list_size",
                "12",
                "-hls_flags",
                "delete_segments+append_list+independent_segments",
                hls_playlist,
            ]
        )

        # Output 3: Low-FPS scaled MJPEG pipe for snapshots + local AI detection
        # Use 960px wide on laptop/server for sharper faces; 640px on Raspberry Pi 4B
        ai_width = 640 if self.settings.hardware_profile == "pi4b" else 960
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-vf",
                f"fps={ai_fps},scale={ai_width}:-2",
                "-q:v",
                "4",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ]
        )
        return cmd

    async def start(self) -> None:
        if not self.camera.get("enabled", True):
            self.status = "disabled"
            return
        if not self.camera.get("rtsp_url"):
            self.status = "unconfigured"
            return
        if shutil.which("ffmpeg") is None:
            logger.error("FFmpeg not found in PATH — cannot record RTSP camera %s", self.camera_id)
            self.status = "offline"
            return

        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name=f"rtsp-{self.camera_id}")

    async def stop(self) -> None:
        self._stop_event.set()
        await self._terminate_proc()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.status = "stopped"

    async def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc and proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    async def _run_loop(self) -> None:
        backoff = 3.0
        while not self._stop_event.is_set():
            cmd = self.build_ffmpeg_command()
            self.status = "connecting"
            logger.info("Starting RTSP pipeline for camera %s", self.camera_id)
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stderr_task = asyncio.create_task(self._drain_stderr(self._proc.stderr))
                await self._read_mjpeg_frames(self._proc.stdout)
                await self._proc.wait()
                stderr_task.cancel()
            except asyncio.CancelledError:
                await self._terminate_proc()
                raise
            except Exception as exc:
                logger.warning("RTSP worker error for %s: %s", self.camera_id, exc)
            finally:
                await self._terminate_proc()

            if self._stop_event.is_set():
                break

            self.status = "offline"
            logger.info("RTSP camera %s disconnected; retrying in %.0fs", self.camera_id, backoff)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                backoff = min(30.0, backoff * 1.5)

    async def _drain_stderr(self, stream: Optional[asyncio.StreamReader]) -> None:
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="ignore").strip()
                if text:
                    logger.debug("ffmpeg[%s]: %s", self.camera_id, text)
        except asyncio.CancelledError:
            pass

    async def _read_mjpeg_frames(self, stream: Optional[asyncio.StreamReader]) -> None:
        """Parse concatenated JPEG frames (SOI 0xFFD8 .. EOI 0xFFD9) from FFmpeg stdout."""
        if stream is None:
            return
        buf = bytearray()
        while not self._stop_event.is_set():
            chunk = await stream.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xff\xd8")
                if start == -1:
                    buf.clear()
                    break
                end = buf.find(b"\xff\xd9", start + 2)
                if end == -1:
                    if start > 0:
                        del buf[:start]
                    if len(buf) > 4 * 1024 * 1024:
                        buf.clear()
                    break
                jpeg = bytes(buf[start : end + 2])
                del buf[: end + 2]

                self.latest_jpeg = jpeg
                self.latest_frame_ts = time.time()
                self.last_seen = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self.status = "recording" if self.camera.get("record_24_7", True) else "online"

                if self.on_frame:
                    try:
                        await self.on_frame(self.camera_id, jpeg)
                    except Exception as exc:
                        logger.debug("Frame callback error for %s: %s", self.camera_id, exc)

    async def export_event_clip(self, output_path: Path, post_roll_seconds: int = 12) -> Optional[Path]:
        """
        Build a self-contained MP4 event clip using HLS pre-roll segments + post-roll capture.
        Zero transcoding (direct copy).
        """
        if shutil.which("ffmpeg") is None:
            return None
        playlist = self.hls_dir / "index.m3u8"
        if not playlist.exists():
            return None

        # Wait briefly so post-roll segments land in the HLS directory
        await asyncio.sleep(min(post_roll_seconds, 10))

        ts_files = sorted(self.hls_dir.glob("*.ts"), key=lambda p: p.stat().st_mtime)
        if not ts_files:
            return None

        selected = ts_files[-8:]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        concat_list = output_path.with_suffix(".txt")
        try:
            lines = [f"file '{p.resolve().as_posix()}'" for p in selected if p.exists()]
            if not lines:
                return None
            concat_list.write_text("\n".join(lines), encoding="utf-8")
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output_path),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=20.0)
            if proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 1024:
                return output_path
        except Exception as exc:
            logger.warning("Failed to export event clip for %s: %s", self.camera_id, exc)
        finally:
            concat_list.unlink(missing_ok=True)
        return None
