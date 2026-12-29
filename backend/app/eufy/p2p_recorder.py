from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path
from typing import Awaitable, Callable, Optional

from ..config import Settings

logger = logging.getLogger("openbase.eufy.p2p_recorder")

P2PFrameCallback = Callable[[str, bytes], Awaitable[None]]


def detect_annexb_codec(data: bytes) -> str:
    """
    Inspect an Annex-B bitstream chunk and return 'hevc' when both HEVC VPS (32)
    and SPS (33) NAL units are present, otherwise 'h264'.
    """
    vps = False
    sps265 = False
    limit = len(data) - 4
    i = 0
    while i < limit:
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            b = data[i + 3]
            if (b & 0x80) == 0 and (b & 0x1F) == 7:
                return "h264"
            nal_type_265 = (b >> 1) & 0x3F
            if data[i + 4] == 0x01:
                if nal_type_265 == 32:
                    vps = True
                elif nal_type_265 == 33:
                    sps265 = True
            i += 3
        else:
            i += 1
    return "hevc" if (vps and sps265) else "h264"


class P2PStreamRecorder:
    """
    Accepts raw Annex-B H.264/HEVC video packets streamed from `ha-eufy-sdk-bridge`
    (`/stream/<sn>`) and pipes them into a single FFmpeg process to produce:
      1. An MP4 event clip (stream copy, faststart)
      2. A live HLS playlist for browser playback while the doorbell is awake
      3. 1-FPS JPEG snapshots over stdout for local AI object + face recognition
    """

    def __init__(
        self,
        camera_id: str,
        settings: Settings,
        clip_path: Optional[Path] = None,
        on_frame: Optional[P2PFrameCallback] = None,
    ) -> None:
        self.camera_id = camera_id
        self.settings = settings
        self.clip_path = clip_path
        self.on_frame = on_frame

        self.hls_dir = settings.hls_dir / camera_id
        self.latest_jpeg: Optional[bytes] = None
        self.started_at: float = 0.0
        self.bytes_received: int = 0
        self.active: bool = False
        self.codec: str = "h264"

        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None

    def _clear_stale_hls(self) -> None:
        if not self.hls_dir.exists():
            return
        for item in self.hls_dir.iterdir():
            if item.suffix in (".m3u8", ".ts", ".m4s", ".mp4"):
                try:
                    item.unlink()
                except OSError:
                    pass

    async def start(self, codec: str = "h264") -> bool:
        if shutil.which("ffmpeg") is None:
            logger.error("FFmpeg not found; cannot record P2P stream for %s", self.camera_id)
            return False

        self.codec = "hevc" if codec == "hevc" else "h264"
        self.hls_dir.mkdir(parents=True, exist_ok=True)
        self._clear_stale_hls()
        if self.clip_path:
            self.clip_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-fflags",
            "+genpts+nobuffer",
            "-f",
            self.codec,
            "-i",
            "pipe:0",
        ]

        # Output 1: Event MP4 clip (if recording an event)
        if self.clip_path:
            clip_args = ["-map", "0:v:0", "-c:v", "copy"]
            if self.codec == "hevc":
                clip_args.extend(["-tag:v", "hvc1"])
            clip_args.extend(["-movflags", "+faststart", "-y", str(self.clip_path)])
            cmd.extend(clip_args)

        # Output 2: Live HLS stream for dashboard while doorbell is awake
        # H.264 uses stream-copy (near-zero CPU); HEVC transcodes to H.264 for universal browser HLS playback.
        hls_args = ["-map", "0:v:0"]
        if self.codec == "hevc":
            hls_args.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "zerolatency",
                    "-pix_fmt",
                    "yuv420p",
                    "-g",
                    "30",
                ]
            )
        else:
            hls_args.extend(["-c:v", "copy"])
        hls_args.extend(
            [
                "-f",
                "hls",
                "-hls_time",
                "1",
                "-hls_list_size",
                "5",
                "-hls_flags",
                "delete_segments+independent_segments",
                str(self.hls_dir / "index.m3u8"),
            ]
        )
        cmd.extend(hls_args)

        # Output 3: 1-FPS JPEG frames piped to stdout for local AI + snapshot
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-vf",
                "fps=1,scale=640:-2",
                "-q:v",
                "5",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ]
        )

        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self.started_at = time.time()
        self.active = True
        self._reader_task = asyncio.create_task(self._read_jpegs(self._proc.stdout))
        self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc.stderr))
        return True

    async def feed_video(self, data: bytes) -> None:
        if not self.active or not self._proc or not self._proc.stdin:
            return
        if self._proc.returncode is not None:
            return
        try:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()
            self.bytes_received += len(data)
        except (BrokenPipeError, ConnectionResetError):
            self.active = False

    async def stop(self) -> Optional[Path]:
        self.active = False
        proc = self._proc
        self._proc = None
        if proc:
            try:
                if proc.stdin and not proc.stdin.is_closing():
                    proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=6.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

        for task in (self._reader_task, self._stderr_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._reader_task = None
        self._stderr_task = None

        if self.clip_path and self.clip_path.exists() and self.clip_path.stat().st_size > 1024:
            return self.clip_path
        return None

    async def _read_jpegs(self, stream: Optional[asyncio.StreamReader]) -> None:
        if stream is None:
            return
        buf = bytearray()
        try:
            while True:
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
                        break
                    jpeg = bytes(buf[start : end + 2])
                    del buf[: end + 2]
                    self.latest_jpeg = jpeg
                    if self.on_frame:
                        try:
                            await self.on_frame(self.camera_id, jpeg)
                        except Exception as exc:
                            logger.debug("P2P frame callback error (%s): %s", self.camera_id, exc)
        except asyncio.CancelledError:
            pass

    async def _drain_stderr(self, stream: Optional[asyncio.StreamReader]) -> None:
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                logger.debug("p2p-ffmpeg[%s]: %s", self.camera_id, line.decode("utf-8", errors="ignore").strip())
        except asyncio.CancelledError:
            pass
