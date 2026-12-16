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


class P2PStreamRecorder:
    """
    Accepts raw H.264 Annex-B video packets streamed over `eufy-security-ws`
    ("livestream video data") and pipes them into a single FFmpeg process to produce:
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

        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None

    async def start(self) -> bool:
        if shutil.which("ffmpeg") is None:
            logger.error("FFmpeg not found; cannot record P2P stream for %s", self.camera_id)
            return False

        self.hls_dir.mkdir(parents=True, exist_ok=True)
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
            "h264",
            "-i",
            "pipe:0",
        ]

        # Output 1: Event MP4 clip (if recording an event)
        if self.clip_path:
            cmd.extend(
                [
                    "-map",
                    "0:v:0",
                    "-c:v",
                    "copy",
                    "-movflags",
                    "+faststart",
                    "-y",
                    str(self.clip_path),
                ]
            )

        # Output 2: Live HLS stream for dashboard while doorbell is awake
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-c:v",
                "copy",
                "-f",
                "hls",
                "-hls_time",
                "2",
                "-hls_list_size",
                "6",
                "-hls_flags",
                "delete_segments+independent_segments",
                str(self.hls_dir / "index.m3u8"),
            ]
        )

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
