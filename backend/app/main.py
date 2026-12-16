from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import routes_cameras, routes_events, routes_faces, routes_storage, routes_system
from .config import Settings
from .runtime import OpenBaseRuntime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class NoCacheHLSStaticFiles(StaticFiles):
    """Serve /media files while preventing browsers from caching rolling HLS .m3u8 playlists."""

    async def get_response(self, path: str, scope):
        resp = await super().get_response(path, scope)
        if path.endswith(".m3u8"):
            resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp


def create_app(
    settings: Optional[Settings] = None,
    start_background_services: bool = True,
) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_dirs()
    runtime = OpenBaseRuntime(cfg, start_background_services=start_background_services)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(
        title="OpenBase — DIY Eufy HomeBase",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(routes_system.router)
    app.include_router(routes_cameras.router)
    app.include_router(routes_events.router)
    app.include_router(routes_faces.router)
    app.include_router(routes_storage.router)

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket):
        await runtime.register_ws(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            runtime.unregister_ws(websocket)
        except Exception:
            runtime.unregister_ws(websocket)

    # Serve saved snapshots, MP4 clips, continuous recordings, faces, and live HLS
    app.mount("/media", NoCacheHLSStaticFiles(directory=str(cfg.data_dir)), name="media")

    # Serve web dashboard frontend
    frontend_dir = _resolve_frontend_dir()
    if frontend_dir and frontend_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(frontend_dir)), name="assets")

        @app.get("/")
        async def index():
            return FileResponse(str(frontend_dir / "index.html"))

    return app


def _resolve_frontend_dir() -> Optional[Path]:
    candidates = [
        Path("/app/frontend"),
        Path(__file__).resolve().parents[2] / "frontend",
        Path(__file__).resolve().parents[3] / "frontend",
    ]
    for path in candidates:
        if (path / "index.html").exists():
            return path
    return None


app = create_app()
