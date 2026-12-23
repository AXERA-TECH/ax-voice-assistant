from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .config import Settings, settings
from .engines import EngineBundle
from .session import VoiceSession
from .smarthome import SmartHomeState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


class DevicePatchRequest(BaseModel):
    on: bool | None = None
    brightness: int | None = None
    color_temp: str | None = None
    temperature: int | None = None
    mode: str | None = None
    open_pct: int | None = None
    volume: int | None = None
    state: str | None = None
    target_humidity: int | None = None


def create_app(
    cfg: Settings | None = None,
    *,
    engines: EngineBundle | None = None,
    home: SmartHomeState | None = None,
    use_silero: bool = True,
) -> FastAPI:
    active_cfg = cfg or settings
    active_engines = engines or EngineBundle(active_cfg)
    state_env = os.environ.get("AX_HOME_STATE_PATH")
    state_path = Path(state_env) if state_env else active_cfg.root_dir / "data" / "home_state.json"
    active_home = home or SmartHomeState(state_file=state_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if active_cfg.warmup_on_start and engines is None:
            active_engines.warmup_background()
        yield

    app = FastAPI(
        title="AX Voice Assistant",
        version=__version__,
        description="Fully offline AX8860 real-time voice assistant & smart home agent demo",
        lifespan=lifespan,
    )
    app.state.cfg = active_cfg
    app.state.engines = active_engines
    app.state.home = active_home

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            **active_engines.health(),
        }

    @app.get("/api/device")
    def device_stats() -> dict[str, Any]:
        return active_engines.tempmon.stats()

    @app.get("/api/voices")
    def voices() -> dict[str, Any]:
        return {
            "default": active_cfg.default_voice,
            "voices": active_engines.tts.list_voices(),
        }

    @app.get("/api/home")
    def get_home() -> dict[str, Any]:
        return active_home.snapshot()

    @app.post("/api/home/device/{device_id}")
    def patch_device(device_id: str, body: DevicePatchRequest) -> dict[str, Any]:
        patch = body.model_dump(exclude_none=True)
        ok, snap = active_home.apply_direct_patch(device_id, patch)
        if not ok:
            raise HTTPException(status_code=404, detail=snap.get("error", "device not found"))
        return snap

    @app.post("/api/home/scene/{scene_id}")
    def activate_scene(scene_id: str) -> dict[str, Any]:
        res, _ = active_home.execute_tool("activate_scene", {"scene": scene_id})
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "invalid scene"))
        return active_home.snapshot()

    @app.post("/api/home/reset")
    def reset_home() -> dict[str, Any]:
        return active_home.reset()

    @app.websocket("/ws/voice")
    async def ws_voice(ws: WebSocket) -> None:
        await ws.accept()
        send_lock = __import__("asyncio").Lock()

        async def send_json(payload: dict[str, Any]) -> None:
            async with send_lock:
                await ws.send_text(json.dumps(payload, ensure_ascii=False))

        async def send_bytes(data: bytes) -> None:
            async with send_lock:
                await ws.send_bytes(data)

        session = VoiceSession(
            engines=active_engines,
            home=active_home,
            send_json=send_json,
            send_bytes=send_bytes,
            cfg=active_cfg,
            use_silero=use_silero,
        )
        await session.send_ready()

        try:
            while True:
                packet = await ws.receive()
                if packet.get("type") == "websocket.disconnect":
                    break
                if packet.get("bytes") is not None:
                    await session.handle_audio_bytes(packet["bytes"])
                elif packet.get("text") is not None:
                    try:
                        msg = json.loads(packet["text"])
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict):
                        await session.handle_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()

    web_dir: Path = active_cfg.web_dir

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html", headers={"Cache-Control": "no-cache"})

    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dir)), name="web")

    return app


app = create_app()
