"""FastAPI backend + WebSocket live telemetry server for K-Slayers Mesh Ops."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from sim.engine import MeshSimulationEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

engine = MeshSimulationEngine()
engine.load_topology("substation", seed=42)
engine.enable_stage5_rf(True, model_name="random_forest")
clients: Set[WebSocket] = set()
_sim_task: Optional[asyncio.Task] = None


async def _simulation_loop() -> None:
    while True:
        if engine.running:
            state = engine.step()
            if clients:
                dead = []
                for ws in list(clients):
                    try:
                        await ws.send_json(state)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    clients.discard(ws)
        await asyncio.sleep(engine.tick_interval_s)


async def _broadcast_now() -> None:
    if not clients:
        return
    state = engine.get_state()
    dead = []
    for ws in list(clients):
        try:
            await ws.send_json(state)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _sim_task
    _sim_task = asyncio.create_task(_simulation_loop())
    yield
    if _sim_task:
        _sim_task.cancel()


app = FastAPI(title="K-Slayers Self-Healing Mesh Ops API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost"],
)


def _origin_matches(origin: Optional[str], scheme: str, host: str) -> bool:
    if not origin or not host:
        return False
    try:
        parsed = urlsplit(origin)
        return (
            parsed.scheme.lower() == scheme.lower()
            and parsed.netloc.lower() == host.lower()
            and parsed.path in ("", "/")
            and not parsed.query
            and not parsed.fragment
            and parsed.username is None
            and parsed.password is None
        )
    except ValueError:
        return False


@app.middleware("http")
async def _no_cache_static(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and not _origin_matches(
        request.headers.get("origin"),
        request.url.scheme,
        request.headers.get("host", ""),
    ):
        return PlainTextResponse("Same-origin request required", status_code=403)

    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


class ModeBody(BaseModel):
    mode: str


class TopologyBody(BaseModel):
    topology: str
    seed: int = 42


class LinkBody(BaseModel):
    a: str
    b: str
    action: str = "degrade"


class NoiseBody(BaseModel):
    noise: float


class SpeedBody(BaseModel):
    interval_s: float


class ScenarioBody(BaseModel):
    name: str


@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/state")
async def get_state() -> Dict[str, Any]:
    return engine.get_state()


@app.post("/api/control/toggle")
async def toggle_running() -> Dict[str, Any]:
    engine.running = not engine.running
    await _broadcast_now()
    return {"running": engine.running}


@app.post("/api/control/step")
async def step_once() -> Dict[str, Any]:
    state = engine.step()
    await _broadcast_now()
    return state


@app.post("/api/control/speed")
async def set_speed(body: SpeedBody) -> Dict[str, Any]:
    engine.tick_interval_s = max(0.2, min(2.5, float(body.interval_s)))
    return {"interval_s": engine.tick_interval_s}


@app.post("/api/mode")
async def set_mode(body: ModeBody) -> Dict[str, Any]:
    try:
        engine.set_mode(body.mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    await _broadcast_now()
    return engine.get_state()


@app.post("/api/topology")
async def set_topology(body: TopologyBody) -> Dict[str, Any]:
    if body.topology not in ("small_mesh", "espnow_mesh", "demo", "substation", "medium", "scale60", "scale100"):
        raise HTTPException(status_code=400, detail="topology must be small_mesh|espnow_mesh|demo|substation|medium|scale60|scale100")
    engine.load_topology(body.topology, seed=body.seed)
    await _broadcast_now()
    return engine.get_state()


@app.post("/api/node/{node_id}/kill")
async def kill_node(node_id: str) -> Dict[str, Any]:
    if not engine.kill_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
    await _broadcast_now()
    return engine.get_state()


@app.post("/api/node/{node_id}/restore")
async def restore_node(node_id: str) -> Dict[str, Any]:
    if not engine.restore_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
    await _broadcast_now()
    return engine.get_state()


@app.post("/api/link/toggle")
async def toggle_link(body: LinkBody) -> Dict[str, Any]:
    if not engine.toggle_link(body.a, body.b, body.action):
        raise HTTPException(status_code=404, detail="Link not found")
    await _broadcast_now()
    return engine.get_state()


@app.post("/api/noise")
async def set_noise(body: NoiseBody) -> Dict[str, Any]:
    engine.set_noise(body.noise)
    await _broadcast_now()
    return {"global_noise": engine.radio.global_noise}


@app.post("/api/scenario")
async def trigger_scenario(body: ScenarioBody) -> Dict[str, Any]:
    res = engine.run_scenario(body.name)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("message", "Scenario failed"))
    await _broadcast_now()
    return {"result": res, "state": engine.get_state()}


@app.post("/api/benchmark")
async def run_benchmark(ticks: int = 35) -> Dict[str, Any]:
    return engine.run_benchmark(ticks=max(15, min(120, ticks)))


@app.get("/api/ml/status")
async def ml_status() -> Dict[str, Any]:
    return engine.ml.status()


@app.get("/api/ml/rf-status")
async def ml_rf_status() -> Dict[str, Any]:
    predictor = engine.advisory_predictor
    if predictor is None or not hasattr(predictor, "diagnostics"):
        return {
            "ml_backend": engine.ml_backend,
            "active": False,
            "model_name": "unavailable",
            "model_available": False,
            "load_error": "predictor_not_initialized",
            "decision_threshold": None,
            "inference_count": 0,
            "fallback_count": 0,
            "total_calls": 0,
            "latest_probability": None,
            "latest_rf_probability": None,
            "latest_prediction": None,
            "latest_risk_level": None,
            "latest_reason": None,
            "fallback_reason": "predictor_not_initialized",
        }
    return {
        "ml_backend": engine.ml_backend,
        "active": engine.ml_backend == "stage5_rf",
        **predictor.diagnostics(),
    }


@app.post("/api/ml/train")
async def ml_train() -> Dict[str, Any]:
    status = engine.ml.train_and_compare()
    await _broadcast_now()
    return status


@app.get("/api/ml/export-tinyml", response_class=PlainTextResponse)
async def ml_export_tinyml():
    return engine.ml.export_tinyml_header()


@app.get("/api/ml/stage4")
async def ml_stage4_report() -> Dict[str, Any]:
    p = RESULTS_DIR / "stage4_evaluation.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="stage4_evaluation.json not found")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/ml/real-hardware")
async def ml_real_hardware_report() -> Dict[str, Any]:
    p = RESULTS_DIR / "real_hardware_rf_evaluation.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="real_hardware_rf_evaluation.json not found")
    return json.loads(p.read_text(encoding="utf-8"))


class BackendBody(BaseModel):
    backend: str


@app.post("/api/ml/backend")
async def set_ml_backend(body: BackendBody) -> Dict[str, Any]:
    if body.backend not in ("stage5_rf", "legacy_sgd"):
        raise HTTPException(status_code=400, detail="backend must be stage5_rf|legacy_sgd")
    active = engine.enable_stage5_rf(body.backend == "stage5_rf", model_name="random_forest")
    await _broadcast_now()
    return {"ml_backend": active}


@app.get("/api/hardware/files")
async def list_hardware_files() -> Dict[str, List[str]]:
    hw_dir = BASE_DIR / "hardware"
    if not hw_dir.exists():
        return {"files": []}
    return {"files": sorted(p.name for p in hw_dir.iterdir() if p.is_file())}


@app.get("/api/mcp/config")
async def mcp_config() -> Dict[str, Any]:
    mcp_path = str((BASE_DIR / "mcp_server.py").resolve()).replace("\\", "/")
    return {
        "server_name": "kslayers-mesh-sim",
        "command": "python",
        "args": [mcp_path],
        "claude_desktop_config": {
            "mcpServers": {
                "kslayers-mesh-sim": {
                    "command": "python",
                    "args": [mcp_path],
                }
            }
        },
        "tools": [
            "sim_status",
            "sim_load_topology",
            "sim_step",
            "sim_kill_node",
            "sim_restore_node",
            "sim_run_benchmark",
            "ml_train_and_compare",
            "ml_export_tinyml_header",
        ],
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    scheme = "https" if ws.url.scheme == "wss" else "http"
    if not _origin_matches(ws.headers.get("origin"), scheme, ws.headers.get("host", "")):
        await ws.close(code=1008)
        return

    await ws.accept()
    clients.add(ws)
    try:
        await ws.send_json(engine.get_state())
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        clients.discard(ws)
    except Exception:
        clients.discard(ws)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
