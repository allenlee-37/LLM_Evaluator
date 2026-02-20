from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import list_config_files, load_run_config, read_config_text
from app.runner import EvaluationRunner
from app.schemas import RunListResponse, RunRequest, RunResponse, RunStatus

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="LLM Evaluator", version="0.1")
runner = EvaluationRunner()


@app.on_event("startup")
def ensure_static_files() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/", response_class=HTMLResponse)
def get_index() -> HTMLResponse:
    index = WEB_DIR / "index.html"
    if not index.exists():
        return HTMLResponse("<h1>LLM Evaluator</h1>")
    return HTMLResponse(index.read_text(encoding="utf-8"))


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/api/configs")
def configs():
    return {"configs": list_config_files()}


@app.get("/api/configs/{config_name}")
def config_detail(config_name: str):
    try:
        content = read_config_text(config_name)
    except FileNotFoundError as exc:  # pragma: no cover - API guardrail
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"name": config_name, "content": content}


@app.get("/api/runs", response_model=RunListResponse)
def list_runs():
    return RunListResponse(runs=runner.get_runs())


@app.get("/api/runs/{run_id}", response_model=RunStatus)
def get_run(run_id: str):
    try:
        return runner.get_run(run_id)
    except KeyError as exc:  # pragma: no cover - minimal API fallback
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}/log")
def get_run_log(run_id: str):
    status = runner.get_run(run_id)
    if not status.log_path or not Path(status.log_path).exists():
        raise HTTPException(status_code=404, detail="Log not found")
    return FileResponse(status.log_path, media_type="text/plain")


@app.post("/api/runs", response_model=RunResponse)
async def create_run(request: RunRequest, background: BackgroundTasks):
    config = _resolve_config(request)
    if request.run_name:
        config.run_name = request.run_name
    status = runner.register_run(config)
    background.add_task(_execute_run, status.run_id, config)
    return RunResponse(
        run_id=status.run_id,
        status=status.status,
        message="Run accepted",
        run_name=status.run_name,
    )


async def _execute_run(run_id: str, config) -> None:
    await asyncio.to_thread(runner.run, run_id, config)


def _resolve_config(request: RunRequest):
    if request.config:
        return request.config
    if request.config_path:
        return load_run_config(request.config_path)
    raise HTTPException(status_code=400, detail="Provide config or config_path")


if __name__ == "__main__":  # pragma: no cover - manual launch helper
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
