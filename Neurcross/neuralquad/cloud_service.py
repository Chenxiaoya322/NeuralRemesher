"""Authenticated NeurCross training API for the Blender workspace."""

from __future__ import annotations

import asyncio
from base64 import b64decode
from binascii import Error as Base64Error
from contextlib import asynccontextmanager
import hmac
import json
import math
import os
from pathlib import Path
import sys
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StrictBool, ValidationError, conint
from starlette.concurrency import run_in_threadpool

from .cloud_worker import ARTIFACTS, CloudQueue, directory_lock


class Submission(BaseModel):
    source_name: str = Field(min_length=1, max_length=255)
    source_transform: list[list[float]] | None = None
    source_obj_base64: str
    target_quad_count: conint(strict=True, ge=1, le=2_000_000)
    training_tier: Literal["fast", "standard", "fine"] = "standard"
    smooth: StrictBool = True
    isolation: dict | None = None


Command = Literal["pause", "resume", "retry", "cancel", "move_up", "move_down"]


def positive_env(name, default):
    value = int(os.getenv(name, default))
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def authorized(header):
    token = os.getenv("NC_TOKEN", "").strip()
    scheme, _, supplied = (header or "").partition(" ")
    return bool(token and scheme.lower() == "bearer" and
                hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")))


def require_token(authorization: str | None = Header(default=None)):
    if not authorized(authorization):
        raise HTTPException(401, "Invalid or missing token.", headers={"WWW-Authenticate": "Bearer"})


def validated_obj(raw, max_faces):
    """Accept geometry-only triangle OBJ, without references to external files."""
    lines = raw.decode("ascii").splitlines()
    vertices, faces, highest_index = 0, 0, 0
    for line in lines:
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        tag, *values = parts
        if tag == "v" and len(values) == 3 and all(math.isfinite(float(x)) for x in values):
            vertices += 1
            if vertices > max_faces * 3:
                raise ValueError("Too many vertices in the uploaded proxy.")
        elif tag == "f" and len(values) == 3:
            ids = [int(x) for x in values]
            if min(ids) <= 0 or len(set(ids)) != 3:
                raise ValueError("OBJ faces must use three distinct positive vertex indices.")
            faces += 1
            highest_index = max(highest_index, *ids)
            if faces > max_faces:
                raise ValueError("Too many triangles in the uploaded proxy.")
        else:
            raise ValueError("Upload a geometry-only triangular OBJ with v/f records.")
    if faces < 1 or highest_index > vertices:
        raise ValueError("OBJ contains no triangles or has out-of-range vertex indices.")


def decode_submission(body, max_bytes, max_faces):
    try:
        submission = Submission(**json.loads(body))
        transform = submission.source_transform
        if transform is not None and (
            len(transform) != 4 or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in transform)
        ):
            raise ValueError("Source transform must be a finite 4×4 matrix.")
        raw = b64decode(submission.source_obj_base64, validate=True)
        if len(raw) > max_bytes:
            raise HTTPException(413, "Source OBJ exceeds the configured upload limit.")
        validated_obj(raw, max_faces)
        fields = {
            "source_name": submission.source_name, "source_transform": transform,
            "training_tier": submission.training_tier, "smooth": submission.smooth,
            "body_target_quad_count": submission.target_quad_count, "isolation": submission.isolation,
        }
        json.dumps(fields, allow_nan=False)
        return raw, fields
    except ValidationError as exc:
        raise HTTPException(422, "Invalid task submission fields.") from exc
    except (Base64Error, ValueError, TypeError, RecursionError) as exc:
        raise HTTPException(422, str(exc) if isinstance(exc, ValueError) else "Invalid task submission.") from exc


@asynccontextmanager
async def lifespan(app):
    root = Path(os.getenv("NC_DATA_DIR", "./nc-cloud-data")).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    app.state.max_upload = positive_env("NC_MAX_UPLOAD_MB", 32) * 1024 * 1024
    app.state.max_faces = positive_env("NC_MAX_TRIANGLES", 250_000)
    app.state.max_request = 4 * ((app.state.max_upload + 2) // 3) + 1024 * 1024
    python = os.getenv("NC_TRAIN_PYTHON") or sys.executable
    device = os.getenv("NC_DEVICE", "auto")
    tiers = {"fast": positive_env("NC_FAST_STEPS", 1000),
             "standard": positive_env("NC_STANDARD_STEPS", 4000),
             "fine": positive_env("NC_FINE_STEPS", 10000)}
    with directory_lock(root / "service.lock"):
        # A trainer surviving a force-killed server can finish writing its attempt
        # before the replacement server recovers and resumes the paused task.
        with directory_lock(root / "trainer.lock"):
            pass
        queue = CloudQueue(root, python, device, tiers, positive_env("NC_TRAIN_POINTS", 15000))
        app.state.queue = queue
        queue.start()
        try:
            yield
        finally:
            await run_in_threadpool(queue.close)


def create_app() -> FastAPI:
    app = FastAPI(title="NeuralQuad cloud service", version="0.2.0", lifespan=lifespan)
    auth = [Depends(require_token)]

    @app.get("/health")
    def health():
        if not app.state.queue.worker.is_alive():
            raise HTTPException(503, "Training queue worker is unavailable.")
        return {"status": "ok", "service": "neuralquad"}

    @app.get("/status", dependencies=auth)
    def status():
        return {"status": "ok", "service": "neuralquad", "auth": "verified"}

    @app.get("/tasks", dependencies=auth)
    def tasks():
        return {"tasks": app.state.queue.list()}

    @app.post("/tasks", status_code=201, dependencies=auth)
    async def submit(request: Request):
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > app.state.max_request:
                raise HTTPException(413, "Request exceeds the configured upload limit.")
            content.extend(chunk)
        mesh, fields = await run_in_threadpool(
            decode_submission, content, app.state.max_upload, app.state.max_faces,
        )
        return await run_in_threadpool(app.state.queue.submit, mesh, fields)

    def get_task(task_id):
        try:
            return app.state.queue.get(task_id)
        except KeyError as exc:
            raise HTTPException(404, "Task was not found.") from exc

    def completed(task_id):
        job = get_task(task_id)
        if job["training_state"] != "completed" or job["artifact_state"] != "available":
            raise HTTPException(409, "Artifacts are not available yet.")
        return job

    @app.get("/tasks/{task_id}", dependencies=auth)
    def task(task_id: str):
        return app.state.queue.public(get_task(task_id))

    @app.get("/tasks/{task_id}/artifacts", dependencies=auth)
    def manifest(task_id: str):
        job = completed(task_id)
        return {
            **{key: job[key] for key in ("task_id", "source_transform", "body_target_quad_count",
                                        "isolation", "smooth")},
            **{key: {**job["artifacts"][key], "path": f"tasks/{task_id}/artifacts/{name}"}
               for key, name in ARTIFACTS.items()},
        }

    @app.get("/tasks/{task_id}/artifacts/{filename}", dependencies=auth)
    def artifact(task_id: str, filename: str):
        job = completed(task_id)
        key = next((key for key, value in ARTIFACTS.items() if value == filename), None)
        if key is None:
            raise HTTPException(404, "Artifact was not found.")
        path = app.state.queue.artifact_path(job, key)
        if not path.is_file():
            raise HTTPException(410, "Artifact is missing from storage.")
        return FileResponse(path, filename=filename, media_type="application/octet-stream")

    @app.post("/tasks/{task_id}/{command}", dependencies=auth)
    def action(task_id: str, command: Command):
        try:
            return app.state.queue.action(task_id, command)
        except KeyError as exc:
            raise HTTPException(404, "Task was not found.") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.websocket("/ws/tasks")
    async def task_updates(socket: WebSocket):
        if not authorized(socket.headers.get("authorization")):
            await socket.close(code=1008)
            return
        await socket.accept()
        queue = app.state.queue
        revision = -1
        try:
            while True:
                latest = queue.revision
                if revision != latest:
                    await socket.send_json({"event": "tasks_changed", "revision": latest})
                    revision = latest
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=1)
                except asyncio.TimeoutError:
                    continue
                if message["type"] == "websocket.disconnect":
                    return
        except (WebSocketDisconnect, OSError):
            return

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
