"""Persistent single-device queue for NeurCross training."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import threading
from uuid import uuid4
from zipfile import is_zipfile


log = logging.getLogger(__name__)
ARTIFACTS = {"source": "source.obj", "field": "field.vec"}

TRAINER_BOOTSTRAP = """
import runpy
import sys
from pathlib import Path

sys.path.append(sys.argv[1])
from cloud_worker import directory_lock

with directory_lock(Path(sys.argv[2])):
    sys.argv = ["neurcross", *sys.argv[3:]]
    runpy.run_module("neurcross", run_name="__main__", alter_sys=True)
"""


@contextmanager
def directory_lock(path):
    """Hold a process-owned lock until server shutdown."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("A server already owns this training directory.") from exc
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("A server already owns this training directory.") from exc
        yield


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def describe(path):
    digest, size = sha256(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "size": size}


def completed_steps(path):
    """Read recent complete CSV records, including on long training runs."""
    try:
        with path.open("rb") as stream:
            columns = next(csv.reader([stream.readline().decode()]))
            column = columns.index("global_step")
            start = stream.tell()
            end = stream.seek(0, os.SEEK_END)
            offset = max(start, end - 16384)
            stream.seek(offset)
            lines = stream.read().split(b"\n")
            for line in reversed(lines[1 if offset > start else 0:-1]):
                row = next(csv.reader([line.decode()]))
                if len(row) == len(columns):
                    return int(row[column]) + 1
    except (OSError, ValueError, StopIteration, csv.Error):
        pass
    return 0


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            log.warning("Could not stop the trainer process tree")
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()


def find_checkpoint(directory, attempt, steps, first_attempt):
    candidates = []
    for number in range(first_attempt, attempt):
        checkpoints = directory / f"attempt-{number}" / "training" / "source" / "checkpoints"
        for path in checkpoints.glob("checkpoint_step_*.pt"):
            step = path.stem.removeprefix("checkpoint_step_")
            if step.isdecimal() and 0 < int(step) < steps:
                candidates.append((int(step), number, path))
    for step, _, path in sorted(candidates, reverse=True):
        if is_zipfile(path):
            return step, path
    return 0, None


class CloudQueue:
    def __init__(self, root, python, device, tiers, points):
        self.root = root
        self.python, self.device, self.tiers, self.points = python, device, tiers, points
        self.index = root / "tasks.json"
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.revision = 0
        self.tasks = {}
        self.worker = threading.Thread(target=self._work, name="neurcross-training")

    def start(self):
        if self.index.is_file():
            self.tasks = json.loads(self.index.read_text(encoding="utf-8"))
        for job in list(self.tasks.values()):
            if job["training_state"] in {"training", "pausing", "cancelling"}:
                state = "cancelled" if job["training_state"] == "cancelling" else "paused"
                self._update(job["task_id"], training_state=state)
        self.worker.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join()

    def _commit(self, tasks):
        temporary = self.index.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(tasks, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.index)
        self.tasks = tasks
        self.revision += 1
        self.wake.set()

    def _update(self, identifier, **fields):
        job = {**self.tasks[identifier], **fields, "updated_at": timestamp()}
        self._commit({**self.tasks, identifier: job})
        return job

    def get(self, identifier):
        with self.lock:
            return self.tasks[identifier]

    @staticmethod
    def public(job):
        return {key: value for key, value in job.items() if key not in {
            "attempt", "artifacts", "input_digest", "order", "restart", "checkpoint_floor",
        }}

    def list(self):
        with self.lock:
            return [self.public(job) for job in self._ordered()]

    def _ordered(self):
        return sorted(self.tasks.values(), key=lambda job: job["order"])

    def submit(self, mesh, parameters):
        identifier = uuid4().hex
        folder = self.root / identifier
        folder.mkdir()
        (folder / "upload.obj").write_bytes(mesh)
        now = timestamp()
        with self.lock:
            job = {
                **parameters, "task_id": identifier, "training_state": "queued",
                "created_at": now, "updated_at": now, "training_percent": 0.0,
                "artifact_state": "pending", "training_error": "", "attempt": 0,
                "order": max((j["order"] for j in self.tasks.values()), default=0) + 1,
                "steps": self.tiers[parameters["training_tier"]],
                "points": self.points, "input_digest": sha256(mesh).hexdigest(),
            }
            self._commit({**self.tasks, identifier: job})
        return self.public(job)

    def action(self, identifier, command):
        with self.lock:
            job = self.tasks[identifier]
            state = job["training_state"]
            next_state = {
                "pause": {"queued": "paused", "training": "pausing"},
                "cancel": {"queued": "cancelled", "training": "cancelling",
                           "paused": "cancelled", "failed": "cancelled", "pausing": "cancelling"},
                "resume": {"paused": "queued"},
                "retry": {"failed": "queued"},
                "move_up": {"queued": "queued"},
                "move_down": {"queued": "queued"},
            }[command].get(state)
            if next_state is None:
                raise ValueError(f"Cannot {command} a task in state {state}.")
            if command in {"move_up", "move_down"}:
                pending = [j for j in self._ordered() if j["training_state"] == "queued"]
                i = pending.index(job)
                other_index = i + (-1 if command == "move_up" else 1)
                if 0 <= other_index < len(pending):
                    other = pending[other_index]
                    job = {**job, "order": other["order"], "updated_at": timestamp()}
                    self._commit({**self.tasks, identifier: job, other["task_id"]: {
                        **other, "order": pending[i]["order"], "updated_at": timestamp(),
                    }})
                return self.public(job)
            fields = {"training_state": next_state}
            if command == "retry":
                fields.update(training_percent=0.0, training_error="", restart=True)
            return self.public(self._update(identifier, **fields))

    def _claim(self):
        with self.lock:
            if self.stop.is_set():
                return None
            for job in self._ordered():
                if job["training_state"] == "queued":
                    attempt = job["attempt"] + 1
                    floor = attempt if job.get("restart") else job.get("checkpoint_floor", 1)
                    return self._update(job["task_id"], training_state="training",
                                        attempt=attempt, checkpoint_floor=floor, restart=False,
                                        training_error="")
        return None

    def _work(self):
        while not self.stop.is_set():
            self.wake.clear()
            job = self._claim()
            if job is None:
                self.wake.wait(1)
            else:
                self._train(job)

    def _train(self, job):
        identifier = job["task_id"]
        folder = self.root / identifier
        attempt = folder / f"attempt-{job['attempt']}"
        log_path = folder / f"attempt-{job['attempt']}.log"
        metrics = attempt / "training" / "source" / "metrics" / "training_metrics.csv"

        def cancelled():
            return self.stop.is_set() or self.get(identifier)["training_state"] != "training"

        def run(command, *, cwd, check):
            if cancelled():
                return
            # The child holds its own lock, so abrupt API exit cannot leave
            # two trainers using the same storage/device on the next startup.
            command = [command[0], "-B", "-u", "-c", TRAINER_BOOTSTRAP,
                       str(Path(__file__).resolve().parent), str(self.root / "trainer.lock"),
                       *command[4:]]
            environment = os.environ.copy()
            environment.pop("NC_TOKEN", None)
            with log_path.open("wb") as output:
                options = ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
                           else {"start_new_session": True})
                process = subprocess.Popen(
                    command, cwd=cwd, stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT, env=environment, **options,
                )
                try:
                    while process.poll() is None:
                        if cancelled():
                            return
                        percent = min(99.9, round(100 * completed_steps(metrics) / job["steps"], 1))
                        with self.lock:
                            current = self.tasks[identifier]
                            if current["training_state"] == "training" and percent > current["training_percent"]:
                                self._update(identifier, training_percent=percent)
                        self.stop.wait(.75)
                    if check and process.returncode != 0:
                        raise RuntimeError(f"NeurCross exited with code {process.returncode}.")
                finally:
                    stop_process(process)

        error, artifacts = "", {}
        try:
            from .train_crossfield import train_crossfield

            mesh = folder / "upload.obj"
            if describe(mesh)["sha256"] != job["input_digest"]:
                raise ValueError("Uploaded mesh changed on disk.")
            step, checkpoint = find_checkpoint(
                folder, job["attempt"], job["steps"], job["checkpoint_floor"],
            )
            with self.lock:
                if not cancelled():
                    self._update(identifier, training_percent=round(100 * step / job["steps"], 1))
            if not cancelled():
                source, field = train_crossfield(
                    mesh, attempt, python=self.python, device=self.device,
                    steps=job["steps"], points=job["points"], checkpoint=checkpoint, run_command=run,
                )
                artifacts = {"source": describe(source), "field": describe(field)}
        except Exception as exc:
            if not cancelled():
                log.exception("NeurCross task %s failed", identifier)
                # The client sees a concise failure. Full paths and diagnostics stay in server logs.
                message = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
                error = message[:300] if message else type(exc).__name__
        with self.lock:
            current = self.tasks[identifier]["training_state"]
            if current == "cancelling":
                self._update(identifier, training_state="cancelled")
            elif current == "pausing" or self.stop.is_set():
                self._update(identifier, training_state="paused")
            elif artifacts:
                self._update(identifier, training_state="completed", training_percent=100.0,
                             artifact_state="available", artifacts=artifacts)
            else:
                self._update(identifier, training_state="failed", artifact_state="pending",
                             training_error=error or "Training produced no artifacts.")

    def artifact_path(self, job, key):
        return self.root / job["task_id"] / f"attempt-{job['attempt']}" / ARTIFACTS[key]
