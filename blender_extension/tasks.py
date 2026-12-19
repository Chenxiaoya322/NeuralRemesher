"""Background transport for the task workspace."""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request


def request_tasks(url, token, callback, snapshot=None, parameters=None, action=None):
    """Submit a source snapshot or retrieve the server's task list."""
    def worker():
        try:
            data = None
            endpoint = "/tasks"
            if action is not None:
                from urllib.parse import quote
                task_id, command = action
                endpoint += "/" + quote(task_id, safe="") + "/" + command
                data = json.dumps(parameters or {}).encode("utf-8")
            if snapshot is not None:
                data = json.dumps({
                    "source_name": snapshot["name"],
                    "source_transform": snapshot["transform"],
                    "source_obj_base64": base64.b64encode(
                        snapshot["content"]
                    ).decode("ascii"),
                    **(parameters or {}),
                }).encode("utf-8")
            request = urllib.request.Request(
                url.rstrip("/") + endpoint, data=data,
                headers={"Authorization": "Bearer " + token,
                         "Content-Type": "application/json"},
                method="POST" if data is not None else "GET",
            )
            with urllib.request.urlopen(request, timeout=800) as response:
                payload = json.load(response)
            if snapshot is None and action is None:
                if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
                    raise ValueError("Invalid task list response.")
                if any(not isinstance(item, dict) or "task_id" not in item
                       for item in payload["tasks"]):
                    raise ValueError("Invalid task entry.")
            elif not isinstance(payload, dict) or not payload.get("task_id"):
                raise ValueError("Submission did not return a task ID.")
            callback(payload, "")
        except urllib.error.HTTPError as exc:
            if exc.code == 413 and snapshot is not None:
                size_mb = len(snapshot["content"]) / (1024 * 1024)
                callback(None, f"Upload failed: HTTP 413 (mesh {size_mb:.1f} MB; server request limit exceeded).")
            else:
                try:
                    detail = json.loads(exc.read(4096)).get("detail")
                except (ValueError, AttributeError, OSError):
                    detail = None
                suffix = f" {detail[:300]}" if isinstance(detail, str) else ""
                callback(None, f"Cloud service returned HTTP {exc.code}.{suffix}")
        except Exception as exc:
            # Boundary: every worker failure must release the UI's busy state.
            callback(None, f"Task request failed: {type(exc).__name__}.")
    threading.Thread(target=worker, name="neuralquad-tasks", daemon=True).start()
