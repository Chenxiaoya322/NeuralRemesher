"""Non-blocking HTTP client used by the Blender extension.

The module deliberately uses the Python standard library so it can run inside
Blender's bundled Python without installing an additional HTTP package.
"""

from __future__ import annotations

import json
import http.client
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ClientResult:
    """Result delivered to the Blender UI thread."""

    ok: bool
    status_code: int | None = None
    payload: dict[str, Any] | None = None
    error_kind: str | None = None
    message: str | None = None


def _normalise_base_url(base_url: str) -> str:
    value = base_url.strip().rstrip("/")
    if not value:
        raise ValueError("Service URL cannot be empty.")
    if not value.startswith(("http://", "https://")):
        raise ValueError("Service URL must start with http:// or https://.")
    return value


def request_health(
    base_url: str,
    token: str,
    callback: Callable[[ClientResult], None],
    *,
    timeout: float = 10.0,
) -> None:
    """Request the service health endpoint on a worker thread."""

    def worker() -> None:
        try:
            url = f"{_normalise_base_url(base_url)}/status"
            headers = {"Accept": "application/json"}
            if token.strip():
                headers["Authorization"] = f"Bearer {token.strip()}"
            request = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
                payload = json.loads(raw) if raw else {}
                if response.status != 200 or not isinstance(payload, dict) or any(
                    payload.get(key) != value
                    for key, value in {
                        "status": "ok", "service": "neuralquad", "auth": "verified"
                    }.items()
                ):
                    callback(ClientResult(ok=False, error_kind="protocol", message="Invalid authentication response."))
                    return
                callback(
                    ClientResult(
                        ok=True,
                        status_code=response.status,
                        payload=payload,
                    )
                )
        except (json.JSONDecodeError, UnicodeDecodeError):
            callback(ClientResult(ok=False, error_kind="protocol", message="Cloud service returned invalid JSON."))
        except ValueError as exc:
            callback(ClientResult(ok=False, error_kind="configuration", message=str(exc)))
        except urllib.error.HTTPError as exc:
            kind = "authentication" if exc.code in (401, 403) else "http"
            callback(
                ClientResult(
                    ok=False,
                    status_code=exc.code,
                    error_kind=kind,
                    message=f"Service returned HTTP {exc.code}.",
                )
            )
        except urllib.error.URLError:
            callback(
                ClientResult(
                    ok=False,
                    error_kind="network",
                    message="Unable to reach the cloud service.",
                )
            )
        except (TimeoutError, OSError, http.client.HTTPException):
            callback(
                ClientResult(
                    ok=False,
                    error_kind="network",
                    message="Cloud service request timed out or failed.",
                )
            )
    threading.Thread(target=worker, name="neuralquad-health", daemon=True).start()
