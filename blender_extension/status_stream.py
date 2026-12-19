"""Reconnectable WebSocket notification listener; no Blender calls on workers."""

import threading
from urllib.parse import urlsplit, urlunsplit


class StatusStream:
    def __init__(self):
        self.stop_event = threading.Event()
        self.socket = None

    def start(self, base_url, token, notify):
        self.close()
        stop = threading.Event()
        self.stop_event = stop

        def worker():
            try:
                from websockets.sync.client import connect
            except ImportError:
                notify("WebSocket package unavailable; HTTP synchronization remains active")
                return
            parsed = urlsplit(base_url)
            url = urlunsplit(("wss" if parsed.scheme == "https" else "ws", parsed.netloc,
                              parsed.path.rstrip("/") + "/ws/tasks", "", ""))
            while not stop.is_set():
                try:
                    with connect(url, additional_headers={"Authorization": "Bearer " + token},
                                 open_timeout=10, close_timeout=2) as socket:
                        self.socket = socket
                        notify("connected")
                        while not stop.is_set():
                            try:
                                socket.recv(timeout=1)
                                notify("changed")
                            except TimeoutError:
                                continue
                except Exception:
                    if stop.wait(5):
                        break
                finally:
                    self.socket = None
        threading.Thread(target=worker, name="neuralquad-status", daemon=True).start()

    def close(self):
        self.stop_event.set()
        socket = self.socket
        if socket is not None:
            socket.close()
