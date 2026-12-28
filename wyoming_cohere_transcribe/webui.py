"""Small threaded HTTP dashboard for detection history and stored audio."""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import unquote, urlsplit

from .audio import WavAudioStore
from .history import DetectionHistory

_LOGGER = logging.getLogger(__name__)


class WebUI:
    """Serve a live dashboard without blocking the Wyoming event loop."""

    def __init__(
        self,
        history: DetectionHistory,
        audio_store: WavAudioStore,
        host: str = "0.0.0.0",
        port: int = 8080,
        ha_auth: bool = False,
        supervisor_ip: str = "172.30.32.2",
        device: str = "unknown",
    ) -> None:
        if not 0 <= port <= 65535:
            raise ValueError("web UI port must be between 0 and 65535")
        self.history = history
        self.audio_store = audio_store
        self.host = host
        self.port = port
        self.ha_auth = ha_auth
        self.supervisor_ip = supervisor_ip
        self.device = device
        self._server = None
        self._thread = None
        self._index_bytes = (
            files("wyoming_cohere_transcribe")
            .joinpath("webui_index.html")
            .read_bytes()
        )

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._server is not None:
            return
        handler = self._make_handler()
        try:
            self._server = ThreadingHTTPServer((self.host, self.port), handler)
        except OSError as exc:
            raise RuntimeError(
                f"could not start web UI on {self.host}:{self.port}: {exc}"
            ) from exc
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="wyoming-cohere-web-ui",
            daemon=True,
        )
        self._thread.start()
        _LOGGER.info("Web UI ready on %s", self.url)

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._server = None
        self._thread = None

    def _make_handler(self):
        history = self.history
        audio_store = self.audio_store
        index_bytes = self._index_bytes
        ha_auth = self.ha_auth
        supervisor_ip = self.supervisor_ip
        device = self.device

        class DashboardHandler(BaseHTTPRequestHandler):
            server_version = "CohereTranscribeDashboard/1.0"

            def do_GET(self) -> None:
                if ha_auth and self.client_address[0] != supervisor_ip:
                    self._send_bytes(b"Forbidden\n", "text/plain; charset=utf-8", 403)
                    return
                path = self._normalized_path()
                if path in ("/", "/index.html"):
                    self._send_bytes(index_bytes, "text/html; charset=utf-8")
                elif path == "/api/state":
                    state = history.snapshot()
                    state["device"] = device
                    self._send_json(state)
                elif path == "/api/health":
                    self._send_json({"status": "ok"})
                elif path.startswith("/api/audio/"):
                    self._send_audio(unquote(path.rsplit("/", 1)[-1]))
                else:
                    self._send_bytes(b"Not found\n", "text/plain; charset=utf-8", 404)

            def _normalized_path(self) -> str:
                path = urlsplit(self.path).path
                prefix = self.headers.get("X-Forwarded-Prefix") or self.headers.get(
                    "X-Ingress-Path"
                )
                if prefix:
                    prefix = "/" + prefix.strip("/")
                    if path == prefix or path.startswith(prefix + "/"):
                        path = path[len(prefix) :] or "/"
                return path

            def _send_json(self, value: dict) -> None:
                self._send_bytes(
                    json.dumps(value).encode("utf-8"),
                    "application/json; charset=utf-8",
                )

            def _send_audio(self, filename: str) -> None:
                if not filename.endswith(".wav"):
                    self._send_bytes(b"Not found\n", "text/plain; charset=utf-8", 404)
                    return
                try:
                    audio_bytes = audio_store.read(filename)
                except (FileNotFoundError, ValueError):
                    self._send_bytes(b"Not found\n", "text/plain; charset=utf-8", 404)
                    return
                self._send_bytes(audio_bytes, "audio/wav")

            def _send_bytes(
                self, content: bytes, content_type: str, status: int = 200
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, format: str, *args) -> None:
                _LOGGER.debug("Web UI: " + format, *args)

        return DashboardHandler
