"""Stdlib-only HTTP server serving a live training dashboard.

Routes
------
``GET /``                 self-contained ``static/index.html``
``GET /static/<file>``    ``app.js`` / ``style.css`` and friends
``GET /api/state``        ``{"events": [...], "files": [...]}`` snapshot
``GET /api/control``      current ``control.json`` state
``POST /api/control``     pause / resume / stop / restart / stage changes
``GET /api/identity``     ``{"run_dir": ..., "server": ...}`` (binding check)
``GET /events``           Server-Sent Events tail of ``logs/events.jsonl``
``GET /artifacts/<rel>``  files under the run directory only

The SSE route accepts a byte offset via ``?offset=`` or the
``Last-Event-ID`` header, polls the log every 0.2 s and sends a comment
heartbeat every 15 s.  Every response is flushed so the browser sees events
immediately; disconnects are swallowed and the handler exits cleanly.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_EVENTS_POLL_SECONDS = 0.2
_HEARTBEAT_SECONDS = 15.0
_MAX_CONTROL_BODY = 64 * 1024
_CONTROL_ACTIONS = frozenset({"pause", "resume", "stop", "restart", "staged"})
_LR_KEYS = frozenset({"pixel", "decoder", "xattn"})
_MAX_FREEZE_ENTRIES = 128
_MAX_FREEZE_CHARS = 128

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".npy": "application/octet-stream",
    ".pth": "application/octet-stream",
}


def _mime_for(path: Path) -> str:
    return _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _read_events(path: Path) -> list[dict]:
    """Parse ``events.jsonl``; skip blank, partial and malformed lines."""
    events: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except (TypeError, ValueError):
                    continue
                if isinstance(item, dict):
                    events.append(item)
    except OSError:
        return events
    return events


def _attention_files(run_dir: Path) -> list[str]:
    """Relative POSIX paths of every ``attention/**/*.png`` under a run."""
    root = run_dir / "attention"
    if not root.is_dir():
        return []
    base = run_dir.resolve()
    files: list[str] = []
    try:
        for candidate in root.rglob("*.png"):
            if not candidate.is_file():
                continue
            try:
                relative = candidate.resolve().relative_to(base)
            except (OSError, ValueError):
                continue
            files.append(relative.as_posix())
    except OSError:
        return sorted(files)
    return sorted(files)


def _parse_offset(query: str, last_event_id: str | None) -> int:
    """Resolve the starting byte offset.

    ``Last-Event-ID`` wins over the query so an SSE reconnect resumes instead
    of replaying the whole log from ``?offset=0``.
    """
    raw = last_event_id
    if raw in (None, ""):
        raw = parse_qs(query).get("offset", [None])[0]
    if raw in (None, ""):
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


class DashboardServer:
    """Serve one training run directory over a local HTTP server."""

    def __init__(self, run_dir: str | Path, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.host = host
        self.port = int(port)
        self._httpd: _DashboardHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self.note: str | None = None

    @property
    def url(self) -> str:
        """Base URL of the running (or last bound) server, always ending in ``/``."""
        host = self.host
        if host in ("", "0.0.0.0", "::"):
            host = "127.0.0.1"
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = self.port
        if self._httpd is not None:
            port = int(self._httpd.server_address[1])
        return f"http://{host}:{port}/"

    def start(self, background: bool = True) -> str:
        """Bind and start serving; returns the base URL.

        With ``background=False`` the call blocks (serving in the calling
        thread) until :meth:`stop` is invoked, then returns the URL.
        """
        with self._lock:
            self.note = None
            if self._httpd is None:
                self._stop_event.clear()
                self._bind(self.port)
                if not self._probes_ourself():
                    # Windows' SO_REUSEADDR lets a second process bind an
                    # already-listening port and the kernel routes traffic to
                    # the first listener - our dashboard would go dark.
                    self.note = (
                        f"port {self.port} is already serving another run; "
                        "dashboard moved to an OS-assigned port"
                    )
                    self._teardown()
                    self._stop_event.clear()
                    self._bind(0)
        if not background:
            thread = self._thread
            if thread is not None:
                thread.join()
        return self.url

    def _bind(self, port: int) -> None:
        """Bind ``port`` (0 = OS-assigned) and start the serving thread."""
        httpd = _DashboardHTTPServer((self.host, int(port)), _DashboardHandler)
        httpd.run_dir = self.run_dir
        httpd.stop_event = self._stop_event
        httpd.daemon_threads = True
        self._httpd = httpd
        self.port = int(httpd.server_address[1])
        thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="deitnetra-dashboard",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _teardown(self) -> None:
        """Stop serving and release the port. Caller must hold ``_lock``."""
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        self._stop_event.set()

        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:  # pragma: no cover - shutdown is best effort
                pass
            try:
                httpd.server_close()
            except Exception:  # pragma: no cover - close is best effort
                pass
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=5.0)

    def _probes_ourself(self, attempts: int = 10, delay: float = 0.15) -> bool:
        """Return True only if *this* server owns the bound port.

        Verified through ``/api/identity``: connection errors mean the serving
        thread is not ready yet (retry); a foreign answer means another
        process answered on our port (definitive mismatch).
        """
        url = self.url + "api/identity"
        for _ in range(attempts):
            try:
                with urllib.request.urlopen(url, timeout=2.0) as response:
                    payload = json.loads(response.read())
            except (urllib.error.URLError, OSError):
                time.sleep(delay)
                continue
            except ValueError:  # non-JSON: a non-dashboard server answered
                return False
            if payload.get("run_dir") == str(self.run_dir):
                return True
            return False
        return False

    def stop(self) -> None:
        """Stop serving and release the port.  Safe to call more than once."""
        with self._lock:
            self._teardown()


class _DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    run_dir: Path
    stop_event: threading.Event

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class _DashboardHandler(BaseHTTPRequestHandler):
    server_version = "DeiTNetraDashboard/1.0"

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003 - stdlib signature
        """Keep request logging quiet; runs should read stdout, not this."""
        return

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def do_POST(self) -> None:  # noqa: N802 - stdlib signature
        try:
            self._route_post()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    # -- routing ---------------------------------------------------------

    def _route(self) -> None:
        parts = urlsplit(self.path)
        path = parts.path

        if path in ("/", "/index.html"):
            self._serve_static("index.html")
        elif path.startswith("/static/"):
            self._serve_static(unquote(path[len("/static/"):]))
        elif path == "/api/state":
            self._serve_state()
        elif path == "/api/control":
            self._serve_control()
        elif path == "/api/identity":
            self._serve_identity()
        elif path == "/events":
            self._serve_events(parts.query)
        elif path.startswith("/artifacts/"):
            self._serve_artifact(unquote(path[len("/artifacts/"):]))
        elif path == "/favicon.ico":
            self._respond(204, b"", "text/plain; charset=utf-8")
        else:
            self._respond(404, b"Not found\n", "text/plain; charset=utf-8")

    # -- responses -------------------------------------------------------

    def _respond(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body)
            self.wfile.flush()

    def _respond_json(self, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._respond(200, body, "application/json; charset=utf-8")

    @staticmethod
    def _safe_join(base: Path, relative: str) -> Path | None:
        """Resolve ``relative`` under ``base``, rejecting escapes and absolutes."""
        if relative in ("", ".", "/"):
            return None
        try:
            base_resolved = base.resolve()
            candidate = (base_resolved / relative).resolve()
        except (OSError, ValueError):
            return None
        if candidate == base_resolved:
            return None
        try:
            candidate.relative_to(base_resolved)
        except ValueError:
            # Python 3.8-compatible containment check.
            return None
        return candidate

    def _serve_bytes(self, candidate: Path) -> None:
        try:
            body = candidate.read_bytes()
        except OSError:
            self._respond(404, b"Not found\n", "text/plain; charset=utf-8")
            return
        self._respond(200, body, _mime_for(candidate))

    def _serve_static(self, relative: str) -> None:
        candidate = self._safe_join(_STATIC_DIR, relative)
        if candidate is None or not candidate.is_file():
            self._respond(404, b"Not found\n", "text/plain; charset=utf-8")
            return
        self._serve_bytes(candidate)

    def _serve_artifact(self, relative: str) -> None:
        candidate = self._safe_join(self.server.run_dir, relative)  # type: ignore[attr-defined]
        if candidate is None or not candidate.is_file():
            self._respond(404, b"Not found\n", "text/plain; charset=utf-8")
            return
        self._serve_bytes(candidate)

    def _serve_state(self) -> None:
        run_dir: Path = self.server.run_dir  # type: ignore[attr-defined]
        payload = {
            "events": _read_events(run_dir / "logs" / "events.jsonl"),
            "files": _attention_files(run_dir),
        }
        self._respond_json(payload)

    def _serve_identity(self) -> None:
        run_dir: Path = self.server.run_dir  # type: ignore[attr-defined]
        self._respond_json({"run_dir": str(run_dir), "server": self.server_version})

    # -- training controls -----------------------------------------------

    def _route_post(self) -> None:
        parts = urlsplit(self.path)
        if parts.path != "/api/control":
            self._respond(404, b"Not found\n", "text/plain; charset=utf-8")
            return
        self._serve_control_post()

    def _respond_error(self, status: int, message: str) -> None:
        body = json.dumps({"error": message}, ensure_ascii=False).encode("utf-8")
        self._respond(status, body, "application/json; charset=utf-8")

    def _serve_control(self) -> None:
        # Imported lazily: the dashboard module must not import the trainer.
        from ..train.control import ControlState

        run_dir: Path = self.server.run_dir  # type: ignore[attr-defined]
        self._respond_json(ControlState(run_dir).snapshot())

    def _serve_control_post(self) -> None:
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            self._respond_error(400, "Content-Type must be application/json")
            return

        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            self._respond_error(400, "Content-Length is required")
            return
        if length < 0 or length > _MAX_CONTROL_BODY:
            self._respond_error(400, "request body too large")
            return
        try:
            body = self.rfile.read(length)
        except OSError:
            self._respond_error(400, "could not read request body")
            return

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._respond_error(400, "body must be valid JSON")
            return
        if not isinstance(payload, dict):
            self._respond_error(400, "body must be a JSON object")
            return

        from ..train.control import ControlState

        run_dir: Path = self.server.run_dir  # type: ignore[attr-defined]
        control = ControlState(run_dir)
        try:
            result = self._apply_control(control, payload)
        except ValueError as exc:
            self._respond_error(400, str(exc))
            return
        except OSError as exc:
            self._respond_error(500, f"could not write control state: {exc}")
            return
        self._respond_json(result)

    @staticmethod
    def _apply_control(control, payload: dict) -> dict:
        """Validate one control action and persist it; returns the snapshot."""
        action = payload.get("action")
        if not isinstance(action, str) or action not in _CONTROL_ACTIONS:
            raise ValueError(
                "action must be one of: " + ", ".join(sorted(_CONTROL_ACTIONS))
            )

        if action == "pause":
            return control.set_paused(True)
        if action == "resume":
            return control.set_paused(False)
        if action == "stop":
            return control.request_stop(False)
        if action == "restart":
            # Copy staged LR/freeze into the one-shot pending_restart slot and
            # flag the relaunched process to wipe the run and start at epoch 0.
            control.stage_for_restart()
            control.mark_fresh_start()
            return control.request_stop(True)

        lr = payload.get("lr")
        freeze = payload.get("freeze")
        if lr is None and freeze is None:
            raise ValueError("staged requires 'lr' or 'freeze'")

        cleaned_lr = None
        if lr is not None:
            if not isinstance(lr, dict):
                raise ValueError("lr must be an object")
            unknown = sorted(set(lr) - _LR_KEYS)
            if unknown:
                raise ValueError(f"unknown lr keys: {unknown}")
            cleaned_lr = {}
            for key, value in lr.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"lr.{key} must be a number")
                number = float(value)
                if not math.isfinite(number) or not 0.0 < number <= 1.0:
                    raise ValueError(f"lr.{key} must be a finite number in (0, 1.0]")
                cleaned_lr[key] = number

        cleaned_freeze = None
        if freeze is not None:
            if not isinstance(freeze, list):
                raise ValueError("freeze must be a list of strings")
            if len(freeze) > _MAX_FREEZE_ENTRIES:
                raise ValueError(f"freeze accepts at most {_MAX_FREEZE_ENTRIES} entries")
            cleaned_freeze = []
            for item in freeze:
                if not isinstance(item, str):
                    raise ValueError("freeze entries must be strings")
                if len(item) > _MAX_FREEZE_CHARS:
                    raise ValueError(
                        f"freeze entries must be at most {_MAX_FREEZE_CHARS} characters"
                    )
                cleaned_freeze.append(item)

        return control.set_staged(lr=cleaned_lr, freeze=cleaned_freeze)

    # -- Server-Sent Events ----------------------------------------------

    def _serve_events(self, query: str) -> None:
        offset = _parse_offset(query, self.headers.get("Last-Event-ID"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True

        run_dir: Path = self.server.run_dir  # type: ignore[attr-defined]
        stop_event: threading.Event = self.server.stop_event  # type: ignore[attr-defined]
        events_path = run_dir / "logs" / "events.jsonl"

        handle = None
        buffer = b""
        consumed = 0
        last_beat = time.monotonic()

        try:
            while not stop_event.is_set():
                if handle is None:
                    try:
                        handle = open(events_path, "rb")
                        handle.seek(offset)
                    except OSError:
                        handle = None

                chunk = b""
                if handle is not None:
                    try:
                        chunk = handle.read(65536)
                    except OSError:
                        try:
                            handle.close()
                        except OSError:
                            pass
                        handle = None
                        chunk = b""

                if chunk:
                    buffer += chunk
                    wrote = False
                    while True:
                        newline = buffer.find(b"\n")
                        if newline < 0:
                            break
                        line = buffer[:newline]
                        buffer = buffer[newline + 1:]
                        consumed += newline + 1
                        line = line.rstrip(b"\r")
                        if not line:
                            continue
                        self.wfile.write(
                            b"id: %d\ndata: " % (offset + consumed) + line + b"\n\n"
                        )
                        wrote = True
                    if wrote:
                        self.wfile.flush()
                        last_beat = time.monotonic()
                    continue

                now = time.monotonic()
                if now - last_beat >= _HEARTBEAT_SECONDS:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    last_beat = now
                stop_event.wait(_EVENTS_POLL_SECONDS)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError, ValueError):
            pass
        finally:
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
