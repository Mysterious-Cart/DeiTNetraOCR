"""Structured run logging.

Writes one JSON object per line to ``<out_dir>/logs/events.jsonl`` and a
human-readable tee to ``<out_dir>/logs/train.log``. Writes are lock-protected
and flushed so a dashboard tailing the file sees them immediately.
"""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize(value):
    """Replace non-finite floats so the JSON stays browser-parseable."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


class RunLogger:
    """Append-only JSONL + text logger for a training run.

    Args:
        out_dir: Run output directory; ``logs/`` is created under it.
        run_id: Optional stable id; defaults to a UTC timestamp.
    """

    def __init__(self, out_dir: str | Path, run_id: str | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.log_dir = self.out_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.log_dir / "events.jsonl"
        self.text_path = self.log_dir / "train.log"
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

        self._lock = threading.Lock()
        self._events = open(self.events_path, "a", encoding="utf-8")
        self._text = open(self.text_path, "a", encoding="utf-8")
        self._closed = False

    def event(self, name: str, **data) -> None:
        """Append one structured event.

        Args:
            name: Event name (``run_start``, ``step``, ``epoch_end``, ...).
            **data: JSON-serialisable payload. Non-serialisable values use
                ``str`` as a fallback.
        """
        record = {"ts": _utc_now(), "run_id": self.run_id, "event": name}
        record.update(_sanitize(data))
        line = json.dumps(record, ensure_ascii=False, default=str, allow_nan=False)
        with self._lock:
            if self._closed:
                return
            self._events.write(line + "\n")
            self._events.flush()

    def log(self, message: str) -> None:
        """Print a message and append it to ``train.log``."""
        line = f"{_utc_now()} {message}"
        print(message, flush=True)
        with self._lock:
            if self._closed:
                return
            self._text.write(line + "\n")
            self._text.flush()

    def close(self) -> None:
        """Flush and close both files. Safe to call more than once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._events.close()
            self._text.close()

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
