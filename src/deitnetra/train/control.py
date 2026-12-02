"""Live training control for the local dashboard.

The dashboard never mutates a running model.  It only writes a small
``control.json`` file under the run directory; the trainer polls that file
between steps (pause / stop) and reads one-shot ``pending_restart`` overrides
(LR schedule and frozen groups) when it (re)starts a process.

State file shape::

    {"seq": 0, "paused": false, "stop": null,
     "staged": {"lr": {"pixel": 5e-4, "decoder": 5e-5, "xattn": 5e-6},
                "freeze": []},
     "pending_restart": null, "fresh_start": false, "updated": "2026-..."}

Writes are atomic (``tmp`` + :func:`os.replace`) and reads tolerate a missing,
partial or corrupt file by falling back to defaults.

A dashboard **Restart** is destructive: it sets ``fresh_start`` so the
relaunched process deletes everything in the run directory except
``control.json`` before training, then starts from epoch 0 with the staged
learning rates / frozen groups.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LR = ("pixel", "decoder", "xattn")

_LR_KEYS = frozenset(DEFAULT_LR)
_DEFAULT_LR = {"pixel": 5e-4, "decoder": 5e-5, "xattn": 5e-6}
_STOP_VALUES = ("stop", "restart")
_POLL_SECONDS = 0.25


class TrainingStopped(Exception):
    """Raised inside the training loop when the dashboard requests a stop."""

    def __init__(self, restart: bool = False) -> None:
        self.restart = bool(restart)
        super().__init__("training stopped for restart" if restart else "training stopped")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_state(lr: dict[str, float]) -> dict[str, Any]:
    return {
        "seq": 0,
        "paused": False,
        "stop": None,
        "staged": {"lr": dict(lr), "freeze": []},
        "pending_restart": None,
        "fresh_start": False,
        "updated": _utc_now(),
    }


def _clean_lr(value: Any, fallback: dict[str, float]) -> dict[str, float]:
    """Keep well-formed positive finite LRs and fall back for anything else."""
    out = dict(fallback)
    if not isinstance(value, dict):
        return out
    for key in DEFAULT_LR:
        if key not in value:
            continue
        try:
            number = float(value[key])
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0.0:
            out[key] = number
    return out


def _clean_freeze(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, str)]


def _normalize(raw: Any, lr: dict[str, float]) -> dict[str, Any]:
    """Merge a decoded file (possibly garbage) over the defaults."""
    state = _default_state(lr)
    if not isinstance(raw, dict):
        return state

    seq = raw.get("seq")
    if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0:
        state["seq"] = seq
    paused = raw.get("paused")
    if isinstance(paused, bool):
        state["paused"] = paused
    if raw.get("stop") in _STOP_VALUES:
        state["stop"] = raw["stop"]

    staged = raw.get("staged")
    if isinstance(staged, dict):
        state["staged"]["lr"] = _clean_lr(staged.get("lr"), state["staged"]["lr"])
        state["staged"]["freeze"] = _clean_freeze(staged.get("freeze"))

    pending = raw.get("pending_restart")
    if isinstance(pending, dict):
        state["pending_restart"] = {
            "lr": _clean_lr(pending.get("lr"), state["staged"]["lr"]),
            "freeze": _clean_freeze(pending.get("freeze")),
        }

    fresh = raw.get("fresh_start")
    if isinstance(fresh, bool):
        state["fresh_start"] = fresh

    updated = raw.get("updated")
    if isinstance(updated, str) and updated:
        state["updated"] = updated
    return state


def _group_id(name: str) -> str:
    """Derive a stable freeze-group id from a parameter name.

    Handles both the plain ``encoder.layers.0.*`` shape and the double
    ``encoder.layers.layers.0.*`` produced by wrapping an ``nn.Transformer*``
    (its child ModuleList is itself called ``layers``).
    """
    parts = name.split(".")
    root = parts[0] if parts else ""
    if root not in ("encoder", "decoder"):
        return "other"
    for index, part in enumerate(parts[1:], start=1):
        if not part.isdigit():
            continue
        if "layers" in parts[1:index]:
            layer = str(int(part))
            if root == "decoder" and "multihead_attn" in name:
                return f"decoder.layers.{layer}.cross_attn"
            return f"{root}.layers.{layer}"
        break
    return f"{root}.other"


def parameter_groups(model: Any) -> dict[str, int]:
    """Map derived group id -> number of parameters (trainable or not)."""
    groups: dict[str, int] = {}
    for name, param in model.named_parameters():
        group = _group_id(name)
        try:
            count = int(param.numel())
        except (AttributeError, TypeError, ValueError):
            count = 0
        groups[group] = groups.get(group, 0) + count
    return groups


def apply_freeze(model: Any, group_ids: list[str]) -> int:
    """Freeze every parameter whose derived group is in ``group_ids``.

    Returns the number of tensors that changed to ``requires_grad=False``.

    Raises:
        ValueError: if the request would leave no trainable parameters.
    """
    wanted = {str(group) for group in group_ids}
    trainable = [
        (name, param)
        for name, param in model.named_parameters()
        if getattr(param, "requires_grad", False)
    ]
    targets = [
        (name, param)
        for name, param in trainable
        if _group_id(name) in wanted
    ]
    if trainable and len(targets) == len(trainable):
        known = ", ".join(sorted(parameter_groups(model))) or "(none)"
        raise ValueError(
            "refusing to freeze every trainable group: training would have no "
            "gradients. Leave at least one group trainable (known groups: "
            f"{known})."
        )
    for _, param in targets:
        param.requires_grad_(False)
    return len(targets)


def apply_start_overrides(
    model: Any,
    overrides: dict[str, Any],
    config: Any,
) -> dict[str, float]:
    """Apply one-shot restart overrides before the optimizer is built.

    ``overrides["freeze"]`` mutates ``model.requires_grad``; the returned
    absolute learning rates are merged over the config-derived defaults.  The
    config object itself is never mutated - the caller applies the LRs.
    """
    if not isinstance(overrides, dict):
        overrides = {}
    freeze = overrides.get("freeze") or []
    if freeze:
        apply_freeze(model, list(freeze))

    base = float(config.train.base_lr)
    decoder_scale = float(config.train.decoder_lr_scale)
    xattn_scale = float(config.train.xattn_lr_scale)
    effective = {
        "pixel": base,
        "decoder": base * decoder_scale,
        "xattn": base * decoder_scale * xattn_scale,
    }
    staged_lr = overrides.get("lr")
    if isinstance(staged_lr, dict):
        for key in DEFAULT_LR:
            if key not in staged_lr:
                continue
            try:
                value = float(staged_lr[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0.0:
                effective[key] = value
    return effective


class ControlState:
    """Atomic, corruption-tolerant wrapper around ``<run_dir>/control.json``."""

    def __init__(
        self,
        run_dir: str | Path,
        lr: dict[str, float] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "control.json"
        defaults = dict(_DEFAULT_LR)
        if isinstance(lr, dict):
            defaults = _clean_lr(lr, defaults)
        self._default_lr = defaults
        self._lock = threading.RLock()
        self._poll_key: tuple[int, int] | None = None
        self._poll_cached: dict[str, Any] = {"paused": False, "stop": None}

    # -- raw file I/O -----------------------------------------------------

    def read(self) -> dict[str, Any]:
        """Return the merged state; never raises, even for a corrupt file."""
        with self._lock:
            try:
                with open(self.path, "r", encoding="utf-8") as handle:
                    raw = json.load(handle)
            except (OSError, ValueError, TypeError):
                return _default_state(self._default_lr)
        return _normalize(raw, self._default_lr)

    def write(self, state: dict[str, Any]) -> dict[str, Any]:
        """Atomically persist ``state`` (merged over what is on disk)."""
        with self._lock:
            current = self.read()
            merged = dict(current)
            if isinstance(state, dict):
                merged.update(state)
            merged = _normalize(merged, self._default_lr)
            merged["seq"] = int(current.get("seq") or 0) + 1
            merged["updated"] = _utc_now()

            self.run_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(
                f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                with open(tmp, "w", encoding="utf-8") as handle:
                    json.dump(merged, handle, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self.path)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            self._poll_key = None
            return merged

    def snapshot(self) -> dict[str, Any]:
        """State for the dashboard API (no extra schema keys)."""
        return self.read()

    # -- mutations --------------------------------------------------------

    def set_paused(self, paused: bool) -> dict[str, Any]:
        state = self.read()
        state["paused"] = bool(paused)
        return self.write(state)

    def request_stop(self, restart: bool) -> dict[str, Any]:
        state = self.read()
        state["stop"] = "restart" if restart else "stop"
        return self.write(state)

    def clear_stop(self) -> dict[str, Any]:
        """Clear a pending stop so a surviving dashboard shows an idle run."""
        state = self.read()
        state["stop"] = None
        return self.write(state)

    def mark_fresh_start(self) -> dict[str, Any]:
        """Flag the next process to wipe the run directory before training."""
        state = self.read()
        state["fresh_start"] = True
        return self.write(state)

    def consume_fresh_start(self) -> bool:
        """Return and clear the fresh-start flag so it fires exactly once."""
        with self._lock:
            state = self.read()
            if not state.get("fresh_start"):
                return False
            state["fresh_start"] = False
            self.write(state)
            return True

    def set_staged(
        self,
        lr: dict[str, float] | None = None,
        freeze: list[str] | None = None,
    ) -> dict[str, Any]:
        state = self.read()
        if isinstance(lr, dict):
            for key, value in lr.items():
                if key not in _LR_KEYS:
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number) and number > 0.0:
                    state["staged"]["lr"][key] = number
        if freeze is not None:
            state["staged"]["freeze"] = _clean_freeze(list(freeze))
        return self.write(state)

    def stage_for_restart(self) -> dict[str, Any]:
        """Copy ``staged`` into ``pending_restart`` (read by the next start)."""
        state = self.read()
        pending = {
            "lr": dict(state["staged"]["lr"]),
            "freeze": list(state["staged"]["freeze"]),
        }
        state["pending_restart"] = pending
        self.write(state)
        return {"lr": dict(pending["lr"]), "freeze": list(pending["freeze"])}

    def consume_pending_restart(self) -> dict[str, Any] | None:
        """Return and clear ``pending_restart`` so it can only apply once."""
        with self._lock:
            state = self.read()
            pending = state.get("pending_restart")
            if not isinstance(pending, dict) or not pending:
                return None
            state["pending_restart"] = None
            self.write(state)
            return {
                "lr": dict(pending.get("lr") or {}),
                "freeze": list(pending.get("freeze") or []),
            }

    # -- trainer polling --------------------------------------------------

    def poll(self) -> dict[str, Any]:
        """Cheap stat-gated read; returns ``{"paused": bool, "stop": str|None}``."""
        key: tuple[int, int] | None
        try:
            stat = os.stat(self.path)
            key = (int(stat.st_mtime_ns), int(stat.st_size))
        except OSError:
            key = None
        if key is not None and key == self._poll_key:
            return dict(self._poll_cached)
        state = self.read()
        result = {"paused": bool(state.get("paused")), "stop": state.get("stop")}
        self._poll_key = key
        self._poll_cached = dict(result)
        return result

    def wait_if_paused(
        self,
        log: Any = None,
        poll_seconds: float = _POLL_SECONDS,
    ) -> dict[str, Any]:
        """Block while paused; return immediately when unpaused or stopping."""
        announced = False
        delay = max(0.02, float(poll_seconds))
        while True:
            state = self.poll()
            if state.get("stop"):
                return state
            if not state.get("paused"):
                if announced and callable(log):
                    log("Resumed on dashboard request")
                return state
            if not announced and callable(log):
                log("Paused on dashboard request; waiting for resume...")
                announced = True
            time.sleep(delay)

def wipe_run_dir(run_dir: str | Path, keep: tuple[str, ...] = ("control.json",)) -> list[str]:
    """Delete a run directory's contents, keeping ``keep`` entries."""
    root = Path(run_dir)
    removed: list[str] = []
    if not root.is_dir():
        return removed
    for child in root.iterdir():
        if child.name in keep:
            continue
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        except OSError:
            continue
        removed.append(child.name)
    return removed
