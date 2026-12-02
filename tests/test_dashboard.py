"""Tests for the local training dashboard server."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from deitnetra.dashboard.server import _parse_offset


def test_last_event_id_wins_over_query_offset():
    assert _parse_offset("offset=0", "999") == 999
    assert _parse_offset("offset=42", None) == 42

from deitnetra.dashboard.server import DashboardServer


def _get(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, response.read()


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    (root / "logs").mkdir(parents=True)
    (root / "logs" / "events.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-12-02T10:00:00Z",
                "run_id": "run-1",
                "event": "run_start",
                "config": {"train": {"epochs": 2}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    attention = root / "attention" / "epoch_0001"
    attention.mkdir(parents=True)
    (attention / "sample_0_heatmap.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return root


def test_index_and_state(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        assert isinstance(base, str)
        assert base.startswith("http://127.0.0.1:")
        assert base.endswith("/")
        assert server.port != 0

        status, body = _get(base)
        assert status == 200
        assert b"DeiTNetraOCR" in body
        assert b"Training Dashboard" in body or b"Training dashboard" in body

        status, body = _get(base + "api/state")
        assert status == 200
        payload = json.loads(body)
        assert isinstance(payload["events"], list)
        assert payload["events"][0]["event"] == "run_start"
        assert "attention/epoch_0001/sample_0_heatmap.png" in payload["files"]

        status, body = _get(base + "static/style.css")
        assert status == 200
        assert b"--bg:" in body

        with urllib.request.urlopen(base + "static/app.js", timeout=5) as response:
            assert "javascript" in response.headers.get("Content-Type", "")
    finally:
        server.stop()


def test_events_streams_appended_line(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    response = None
    try:
        base = server.start()
        page = base + "events?offset=0"

        event = {
            "ts": "2026-12-02T10:00:01Z",
            "run_id": "run-1",
            "event": "status",
            "state": "running",
            "message": "epoch 1",
        }
        with open(run_dir / "logs" / "events.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

        response = urllib.request.urlopen(page, timeout=5)
        assert response.status == 200
        assert "text/event-stream" in response.headers.get("Content-Type", "")

        deadline = time.time() + 5.0
        seen = []
        while time.time() < deadline:
            raw = response.fp.readline()
            if not raw:
                break
            if raw.startswith(b"data: "):
                seen.append(json.loads(raw[len(b"data: "):]))
                if seen[-1].get("event") == "status":
                    break

        assert any(item.get("event") == "run_start" for item in seen)
        status_event = next(item for item in seen if item.get("event") == "status")
        assert status_event["state"] == "running"
    finally:
        if response is not None:
            response.close()
        server.stop()


def test_artifacts_reject_traversal(run_dir: Path) -> None:
    (run_dir.parent / "outside.txt").write_text("secret", encoding="utf-8")
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        status, body = _get(
            base + "artifacts/attention/epoch_0001/sample_0_heatmap.png"
        )
        assert status == 200
        assert body.startswith(b"\x89PNG")

        for path in (
            "artifacts/../outside.txt",
            "artifacts/../../etc/passwd",
            "artifacts/../../outside.txt",
        ):
            with pytest.raises(urllib.error.HTTPError) as excinfo:
                urllib.request.urlopen(base + path, timeout=5)
            assert excinfo.value.code == 404
    finally:
        server.stop()


def test_identity_route(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        status, body = _get(base + "api/identity")
        assert status == 200
        assert json.loads(body)["run_dir"] == str(run_dir.resolve())
    finally:
        server.stop()


def test_conflicting_listener_falls_back_to_free_port(run_dir: Path, tmp_path: Path) -> None:
    """A squatter on the configured port must not silently steal our traffic."""
    other = tmp_path / "other"
    (other / "logs").mkdir(parents=True)
    (other / "logs" / "events.jsonl").write_text("", encoding="utf-8")
    squatter = DashboardServer(other, port=0)
    squatter.start()
    try:
        server = DashboardServer(run_dir, port=squatter.port)
        base = server.start()
        assert server.note
        assert server.port != squatter.port
        status, body = _get(base + "api/identity")
        assert json.loads(body)["run_dir"] == str(run_dir.resolve())
    finally:
        server.stop()
        squatter.stop()


def test_stop_is_idempotent(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    server.start()
    server.stop()
    server.stop()


# --------------------------------------------------------------- training controls


def _post(url: str, payload, content_type: str = "application/json"):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": content_type},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, response.read()


def _post_error(url: str, payload, content_type: str = "application/json"):
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        _post(url, payload, content_type)
    return excinfo.value.code, json.loads(excinfo.value.read())


def test_control_get_returns_snapshot(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        status, body = _get(base + "api/control")
        assert status == 200
        payload = json.loads(body)
        assert payload["paused"] is False
        assert payload["stop"] is None
        assert payload["staged"]["lr"].keys() == {"pixel", "decoder", "xattn"}
        assert payload["pending_restart"] is None
    finally:
        server.stop()


def test_control_pause_persists(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        status, body = _post(base + "api/control", {"action": "pause"})
        assert status == 200
        assert json.loads(body)["paused"] is True

        on_disk = json.loads((run_dir / "control.json").read_text(encoding="utf-8"))
        assert on_disk["paused"] is True

        status, body = _post(base + "api/control", {"action": "resume"})
        assert json.loads(body)["paused"] is False
    finally:
        server.stop()


def test_control_restart_stages_pending_overrides(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        _post(
            base + "api/control",
            {"action": "staged", "lr": {"pixel": 2e-4}, "freeze": ["encoder.other"]},
        )
        _post(base + "api/control", {"action": "restart"})

        status, body = _get(base + "api/control")
        payload = json.loads(body)
        assert payload["stop"] == "restart"
        assert payload["pending_restart"]["lr"]["pixel"] == 2e-4
        assert payload["pending_restart"]["freeze"] == ["encoder.other"]
        assert payload["fresh_start"] is True
    finally:
        server.stop()


def test_control_staged_round_trip(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        status, body = _post(
            base + "api/control",
            {
                "action": "staged",
                "lr": {"pixel": 1e-3, "xattn": 2e-4},
                "freeze": ["encoder.layers.0", "decoder.layers.1.cross_attn"],
            },
        )
        assert status == 200
        payload = json.loads(body)
        assert payload["staged"]["lr"]["pixel"] == 1e-3
        assert payload["staged"]["lr"]["xattn"] == 2e-4
        assert payload["staged"]["lr"]["decoder"] == 5e-5  # untouched default
        assert payload["staged"]["freeze"] == [
            "encoder.layers.0",
            "decoder.layers.1.cross_attn",
        ]

        status, body = _get(base + "api/control")
        assert json.loads(body)["staged"]["freeze"] == payload["staged"]["freeze"]
    finally:
        server.stop()


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "explode"},
        {},
        {"action": "staged"},
        {"action": "staged", "lr": {"bogus": 1e-3}},
        {"action": "staged", "lr": {"pixel": 0}},
        {"action": "staged", "lr": {"pixel": 1.5}},
        {"action": "staged", "lr": {"pixel": "fast"}},
        {"action": "staged", "freeze": "encoder.layers.0"},
        {"action": "staged", "freeze": [1]},
        {"action": "staged", "freeze": ["x" * 129]},
    ],
)
def test_control_rejects_invalid_actions(run_dir: Path, payload) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        code, body = _post_error(base + "api/control", payload)
        assert code == 400
        assert body["error"]
    finally:
        server.stop()


def test_control_rejects_wrong_content_type(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        code, body = _post_error(
            base + "api/control", {"action": "pause"}, content_type="text/plain"
        )
        assert code == 400
        assert "application/json" in body["error"]
    finally:
        server.stop()


def test_unknown_post_route_is_404(run_dir: Path) -> None:
    server = DashboardServer(run_dir, port=0)
    try:
        base = server.start()
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            _post(base + "api/other", {"action": "pause"})
        assert excinfo.value.code == 404
    finally:
        server.stop()
