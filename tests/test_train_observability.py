import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(args, env):
    return subprocess.run(
        [sys.executable, "-m", "deitnetra.cli.train", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _base_args(out_dir):
    return [
        "--config", "configs/base.yaml",
        "--train-manifest", "data/test_manifest.tsv",
        "--dev-manifest", "data/test_manifest.tsv",
        "--max-steps", "1",
        "--batch-tokens", "2048",
        "--max-images", "4",
        "--device", "cpu",
        "--no-dashboard",
        "--no-diagnostics",
        "--out-dir", str(out_dir),
    ]


def test_one_epoch_then_resume_continues(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    first = _run(_base_args(tmp_path) + ["--epochs", "2"], env)
    assert first.returncode == 0, first.stderr
    assert (tmp_path / "epoch_0001.pth").exists()
    assert (tmp_path / "last.pth").exists()

    # No --epochs on resume: the saved run target (2) must be used.
    second = _run(_base_args(tmp_path) + ["--resume", "auto"], env)
    assert second.returncode == 0, second.stderr
    assert "Resumed" in second.stdout
    assert (tmp_path / "epoch_0002.pth").exists()
    events_path = tmp_path / "logs" / "events.jsonl"
    assert events_path.exists()

    import json
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "status" and e.get("state") == "running" for e in events)
    assert any(e["event"] == "status" and e.get("state") == "completed" for e in events)


def test_bad_resume_logs_error_and_exits_nonzero(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    assert _run(_base_args(tmp_path) + ["--epochs", "1"], env).returncode == 0
    bad = _run(_base_args(tmp_path) + ["--resume", "missing.pth"], env)
    assert bad.returncode == 1

    import json
    events = [
        json.loads(line)
        for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(e["event"] == "error" for e in events)
    assert any(e["event"] == "status" and e.get("state") == "failed" for e in events)
