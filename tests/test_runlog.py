import json

from deitnetra.train.runlog import RunLogger


def test_events_and_text_log(tmp_path):
    logger = RunLogger(tmp_path, run_id="run-1")
    logger.event("run_start", device="cpu")
    logger.event("step", step=1, loss=1.5)
    logger.log("hello")
    logger.close()

    events = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8")
    records = [json.loads(line) for line in events.strip().splitlines()]
    assert [r["event"] for r in records] == ["run_start", "step"]
    assert records[0]["run_id"] == "run-1"
    assert records[1]["loss"] == 1.5
    assert all("ts" in r for r in records)

    text = (tmp_path / "logs" / "train.log").read_text(encoding="utf-8")
    assert "hello" in text


def test_close_is_idempotent(tmp_path):
    logger = RunLogger(tmp_path)
    logger.close()
    logger.close()


def test_non_finite_floats_become_null(tmp_path):
    logger = RunLogger(tmp_path)
    logger.event("metrics", loss=float("nan"), grad=float("inf"),
                 nested={"x": float("-inf")})
    logger.close()

    line = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").strip()
    record = json.loads(line)  # strict JSON would reject NaN/Infinity
    assert record["loss"] is None
    assert record["grad"] is None
    assert record["nested"]["x"] is None
