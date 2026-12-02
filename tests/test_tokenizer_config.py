import json
import sys
from pathlib import Path

import yaml


def test_base_config_points_to_existing_cluster_vocab() -> None:
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    path = Path(cfg["tokenizer"]["char2idx_json"])
    assert path.name == "char2idx_cluster.json"
    assert path.exists()
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 2101


def test_precompute_has_vocab_arg(monkeypatch) -> None:
    from deitnetra.cli.precompute import parse_args

    monkeypatch.setattr(sys, "argv", [
        "prog", "--manifest", "m.tsv", "--out-dir", "o",
    ])
    a = parse_args()
    assert a.vocab.endswith("char2idx_cluster.json")
