import sys

from deitnetra.cli.train import parse_args


def test_cli_flags(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "prog", "--train-manifest", "x", "--dev-manifest", "y",
        "--bilstm", "--init-netra", "ck.pth", "--init-encoder", "deit.pth",
    ])
    a = parse_args()
    assert a.bilstm is True
    assert a.init_netra == "ck.pth"
    assert a.init_encoder == "deit.pth"
    assert a.init_bilstm is None


def test_init_netra_implies_bilstm(monkeypatch):
    from deitnetra.cli.train import _apply_cli_overrides
    from deitnetra.config import Config

    monkeypatch.setattr(sys, "argv", [
        "prog", "--train-manifest", "x", "--dev-manifest", "y",
        "--init-netra", "ck.pth",
    ])
    cfg = _apply_cli_overrides(Config.from_dict({}), parse_args())
    assert cfg.model.use_bilstm is True


def test_config_opt_outs_are_preserved(monkeypatch):
    from deitnetra.cli.train import _apply_cli_overrides
    from deitnetra.config import Config

    monkeypatch.setattr(sys, "argv", [
        "prog", "--train-manifest", "x", "--dev-manifest", "y",
    ])
    cfg = _apply_cli_overrides(
        Config.from_dict({"train": {"dashboard": False, "dashboard_open": False,
                                    "diagnostics": False}}),
        parse_args(),
    )
    assert cfg.train.dashboard is False
    assert cfg.train.dashboard_open is False
    assert cfg.train.diagnostics is False
    assert cfg.train.epochs == 10  # no --epochs: config value wins
