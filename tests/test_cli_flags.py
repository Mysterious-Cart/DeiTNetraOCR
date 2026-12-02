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


def test_config_hyperparameters_are_not_stomped(monkeypatch):
    from deitnetra.cli.train import _apply_cli_overrides
    from deitnetra.config import Config

    monkeypatch.setattr(sys, "argv", [
        "prog", "--train-manifest", "x", "--dev-manifest", "y",
    ])
    base = Config.from_dict({
        "model": {"enc_d_model": 0, "layer_scale_init": 0.0, "max_tokens_per_line": 256},
        "train": {"batch_tokens": 32768, "max_batch_images": 128, "base_lr": 5e-5,
                  "decoder_lr_scale": 8.0, "xattn_lr_scale": 1.0},
    })
    cfg = _apply_cli_overrides(base, parse_args())
    assert cfg.model.enc_d_model == 0
    assert cfg.model.layer_scale_init == 0.0
    assert cfg.model.max_tokens_per_line == 256
    assert cfg.train.batch_tokens == 32768
    assert cfg.train.max_batch_images == 128
    assert cfg.train.base_lr == 5e-5
    assert cfg.train.decoder_lr_scale == 8.0
    assert cfg.train.xattn_lr_scale == 1.0


def test_cli_overrides_still_apply_when_given(monkeypatch):
    from deitnetra.cli.train import _apply_cli_overrides
    from deitnetra.config import Config

    monkeypatch.setattr(sys, "argv", [
        "prog", "--train-manifest", "x", "--dev-manifest", "y",
        "--max-images", "2", "--enc-d-model", "128", "--lr", "1e-3",
        "--layer-scale-init", "0.0", "--batch-tokens", "4096",
        "--decoder-lr-scale", "2.0", "--xattn-lr-scale", "0.5",
    ])
    cfg = _apply_cli_overrides(Config.from_dict({"model": {"layer_scale_init": 0.01}}),
                               parse_args())
    assert cfg.train.max_batch_images == 2
    assert cfg.model.enc_d_model == 128
    assert cfg.train.base_lr == 1e-3
    assert cfg.model.layer_scale_init == 0.0
    assert cfg.train.batch_tokens == 4096
    assert cfg.train.decoder_lr_scale == 2.0
    assert cfg.train.xattn_lr_scale == 0.5

