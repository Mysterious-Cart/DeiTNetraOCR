import random

import numpy as np
import pytest
import torch

from deitnetra.config import Config, DataConfig, ModelConfig, TokenizerConfig, TrainConfig
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.train.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    resolve_resume_path,
    restore_rng_state,
    save_checkpoint,
    validate_resume_config,
)


def _model_config(**kw):
    base = dict(vocab_size=50, d_model=32, nhead=4, num_encoder_layers=1,
                num_decoder_layers=1, dim_feedforward=64, layer_scale_init=0.0)
    base.update(kw)
    return ModelConfig(**base)


def _config(model_config):
    return Config(model=model_config, train=TrainConfig(),
                  data=DataConfig(), tokenizer=TokenizerConfig())


def _model(**kw):
    return DeiTNetraOCR(_model_config(**kw))


def test_save_includes_resume_metadata(tmp_path):
    model = _model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    path = tmp_path / "epoch_0001.pth"
    save_checkpoint(path, model, _config(_model_config()), 0, 1.2, opt,
                    is_best=True, best_cer=1.1, global_step=10)

    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["epoch"] == 0
    assert ck["best_cer"] == 1.1
    assert ck["global_step"] == 10
    assert "rng_state" in ck
    assert "optimizer_state_dict" in ck
    assert not list(tmp_path.glob("*.tmp"))  # atomic writes leave no debris


def test_resume_restores_model_optimizer_and_metadata(tmp_path):
    src = _model()
    opt = torch.optim.Adam(src.parameters(), lr=1e-3)
    path = tmp_path / "last.pth"
    save_checkpoint(path, src, _config(_model_config()), 3, 0.9, opt,
                    best_cer=0.8, global_step=42)

    dst = _model()
    opt2 = torch.optim.Adam(dst.parameters(), lr=1e-3)
    meta = load_checkpoint(path, dst, opt2)
    assert meta["epoch"] == 3
    assert meta["best_cer"] == 0.8
    assert meta["global_step"] == 42
    for key, value in src.state_dict().items():
        assert torch.equal(value, dst.state_dict()[key])


def test_resolve_resume_path(tmp_path):
    (tmp_path / "last.pth").write_bytes(b"x")
    assert resolve_resume_path(tmp_path, None) is None
    assert resolve_resume_path(tmp_path, "auto") == tmp_path / "last.pth"
    assert resolve_resume_path(tmp_path, "custom.pth") == tmp_path / "custom.pth"


def test_resolve_auto_without_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_resume_path(tmp_path, "auto")


def test_validate_resume_config_mismatch_raises():
    saved = {"model": _model_config().__dict__}
    with pytest.raises(ValueError):
        validate_resume_config(_model(vocab_size=60), saved)


@pytest.mark.parametrize("field,value", [
    ("stem_layers", 3),
    ("max_decode_len", 128),
    ("pos_max_h", 32),
    ("pos_max_w", 512),
])
def test_validate_resume_config_shape_fields(field, value):
    saved = {"model": _model_config(**{field: value}).__dict__}
    with pytest.raises(ValueError):
        validate_resume_config(_model(**{field: value + 1}), saved)


def test_strict_resume_missing_tensor_raises(tmp_path):
    model = _model()
    path = tmp_path / "last.pth"
    save_checkpoint(path, model, _config(_model_config()), 0, 1.0)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    del checkpoint["model_state_dict"]["decoder.out_proj.weight"]
    torch.save(checkpoint, path)

    with pytest.raises(ValueError):
        load_checkpoint(path, _model(), strict=True)


def test_validate_resume_config_match_passes():
    saved = {"model": _model_config().__dict__}
    validate_resume_config(_model(), saved)


def test_rng_roundtrip():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    state = capture_rng_state()
    a = torch.rand(1)
    b = random.random()
    c = np.random.rand()
    restore_rng_state(state)
    assert torch.equal(a, torch.rand(1))
    assert b == random.random()
    assert c == np.random.rand()


def test_restore_rng_state_coerces_dtype_and_device():
    """A CPU checkpoint loaded onto CUDA yields CUDA tensors; restore must cope.

    ``load_checkpoint`` uses ``map_location=device``, so the saved CPU RNG
    state arrives on the GPU as a uint8 CUDA tensor, which
    ``torch.set_rng_state`` rejects ("must be a torch.ByteTensor").
    """
    torch.manual_seed(7)
    state = capture_rng_state()
    expected = torch.rand(2)
    state["torch"] = state["torch"].to(torch.int64)
    if torch.cuda.is_available():
        state["torch"] = state["torch"].to("cuda")
    restore_rng_state(state)
    assert torch.equal(expected, torch.rand(2))


def test_load_checkpoint_on_device_then_restore(tmp_path):
    """End-to-end: save on CPU, load with a non-CPU device, restore RNG."""
    model = _model()
    path = tmp_path / "last.pth"
    torch.manual_seed(11)
    state = capture_rng_state()
    expected = torch.rand(1)
    save_checkpoint(path, model, _config(_model_config()), 0, 1.0, rng_state=state)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = load_checkpoint(path, _model(), device=device, strict=True)
    restore_rng_state(meta["rng_state"])
    assert torch.equal(expected, torch.rand(1))

def test_load_state_dict_overwrites_lr_and_restore_fixes_it():
    from deitnetra.train.checkpoint import restore_optimizer_lrs

    model = _model()
    params = list(model.parameters())
    saved = torch.optim.Adam([{"params": params, "lr": 1e-3, "lr_scale": 0.1}])
    restored = torch.optim.Adam([{"params": params, "lr": 5e-4, "lr_scale": 0.3}])
    restored.load_state_dict(saved.state_dict())

    # The bug: the checkpoint's LR wins silently on resume.
    assert restored.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert restored.param_groups[0]["lr_scale"] == pytest.approx(0.1)

    restore_optimizer_lrs(restored, [(5e-4, 0.3)])
    assert restored.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert restored.param_groups[0]["lr_scale"] == pytest.approx(0.3)
