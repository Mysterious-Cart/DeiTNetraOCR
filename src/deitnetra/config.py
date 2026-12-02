"""Configuration dataclasses for DeiTNetraOCR model and training."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields
from typing import Any


def _as_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"expected an integer, got bool {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"expected an integer, got {value!r}")
        return int(value)
    if isinstance(value, str):
        number = float(value)
        if not number.is_integer():
            raise ValueError(f"expected an integer, got {value!r}")
        return int(number)
    raise ValueError(f"expected an integer, got {type(value).__name__}")


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"expected a float, got bool {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(value)
    raise ValueError(f"expected a float, got {type(value).__name__}")


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"expected a boolean, got {value!r}")


def _coerce_numeric(obj: Any, int_fields=(), float_fields=(), bool_fields=()) -> None:
    """Coerce YAML/JSON values that arrive as strings (e.g. ``5e-4``).

    Only string-encoded numbers are accepted as a convenience; wrong types
    (bool for int, non-integral float for int, unknown bool strings) raise.
    """
    for name in int_fields:
        if hasattr(obj, name):
            setattr(obj, name, _as_int(getattr(obj, name)))
    for name in float_fields:
        if hasattr(obj, name):
            setattr(obj, name, _as_float(getattr(obj, name)))
    for name in bool_fields:
        if hasattr(obj, name):
            setattr(obj, name, _as_bool(getattr(obj, name)))


def _build_dataclass(cls, data: dict[str, Any]):
    """Build a dataclass, ignoring unknown keys with a warning (old configs)."""
    known = {field.name for field in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        warnings.warn(
            f"{cls.__name__}: ignoring unknown config keys {unknown}",
            stacklevel=3,
        )
    return cls(**{key: value for key, value in data.items() if key in known})


@dataclass
class ModelConfig:
    """Configuration for the DeiTNetraOCR model."""
    vocab_size: int = 2101
    d_model: int = 384
    nhead: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 2
    dim_feedforward: int = 1024
    dropout: float = 0.1
    patch_size: int = 8
    stem_layers: int = 1
    in_channels: int = 1
    max_tokens_per_line: int = 2048
    max_factor: int = 16
    max_decode_len: int = 512
    enc_d_model: int = 0  # 0 = same as d_model
    enc_layers: int = 0   # 0 = same as num_encoder_layers
    mem_proj: bool = True
    use_bilstm: bool = False
    bilstm_layers: int = 1
    pos_max_h: int = 64
    pos_max_w: int = 2048
    qk_norm: bool = False
    layer_scale_init: float = 0.0
    pad_id: int = 0
    sos_id: int = 2
    eos_id: int = 3


@dataclass
class TrainConfig:
    """Configuration for training."""
    epochs: int = 10
    batch_tokens: int = 8192
    max_batch_images: int = 64
    base_lr: float = 5e-4
    min_lr: float = 5e-5
    warmup_epochs: int = 1
    head_warmup_epochs: int = 0  # extra linear ramp for decoder + cross-attn only
    scheduler: str = "cosine"  # "cosine", "linear", "constant"
    grad_clip_norm: float = 1.0
    weight_decay: float = 0.0
    optimizer: str = "adam"  # "adam" or "adamw"
    stages: list = field(default_factory=list)  # staged curriculum (see schedule.normalize_stages)
    decoder_lr_scale: float = 0.1
    xattn_lr_scale: float = 0.1
    kd_weight: float = 0.0
    kd_temp: float = 2.0
    eos_weight: float = 1.0
    teacher_dir: str = ""
    log_every: int = 100
    seed: int = 42
    diagnostics: bool = True
    diag_samples: int = 3
    dashboard: bool = True
    dashboard_port: int = 8765
    dashboard_open: bool = True


@dataclass
class DataConfig:
    """Configuration for data loading."""
    train_manifest: str = "data/train.tsv"
    dev_manifest: str = "data/dev.tsv"


@dataclass
class TokenizerConfig:
    """Configuration for tokenizer."""
    char2idx_json: str = "data/vocab.json"


@dataclass
class Config:
    """Complete configuration for DeiTNetraOCR."""
    model: ModelConfig
    train: TrainConfig
    data: DataConfig
    tokenizer: TokenizerConfig
    
    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> Config:
        """Create config from a dictionary, coercing string-encoded numbers."""
        model = _build_dataclass(ModelConfig, config_dict.get("model", {}))
        _coerce_numeric(
            model,
            int_fields=(
                "vocab_size", "d_model", "nhead", "num_encoder_layers",
                "num_decoder_layers", "dim_feedforward", "patch_size",
                "stem_layers", "in_channels", "max_tokens_per_line",
                "max_factor", "max_decode_len", "enc_d_model", "enc_layers",
                "bilstm_layers", "pos_max_h", "pos_max_w", "pad_id", "sos_id",
                "eos_id",
            ),
            float_fields=("dropout", "layer_scale_init"),
            bool_fields=("mem_proj", "use_bilstm", "qk_norm"),
        )

        train = _build_dataclass(TrainConfig, config_dict.get("train", {}))
        _coerce_numeric(
            train,
            int_fields=(
                "epochs", "batch_tokens", "max_batch_images", "warmup_epochs",
                "head_warmup_epochs",
                "seed", "diag_samples", "dashboard_port", "log_every",
            ),
            float_fields=(
                "base_lr", "min_lr", "grad_clip_norm", "weight_decay",
                "decoder_lr_scale", "xattn_lr_scale",
                "kd_weight", "kd_temp", "eos_weight",
            ),
            bool_fields=("diagnostics", "dashboard", "dashboard_open"),
        )

        return cls(
            model=model,
            train=train,
            data=_build_dataclass(DataConfig, config_dict.get("data", {})),
            tokenizer=_build_dataclass(TokenizerConfig, config_dict.get("tokenizer", {})),
        )