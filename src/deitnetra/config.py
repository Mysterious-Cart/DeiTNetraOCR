"""Configuration dataclasses for DeiTNetraOCR model and training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _coerce_numeric(obj: Any, int_fields=(), float_fields=(), bool_fields=()) -> None:
    """Coerce YAML/JSON values that arrive as strings (e.g. ``5e-4``)."""
    for name in int_fields:
        if hasattr(obj, name):
            setattr(obj, name, int(getattr(obj, name)))
    for name in float_fields:
        if hasattr(obj, name):
            setattr(obj, name, float(getattr(obj, name)))
    for name in bool_fields:
        if hasattr(obj, name):
            setattr(obj, name, _as_bool(getattr(obj, name)))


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
    unk_id: int = 1


@dataclass
class TrainConfig:
    """Configuration for training."""
    epochs: int = 10
    batch_tokens: int = 8192
    max_batch_images: int = 64
    base_lr: float = 5e-4
    min_lr: float = 5e-5
    warmup_epochs: int = 1
    scheduler: str = "cosine"  # "cosine", "linear", "constant"
    grad_clip_norm: float = 1.0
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
        model = ModelConfig(**config_dict.get("model", {}))
        _coerce_numeric(
            model,
            int_fields=(
                "vocab_size", "d_model", "nhead", "num_encoder_layers",
                "num_decoder_layers", "dim_feedforward", "patch_size",
                "stem_layers", "in_channels", "max_tokens_per_line",
                "max_factor", "max_decode_len", "enc_d_model", "enc_layers",
                "bilstm_layers", "pos_max_h", "pos_max_w", "pad_id", "sos_id",
                "eos_id", "unk_id",
            ),
            float_fields=("layer_scale_init",),
            bool_fields=("mem_proj", "use_bilstm", "qk_norm"),
        )

        train = TrainConfig(**config_dict.get("train", {}))
        _coerce_numeric(
            train,
            int_fields=(
                "epochs", "batch_tokens", "max_batch_images", "warmup_epochs",
                "seed", "diag_samples", "dashboard_port",
            ),
            float_fields=("base_lr", "min_lr", "grad_clip_norm"),
            bool_fields=("diagnostics", "dashboard", "dashboard_open"),
        )

        return cls(
            model=model,
            train=train,
            data=DataConfig(**config_dict.get("data", {})),
            tokenizer=TokenizerConfig(**config_dict.get("tokenizer", {})),
        )