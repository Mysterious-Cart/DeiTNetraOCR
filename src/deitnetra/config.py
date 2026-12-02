"""Configuration dataclasses for DeiTNetraOCR model and training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Configuration for the DeiTNetraOCR model."""
    vocab_size: int = 2101
    d_model: int = 384
    nhead: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 2
    dim_feedforward: int = 1024
    decoder_dim_feedforward: int = 1536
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
    pos_mode: str = "table"  # "table" or "xy"
    pos_freqs: int = 16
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
    early_stop_patience: int = 0  # 0 = disabled


@dataclass
class DataConfig:
    """Configuration for data loading."""
    num_workers: int = 4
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
        """Create config from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            train=TrainConfig(**config_dict.get("train", {})),
            data=DataConfig(**config_dict.get("data", {})),
            tokenizer=TokenizerConfig(**config_dict.get("tokenizer", {})),
        )