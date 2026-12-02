"""Weight-mapping tests for the Netra -> DeiTNetraOCR decoder transfer.

These tests pin the decoder key mapping used by
``deitnetra.train.weights.load_decoder_weights`` to the decoder's *real*
``state_dict`` names (``decoder.tok_emb.weight``, ``decoder.pos_emb``,
``decoder.decoder.norm.*``, ``decoder.out_proj.*`` and
``decoder.decoder.layers.*.linear1/linear2``). The old mapping pointed at
non-existent names, so embeddings, positional table, output projection and both
FFNs were silently skipped; the round-trip below perturbs exactly the tensors the
mapping is expected to restore, so a regression to the stale names fails loudly.
"""

from __future__ import annotations

import torch

from deitnetra.config import (
    Config,
    DataConfig,
    ModelConfig,
    TokenizerConfig,
    TrainConfig,
)
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.train.checkpoint import load_checkpoint, save_checkpoint
from deitnetra.train.weights import load_decoder_weights


def _build_model() -> DeiTNetraOCR:
    # layer_scale_init > 0 makes the decoder layers wrap in LayerScale, which is
    # the case that renames every decoder layer tensor (and adds ``gamma``).
    return DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.01))


def _reverse_name(model_key: str) -> str | None:
    """Map a DeiTNetraOCR decoder key back to Netra's ``dec.*`` spelling.

    Returns ``None`` for keys with no Netra counterpart (the LayerScale ``gamma``
    gain), which therefore must not be part of the fake checkpoint.
    """
    # Strip the LayerScale wrapper inserted by wrap_residual_layers.
    key = model_key.replace(".layer.", ".")

    simple = {
        "decoder.tok_emb.weight": "dec.emb.weight",
        "decoder.pos_emb": "dec.pos_emb.weight",
        "decoder.decoder.norm.weight": "dec.final_norm.weight",
        "decoder.decoder.norm.bias": "dec.final_norm.bias",
        "decoder.out_proj.weight": "dec.proj.weight",
        "decoder.out_proj.bias": "dec.proj.bias",
    }
    if key in simple:
        return simple[key]

    prefix = "decoder.decoder.layers."
    if key.startswith(prefix):
        i, _, tail = key[len(prefix):].partition(".")
        if tail == "gamma":
            return None
        tail = tail.replace("linear1", "ffn.fc1").replace("linear2", "ffn.fc2")
        return f"dec.layers.{i}.{tail}"

    return None


def test_decoder_mapping_restores_every_tensor(tmp_path, capsys):
    model = _build_model()

    # 1. Snapshot every tensor in the model.
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 2. Build a fake Netra-style checkpoint by renaming in reverse.
    fake: dict[str, torch.Tensor] = {}
    mapped_keys: set[str] = set()
    for key, value in snapshot.items():
        netra_key = _reverse_name(key)
        if netra_key is not None:
            fake[netra_key] = value.clone()
            mapped_keys.add(key)
    assert mapped_keys, "reverse mapping produced no decoder keys"

    path = tmp_path / "netra_decoder.pt"
    torch.save({"model": fake}, path)

    # 3. Perturb exactly the tensors the mapping is supposed to restore, so a
    #    stale mapping leaves them different from the snapshot. ``gamma`` and any
    #    other unmapped tensor are left untouched on purpose.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in mapped_keys:
                param.normal_()

    # 4. Load; the printable log counts the remapped tensors.
    n = load_decoder_weights(model, path, log=print)
    printed = capsys.readouterr().out
    assert n > 0, "load_decoder_weights mapped zero tensors"
    assert n == len(fake), f"mapped {n} tensors, expected {len(fake)}"
    assert "decoder seeded" in printed

    # 5. Every decoder parameter must match the pre-load snapshot.
    after = model.state_dict()
    decoder_keys = [k for k in snapshot if k.startswith("decoder.")]
    assert decoder_keys
    for key in decoder_keys:
        assert torch.equal(after[key], snapshot[key]), f"decoder param not restored: {key}"

    # Sanity: the previously-skipped families really were remapped.
    # (``decoder.decoder.norm.*`` is intentionally absent: this torch's
    # ``nn.TransformerDecoder`` is constructed with ``norm=None`` and exposes no
    # final norm, so the correctness-gated ``dec.final_norm.*`` entries simply
    # never fire here.)
    for key in (
        "decoder.tok_emb.weight",
        "decoder.pos_emb",
        "decoder.out_proj.weight",
        "decoder.out_proj.bias",
        "decoder.decoder.layers.0.layer.linear1.weight",
        "decoder.decoder.layers.0.layer.linear1.bias",
        "decoder.decoder.layers.1.layer.linear2.weight",
        "decoder.decoder.layers.1.layer.linear2.bias",
    ):
        assert key in mapped_keys, f"missing from mapping: {key}"


def test_checkpoint_roundtrip_weights_only(tmp_path):
    config = Config(
        model=ModelConfig(vocab_size=50, layer_scale_init=0.01),
        train=TrainConfig(),
        data=DataConfig(),
        tokenizer=TokenizerConfig(),
    )
    model = _build_model()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, config, epoch=3, loss=1.25)

    fresh = _build_model()
    # load_checkpoint now prefers weights_only=True; this must not raise.
    meta = load_checkpoint(path, fresh)
    assert "epoch" in meta and "loss" in meta
    assert meta["epoch"] == 3
    assert meta["loss"] == 1.25


def test_checkpoint_has_any_import():
    import inspect

    import deitnetra.train.checkpoint as checkpoint

    # ``Any`` must be importable so the ``dict[str, Any]`` return annotation is
    # valid rather than relying on ``from __future__ import annotations``.
    assert hasattr(checkpoint, "Any")
    assert "Any" in inspect.getsource(checkpoint)
