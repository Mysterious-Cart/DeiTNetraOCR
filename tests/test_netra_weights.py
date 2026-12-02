import torch

from deitnetra.config import ModelConfig
from deitnetra.model.model import DeiTNetraOCR
import pytest

from deitnetra.train.weights import (
    load_bilstm_weights,
    load_decoder_weights,
    load_encoder_weights,
)


def _netra_decoder_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith("decoder.tok_emb."):
            out["dec.tok_emb." + k.split("decoder.tok_emb.", 1)[1]] = v
        elif k == "decoder.pos_emb":
            out["dec.pos_emb"] = v
        elif k.startswith("decoder.out_proj."):
            out["dec.out_proj." + k.split("decoder.out_proj.", 1)[1]] = v
        elif k.startswith("decoder.decoder."):
            out["dec.decoder." + k.split("decoder.decoder.", 1)[1]] = v
    return out


def test_decoder_hf_mapping_loads_all_40(tmp_path):
    src = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    fake = _netra_decoder_keys(src.state_dict())
    assert len(fake) == 40
    path = tmp_path / "netra.pth"
    torch.save({"model_state_dict": fake}, path)

    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    n = load_decoder_weights(dst, path, print)
    assert n == 40
    for k, v in src.state_dict().items():
        if k.startswith("decoder"):
            assert torch.equal(v, dst.state_dict()[k])


def test_bilstm_loads_all_8(tmp_path):
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                 layer_scale_init=0.0))
    fake = {"context_bilstm." + k.split("encoder_bilstm.lstm.", 1)[1]: v.clone()
            for k, v in m.state_dict().items()
            if k.startswith("encoder_bilstm.lstm.")}
    assert len(fake) == 8
    path = tmp_path / "netra.pth"
    torch.save({"model_state_dict": fake}, path)

    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                   layer_scale_init=0.0))
    n = load_bilstm_weights(dst, path, print)
    assert n == 8
    for k, v in dst.state_dict().items():
        if k.startswith("encoder_bilstm.lstm."):
            suffix = k.split("encoder_bilstm.lstm.", 1)[1]
            assert torch.equal(v, fake["context_bilstm." + suffix])


def test_bilstm_loader_fails_loudly(tmp_path):
    path = tmp_path / "bad.pth"
    torch.save({"model_state_dict": {"nope": torch.zeros(1)}}, path)
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                 layer_scale_init=0.0))
    with pytest.raises(SystemExit):
        load_bilstm_weights(m, path, print)


def test_distilled_deit_loads_50_and_ignores_tokens(tmp_path):
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    sd = m.state_dict()
    fake = {}
    for i in range(6):
        p = f"encoder.layers.layers.{i}."
        b = f"blocks.{i}."
        fake[b + "attn.qkv.weight"] = sd[p + "self_attn.in_proj_weight"].clone()
        fake[b + "attn.qkv.bias"] = sd[p + "self_attn.in_proj_bias"].clone()
        fake[b + "attn.proj.weight"] = sd[p + "self_attn.out_proj.weight"].clone()
        fake[b + "attn.proj.bias"] = sd[p + "self_attn.out_proj.bias"].clone()
        fake[b + "norm1.weight"] = sd[p + "norm1.weight"].clone()
        fake[b + "norm1.bias"] = sd[p + "norm1.bias"].clone()
        fake[b + "norm2.weight"] = sd[p + "norm2.weight"].clone()
        fake[b + "norm2.bias"] = sd[p + "norm2.bias"].clone()
    fake["norm.weight"] = sd["encoder.final_norm.weight"].clone()
    fake["norm.bias"] = sd["encoder.final_norm.bias"].clone()
    fake["cls_token"] = torch.zeros(1, 1, 384)
    fake["dist_token"] = torch.zeros(1, 1, 384)
    fake["pos_embed"] = torch.zeros(1, 197, 384)
    fake["head.weight"] = torch.zeros(1000, 384)
    fake["head.bias"] = torch.zeros(1000)
    fake["head_dist.weight"] = torch.zeros(1000, 384)
    fake["head_dist.bias"] = torch.zeros(1000)

    path = tmp_path / "deit.pth"
    torch.save(fake, path)
    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    msgs = []
    n = load_encoder_weights(dst, path, msgs.append)
    assert n == 50
    assert any("distilled deit checkpoint" in msg.lower() for msg in msgs)
    assert not any("cls" in k or "dist" in k for k in dst.state_dict())


def test_decoder_partial_checkpoint_raises(tmp_path):
    src = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    fake = _netra_decoder_keys(src.state_dict())
    fake.pop("dec.out_proj.bias")
    path = tmp_path / "partial.pth"
    torch.save({"model_state_dict": fake}, path)
    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    with pytest.raises(SystemExit):
        load_decoder_weights(dst, path, print)


def test_bilstm_partial_checkpoint_raises(tmp_path):
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                 layer_scale_init=0.0))
    fake = {"context_bilstm." + k.split("encoder_bilstm.lstm.", 1)[1]: v.clone()
            for k, v in m.state_dict().items()
            if k.startswith("encoder_bilstm.lstm.")}
    fake.pop("context_bilstm.weight_ih_l0")
    path = tmp_path / "partial_bil.pth"
    torch.save({"model_state_dict": fake}, path)
    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                   layer_scale_init=0.0))
    with pytest.raises(SystemExit):
        load_bilstm_weights(dst, path, print)


def test_bilstm_loader_requires_enabled_module(tmp_path):
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                 layer_scale_init=0.0))
    fake = {"context_bilstm." + k.split("encoder_bilstm.lstm.", 1)[1]: v.clone()
            for k, v in m.state_dict().items()
            if k.startswith("encoder_bilstm.lstm.")}
    path = tmp_path / "netra_bil.pth"
    torch.save({"model_state_dict": fake}, path)
    off = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    with pytest.raises(SystemExit) as exc:
        load_bilstm_weights(off, path, print)
    assert "no BiLSTM" in str(exc.value)
