import torch

from deitnetra.config import ModelConfig
from deitnetra.model.model import DeiTNetraOCR
import pytest

from deitnetra.train.weights import (
    load_bilstm_weights,
    load_decoder_weights,
    load_encoder_weights,
    seed_encoder_from_native,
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


def test_adapt_patch_embed_folds_16_to_8_and_rgb_to_gray():
    from deitnetra.train.weights import _adapt_patch_embed

    w = torch.arange(4 * 3 * 16 * 16, dtype=torch.float32).reshape(4, 3, 16, 16)
    out = _adapt_patch_embed(w, in_channels=1, patch_size=8)
    assert out.shape == (4, 1, 8, 8)
    gray = w.mean(dim=1, keepdim=True)
    expected = gray.reshape(4, 1, 8, 2, 8, 2).mean(dim=(3, 5))
    assert torch.allclose(out, expected)

    # 1-channel source with the right patch size passes through untouched.
    w1 = torch.randn(4, 1, 8, 8)
    assert torch.allclose(_adapt_patch_embed(w1, 1, 8), w1)
    # Cannot upsample a smaller kernel.
    assert _adapt_patch_embed(torch.randn(4, 1, 8, 8), 1, 16) is None


def test_deit_encoder_loads_stem_and_cropped_ffn(tmp_path):
    cfg = ModelConfig(vocab_size=50, d_model=64, nhead=4,
                      num_encoder_layers=2, dim_feedforward=128,
                      patch_size=8, layer_scale_init=0.01)
    dst = DeiTNetraOCR(cfg)
    d = cfg.d_model
    fake = {}
    for i in range(2):
        b = f"blocks.{i}."
        fake[b + "attn.qkv.weight"] = torch.randn(3 * d, d)
        fake[b + "attn.qkv.bias"] = torch.randn(3 * d)
        fake[b + "attn.proj.weight"] = torch.randn(d, d)
        fake[b + "attn.proj.bias"] = torch.randn(d)
        fake[b + "norm1.weight"] = torch.randn(d)
        fake[b + "norm1.bias"] = torch.randn(d)
        fake[b + "norm2.weight"] = torch.randn(d)
        fake[b + "norm2.bias"] = torch.randn(d)
        fake[b + "mlp.fc1.weight"] = torch.randn(256, d)   # wider than ours
        fake[b + "mlp.fc1.bias"] = torch.randn(256)
        fake[b + "mlp.fc2.weight"] = torch.randn(d, 256)
        fake[b + "mlp.fc2.bias"] = torch.randn(d)
    fake["patch_embed.proj.weight"] = torch.randn(d, 3, 16, 16)
    fake["patch_embed.proj.bias"] = torch.randn(d)
    fake["norm.weight"] = torch.randn(d)
    fake["norm.bias"] = torch.randn(d)
    path = tmp_path / "deit_small.pth"
    torch.save(fake, path)

    msgs = []
    n = load_encoder_weights(dst, path, msgs.append)
    # 2 blocks x 12 tensors + final norm + stem weight/bias = 28
    assert n == 28
    assert any("stem=adapted" in m for m in msgs)
    assert any("FFN cropped" in m for m in msgs)
    sd = dst.state_dict()
    expected_stem = fake["patch_embed.proj.weight"].mean(dim=1, keepdim=True)
    expected_stem = expected_stem.reshape(d, 1, 8, 2, 8, 2).mean(dim=(3, 5))
    assert torch.allclose(sd["patchify.proj.weight"], expected_stem, atol=1e-5)
    assert torch.allclose(sd["patchify.proj.bias"], fake["patch_embed.proj.bias"])
    l1 = sd["encoder.layers.layers.0.layer.linear1.weight"]
    assert l1.shape == (128, d)
    assert torch.allclose(l1, fake["blocks.0.mlp.fc1.weight"][:128])

    # The adapted encoder still runs end to end.
    img = torch.randn(1, 1, 32, 64)
    tokens, mask = dst.encode_batch([img[0]])
    assert tokens.shape[-1] == d


def _fake_deit_ckpt(tmp_path, d, n_blocks, ffn=256):
    fake = {}
    for i in range(n_blocks):
        b = f"blocks.{i}."
        fake[b + "attn.qkv.weight"] = torch.randn(3 * d, d)
        fake[b + "attn.qkv.bias"] = torch.randn(3 * d)
        fake[b + "attn.proj.weight"] = torch.randn(d, d)
        fake[b + "attn.proj.bias"] = torch.randn(d)
        fake[b + "norm1.weight"] = torch.randn(d)
        fake[b + "norm1.bias"] = torch.randn(d)
        fake[b + "norm2.weight"] = torch.randn(d)
        fake[b + "norm2.bias"] = torch.randn(d)
        fake[b + "mlp.fc1.weight"] = torch.randn(ffn, d)
        fake[b + "mlp.fc1.bias"] = torch.randn(ffn)
        fake[b + "mlp.fc2.weight"] = torch.randn(d, ffn)
        fake[b + "mlp.fc2.bias"] = torch.randn(d)
    fake["patch_embed.proj.weight"] = torch.randn(d, 3, 16, 16)
    fake["patch_embed.proj.bias"] = torch.randn(d)
    fake["norm.weight"] = torch.randn(d)
    fake["norm.bias"] = torch.randn(d)
    path = tmp_path / "deit_small.pth"
    torch.save(fake, path)
    return path


def test_encoder_seed_can_raise_layerscale_to_transfer_strength(tmp_path):
    from deitnetra.model.layerscale import LayerScale

    cfg = ModelConfig(vocab_size=50, d_model=32, nhead=4,
                      num_encoder_layers=2, dim_feedforward=64,
                      patch_size=8, layer_scale_init=0.01)
    path = _fake_deit_ckpt(tmp_path, cfg.d_model, n_blocks=2)

    # Default: the configured anti-collapse init survives the seed.
    keep = DeiTNetraOCR(cfg)
    msgs = []
    load_encoder_weights(keep, path, msgs.append)
    gammas = [m for m in keep.encoder.modules() if isinstance(m, LayerScale)]
    assert gammas and all(torch.allclose(g.gamma, torch.full_like(g.gamma, 0.01))
                          for g in gammas)
    assert not any("LayerScale gamma" in m for m in msgs)

    # layer_scale=1.0: every encoder block runs the pretrained weights at full strength.
    full = DeiTNetraOCR(cfg)
    msgs = []
    load_encoder_weights(full, path, msgs.append, layer_scale=1.0)
    gammas = [m for m in full.encoder.modules() if isinstance(m, LayerScale)]
    assert gammas and all(torch.allclose(g.gamma, torch.ones_like(g.gamma)) for g in gammas)
    assert any("LayerScale gamma set to 1" in m for m in msgs)
    # The decoder's LayerScale must not be touched by an encoder-only seed.
    dec_gammas = [m for m in full.decoder.modules() if isinstance(m, LayerScale)]
    assert all(torch.allclose(g.gamma, torch.full_like(g.gamma, 0.01)) for g in dec_gammas)


def test_native_netra_checkpoint_seeds_encoder_and_leaves_decoder(tmp_path):
    """A NetraOCR run is a drop-in encoder teacher: stem, pos emb and blocks copy 1:1."""
    cfg = ModelConfig(vocab_size=50, d_model=32, nhead=4,
                      num_encoder_layers=2, dim_feedforward=64,
                      patch_size=8, layer_scale_init=0.01)
    teacher = DeiTNetraOCR(cfg)
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    path = tmp_path / "netra_run.pth"
    torch.save({"model_state_dict": teacher.state_dict()}, path)

    student = DeiTNetraOCR(cfg)
    decoder_before = {k: v.clone() for k, v in student.decoder.state_dict().items()}
    msgs = []
    n = load_encoder_weights(student, path, msgs.append)

    src = teacher.state_dict()
    dst = student.state_dict()
    expected = [k for k in src if k.startswith(("encoder.", "patchify.", "pos."))]
    assert n == len(expected)
    for key in expected:
        assert torch.equal(dst[key], src[key]), key
    # Encoder-only: the decoder stays exactly as it was.
    for key, value in student.decoder.state_dict().items():
        assert torch.equal(value, decoder_before[key]), key
    assert any("NetraOCR run" in m for m in msgs)
    assert any("patch stem + pos emb included" in m for m in msgs)


def test_native_seed_can_still_override_layer_scale(tmp_path):
    from deitnetra.model.layerscale import LayerScale

    cfg = ModelConfig(vocab_size=50, d_model=32, nhead=4,
                      num_encoder_layers=2, dim_feedforward=64,
                      patch_size=8, layer_scale_init=0.01)
    teacher = DeiTNetraOCR(cfg)
    with torch.no_grad():
        for m in teacher.encoder.modules():
            if isinstance(m, LayerScale):
                m.gamma.fill_(0.37)
    path = tmp_path / "netra_run.pth"
    torch.save({"model_state_dict": teacher.state_dict()}, path)

    student = DeiTNetraOCR(cfg)
    load_encoder_weights(student, path, lambda s: None)
    # Without an override the teacher's learned gammas survive.
    gammas = [m for m in student.encoder.modules() if isinstance(m, LayerScale)]
    assert all(torch.allclose(g.gamma, torch.full_like(g.gamma, 0.37)) for g in gammas)

    overridden = DeiTNetraOCR(cfg)
    load_encoder_weights(overridden, path, lambda s: None, layer_scale=0.1)
    gammas = [m for m in overridden.encoder.modules() if isinstance(m, LayerScale)]
    assert all(torch.allclose(g.gamma, torch.full_like(g.gamma, 0.1)) for g in gammas)


def test_native_seed_rejects_an_incompatible_checkpoint(tmp_path):
    path = tmp_path / "wrong.pth"
    torch.save({"model_state_dict": {"encoder.nope": torch.zeros(1)}}, path)
    student = DeiTNetraOCR(ModelConfig(vocab_size=50, d_model=32, nhead=4,
                                       num_encoder_layers=1, dim_feedforward=64))
    with pytest.raises(SystemExit) as exc:
        seed_encoder_from_native(student, path, print)
    assert "no encoder/patchify/pos tensors match" in str(exc.value)

def test_native_checkpoint_seeds_decoder_one_to_one(tmp_path):
    """A this-project checkpoint seeds the decoder 1:1 and leaves the encoder alone."""
    cfg = ModelConfig(vocab_size=50, d_model=32, nhead=4,
                      num_encoder_layers=1, num_decoder_layers=1,
                      dim_feedforward=64, patch_size=8, layer_scale_init=0.01)
    teacher = DeiTNetraOCR(cfg)
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    path = tmp_path / "netra_run.pth"
    torch.save({"model_state_dict": teacher.state_dict()}, path)

    student = DeiTNetraOCR(cfg)
    encoder_before = {k: v.clone() for k, v in student.encoder.state_dict().items()}
    msgs = []
    n = load_decoder_weights(student, path, msgs.append)

    src = teacher.state_dict()
    dec_keys = [k for k in src if k.startswith("decoder.")]
    assert n == len(dec_keys)
    for key in dec_keys:
        assert torch.equal(student.state_dict()[key], src[key]), key
    for key, value in student.encoder.state_dict().items():
        assert torch.equal(value, encoder_before[key]), key
    assert any("decoder seeded from NetraOCR run" in m for m in msgs)


def test_native_decoder_seed_rejects_a_partial_checkpoint(tmp_path):
    cfg = ModelConfig(vocab_size=50, d_model=32, nhead=4,
                      num_encoder_layers=1, num_decoder_layers=1,
                      dim_feedforward=64)
    full = DeiTNetraOCR(cfg).state_dict()
    partial = {k: v for k, v in full.items() if k.startswith("decoder.")}
    partial.pop("decoder.out_proj.weight")
    path = tmp_path / "partial.pth"
    torch.save({"model_state_dict": partial}, path)
    student = DeiTNetraOCR(cfg)
    with pytest.raises(SystemExit) as exc:
        load_decoder_weights(student, path, print)
    assert "incomplete decoder seed" in str(exc.value)
