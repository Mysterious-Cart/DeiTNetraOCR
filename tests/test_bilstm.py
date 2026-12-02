import pytest
import torch

from deitnetra.model.context import BidirectionalContext


def test_shape_and_even_width_guard():
    m = BidirectionalContext(384)
    assert m(torch.randn(2, 7, 384)).shape == (2, 7, 384)
    with pytest.raises(ValueError):
        BidirectionalContext(383)


def test_padding_invariance():
    torch.manual_seed(0)
    m = BidirectionalContext(32).eval()
    x = torch.randn(1, 6, 32)
    mask = torch.zeros(1, 6, dtype=torch.bool)
    mask[0, 4:] = True
    y1 = m(x, mask)
    x2 = x.clone()
    x2[0, 4:] = 99.0
    y2 = m(x2, mask)
    assert torch.allclose(y1[0, :4], y2[0, :4], atol=1e-5)
    assert torch.allclose(y1[0, 4:], torch.zeros_like(y1[0, 4:]))


def test_all_padding_does_not_raise():
    m = BidirectionalContext(32)
    x = torch.randn(1, 5, 32)
    mask = torch.ones(1, 5, dtype=torch.bool)
    assert m(x, mask).shape == (1, 5, 32)


def test_single_layer_dropout_is_zero():
    assert BidirectionalContext(32, layers=1, dropout=0.1).lstm.dropout == 0.0


from deitnetra.config import DataConfig, ModelConfig, TokenizerConfig, TrainConfig
from deitnetra.model.model import DeiTNetraOCR


def _cfg(**kw):
    base = dict(vocab_size=50, d_model=32, nhead=4, num_encoder_layers=1,
                num_decoder_layers=1, dim_feedforward=64,
                max_tokens_per_line=256, max_decode_len=32,
                layer_scale_init=0.0)
    base.update(kw)
    return ModelConfig(**base)


def test_flag_off_is_unchanged():
    off = DeiTNetraOCR(_cfg())
    assert off.encoder_bilstm is None
    assert not any(k.startswith("encoder_bilstm") for k in off.state_dict())


def test_flag_on_adds_exactly_887808_params():
    base = DeiTNetraOCR(ModelConfig(layer_scale_init=0.0))
    on = DeiTNetraOCR(ModelConfig(layer_scale_init=0.0, use_bilstm=True))
    assert (sum(p.numel() for p in on.parameters())
            - sum(p.numel() for p in base.parameters())) == 887_808


def test_encode_batch_flattens_to_sequence_without_cls_dist():
    m = DeiTNetraOCR(_cfg(use_bilstm=True))
    memory, mask = m.encode_batch([torch.randn(1, 48, 128)])
    assert memory.shape == (1, 96, 32)          # 6 * 16 patches, no cls/dist
    assert mask.shape == (1, 96)
    assert not any("cls" in k or "dist" in k for k in m.state_dict())


def test_bilstm_gradients_flow():
    m = DeiTNetraOCR(_cfg(use_bilstm=True))
    images = [torch.randn(1, 16, 32)]
    labels = torch.tensor([[2, 4, 5, 3]])
    logits = m(images, labels, torch.tensor([4]))
    logits.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.encoder_bilstm.parameters())


def test_checkpoint_roundtrip_with_bilstm(tmp_path):
    from deitnetra.config import Config
    from deitnetra.train.checkpoint import load_checkpoint, save_checkpoint
    a = DeiTNetraOCR(_cfg(use_bilstm=True))
    cfg = Config(model=_cfg(use_bilstm=True), train=TrainConfig(),
                 data=DataConfig(), tokenizer=TokenizerConfig())
    path = tmp_path / "ck.pth"
    save_checkpoint(path, a, cfg, epoch=0, loss=1.0)
    b = DeiTNetraOCR(_cfg(use_bilstm=True))
    load_checkpoint(path, b)
    for k, v in a.state_dict().items():
        if k.startswith("encoder_bilstm"):
            assert torch.equal(v, b.state_dict()[k])
