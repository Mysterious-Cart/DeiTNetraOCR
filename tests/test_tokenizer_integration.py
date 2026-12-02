import torch

from deitnetra.config import ModelConfig
from deitnetra.data.collate import collate_fn
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.text.tokenizer import ClusterTokenizer

VOCAB = "data/netra/char2idx_cluster.json"


def test_collate_uses_cluster_ids():
    tok = ClusterTokenizer(VOCAB)
    batch = [(torch.randn(1, 16, 64), "សាលាក្តី", "p")]
    out = collate_fn(batch, tok, max_len=32)
    ids = out["labels"][0, : out["label_lengths"][0]].tolist()
    assert ids[0] == tok.sos_idx and ids[-1] == tok.eos_idx
    assert all(0 <= i < 2101 for i in ids)


def test_model_forward_with_cluster_labels():
    tok = ClusterTokenizer(VOCAB)
    out = collate_fn([(torch.randn(1, 16, 64), "សាលាក្តី", "p")], tok, max_len=32)
    m = DeiTNetraOCR(ModelConfig(
        vocab_size=2101, d_model=32, nhead=4,
        num_encoder_layers=1, num_decoder_layers=1,
        dim_feedforward=64, layer_scale_init=0.0,
    ))
    logits = m(out["images"], out["labels"], out["label_lengths"])
    assert logits.shape[-1] == 2101
