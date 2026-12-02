"""Tests for the greedy-CER reference fix and token-budget batching."""

from __future__ import annotations

import torch

from deitnetra.data.batching import AttentionCappedBatches
from deitnetra.data.collate import TokenBudgetBatchSampler, collate_fn
from deitnetra.train.evaluate import evaluate_greedy


class _CollateTokenizer:
    """Minimal tokenizer for collate tests."""

    pad_idx = 0
    eos_idx = 1

    def encode(self, text: str) -> list[int]:
        # Style: [2, ord(char)..., 3]
        return [2] + [ord(c) for c in text] + [3]


def test_collate_returns_texts():
    batch = [
        (torch.randn(1, 4, 8), "ab", "p"),
        (torch.randn(1, 4, 8), "cd", "q"),
    ]
    out = collate_fn(batch, _CollateTokenizer(), max_len=16)

    # Raw texts are now exposed under "texts"
    assert out["texts"] == ["ab", "cd"]
    # Images/paths preserved
    assert out["images"] == [batch[0][0], batch[1][0]]
    assert out["paths"] == ["p", "q"]
    # Labels padded to shared max length 4
    assert out["labels"].shape == (2, 4)
    assert out["labels"][0].tolist() == [2, 97, 98, 3]
    assert out["labels"][1].tolist() == [2, 99, 100, 3]
    assert out["label_lengths"].tolist() == [4, 4]
    assert out["n_text_trunc"] == 0


class _GreedyTokenizer:
    def decode(self, ids) -> str:
        return "ab"


class _FakeGreedyModel:
    def eval(self):
        return self

    def greedy_decode(self, image, **kwargs):
        return [2, 97, 98, 3]  # Decodes to "ab", matching the reference


def test_evaluate_greedy_uses_texts():
    # Old code read batch["raw"] (never present) and scored refs as "".
    loader = [{"images": [torch.randn(1, 4, 8)], "texts": ["ab"]}]
    result = evaluate_greedy(
        _FakeGreedyModel(), loader, _GreedyTokenizer(), torch.device("cpu"), max_samples=1
    )
    assert result == 0.0


def test_batch_sampler_len_matches_iter():
    sizes = [(48, 200)] * 5
    sampler = TokenBudgetBatchSampler(sizes, batch_tokens=256, max_images=2)
    batches = list(iter(sampler))
    assert all(batch for batch in batches)
    assert len(sampler) == len(batches)


def test_batch_sampler_uses_max_factor():
    # (96, 4000) @ patch 8: 12 x 500 token grid. With max_tokens=700 the
    # budget needs factor 16 to fit, which max_factor=8 cannot reach.
    sizes = [(96, 4000)]
    s8 = TokenBudgetBatchSampler(sizes, batch_tokens=4096, max_tokens=700, max_factor=8)
    s16 = TokenBudgetBatchSampler(sizes, batch_tokens=4096, max_tokens=700, max_factor=16)
    assert all(t >= 1 for t in s8.token_counts)
    assert all(t >= 1 for t in s16.token_counts)
    assert s16.token_counts != s8.token_counts


def test_attention_capped_len_matches_iter():
    # (48, 200) @ patch 8: 6 x 25 grid -> 150 tokens each, factor 1.
    # batch_tokens/max_images wide enough that the inner sampler yields a
    # single 3-item batch; the tiny attention cap then forces max_b = 1,
    # splitting it into 3 sub-batches, so len must count the splits.
    sizes = [(48, 200)] * 3
    inner = TokenBudgetBatchSampler(sizes, batch_tokens=1000, max_images=3)
    t_max = max(inner.token_counts)  # 150 for this config
    cap_elements = 100_000  # 8 * 150 * 150 = 180,000 > cap -> max_b = 1
    wrapped = AttentionCappedBatches(inner, inner.token_counts, cap_elements, heads=8)
    batches = list(iter(wrapped))
    assert all(batch for batch in batches)
    assert len(wrapped) == len(batches) == 3
    assert t_max * t_max * 8 > cap_elements  # sanity: split actually happens
