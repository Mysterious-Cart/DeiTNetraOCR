"""Per-epoch collapse probe: is the encoder still telling patches apart?

A collapsed encoder still improves CER slowly, because the decoder can learn a
language prior conditioned on one global summary of the line. CER therefore
CANNOT detect this failure -- it hid for weeks. These three numbers can:

    memory_cos        pairwise cosine similarity between encoder memory positions.
                      1.0 = every patch is the same vector = the image is gone.
                      Healthy is below about 0.9.
    xattn_entropy     normalised entropy of decoder cross-attention (1 = uniform).
                      Uniform means the decoder attends to every patch equally.
    xattn_step_cos    cosine between attention at consecutive decode steps.
                      1.0 = frozen, i.e. attention does not follow the text.

Run once per epoch on a single image: cheap (one encode + a short greedy decode)
and it catches the failure that CER cannot.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["memory_pairwise_cosine", "cross_attention_stats", "collapse_report"]


@torch.no_grad()
def memory_pairwise_cosine(memory: torch.Tensor) -> float:
    """Mean off-diagonal cosine similarity between memory positions.

    Args:
        memory: (1, S, D) or (S, D).
    """
    x = memory[0] if memory.dim() == 3 else memory
    if x.shape[0] < 2:
        return 0.0
    xn = F.normalize(x.float(), dim=-1)
    sim = xn @ xn.T
    n = sim.shape[0]
    off = sim[~torch.eye(n, dtype=torch.bool, device=sim.device)]
    return float(off.mean())


def _install_hooks(modules) -> tuple[list[list], list]:
    """Record cross-attention weights for QKNormMHA and nn.MultiheadAttention alike."""
    stores: list[list] = [[] for _ in modules]
    handles = []
    for mod in modules:
        sink = stores[len(handles)]

        def make(module, out):
            def pre_hook(_m, args, kwargs):
                q_in = kwargs.get("query", args[0] if len(args) > 0 else None)
                k_in = kwargs.get("key", args[1] if len(args) > 1 else None)
                if q_in is None or k_in is None or q_in is k_in:
                    return
                w, b = module.in_proj_weight, module.in_proj_bias
                e, nh = module.embed_dim, module.num_heads
                hd = e // nh
                q = F.linear(q_in, w[:e], None if b is None else b[:e])
                kv = F.linear(k_in, w[e:], None if b is None else b[e:])
                k, _v = kv.chunk(2, dim=-1)

                def split(x):
                    t, bb, _ = x.shape
                    return x.reshape(t, bb * nh, hd).transpose(0, 1).reshape(bb, nh, t, hd)

                q, k = split(q), split(k)
                if hasattr(module, "q_norm"):
                    q, k = module.q_norm(q), module.k_norm(k)
                s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
                kp = kwargs.get("key_padding_mask", args[3] if len(args) > 3 else None)
                if kp is not None:
                    s = s.masked_fill(kp.bool()[:, None, None, :], float("-inf"))
                out.append(s.softmax(dim=-1).detach().float().cpu())
            return pre_hook

        handles.append(mod.register_forward_pre_hook(make(mod, sink), with_kwargs=True))
    return stores, handles


@torch.no_grad()
def cross_attention_stats(model, memory: torch.Tensor, mask, sos_idx: int,
                          steps: int = 8) -> dict:
    """Greedy-decode a few steps and summarise the deepest cross-attention layer."""
    layers = model.decoder.decoder.layers
    mods = [getattr(l, "multihead_attn", None) or l for l in layers]
    mods = [m for m in mods if hasattr(m, "in_proj_weight")]
    if not mods:
        return {}
    stores, handles = _install_hooks(mods)
    try:
        generated = [sos_idx]
        for _ in range(steps):
            tgt = torch.tensor([generated], dtype=torch.long, device=memory.device)
            logits = model.decoder(tgt, memory, mask)
            nxt = int(logits[0, -1].argmax().item())
            if nxt == getattr(model.config, "eos_id", 3):
                break
            generated.append(nxt)
    finally:
        for h in handles:
            h.remove()

    out: dict = {}
    for li, caps in enumerate(stores):
        rows = [c[0, :, -1, :].mean(0) for c in caps]
        if not rows:
            continue
        mat = torch.stack(rows)                      # (steps, S)
        s_len = mat.shape[-1]
        p = mat.clamp_min(1e-12)
        ent = (-(p * p.log()).sum(-1) / math.log(s_len)).mean().item()
        step_cos = (F.cosine_similarity(mat[1:], mat[:-1], dim=-1).mean().item()
                    if mat.shape[0] > 1 else 1.0)
        out[f"layer{li}"] = {"xattn_entropy": ent, "xattn_step_cos": step_cos}
    return out


@torch.no_grad()
def collapse_report(model, image: torch.Tensor, sos_idx: int) -> dict:
    """One image -> the collapse gate numbers. Never raises; returns {} on failure.

    Args:
        image: (1, H, W) native-resolution tensor on the model's device.
    """
    try:
        memory, mask = model.encode_batch([image])
        stats = {"memory_cos": memory_pairwise_cosine(memory),
                 "memory_tokens": float(memory.shape[1])}
        xa = cross_attention_stats(model, memory, mask, sos_idx)
        if xa:
            # deepest layer is the most informative; fall back to the last present
            key = sorted(xa)[-1]
            stats.update(xa[key])
        return stats
    except Exception:  # noqa: BLE001 — a diagnostic must never kill training
        return {}