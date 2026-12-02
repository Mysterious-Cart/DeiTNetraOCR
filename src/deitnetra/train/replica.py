"""Multi-GPU replica training with host-side gradient averaging.

Windows has no NCCL, and torch DDP over the gloo backend cannot move CUDA
gradients, so this module keeps one full model per GPU inside a single
process.  Each replica's forward/backward runs on its own thread (CUDA ops
release the GIL, so the two devices overlap), the gradients are averaged on
the host weighted by each replica's target count, and both replicas then take
the same optimizer step.  Because every replica starts from the same weights
and applies the same merged gradient, they remain bit-identical.

The master replica (index 0) owns evaluation, diagnostics and checkpointing;
the other replicas only mirror its weights and optimizer state.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from ..model.model import DeiTNetraOCR
from .control import TrainingStopped
from .loss import combined_loss


def move_optimizer_state(state: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Deep-copy an optimizer state dict, moving every tensor to ``device``."""
    moved: dict[str, Any] = {}
    for key, value in state.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = move_optimizer_state(value, device)
        elif isinstance(value, list):
            moved[key] = [
                move_optimizer_state(v, device) if isinstance(v, dict) else v
                for v in value
            ]
        else:
            moved[key] = value
    return moved


def build_replicas(master: DeiTNetraOCR, master_optimizer, devices: list[torch.device],
                   optimizer_factory) -> tuple[list[DeiTNetraOCR], list]:
    """Clone ``master`` and its optimizer onto the remaining devices.

    ``optimizer_factory(model)`` must return an optimizer with the same param
    groups (and LRs) as ``master_optimizer``.  The master replica is returned
    first and is not re-created.
    """
    models = [master]
    optimizers = [master_optimizer]
    base_state = master.state_dict()
    opt_state = master_optimizer.state_dict()
    for device in devices[1:]:
        replica = DeiTNetraOCR(master.config).to(device)
        replica.load_state_dict(base_state)
        opt = optimizer_factory(replica)
        opt.load_state_dict(move_optimizer_state(opt_state, device))
        models.append(replica)
        optimizers.append(opt)
    return models, optimizers


def _forward_backward(model: DeiTNetraOCR, batch: dict[str, Any], device: torch.device,
                      grad_clip_norm: float) -> tuple[torch.Tensor, int]:
    """Run one replica's forward/backward.  Must be called with grads zeroed."""
    images = [image.to(device, non_blocking=True) for image in batch["images"]]
    labels = batch["labels"].to(device)
    lengths = batch["label_lengths"].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        logits = model(images, labels, lengths)
    loss, _ce, n_targets = combined_loss(
        logits,
        labels[:, 1:],
        pad_id=model.config.pad_id,
        eos_weight=1.0,
        eos_id=getattr(model.config, "eos_id", 3),
        kd_weight=0.0,
    )
    loss.backward()
    return loss.detach(), int(n_targets)


def _merge_and_step(models: list[DeiTNetraOCR], optimizers: list, results: list,
                    grad_clip_norm: float) -> float:
    """Average replicas' gradients, clip, apply to every replica, step all.

    Gradients are flattened into one contiguous buffer per replica before the
    cross-device reduction: per-parameter adds would issue ~140 tiny kernels and
    copies per step, which costs more than the forward pass at these batch sizes.
    """
    params = [list(model.parameters()) for model in models]
    counts = [float(n) for _loss, n in results]
    denom = sum(counts) or 1.0
    union = [
        index
        for index in range(len(params[0]))
        if any(replica[index].grad is not None for replica in params)
    ]
    if not union:
        for optimizer in optimizers:
            optimizer.step()
        return 0.0

    grads = [
        [replica[index].grad if replica[index].grad is not None
         else torch.zeros_like(replica[index]) for index in union]
        for replica in params
    ]
    flat = [_flatten_dense_tensors(replica_grads) for replica_grads in grads]

    total = None
    for buffer, count in zip(flat, counts):
        term = buffer.float() * count
        total = term if total is None else total + term.to(total.device)
    merged = total / denom

    norm_value = float(torch.sqrt((merged * merged).sum()))
    scale = min(1.0, grad_clip_norm / (norm_value + 1e-6))
    merged = merged * scale

    for position, (replica_grads, buffer) in enumerate(zip(grads, flat)):
        pieces = _unflatten_dense_tensors(merged.to(buffer.device), replica_grads)
        for index, piece in zip(union, pieces):
            params[position][index].grad = piece
    for optimizer in optimizers:
        optimizer.step()
    return norm_value


def replica_drift(models: list[DeiTNetraOCR]) -> float:
    """Largest absolute weight difference between the master and any replica."""
    reference = list(models[0].parameters())
    drift = 0.0
    for model in models[1:]:
        for master, other in zip(reference, model.parameters()):
            drift = max(drift, float((master.detach() - other.detach().to(master.device))
                                     .abs().max()))
    return drift


def train_one_epoch_replicas(
    models: list[DeiTNetraOCR],
    optimizers: list,
    loaders: Iterable,
    devices: list[torch.device],
    grad_clip_norm: float = 1.0,
    log_every: int = 100,
    max_steps: int = 0,
    logger: Any = None,
    epoch: int = 0,
    control: Any = None,
) -> tuple[float, int, float, int]:
    """Train one epoch across replicas that each consume their own loader.

    Returns ``(mean_loss, total_targets, mean_grad_norm, step_count)`` and
    raises :class:`TrainingStopped` when the dashboard requests a stop.
    """
    total_loss = 0.0
    total_targets = 0
    total_grad_norm = 0.0
    step_count = 0
    pool = ThreadPoolExecutor(max_workers=len(models))
    # ``zip`` stops at the shortest shard, dropping at most one batch per
    # epoch; the shards are built to differ by at most one batch.
    try:
        for step, batches in enumerate(zip(*loaders)):
            if control is not None:
                state = control.poll()
                if state.get("stop"):
                    raise TrainingStopped(restart=state["stop"] == "restart")
                if state.get("paused"):
                    if logger is not None:
                        logger.event("control", action="paused", epoch=epoch, step=step)
                    control.wait_if_paused()
                    state = control.poll()
                    if state.get("stop"):
                        raise TrainingStopped(restart=state["stop"] == "restart")
                    if logger is not None:
                        logger.event("control", action="resumed", epoch=epoch, step=step)

            if max_steps > 0 and step >= max_steps:
                break
            if any(batch is None or not batch.get("images") for batch in batches):
                continue

            started = time.perf_counter()
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            futures = [
                pool.submit(_forward_backward, model, batch, device, grad_clip_norm)
                for model, batch, device in zip(models, batches, devices)
            ]
            results = [future.result() for future in futures]
            grad_norm = _merge_and_step(models, optimizers, results, grad_clip_norm)
            seconds = time.perf_counter() - started

            step_loss = sum(loss.item() * n for loss, n in results)
            step_targets = sum(n for _loss, n in results)
            images = sum(len(batch["images"]) for batch in batches)
            total_loss += step_loss
            total_targets += step_targets
            total_grad_norm += grad_norm
            step_count += 1

            if logger is not None:
                logger.event(
                    "step",
                    epoch=epoch,
                    step=step + 1,
                    loss=step_loss / max(1, step_targets),
                    grad_norm=grad_norm,
                    lr=[group.get("lr") for group in optimizers[0].param_groups],
                    images=images,
                    replicas=len(models),
                    tokens=int(sum(batch["label_lengths"].sum().item() for batch in batches)),
                    seconds=seconds,
                )
            if log_every and (step + 1) % log_every == 0:
                message = (
                    f"  Step {step + 1}: loss={step_loss / max(1, step_targets):.4f} "
                    f"({images} img, {len(models)} gpu)"
                )
                if logger is not None:
                    logger.log(message)
                else:
                    print(message)
    finally:
        pool.shutdown(wait=True)

    mean_loss = total_loss / max(1, total_targets)
    mean_grad_norm = total_grad_norm / max(1, step_count)
    return mean_loss, total_targets, mean_grad_norm, step_count
