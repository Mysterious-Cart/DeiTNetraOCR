"""Learning rate schedules for training."""

from __future__ import annotations

import math


def cosine_schedule(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int = 0,
) -> float:
    """Cosine learning rate schedule with linear warmup.
    
    Args:
        epoch: Current epoch (0-indexed).
        total_epochs: Total number of epochs.
        base_lr: Peak learning rate after warmup.
        min_lr: Minimum learning rate at the end.
        warmup_epochs: Number of warmup epochs.
        
    Returns:
        Learning rate for the current epoch.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        # Linear warmup
        return base_lr * (epoch + 1) / warmup_epochs
    
    # Cosine decay
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def linear_schedule(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int = 0,
) -> float:
    """Linear learning rate schedule with linear warmup.
    
    Args:
        epoch: Current epoch (0-indexed).
        total_epochs: Total number of epochs.
        base_lr: Peak learning rate after warmup.
        min_lr: Minimum learning rate at the end.
        warmup_epochs: Number of warmup epochs.
        
    Returns:
        Learning rate for the current epoch.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        # Linear warmup
        return base_lr * (epoch + 1) / warmup_epochs
    
    # Linear decay
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)))
    return base_lr - (base_lr - min_lr) * progress


def constant_schedule(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int = 0,
) -> float:
    """Constant learning rate schedule with linear warmup.
    
    Args:
        epoch: Current epoch (0-indexed).
        total_epochs: Total number of epochs.
        base_lr: Peak learning rate after warmup.
        min_lr: Minimum learning rate at the end (ignored).
        warmup_epochs: Number of warmup epochs.
        
    Returns:
        Learning rate for the current epoch.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        # Linear warmup
        return base_lr * (epoch + 1) / warmup_epochs
    
    # Constant after warmup
    return base_lr


def get_lr_schedule(schedule_name: str):
    """Get a learning rate schedule function by name.
    
    Args:
        schedule_name: Name of the schedule ("cosine", "linear", "constant").
        
    Returns:
        Schedule function.
    """
    schedules = {
        "cosine": cosine_schedule,
        "linear": linear_schedule,
        "constant": constant_schedule,
    }
    
    if schedule_name not in schedules:
        raise ValueError(f"Unknown schedule: {schedule_name}")
    
    return schedules[schedule_name]


HEAD_GROUP_NAMES = ("decoder", "cross-attn")

STAGE_GROUP_KEYS = ("encoder", "decoder", "cross_attn")
STAGE_GROUP_NAME = {"encoder": "pixel", "decoder": "decoder", "cross_attn": "cross-attn"}


def _stage_peak(value) -> float | None:
    """Normalise a stage LR entry; ``None``/0/negative mean "frozen"."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "frozen", "freeze", "none", "off"):
            return None
        value = float(text)
    lr = float(value)
    if lr != lr:  # NaN
        raise ValueError("stage learning rate is NaN")
    return lr if lr > 0.0 else None


def normalize_stages(stages, total_epochs: int) -> list[dict]:
    """Resolve a stage curriculum into ``start``/``end`` epoch bounds.

    Each input stage is a mapping with ``until_epoch`` (exclusive end, ascending)
    and optional ``encoder`` / ``decoder`` / ``cross_attn`` learning rates. A
    missing, zero or ``"frozen"`` entry freezes that group. The last stage's end
    is clamped to ``total_epochs``.

    Args:
        stages: Raw stage mappings from the config.
        total_epochs: Total epochs in the run.

    Returns:
        Stages with integer ``start``/``end``, ``name`` and peak LRs (or None).
    """
    out: list[dict] = []
    previous_end = 0
    for index, raw in enumerate(stages or []):
        if not isinstance(raw, dict):
            raise ValueError(f"stage {index} must be a mapping, got {type(raw).__name__}")
        until = int(raw.get("until_epoch", 0) or 0)
        if until <= previous_end and index < len(stages) - 1:
            raise ValueError(
                f"stage {index} until_epoch={until} must be greater than the "
                f"previous stage end {previous_end}"
            )
        start, end = previous_end, min(until if until > 0 else total_epochs, total_epochs)
        if end <= start:
            raise ValueError(f"stage {index} is empty ({start}..{end})")
        out.append({
            "name": str(raw.get("name") or f"stage{index + 1}"),
            "start": start,
            "end": end,
            "frozen": {key: _stage_peak(raw.get(key)) is None for key in STAGE_GROUP_KEYS},
            "peak": {key: _stage_peak(raw.get(key)) for key in STAGE_GROUP_KEYS},
            "warmup_frac": float(raw.get("warmup_frac", 0.05)),
            "decay_floor": float(raw.get("decay_floor", 0.1)),
        })
        previous_end = end
    return out


def stage_for_epoch(stages: list[dict], epoch: int) -> dict | None:
    """Return the stage covering ``epoch`` (or None when no curriculum is set)."""
    for stage in stages:
        if stage["start"] <= epoch < stage["end"]:
            return stage
    return None


def stage_lr(
    peak: float,
    index: int,
    length: int,
    warmup_frac: float = 0.05,
    decay_floor: float = 0.1,
) -> float:
    """Learning rate at ``index`` epochs into a stage of ``length`` epochs.

    The first ``max(1, round(length * warmup_frac))`` epochs ramp linearly from
    ``peak / warmup`` up to ``peak``; the rest decay on a cosine from ``peak``
    down to ``peak * decay_floor``.
    """
    if length <= 1:
        return float(peak)
    warmup = max(1, int(round(length * warmup_frac))) if warmup_frac > 0 else 0
    if index < warmup:
        return float(peak) * (index + 1) / warmup
    span = max(1, length - warmup)
    progress = min(1.0, (index - warmup) / span)
    floor = min(1.0, max(0.0, decay_floor))
    return float(peak) * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def staged_group_lrs(stage: dict, epoch: int, groups: list[dict]) -> list[float]:
    """Per-group learning rates for ``epoch`` under a stage curriculum."""
    length = int(stage["end"]) - int(stage["start"])
    index = int(epoch) - int(stage["start"])
    by_name = {
        STAGE_GROUP_NAME[key]: (stage["peak"][key], stage["frozen"][key])
        for key in STAGE_GROUP_KEYS
    }
    out: list[float] = []
    for group in groups:
        name = group.get("name")
        peak, frozen = by_name.get(name, (None, False))
        if frozen or peak is None:
            out.append(0.0)
            continue
        out.append(stage_lr(peak, index, length,
                            warmup_frac=stage["warmup_frac"],
                            decay_floor=stage["decay_floor"]))
    return out


def head_warmup_factor(epoch: int, warmup_epochs: int) -> float:
    """Linear ramp for the decoder / cross-attention groups on top of the schedule.

    The global ``warmup_epochs`` ramps every group together. Freezing a freshly
    seeded encoder while a random decoder and cross-attention settle needs the
    opposite: the encoder gets its full LR immediately, while the two head
    groups ramp over ``warmup_epochs`` on top of the scheduled value.

    Args:
        epoch: Current epoch (0-indexed).
        warmup_epochs: Length of the head ramp (0 or less disables it).

    Returns:
        Multiplier in (0, 1]; 1.0 once the ramp is complete.
    """
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, (epoch + 1) / float(warmup_epochs))


def group_lrs(
    scheduled_lr: float,
    groups: list[dict],
    epoch: int,
    head_warmup_epochs: int = 0,
) -> list[float]:
    """Per-group learning rates for one epoch.

    ``scheduled_lr`` is the pixel-group rate from the epoch schedule; each group's
    ``lr_scale`` keeps its ratio to that value. Groups named in
    :data:`HEAD_GROUP_NAMES` are additionally ramped by
    :func:`head_warmup_factor`.

    Args:
        scheduled_lr: Scheduled pixel Lr for this epoch.
        groups: Optimizer param groups (dicts with ``lr_scale`` and optional ``name``).
        epoch: Current epoch (0-indexed).
        head_warmup_epochs: Head ramp length.

    Returns:
        One learning rate per group, in order.
    """
    ramp = head_warmup_factor(epoch, head_warmup_epochs)
    out: list[float] = []
    for group in groups:
        lr = scheduled_lr * float(group.get("lr_scale", 1.0))
        if ramp < 1.0 and group.get("name") in HEAD_GROUP_NAMES:
            lr *= ramp
        out.append(lr)
    return out