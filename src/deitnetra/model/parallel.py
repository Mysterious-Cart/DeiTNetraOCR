"""DataParallel that understands ragged-image forward signature."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn


class ListDataParallel(nn.DataParallel):
    """``nn.DataParallel`` for a model whose first argument is a list of images."""
    
    def __getattr__(self, name: str) -> Any:
        """Forward unknown attributes to the wrapped module."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in {"module", "_modules", "_parameters", "_buffers", "training"}:
                raise
            return getattr(self.module, name)
    
    def scatter(
        self,
        inputs: tuple[Any, ...],
        kwargs: dict[str, Any] | None,
        device_ids: Sequence[int | torch.device],
    ) -> tuple[list[tuple], list[dict]]:
        """Split the ragged image list and the matching tensors across devices."""
        images = inputs[0]
        labels = inputs[1]
        lengths = inputs[2] if len(inputs) > 2 else None
        override = (kwargs or {}).get("tgt_in_override", None)
        
        n = len(device_ids)
        total = len(images)
        bounds = [round(k * total / n) for k in range(n + 1)]
        
        slices = [(bounds[k], bounds[k + 1]) for k in range(n)]
        slices = [(a, b) for a, b in slices if b > a]
        if not slices:
            slices = [(0, total)]
        
        args_out: list[tuple] = []
        kwargs_out: list[dict] = []
        for k, (a, b) in enumerate(slices):
            dev = device_ids[k]
            args: tuple = (
                [im.to(dev, non_blocking=True) for im in images[a:b]],
                labels[a:b].to(dev, non_blocking=True),
            )
            if lengths is not None:
                args = args + (lengths[a:b].to(dev, non_blocking=True),)
            kw: dict = {}
            if override is not None:
                kw["tgt_in_override"] = override[a:b].to(dev, non_blocking=True)
            args_out.append(args)
            kwargs_out.append(kw)
        return args_out, kwargs_out