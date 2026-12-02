"""Per-group LR schedule: head warmup for decoder / cross-attention only."""

from __future__ import annotations

import pytest

from deitnetra.train.schedule import (
    head_warmup_factor,
    group_lrs,
    cosine_schedule,
)


def _groups():
    return [
        {"lr": 5e-4, "lr_scale": 1.0, "name": "pixel"},
        {"lr": 6e-5, "lr_scale": 0.12, "name": "decoder"},
        {"lr": 6e-5, "lr_scale": 0.12, "name": "cross-attn"},
    ]


def test_factor_is_one_without_warmup():
    assert head_warmup_factor(0, 0) == 1.0
    assert head_warmup_factor(50, 0) == 1.0
    assert head_warmup_factor(50, -3) == 1.0


def test_factor_ramps_linearly_then_holds():
    assert head_warmup_factor(0, 10) == pytest.approx(0.1)
    assert head_warmup_factor(4, 10) == pytest.approx(0.5)
    assert head_warmup_factor(9, 10) == pytest.approx(1.0)
    assert head_warmup_factor(40, 10) == 1.0


def test_pixel_group_ignores_head_warmup():
    lrs = group_lrs(5e-4, _groups(), epoch=0, head_warmup_epochs=10)
    assert lrs[0] == pytest.approx(5e-4)


def test_decoder_and_xattn_ramp_while_pixel_is_full():
    groups = _groups()
    epoch0 = group_lrs(5e-4, groups, epoch=0, head_warmup_epochs=10)
    epoch4 = group_lrs(5e-4, groups, epoch=4, head_warmup_epochs=10)
    epoch9 = group_lrs(5e-4, groups, epoch=9, head_warmup_epochs=10)

    assert epoch0[1] == pytest.approx(6e-5 * 0.1)
    assert epoch0[2] == pytest.approx(6e-5 * 0.1)
    assert epoch4[1] == pytest.approx(6e-5 * 0.5)
    assert epoch9[1] == pytest.approx(6e-5)
    assert epoch9[2] == pytest.approx(6e-5)
    # The encoder/front-end is never damped by the head ramp.
    assert epoch0[0] == epoch4[0] == epoch9[0] == pytest.approx(5e-4)


def test_scheduled_decay_still_applies_during_head_warmup():
    scheduled = cosine_schedule(5, 150, 5e-4, 5e-5, warmup_epochs=1)
    lrs = group_lrs(scheduled, _groups(), epoch=5, head_warmup_epochs=10)
    assert lrs[1] == pytest.approx(scheduled * 0.12 * 0.6)
    # After the ramp the group is back on the plain schedule ratio.
    late = group_lrs(scheduled, _groups(), epoch=20, head_warmup_epochs=10)
    assert late[1] == pytest.approx(scheduled * 0.12)


def test_unnamed_groups_are_not_ramped():
    groups = [{"lr": 5e-4, "lr_scale": 0.12}]
    assert group_lrs(5e-4, groups, epoch=0, head_warmup_epochs=10) == [pytest.approx(6e-5)]

from deitnetra.train.schedule import (
    normalize_stages,
    stage_for_epoch,
    staged_group_lrs,
)


def _curriculum():
    return normalize_stages([
        {"name": "bridge", "until_epoch": 2, "encoder": "frozen",
         "decoder": "frozen", "cross_attn": 3e-4,
         "warmup_frac": 1.0, "decay_floor": 1.0},
        {"name": "decoder", "until_epoch": 12, "encoder": "frozen",
         "decoder": 5e-5, "cross_attn": 1e-4,
         "warmup_frac": 0.2, "decay_floor": 0.3},
        {"name": "full", "until_epoch": 0, "encoder": 1e-5,
         "decoder": 3e-5, "cross_attn": 5e-5,
         "warmup_frac": 0.05, "decay_floor": 0.1},
    ], 150)


def test_normalize_stages_resolves_bounds_and_freezes():
    stages = _curriculum()
    assert [(s["start"], s["end"]) for s in stages] == [
        (0, 2), (2, 12), (12, 150)
    ]
    assert stages[0]["frozen"] == {
        "encoder": True, "decoder": True, "cross_attn": False
    }
    assert stages[1]["frozen"]["encoder"] is True
    assert stages[2]["frozen"] == {
        "encoder": False, "decoder": False, "cross_attn": False
    }
    assert stage_for_epoch(stages, 0)["name"] == "bridge"
    assert stage_for_epoch(stages, 11)["name"] == "decoder"
    assert stage_for_epoch(stages, 12)["name"] == "full"
    assert stage_for_epoch(stages, 149)["name"] == "full"
    assert stage_for_epoch(stages, 150) is None


def test_staged_group_lrs_freezes_and_ramps():
    stages = _curriculum()
    groups = [
        {"name": "pixel", "lr_scale": 1.0},
        {"name": "decoder", "lr_scale": 1.0},
        {"name": "cross-attn", "lr_scale": 1.0},
    ]
    bridge0 = staged_group_lrs(stages[0], 0, groups)
    assert bridge0[0] == 0.0 and bridge0[1] == 0.0
    assert bridge0[2] == pytest.approx(1.5e-4)  # half of the 3e-4 peak
    bridge1 = staged_group_lrs(stages[0], 1, groups)
    assert bridge1[2] == pytest.approx(3e-4)

    dec0 = staged_group_lrs(stages[1], 2, groups)
    assert dec0[0] == 0.0
    assert dec0[1] == pytest.approx(2.5e-5)  # half of the 5e-5 peak
    assert dec0[2] == pytest.approx(5e-5)    # half of the 1e-4 peak

    full = staged_group_lrs(stages[2], 149, groups)
    assert full[0] == pytest.approx(1e-5 * 0.1, rel=0.02)
    assert full[1] == pytest.approx(3e-5 * 0.1, rel=0.02)
    assert full[2] == pytest.approx(5e-5 * 0.1, rel=0.02)


def test_normalize_stages_rejects_non_increasing_bounds():
    with pytest.raises(ValueError):
        normalize_stages([
            {"until_epoch": 10, "encoder": 1e-5},
            {"until_epoch": 5, "encoder": 1e-5},
        ], 20)
