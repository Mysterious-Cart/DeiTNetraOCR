import pytest

from deitnetra.config import Config


def test_string_numbers_are_coerced():
    config = Config.from_dict({
        "model": {"d_model": "384", "layer_scale_init": "1e-2", "use_bilstm": "true"},
        "train": {"base_lr": "5e-4", "min_lr": "5e-5", "epochs": "2",
                  "warmup_epochs": "1", "dashboard": "false"},
    })
    assert config.model.d_model == 384
    assert config.model.layer_scale_init == 1e-2
    assert config.model.use_bilstm is True
    assert config.train.base_lr == 5e-4
    assert isinstance(config.train.base_lr, float)
    assert config.train.min_lr == 5e-5
    assert config.train.epochs == 2
    assert config.train.dashboard is False


def test_dropout_string_is_coerced():
    assert Config.from_dict({"model": {"dropout": "1e-1"}}).model.dropout == 0.1


def test_kd_fields_are_coerced():
    config = Config.from_dict({"train": {"kd_weight": "0.5", "log_every": "10"}})
    assert config.train.kd_weight == 0.5
    assert config.train.log_every == 10


def test_unknown_keys_are_ignored_with_warning():
    with pytest.warns(UserWarning):
        config = Config.from_dict({
            "model": {"d_model": 32, "decoder_dim_feedforward": 1536},
            "data": {"num_workers": 4},
        })
    assert config.model.d_model == 32


@pytest.mark.parametrize("data", [
    {"train": {"epochs": 10.9}},
    {"train": {"dashboard": "tru"}},
    {"model": {"d_model": True}},
])
def test_invalid_types_raise(data):
    with pytest.raises(ValueError):
        Config.from_dict(data)

def test_stage_curriculum_parses_from_config():
    config = Config.from_dict({
        "train": {
            "optimizer": "adamw",
            "stages": [
                {"name": "a", "until_epoch": 2, "encoder": "frozen",
                 "decoder": "frozen", "cross_attn": 3e-4},
                {"name": "b", "until_epoch": 0, "encoder": 1e-5,
                 "decoder": 3e-5, "cross_attn": 5e-5},
            ],
        }
    })
    assert config.train.optimizer == "adamw"
    assert len(config.train.stages) == 2
    assert config.train.stages[0]["cross_attn"] == 3e-4
