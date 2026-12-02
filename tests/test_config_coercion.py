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
