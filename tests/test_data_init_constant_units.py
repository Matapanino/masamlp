import pytest
import torch

from masamlp.models import build_model


@pytest.mark.parametrize("name,extra", [("realmlp", {}),
    ("realmlp", {"first_layer_groups": [[0], [1]]}), ("realm", {"k": 2})])
def test_zero_variance_init_is_finite_even_in_half(name, extra):
    torch.manual_seed(0)
    model = build_model(name, dict(hidden_sizes=[8, 8], init_mode="std+he5",
                                  zero_init_output=False, **extra), 2, [], 2)
    model.data_init(torch.zeros(16, 2), torch.empty(16, 0, dtype=torch.long))
    assert all(torch.isfinite(p.half()).all() for p in model.parameters())


@pytest.mark.parametrize("name", ["realmlp", "realm"])
def test_every_data_initialized_layer_has_unit_preactivation_std(name):
    torch.manual_seed(6)
    model = build_model(name, dict(hidden_sizes=[8, 7, 6], init_mode="std+he5",
                                  zero_init_output=False), 3, [], 2)
    x = torch.randn(128, 3)
    cat = torch.empty(128, 0, dtype=torch.long)
    model.data_init(x, cat)
    layers = [m for m in model.modules() if hasattr(m, "data_init_")]
    observed = []

    def check(module, inputs, output):
        std = output.detach().reshape(-1, output.shape[-1]).std(0, correction=0)
        observed.append(std)

    handles = [m.register_forward_hook(check) for m in layers]
    model.eval()(x, cat)
    for handle in handles:
        handle.remove()
    assert len(observed) == 4
    for std in observed:
        torch.testing.assert_close(std, torch.ones_like(std), atol=3e-6, rtol=3e-6)
