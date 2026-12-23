"""``param_factors``: learning-rate and weight-decay factors for parameters chosen by name."""
import numpy as np
import pytest
import torch
from torch import nn

from masamlp import MasaClassifier
from masamlp.core.trainer import _build_param_groups

RNG = np.random.default_rng(0)
X = RNG.normal(size=(160, 4)).astype("float32")
Y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
SMALL = {"n_epochs": 2, "batch_size": 32, "device": "cpu", "random_state": 3}


def weights(model, member=0):
    return {n: p.detach().clone() for n, p in model.models_[member].named_parameters()}


class Net(nn.Module):
    """Two layers; the second has its own factors, as RealMLP's groups do."""

    def __init__(self):
        super().__init__()
        self.first, self.second = nn.Linear(2, 2), nn.Linear(2, 1)

    def param_groups(self):
        return [{"params": list(self.first.parameters())},
                {"params": list(self.second.parameters()), "lr_factor": 0.5, "wd_factor": 0.2}]


def factors(net, param_factors, **attrs):
    for name, value in attrs.items():
        setattr(net, name, value)
    names = {id(p): n for n, p in net.named_parameters()}
    groups = _build_param_groups(net, [], 1.0, 1.0, param_factors)
    found = {names[id(p)]: (g["lr"], g["weight_decay"]) for g in groups for p in g["params"]}
    assert len(found) == sum(len(g["params"]) for g in groups) == len(names)
    return found


def test_factors_multiply_those_of_the_model_and_the_first_match_wins():
    found = factors(Net(), {
        "second.weight": {"lr_factor": 0.1},
        "second.*": {"wd_factor": 10.0},
        "*.bias": {"lr_factor": 3.0, "wd_factor": 0.0},
    })
    assert found["first.weight"] == (1.0, 1.0)
    assert found["first.bias"] == (3.0, 0.0)
    assert found["second.weight"] == pytest.approx((0.05, 0.2))
    assert found["second.bias"] == pytest.approx((0.5, 2.0))


def test_pytabkit_decay_uses_the_combined_factors():
    found = factors(Net(), {"second.*": {"lr_factor": 0.5, "wd_factor": 3.0}},
                    pytabkit_decay=True)
    assert found["second.weight"] == pytest.approx((0.25, 0.6**2 * 0.25))


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
@pytest.mark.parametrize("optimizer", ["adamw", "adam", "sgd", "muon", "schedulefree_adamw"])
def test_a_zero_factor_keeps_the_initial_weights(ens_mode, optimizer):
    if optimizer == "muon" and not hasattr(torch.optim, "Muon"):
        pytest.skip("needs torch.optim.Muon")
    if optimizer == "schedulefree_adamw":
        pytest.importorskip("schedulefree")
    settings = dict(SMALL, model="realmlp", n_ens=2, ens_mode=ens_mode, optimizer=optimizer,
                    weight_decay=0.1)
    start = MasaClassifier(**settings).fit(X, Y)
    tuned = MasaClassifier(
        **settings, param_factors={"output_layer.*": {}, "*": {"lr_factor": 0.0}}
    ).fit(X, Y, init_model=start)
    for member in range(2):
        before, after = weights(start, member), weights(tuned, member)
        moved = {n for n in before if not torch.equal(before[n], after[n])}
        assert moved == {n for n in before if n.startswith("output_layer.")}


def test_loop_and_vectorized_agree():
    settings = dict(SMALL, model="realmlp", n_ens=2, weight_decay=0.05, batch_size=None,
                    param_factors={"trunk.*": {"lr_factor": 0.3, "wd_factor": 4.0}})
    a, b = (MasaClassifier(ens_mode=m, **settings).fit(X, Y).predict_proba(X)
            for m in ("loop", "vectorized"))
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_a_shared_weight_is_found_under_each_of_its_names():
    net = Net()
    net.second = nn.Linear(2, 2)
    net.second.weight = net.first.weight
    net.param_groups = lambda: [{"params": list(net.parameters())}]
    found = factors(net, {"second.weight": {"lr_factor": 0.0}})
    assert found["first.weight"][0] == 0.0 and found["first.bias"][0] == 1.0


@pytest.mark.parametrize(("value", "message"), [
    ({"trunck.*": {"lr_factor": 0.1}}, "trunck"),
    ({"*": {"lr": 0.1}}, "lr_factor"),
    ({"*": {"lr_factor": -1.0}}, "negative"),
    ({"*": 0.1}, "lr_factor"),
])
def test_mistakes_are_reported(value, message):
    with pytest.raises(ValueError, match=message):
        MasaClassifier(**SMALL, param_factors=value).fit(X, Y)


def test_a_checkpoint_notices_another_order(tmp_path):
    first = {"trunk.*": {"lr_factor": 0.1}, "*": {"lr_factor": 0.5}}
    swapped = dict(reversed(first.items()))
    MasaClassifier(**SMALL, model="realmlp", param_factors=first).fit(
        X, Y, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="param_factors"):
        MasaClassifier(**SMALL, model="realmlp", param_factors=swapped).fit(
            X, Y, checkpoint_dir=tmp_path)
