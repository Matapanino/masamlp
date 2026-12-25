import numpy as np
import pytest
import torch

from masamlp.core.objectives import MulticlassSoftmax, get_objective, make_objective
from masamlp.regressor import MasaRegressor


def test_squared_error_values_and_bias():
    obj = get_objective("squared_error")
    y = obj.prepare_target(np.array([1.0, 3.0]))
    raw = torch.tensor([[2.0], [3.0]])
    assert torch.allclose(obj.per_sample_loss(y, raw), torch.tensor([1.0, 0.0]))
    bias = obj.init_bias(np.array([1.0, 3.0]), np.array([3.0, 1.0]))
    assert bias == pytest.approx([1.5])


def test_mae_weighted_median_bias():
    obj = get_objective("mae")
    bias = obj.init_bias(np.array([0.0, 1.0, 10.0]), np.array([1.0, 1.0, 5.0]))
    assert bias == pytest.approx([10.0])


def test_huber_matches_quadratic_and_linear_regimes():
    obj = get_objective("huber", delta=1.0)
    y = obj.prepare_target(np.array([0.0, 0.0]))
    raw = torch.tensor([[0.5], [3.0]])
    expected = torch.tensor([0.5 * 0.25, 1.0 * (3.0 - 0.5)])
    assert torch.allclose(obj.per_sample_loss(y, raw), expected)


def test_quantile_pinball():
    obj = get_objective("quantile", alpha=0.9)
    y = obj.prepare_target(np.array([1.0, 1.0]))
    raw = torch.tensor([[0.0], [2.0]])  # under-, over-prediction
    assert torch.allclose(obj.per_sample_loss(y, raw), torch.tensor([0.9, 0.1]))


def test_poisson_rejects_negative_targets():
    with pytest.raises(ValueError, match="non-negative"):
        get_objective("poisson").prepare_target(np.array([-1.0]))


def _poisson_loss_and_grad(y, raw):
    raw = torch.tensor(raw, requires_grad=True)
    loss = get_objective("poisson").per_sample_loss(torch.tensor(y), raw)
    loss.sum().backward()
    return loss.detach(), raw.grad


@pytest.mark.parametrize("y", [0.0, 1.0, 1e14])  # the last one is above the largest prediction
def test_poisson_outputs_above_the_limit_are_pushed_down(y):
    loss, grad = _poisson_loss_and_grad([[y]] * 4, [[30.0], [31.0], [40.0], [100.0]])
    assert torch.allclose(grad[1:], torch.tensor(30.0).exp())
    assert torch.all(loss.diff() > 0) and torch.isfinite(loss).all()


def test_poisson_below_the_limit_is_the_plain_likelihood():
    raw = np.linspace(-90.0, 30.0, 4001, dtype=np.float32)[:, None].repeat(2, axis=1)
    y = np.random.default_rng(0).poisson(3.0, raw.shape).astype(np.float32)
    loss, grad = _poisson_loss_and_grad(y, raw)
    plain = torch.tensor(raw, requires_grad=True)
    want = (torch.exp(plain) - torch.tensor(y) * plain).mean(dim=1)
    want.sum().backward()
    assert torch.equal(loss, want.detach()) and torch.equal(grad, plain.grad)


def test_poisson_starts_every_target_at_its_own_log_mean():
    X = np.arange(8, dtype=np.float32).reshape(4, 2)
    y = np.array([[1.0, 100.0], [3.0, 300.0], [0.0, 0.0], [4.0, 0.0]])
    w = np.array([1.0, 3.0, 0.0, 0.0])
    kw = dict(model="resnet", model_params={"d": 8, "n_blocks": 1}, objective="poisson",
              n_epochs=0, device="cpu", random_state=0)
    both = MasaRegressor(**kw).fit(X, y).model_.output_layer.bias.detach().numpy()
    assert both == pytest.approx(np.log([2.0, 100.0]), rel=1e-6)
    weighted = MasaRegressor(**kw).fit(X, y, sample_weight=w).model_.output_layer.bias
    assert weighted.detach().numpy() == pytest.approx(np.log([2.5, 250.0]), rel=1e-6)
    for j in range(2):  # one target starts where it did
        alone = get_objective("poisson").init_bias(y[:, j])
        assert alone.shape == (1,) and alone.dtype == np.float32
        assert alone[0] == np.float32(np.log(y[:, j].mean())) == both[j]
    assert get_objective("poisson").init_bias(np.zeros(3)) == np.float32(np.log(1e-12))


def test_binary_logistic_bias_is_logit_of_prior():
    obj = get_objective("binary_logistic")
    bias = obj.init_bias(np.array([1, 1, 1, 0]), None)
    p = 0.75
    assert bias == pytest.approx([np.log(p / (1 - p))])


def test_multiclass_softmax_loss_and_bias():
    obj = get_objective("multiclass_softmax")
    y = np.array([0, 1, 1, 2])
    raw = torch.zeros(4, 3)
    loss = obj.per_sample_loss(obj.prepare_target(y), raw)
    assert torch.allclose(loss, torch.full((4,), np.log(3.0)))
    bias = obj.init_bias(y, None)
    assert bias == pytest.approx(np.log([0.25, 0.5, 0.25]), abs=1e-6)


def test_multioutput_squared_error():
    obj = get_objective("squared_error")
    y2 = np.array([[0.0, 0.0], [1.0, 1.0]])
    raw = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    assert obj.out_dim(y2) == 2
    assert torch.allclose(
        obj.per_sample_loss(obj.prepare_target(y2), raw), torch.tensor([1.0, 0.0])
    )


def test_custom_objective_shape_check():
    obj = make_objective(lambda y, raw: ((raw - y) ** 2).mean(), name="bad")
    y = obj.prepare_target(np.array([1.0]))
    with pytest.raises(ValueError, match="per-sample"):
        obj.per_sample_loss(y, torch.zeros(1, 1))


def test_objective_aliases():
    assert get_objective("l2").name == "squared_error"
    assert get_objective("l1").name == "mae"
    with pytest.raises(ValueError, match="Unknown objective"):
        get_objective("nope")


@pytest.mark.parametrize(
    ("objective", "expected"),
    [("mae", 2.5), (get_objective("quantile", alpha=0.9), 3.7)],
)
def test_regressor_constant_weight_uses_unweighted_init_bias(objective, expected):
    X = np.arange(8, dtype=np.float32).reshape(4, 2)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    fitted = MasaRegressor(
        model="resnet",
        model_params={"d": 8, "n_blocks": 1},
        objective=objective,
        target_standardize=False,
        numeric_scaler="none",
        n_epochs=0,
        device="cpu",
        random_state=0,
    ).fit(X, y, sample_weight=np.full(len(y), 7.0))

    assert fitted.model_.output_layer.bias.detach().item() == pytest.approx(expected)


def test_multiclass_softmax_reads_a_list_of_labels():
    objective = MulticlassSoftmax()
    assert objective.prepare_target([0, 1, 2]).tolist() == [0, 1, 2]
    np.testing.assert_allclose(objective.init_bias([0, 1, 1]), np.log([1 / 3, 2 / 3]), rtol=1e-6)
