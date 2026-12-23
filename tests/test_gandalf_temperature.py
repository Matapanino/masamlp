import pytest
import torch

from masamlp.models.gandalf import GatedFeatureLearningUnit
from masamlp.models.layers import t_softmax


def build_layer(parameterization):
    torch.manual_seed(11)
    return GatedFeatureLearningUnit(8, 3, temperature_parameterization=parameterization)


def test_positive_temperature_preserves_initial_masks_and_forward_values():
    rectified = build_layer('rectified')
    positive = build_layer('softplus')
    x = torch.randn(7, 8)
    torch.testing.assert_close(positive.masks(), rectified.masks())
    torch.testing.assert_close(positive(x), rectified(x))


def test_positive_temperature_still_learns_when_raw_parameter_is_negative():
    layer = build_layer('softplus')
    with torch.no_grad():
        layer.t.fill_(-.25)
        layer.feature_masks.copy_(torch.linspace(-1, 0, steps=8).expand_as(layer.feature_masks))
    loss = (layer.masks() * torch.arange(8, dtype=layer.t.dtype)).sum()
    loss.backward()
    assert torch.isfinite(layer.t.grad).all()
    assert (layer.t.grad.abs() > .01).all()


@pytest.mark.parametrize('temperature_value', [0., .25])
def test_half_precision_softmax_has_finite_gradients_on_sparse_support(temperature_value):
    values = torch.tensor([[0., -.1, -.8, -1.]], dtype=torch.float16, requires_grad=True)
    temperature = torch.tensor([[temperature_value]], dtype=torch.float16, requires_grad=True)
    probability = t_softmax(values, temperature)
    (probability * torch.arange(4, dtype=values.dtype)).sum().backward()
    assert probability.dtype == values.dtype
    assert torch.isfinite(values.grad).all() and torch.isfinite(temperature.grad).all()
    torch.testing.assert_close(probability.sum(-1), torch.ones(1, dtype=values.dtype))


def test_mixed_dtype_keeps_wider_temperature_precision():
    values = torch.tensor([[0., -.25, -.75, -1.]], dtype=torch.float16)
    temperature = torch.tensor([[.3]], dtype=torch.float64)
    actual = t_softmax(values, temperature)
    expected = torch.softmax(values + torch.log(torch.relu(values + temperature) + 1e-8), dim=-1)
    assert actual.dtype == temperature.dtype
    torch.testing.assert_close(actual, expected)


def test_half_precision_tied_maxima_keep_mask_gradients_finite():
    values = torch.tensor([[1., 1., 0.]], dtype=torch.float16, requires_grad=True)
    temperature = torch.tensor([[1e-6]], dtype=torch.float16, requires_grad=True)
    t_softmax(values, temperature)[0, 1].backward()
    assert torch.isfinite(values.grad).all() and torch.isfinite(temperature.grad).all()


def test_half_precision_sparse_mask_compiles_as_one_graph():
    values = torch.tensor([[1., 1., 0.]], dtype=torch.float16)
    temperature = torch.zeros((1, 1), dtype=torch.float16)
    compiled = torch.compile(t_softmax, backend='eager', fullgraph=True)
    torch.testing.assert_close(compiled(values, temperature), t_softmax(values, temperature))
