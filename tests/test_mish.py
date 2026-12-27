"""The CPU version of mish, one exponential instead of torch's three functions."""

import pickle

import pytest
import torch
from torch.nn import functional as F

from masamlp.models.layers import Mish, mish


def value_and_slope(f, x):
    x = x.clone().requires_grad_()
    y = f(x)
    return y.detach(), torch.autograd.grad(y.sum(), x)[0]


@pytest.mark.parametrize("dtype, tolerance", [(torch.float32, 2e-6), (torch.float64, 1e-13)])
def test_values_and_slopes_are_those_of_torch(dtype, tolerance):
    x = torch.cat([torch.linspace(-120, 120, 40001), torch.tensor([0.0, 1e30, -1e30, 1e-30])])
    exact = value_and_slope(F.mish, x.double())
    for ours, truth in zip(value_and_slope(mish, x.to(dtype)), exact, strict=True):
        torch.testing.assert_close(ours.double(), truth, rtol=tolerance, atol=tolerance)


def test_the_slope_is_exact_far_below_zero():
    x = torch.linspace(-80, -3, 10001)
    ours, truth = value_and_slope(mish, x)[1], value_and_slope(F.mish, x.double())[1]
    torch.testing.assert_close(ours.double(), truth, rtol=1e-6, atol=0)


def test_the_gradients_check_twice():
    x = torch.linspace(-4, 4, 9, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mish, x)
    assert torch.autograd.gradgradcheck(mish, x)


def test_under_vmap_and_grad_of_torch_func():
    x = torch.randn(3, 5, 4)
    ours, theirs = (
        torch.func.vmap(torch.func.grad(lambda v, f=f: f(v).square().sum()))(x)
        for f in (mish, F.mish)
    )
    torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-6)


def test_half_precision_and_no_grad_and_infinities():
    x = torch.linspace(-5, 5, 101)
    assert torch.equal(mish(x.bfloat16()), F.mish(x.bfloat16()))
    with torch.inference_mode():
        torch.testing.assert_close(mish(x), F.mish(x), rtol=2e-6, atol=2e-6)
    odd = torch.tensor([float("nan"), float("inf"), float("-inf")])
    torch.testing.assert_close(mish(odd), F.mish(odd), equal_nan=True)
    kept = x.clone()
    mish(x.requires_grad_()).sum().backward()
    assert torch.equal(x, kept)  # nothing is written into the input


def test_the_module_is_still_an_nn_mish():
    module = pickle.loads(pickle.dumps(Mish()))
    assert isinstance(module, torch.nn.Mish) and not module.state_dict()
    x = torch.randn(7, 3)
    assert torch.equal(module(x), mish(x))
