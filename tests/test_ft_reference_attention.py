import math

import numpy as np
import pytest
import torch

from masamlp.models import ft_transformer
from test_frozen_default_predictions import prediction


@pytest.mark.parametrize("heads", [1, 2])
def test_reference_attention_initialization_and_forward(heads):
    # rtdl e3ed46ca MultiheadAttention: independent default nn.Linear Q/K/V,
    # and an output projection only for multiple heads.
    torch.manual_seed(9)
    actual = ft_transformer._ReferenceAttention(8, heads, 0.)
    torch.manual_seed(9)
    q, k, v = [torch.nn.Linear(8, 8) for _ in range(3)]
    out = torch.nn.Linear(8, 8) if heads > 1 else None
    for layer in (q, k, v, out):
        if layer is not None:
            torch.nn.init.zeros_(layer.bias)
    for got, ref in zip((actual.W_q, actual.W_k, actual.W_v, actual.W_out),
                        (q, k, v, out), strict=True):
        if ref is None:
            assert got is None
        else:
            assert torch.equal(got.weight, ref.weight)
            assert torch.equal(got.bias, ref.bias)
    x = torch.randn(3, 4, 8)
    query = x[:, :1]
    def reshape(t):
        return t.reshape(3, -1, heads, 8 // heads).transpose(1, 2)

    scores = reshape(q(query)) @ reshape(k(x)).transpose(-2, -1) / math.sqrt(8 // heads)
    ref = (scores.softmax(-1) @ reshape(v(x))).transpose(1, 2).reshape(3, 1, 8)
    if out is not None:
        ref = out(ref)
    torch.testing.assert_close(actual(query, x, x, need_weights=False)[0], ref)


def test_attention_flag_off_is_legacy():
    np.testing.assert_array_equal(prediction("ft_transformer"), prediction("ft_transformer",
                                   {"model_params": {"official_attention": False}}))
