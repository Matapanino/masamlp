import numpy as np
import torch

from masamlp.models import build_model
from masamlp.models.base import TokenEmbedding
from test_frozen_default_predictions import prediction


def test_categorical_bias_matches_rtdl_initialization_and_formula():
    # rtdl e3ed46ca CategoricalEmbeddings: embeddings then per-column uniform bias.
    torch.manual_seed(13)
    emb = TokenEmbedding(0, [3, 4], 8, categorical_bias=True)
    torch.manual_seed(13)
    ref = torch.nn.ModuleList([torch.nn.Embedding(c, 8) for c in [3, 4]])
    for layer in ref:
        torch.nn.init.uniform_(layer.weight, -8**-.5, 8**-.5)
    bias = torch.empty(2, 8).uniform_(-8**-.5, 8**-.5)
    assert torch.equal(emb.cat_bias, bias)
    cat = torch.tensor([[1, 2], [2, 3]])
    actual = emb(torch.empty(2, 0), cat)[0]
    expected = torch.stack([layer(cat[:, j]) for j, layer in enumerate(ref)], dim=1) + bias
    assert torch.equal(actual, expected)
    actual.sum().backward()
    assert torch.equal(emb.cat_bias.grad, torch.full_like(bias, 2))
    ft = build_model("ft_transformer", {"d_block": 8, "n_blocks": 1,
                     "categorical_bias": True}, 0, [3, 4], 1)
    assert ft.embedding.cat_bias.shape == (2, 8)


def test_categorical_bias_off_is_legacy():
    np.testing.assert_array_equal(prediction("ft_transformer"), prediction("ft_transformer",
                                  {"model_params": {"categorical_bias": False}}))
