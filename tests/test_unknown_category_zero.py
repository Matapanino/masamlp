import numpy as np
import pandas as pd
import pytest
import torch

from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.models.base import FeatureEmbedding, TokenEmbedding
from test_frozen_default_predictions import prediction


@pytest.mark.parametrize("tokens", [False, True])
def test_unknown_is_zero_with_no_unknown_gradient(tokens):
    train = pd.DataFrame({"cat": ["a", "b", "a"]})
    pre = TabularPreprocessor().fit(train)
    num, cat = pre.transform(pd.DataFrame({"cat": ["a", "unseen", None]}))
    assert cat[:, 0].tolist() == [1, 0, 0]
    emb = (TokenEmbedding(0, pre.cat_cardinalities_, 8, categorical_bias=True,
                          unknown_category_zero=True) if tokens else
           FeatureEmbedding(0, pre.cat_cardinalities_, unknown_category_zero=True))
    out = emb(torch.from_numpy(num), torch.from_numpy(cat))
    if tokens:
        out = out[0]
    assert torch.count_nonzero(out[1:]) == 0
    assert torch.count_nonzero(out[0]) > 0
    out.sum().backward()
    assert torch.count_nonzero(emb.cat_embeddings[0].weight.grad[0]) == 0


@pytest.mark.parametrize("name", ["realm", "tabm", "ft_transformer"])
def test_unknown_flag_off_is_legacy(name):
    np.testing.assert_array_equal(prediction(name), prediction(name,
                                  {"model_params": {"unknown_category_zero": False}}))
