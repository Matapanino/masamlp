import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.models import build_model


@pytest.mark.parametrize("encoding", ["onehot", "hybrid"])
@pytest.mark.parametrize("embedding", ["plr", "periodic", "ple"])
def test_official_mini_adapter_shares_original_onehot_feature(encoding, embedding):
    x = pd.DataFrame({"num": np.arange(24), "cat": list("abc") * 8,
                      "wide": list("abcdef") * 4})
    model = MasaClassifier(model="tabm", cat_encoding=encoding, onehot_max_categories=3,
                           num_embedding=embedding, n_epochs=0, device="cpu", amp=False,
                           model_params=dict(k=8, d=8, n_blocks=1, d_num_embedding=4,
                                             n_frequencies=2, official_adapter_init=True,
                                             **({"n_bins": 4} if embedding == "ple" else {})))
    model.fit(x, np.arange(24) % 2)
    adapter = model.model_.adapter.detach()
    # One numeric feature, then all three coordinates of the original cat feature.
    # PLE deliberately embeds only original numeric columns in the estimator.
    stop = 7 if embedding == "ple" else 16
    cat_adapter = adapter[:, 4:stop]
    assert torch.equal(cat_adapter, cat_adapter[:, :1].expand_as(cat_adapter))
    assert not torch.equal(adapter[:, :1], cat_adapter[:, :1])


def test_adapter_shares_a_feature_split_between_embedding_and_bypass():
    model = build_model("tabm", dict(k=8, d=8, n_blocks=1, d_num_embedding=4,
                                    num_embedding_idx=[0, 1, 3], _num_input_chunks=[1, 3],
                                    official_adapter_init=True), 4, [], 1, "plr")
    # Source feature 1 occupies two embedded coordinates and one trailing bypass.
    grouped = model.adapter[:, 4:13]
    assert torch.equal(grouped, grouped[:, :1].expand_as(grouped))
