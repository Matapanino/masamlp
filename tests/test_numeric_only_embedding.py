import numpy as np
import pandas as pd
import torch

from masamlp import MasaClassifier


def test_existing_numeric_column_option_excludes_onehot_from_pbld():
    # PyTabKit models.py d232eecd: x_cont goes through PLR; x_one_hot does not.
    x = pd.DataFrame({"a": np.arange(12.), "cat": ["u", "v", "w"] * 4})
    model = MasaClassifier(model="realm", model_params={"hidden_sizes": [4], "k": 2},
                           num_embedding="pbld", num_embedding_cols=["a"],
                           cat_encoding="hybrid", numeric_scaler="rssc",
                           n_epochs=0, device="cpu", amp=False).fit(x, np.arange(12) % 2)
    embedding = model.model_.embedding
    assert embedding.num_embedding_idx == [0]
    num, cat = model.preprocessor_.transform(x)
    out = embedding(torch.from_numpy(num), torch.from_numpy(cat))
    torch.testing.assert_close(out[:, -3:], torch.from_numpy(num[:, 1:]), atol=0, rtol=0)
