"""Estimators pickled by masamlp 0.15.0 keep working."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

# Made by 0.15.0 from a DataFrame with a categorical column.
FILE = Path(__file__).parent / "fixtures" / "estimators-0.15.0.pkl"


@pytest.mark.parametrize("name", ["realmlp", "ft_transformer"])
def test_predict_save_and_refit(tmp_path, name):
    stored = pickle.loads(FILE.read_bytes())
    X, y = pd.DataFrame(stored["columns"]), np.array(stored["y"])
    est = pickle.loads(stored["pickles"][name])

    def predict(model):
        return model.predict_proba(X) if name == "realmlp" else model.predict(X)

    np.testing.assert_allclose(predict(est), stored["predictions"][name], atol=1e-5)
    est.save_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(predict(type(est).load_model(str(tmp_path / "m"))), predict(est))
    clone(est).fit(X, y)
