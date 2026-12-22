"""Estimators pickled by masamlp 0.15.0 keep working."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

# The file was written with NumPy 2, which NumPy before 1.26 cannot unpickle.
pytest.importorskip("numpy._core")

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


@pytest.mark.parametrize("saved", [False, True])
def test_refit_uses_the_best_epoch_of_a_single_model(tmp_path, saved):
    stored = pickle.loads(FILE.read_bytes())
    X, y = pd.DataFrame(stored["columns"]), np.array(stored["y"])
    est = pickle.loads(stored["pickles"]["realmlp"])
    assert "best_iterations_" not in vars(est)
    if saved:
        est.save_model(str(tmp_path / "m"))
        est = type(est).load_model(str(tmp_path / "m"))
    est.n_epochs, est.best_iteration_ = 3, 1
    want = clone(est).set_params(stop_epoch=2).fit(X, y)
    np.testing.assert_array_equal(est.refit(X, y).predict_proba(X), want.predict_proba(X))
    est.best_iteration_ = None
    with pytest.raises(ValueError, match="restore_best"):
        est.refit(X, y)
    est.best_iteration_, est.n_ens = 1, 2
    with pytest.raises(ValueError, match="0.16"):
        est.refit(X, y)
