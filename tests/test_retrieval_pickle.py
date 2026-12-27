"""A fitted retrieval model survives pickle, and so joblib and clone-by-copy."""

import pickle

import numpy as np
import pytest

from masamlp import MasaClassifier


@pytest.mark.parametrize("model", ["tabr", "modernnca", "gnn"])
def test_pickle_round_trip(model, clf_data):
    X, y, _, _ = clf_data
    fitted = MasaClassifier(model=model, n_epochs=1, device="cpu", random_state=0).fit(X, y)
    again = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_allclose(again.predict_proba(X), fitted.predict_proba(X), atol=1e-6)
