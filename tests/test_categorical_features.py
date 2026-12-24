"""Which columns ``categorical_features`` names."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from masamlp import MasaClassifier
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.data.tokenizer import FieldTokenizer

RNG = np.random.default_rng(0)
FRAME = pd.DataFrame({"a": RNG.normal(size=60), "b": RNG.normal(size=60).round(),
                      "c": RNG.integers(0, 3, 60)})
KINDS = [lambda spec: TabularPreprocessor(categorical_features=spec), FieldTokenizer]


@pytest.mark.parametrize("make", KINDS)
@pytest.mark.parametrize("spec,expected", [
    ([False, False, True], [2]),
    (np.array([True, False, True]), [0, 2]),
    (pd.Series([False, True, False]), [1]),
    ([False, False, False], []),
    ([-1], [2]),
    ([0, -1, 2], [0, 2]),
    (np.array([1, -1]), [1, 2]),
    ((1, 2), [1, 2]),
    ([0, 1], [0, 1]),  # two positions, not a mask
    (pd.Index(["b", "c"]), [1, 2]),
    (np.array(["a", "c"]), [0, 2]),
    ({"b"}, [1]),
    (["a", -1], [0, 2]),
    ([], []),
    (None, []),
    ("auto", []),
])
def test_accepted_forms(make, spec, expected):
    pre = make(spec).fit(FRAME)
    assert pre.categorical_idx_ == expected
    assert pre.numeric_idx_ == [i for i in range(3) if i not in expected]


@pytest.mark.parametrize("make", KINDS)
@pytest.mark.parametrize("spec,error,message", [
    ([3], IndexError, r"categorical_features.*\[3\].*3 columns"),
    ([-4, 0], IndexError, r"categorical_features.*\[-4\].*3 columns"),
    ([True, False], ValueError, "categorical_features.*2.*3 columns"),
    ([True, False, 2], ValueError, "categorical_features.*True"),
    (["d"], ValueError, "categorical feature 'd'"),
    ([1.5], ValueError, "categorical_features.*1.5"),
    ([None], ValueError, "categorical_features.*None"),
    ("c", ValueError, "categorical_features.*'c'"),
    (2, ValueError, "categorical_features.*2"),
])
def test_rejected_forms(make, spec, error, message):
    with pytest.raises(error, match=message):
        make(spec).fit(FRAME)


@pytest.mark.parametrize("spec", [
    pd.Index(["c"]), np.array([False, False, True]), np.array([-1]), [np.bool_(False)] * 2 + [True],
])
@pytest.mark.parametrize("model,params", [("grn", {"d": 4, "n_blocks": 1}),
                                          ("gpt", {"d_model": 8, "n_layers": 1, "n_heads": 1})])
def test_every_form_is_saved(tmp_path, spec, model, params):
    y = (FRAME["c"] == 1).astype(int)
    settings = {"model": model, "model_params": params, "n_epochs": 1, "device": "cpu"}
    fitted = MasaClassifier(**settings, categorical_features=spec).fit(FRAME, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(FRAME), fitted.predict_proba(FRAME))
    assert list(loaded.categorical_features) == list(spec)
    again = MasaClassifier(**settings, categorical_features=spec).fit(FRAME, y, init_model=loaded)
    assert again.preprocessor_.categorical_idx_ == [2]
