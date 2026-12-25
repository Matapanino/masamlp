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
    {"c", 2},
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
    assert set(loaded.categorical_features) == set(spec)
    again = MasaClassifier(**settings, categorical_features=spec).fit(FRAME, y, init_model=loaded)
    assert again.preprocessor_.categorical_idx_ == [2]


def object_table():
    return pd.DataFrame({
        "real": [1.5, None, 3.5, 2.5], "count": pd.array([1, None, 3, 2], dtype="Int64"),
        "mixed": pd.Series([1, 2.5, np.nan, 3], dtype=object), "flag": [True, False, None, True],
        "kind": ["a", None, "b", "a"], "empty": pd.Series([None] * 4, dtype=object),
    })


@pytest.mark.parametrize("make", KINDS)
def test_columns_of_an_object_array_have_a_type_each(make):
    table = object_table()
    pre = make("auto").fit(table.to_numpy())
    assert pre.numeric_idx_ == [0, 1, 2] and pre.categorical_idx_ == [3, 4, 5]
    typed = table.astype({"mixed": float})
    want = make("auto").fit(typed).transform(typed)
    for x in (table, table.iloc[2:], table.iloc[:1]):
        got = pre.transform(x.to_numpy(dtype=object))
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(a, b[x.index])


def test_a_data_frame_keeps_the_dtypes_it_has():
    table = object_table().astype(object)
    assert TabularPreprocessor().fit(table).categorical_idx_ == list(range(6))


def test_new_numbers_in_an_object_array_are_not_unknown_categories():
    x = np.array([[1.5, "a"], [2.5, "b"], [3.5, "a"]], dtype=object)
    pre = TabularPreprocessor("none").fit(x)
    num, cat = pre.transform(np.array([[2.0, "b"], [9, None]], dtype=object))
    assert num.tolist() == [[2.0], [9.0]] and cat.tolist() == [[2], [0]]
    named = TabularPreprocessor("none", [0, 1]).fit(x)  # chosen, so a category all the same
    assert named.transform(x)[1].tolist() == [[1, 1], [2, 2], [3, 1]]
