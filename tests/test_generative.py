"""Tokens and column orders of model="gpt" at their edges, and sampling."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from masamlp import MasaClassifier
from masamlp.data.tokenizer import FieldTokenizer


def _every_code(tok):
    """Every combination of the first column's slot values, possible or not."""
    sizes = [len(observed) for observed in tok.columns_[0]["parts"]]
    return np.stack(np.meshgrid(*[np.arange(1, n + 1) for n in sizes]), -1).reshape(-1, len(sizes))


def test_a_boolean_column_read_as_a_number_comes_back():
    flag = np.arange(200) % 3 == 0
    frame = pd.DataFrame({"flag": flag})
    tok = FieldTokenizer(categorical_features=None).fit(frame)
    back = tok.decode(tok.transform(frame)[1], np.random.default_rng(0))["flag"]
    assert back.dtype == bool
    np.testing.assert_array_equal(back, flag)


@pytest.mark.parametrize("values", [
    np.arange(1001), np.arange(-1234, 40), np.round(np.arange(-3.7, 99.95, 0.1), 1),
])
def test_combined_digits_stay_inside_the_fitted_range(values):
    tok = FieldTokenizer().fit(pd.DataFrame({"v": np.repeat(values, 3)}))
    assert tok.columns_[0]["kind"] == "digits"
    back = tok.decode(_every_code(tok), np.random.default_rng(0))["v"]
    assert back.min() == values.min() and back.max() == values.max()
    assert set(values) <= set(back)


@pytest.mark.parametrize("n_keys, slots", [(4, 1), (5, 2), (16, 2), (17, 3), (64, 3), (65, 4)])
def test_any_number_of_categories_fits_narrow_slots(n_keys, slots):
    keys = np.array([f"k{i:03d}" for i in range(n_keys)])
    frame = pd.DataFrame({"c": np.random.default_rng(0).permutation(np.repeat(keys, 2))})
    tok = FieldTokenizer(max_tokens=4).fit(frame)
    assert tok.field_slots_ == [slots] and max(tok.cat_cardinalities_) <= 4 + 1
    codes = tok.transform(frame)[1]
    assert (tok.decode(codes, np.random.default_rng(0))["c"] == frame["c"]).all()
    assert (tok.transform(pd.DataFrame({"c": ["new"]}))[1] == 0).all()
    if slots <= 2:  # the codes of 0.16
        rank = np.searchsorted(keys, frame["c"])
        want = np.stack([rank // 4, rank % 4][-slots:], axis=1) + 1
        np.testing.assert_array_equal(codes, want)


def test_impossible_codes_of_many_categories_keep_what_is_possible():
    keys = np.array([f"k{i:03d}" for i in range(16 + 16 + 4 + 2)])  # 0..37 is 0..211 in base 4
    tok = FieldTokenizer(max_tokens=4).fit(pd.DataFrame({"c": np.repeat(keys, 2)}))
    rng = np.random.default_rng(0)
    draw = lambda *digits: tok.decode(np.tile(np.array(digits) + 1, (300, 1)), rng)["c"]
    assert set(draw(1, 3, 2)) == {"k030"}
    assert set(draw(2, 1, 3)) == set(keys[36:])  # 21x exists for x = 0 and 1
    assert set(draw(2, 2, 0)) == set(keys[32:])  # 22x does not, 2xx does


def test_a_tokenizer_saved_by_0_16_still_loads():
    """There, categories had at most two slots and digits no limits."""
    keys = [f"k{i:03d}" for i in range(300)]
    frame = pd.DataFrame({"c": keys * 2, "v": np.arange(600) * 5})
    tok = FieldTokenizer(max_tokens=16).fit(frame)
    meta, _ = tok.get_state()
    category, digits = meta["columns"]
    category.update(bases=[16], parts=[list(range(19)), list(range(16))])
    digits.pop("limits")
    old = FieldTokenizer.from_state(json.loads(json.dumps(meta)), {})
    assert old.cat_cardinalities_[:2] == [20, 17]
    pd.testing.assert_frame_equal(
        old.decode(old.transform(frame)[1], np.random.default_rng(0)), frame, check_dtype=False
    )


_TINY = dict(
    model="gpt", model_params={"d_model": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0},
    n_epochs=2, batch_size=64, learning_rate=0.01, device="cpu", n_threads=1, random_state=0,
)


def _table(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.integers(0, 5, n)})
    return X, np.digitize(X["a"], [-0.5, 0.5])


def test_a_class_without_weight_keeps_a_small_probability():
    X, y = _table()
    first = MasaClassifier(**_TINY).fit(X, y)
    known = y < 2
    n, counts = known.sum(), np.bincount(y[known])
    tuned = MasaClassifier(**_TINY).fit(X[known], y[known], init_model=first)
    want = np.array([*counts, 0.5]) / (n + 0.5)
    np.testing.assert_allclose(tuned.model_.log_prior.exp(), want, rtol=1e-5)

    ignored = MasaClassifier(**_TINY, class_weight={0: 1, 1: 1, 2: 0}).fit(X, y)
    binary = MasaClassifier(**_TINY, class_weight={False: 1, True: 0}).fit(X, y == 2)
    for est in (tuned, ignored, binary):
        assert (est.predict_proba(X)[:, -1] > 0).all()
