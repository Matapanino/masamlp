"""Rows of pandas inputs are paired by position even when their labels disagree."""

import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_predict, train_test_split

import masamlp as mlp

SMALL = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=2,
             device="cpu", restore_best=True, random_state=1)


def notices(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    found = [w for w in caught if "matched by position" in str(w.message)]
    assert all(w.filename == __file__ and w.category is UserWarning for w in found)
    return [str(w.message) for w in found]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name", [
    "MasaClassifier", "MasaRegressor", "MasaSurvival", "CompetingRisks",
    "TreeMixClassifier", "TreeMixRegressor", "RealPackClassifier", "RealPackRegressor",
    "cross_fit",
])
def test_index_order(name, reverse):
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(120, 3)), columns=list("abc"))
    valid = X.iloc[80:]
    X = X.iloc[:80]
    if reverse:
        X = X.iloc[::-1]
        valid = valid.iloc[::-1]
    survival = name in ("MasaSurvival", "CompetingRisks")

    def target(start, stop):
        rows = np.arange(start, stop)
        if survival:
            return pd.DataFrame(dict(time=rows % 13 + 1,
                                     event=rows % (3 if name == "CompetingRisks" else 2)),
                                index=rows)
        return pd.Series(rows % 2, index=rows)

    y, yv = target(0, 80), target(80, 120)
    w = pd.Series(np.arange(120) + 1)
    weight = w.iloc[:80]
    pairs = [(valid, yv)] if survival else [(valid, yv, w.iloc[80:])]
    if name == "cross_fit":
        groups = pd.Series(np.arange(80) // 4)
        messages = notices(lambda: mlp.cross_fit(
            mlp.MasaRegressor(**SMALL), X, y, sample_weight=weight, cv=2, groups=groups
        ))
        assert len(messages) == 3 * reverse
        if reverse:
            assert any("groups" in m for m in messages)
        return
    cls = getattr(mlp, name)
    if name.startswith("TreeMix"):
        pytest.importorskip("lightgbm")
        model = cls(network_params={"n_epochs": 8}, tree_params={"n_estimators": 2},
                    device="cpu", xrfm=False)
    elif name.startswith("RealPack"):
        base = mlp.MasaClassifier if name.endswith("Classifier") else mlp.MasaRegressor
        model = cls(estimator=base(**SMALL), n_members=2, top_k=1, member_params=[{}, {}])
    elif name == "CompetingRisks":
        model = cls(mlp.MasaSurvival(**SMALL), [1, 2])
    else:
        model = cls(**SMALL)
    messages = notices(lambda: model.fit(X, y, weight, eval_set=pairs))
    assert len(messages) == (3 if survival else 4) * reverse
    if reverse:
        assert any("X and y" in m and "y = y.loc[X.index]" in m
                   and "y = y.set_axis(X.index)" in m and "by position" in m for m in messages)
        assert any("X and sample_weight" in m for m in messages)
        assert any("eval_set[0]" in m and "y_valid" in m for m in messages)
        if not survival:
            assert any("eval_set[0]" in m and "sample_weight_valid" in m for m in messages)
    if not name.startswith("TreeMix"):
        assert len(notices(lambda: model.refit(X, y, weight))) == 2 * reverse


def test_positional_predictions_and_multiple_eval_sets():
    X = pd.DataFrame({"a": np.arange(120)})
    y = pd.Series(np.sin(X.a)).iloc[::-1]
    model = mlp.MasaRegressor(**SMALL)
    sets = [(X, y), (X, y)]
    messages = notices(lambda: model.fit(X, y, eval_set=sets))
    assert len(messages) == 3
    assert any("eval_set[1]" in m for m in messages)
    expected = model.predict(X)
    assert not notices(lambda: model.fit(X, y.to_numpy(), eval_set=[(X, y.to_numpy())] * 2))
    np.testing.assert_array_equal(model.predict(X), expected)


def test_only_unique_permutations_warn():
    model = mlp.MasaRegressor(**{**SMALL, "restore_best": False})
    X = pd.DataFrame({"a": range(4)})
    y = pd.Series(range(4))
    for left, right in [
        ([1, 2, 3, 4], [0, 1, 2, 3]),
        ([1, 2, 2, 3], [2, 1, 3, 2]),
        ([0, 1, 2, 3], [1, 1, 2, 3]),
        ([1, 1, 2, 3], [0, 1, 2, 3]),
        (range(4), np.arange(4)),
        (pd.CategoricalIndex(range(4), categories=range(5)), pd.CategoricalIndex(range(4))),
        (pd.date_range("2020", periods=4), pd.date_range("2020", periods=4).astype(str)[::-1]),
        (range(4), pd.IntervalIndex.from_breaks(range(-1, 4))),
    ]:
        assert not notices(partial(model.fit, X.set_axis(left), y.set_axis(right)))
    assert not notices(lambda: model.fit(X.to_numpy(), y.iloc[::-1]))


def test_survival_tuple():
    X = pd.DataFrame({"a": range(80)})
    time = pd.Series(np.arange(80) + 1).iloc[::-1]
    event = pd.Series(np.arange(80) % 2)
    model = mlp.MasaSurvival(**{**SMALL, "restore_best": False})
    messages = notices(lambda: model.fit(X, (time, event)))
    assert len(messages) == 1 and "time" in messages[0]


def regressor():
    return mlp.MasaRegressor(**{**SMALL, "restore_best": False})


def shuffled(n=300):
    X = pd.DataFrame({"a": np.arange(n) / n})
    return X.sample(frac=1, random_state=0), pd.Series(np.arange(n) / n)


@pytest.mark.parametrize("test_size", [0.25, 0.5])
def test_a_table_that_was_split_after_only_one_was_shuffled(test_size):
    X, y = shuffled()
    X, _, y, _ = train_test_split(X, y, test_size=test_size, random_state=1)
    (message,) = notices(lambda: regressor().fit(X, y))
    assert "before you split" in message and ".loc" not in message


def test_folds_of_scikit_learn_after_only_one_was_shuffled():
    X, y = shuffled()
    with pytest.warns(UserWarning, match="before you split"):  # raised inside scikit-learn
        cross_val_predict(regressor(), X, y, cv=3)


@pytest.mark.parametrize("dates", [False, True])
def test_the_next_row_as_target_is_no_mistake(dates):
    X = pd.DataFrame({"a": range(60)})
    if dates:
        X.index = pd.date_range("2024", periods=60)
    for lag in (1, 7):
        assert not notices(lambda lag=lag: regressor().fit(X[:-lag], X.a[lag:]))
        assert not notices(lambda lag=lag: regressor().fit(X[lag:], X.a[:-lag]))


def test_a_new_index_for_one_part_of_a_table_is_no_mistake():
    X, _ = shuffled()
    y = X.a
    X, _, y, _ = train_test_split(X, y, random_state=1)
    assert not notices(lambda: regressor().fit(X, y))
    assert not notices(lambda: regressor().fit(X, y.reset_index(drop=True)))
    assert not notices(lambda: regressor().fit(X.reset_index(drop=True), y))
    other = y.set_axis(y.index[::-1] + 250)  # few labels in common
    assert not notices(lambda: regressor().fit(X, other))


def test_without_an_index_of_x_the_others_are_compared():
    X = np.arange(80.0)[:, None]
    y = pd.Series(np.arange(80) % 2)
    (message,) = notices(lambda: regressor().fit(X, y, (y + 1)[::-1]))
    assert message.startswith("y and sample_weight")
    assert "sample_weight = sample_weight.loc[y.index]" in message
    model = mlp.MasaSurvival(**{**SMALL, "restore_best": False})
    (message,) = notices(lambda: model.fit(X, ((y + 1)[::-1], y)))
    assert message.startswith("time and event")
