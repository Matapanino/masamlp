"""Warnings about judging a model on answers it has seen."""

import pickle
import warnings
from decimal import Decimal
from functools import partial

import numpy as np
import pandas as pd
import pytest

import masamlp as mlp

SMALL = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=2, device="cpu")


def notices(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    found = [w for w in caught if "validation_scores_" in str(w.message)
             or "target in X" in str(w.message)]
    assert all(w.filename == __file__ and w.category is UserWarning for w in found)
    return [str(w.message) for w in found]


def mix(classifier, **params):
    pytest.importorskip("lightgbm")
    kind = mlp.TreeMixClassifier if classifier else mlp.TreeMixRegressor
    return kind(network_params={"n_epochs": 8, "model_params": {"hidden_sizes": [8]}},
                tree_params={"n_estimators": 3}, device="cpu", xrfm=False, **params)


@pytest.mark.parametrize("table", ["pandas", "numpy", "polars"])
@pytest.mark.parametrize("classifier", [False, True])
def test_refit_rows(table, classifier, tmp_path):
    x = np.random.default_rng(3).normal(size=(120, 3))
    y = (x[:, 0] > 0).astype(int) if classifier else x[:, 0] + x[:, 1]
    convert = {"pandas": pd.DataFrame, "numpy": np.asarray}.get(table)
    if table == "polars":
        convert = pytest.importorskip("polars").DataFrame
    train, valid = convert(x[:80]), convert(x[80:])
    model = mix(classifier)
    assert not notices(lambda: model.fit(train, y[:80], eval_set=[(valid, y[80:])]))
    assert not notices(lambda: model.predict(train))
    assert not notices(lambda: model.predict(valid[:39]))
    assert not notices(lambda: model.predict(convert(x[80:][::-1].copy())))
    assert not notices(lambda: model.predict(convert(x[:40])))
    assert len(notices(lambda: model.predict(x[80:].copy()))) == 1
    model.save_model(tmp_path / "mix")
    for fitted in (model, type(model).load_model(tmp_path / "mix"),
                   pickle.loads(pickle.dumps(model))):
        assert len(notices(partial(fitted.predict, valid))) == 1
        assert len(notices(partial(fitted.score, valid, y[80:]))) == 1
        if classifier:
            assert len(notices(partial(fitted.predict_proba, valid))) == 1


def test_fraction_clears_mark():
    x = np.random.default_rng(3).normal(size=(120, 3))
    y = x.sum(axis=1)
    model = mix(False, validation_fraction=0.25)
    model.fit(x[:90], y[:90], eval_set=[(x[90:], y[90:])])
    model.fit(x, y)
    assert not notices(lambda: model.predict(x[90:]))


@pytest.mark.parametrize("name", [
    "MasaClassifier", "MasaRegressor", "TreeMixClassifier", "TreeMixRegressor",
    "RealPackClassifier", "RealPackRegressor", "cross_fit",
])
def test_target_in_x(name):
    classifier = name.endswith("Classifier") or name == "cross_fit"
    rows = np.arange(90)
    y = np.where(rows % 2, "yes", "no") if classifier else rows + 0.5
    x = pd.DataFrame(dict(other=rows ** 2, answer=rows % 2 if classifier else y))
    base = (mlp.MasaClassifier if classifier else mlp.MasaRegressor)(**SMALL)
    if name == "cross_fit":
        messages = notices(lambda: mlp.cross_fit(base, x[:30], y[:30], cv=2))
    else:
        model = base
        if name.startswith("TreeMix"):
            model = mix(classifier)
        if name.startswith("RealPack"):
            model = getattr(mlp, name)(estimator=base, n_members=2, top_k=1, member_params=[{}, {}])
        messages = notices(lambda: model.fit(x[:60], y[:60], eval_set=[(x[60:], y[60:])]))
    assert len(messages) == 1 and "answer" in messages[0]


def test_labels_and_tables():
    y = np.where(np.arange(30) % 2, "yes", "no")
    x = pd.DataFrame(dict(label=pd.Categorical(y)))
    model = mlp.MasaClassifier(**SMALL)
    for table in [x, x.to_numpy(), x.to_numpy().tolist()]:
        assert len(notices(partial(model.fit, table, y))) == 1


@pytest.mark.parametrize("classifier", [True, False])
def test_only_exact_matches(classifier):
    model = (mlp.MasaClassifier if classifier else mlp.MasaRegressor)(**SMALL)
    y = np.arange(60) % 2
    x = np.column_stack([y, np.arange(60)]).astype(float)
    assert not notices(lambda: model.fit(x[:29], y[:29]))
    assert len(notices(lambda: model.fit(x, y))) == 1
    for value in (0, np.nan, 2):
        x[-1, 0] = value
        assert not notices(lambda: model.fit(x, y))
    if not classifier:
        assert not notices(lambda: model.fit(np.ones_like(x), np.ones(len(y))))


def test_other_columns_and_survival():
    y = np.arange(60) + 1
    x = pd.DataFrame(dict(lists=[[i] for i in y], dates=pd.date_range("2000", periods=60),
                          price=list(map(Decimal, map(int, y)))))
    from masamlp.utils.validation import check_target_column

    assert "price" in notices(lambda: check_target_column(x, y, classifier=False))[0]
    assert not notices(lambda: mlp.MasaSurvival(**SMALL).fit(
        x[["price"]].astype(float), (y, y % 2)
    ))


def test_one_different_row_outside_a_fold():
    y = np.arange(90) % 3
    x = np.column_stack([y, np.arange(90)])
    x[-1, 0] = 0
    assert not notices(lambda: mlp.cross_fit(mlp.MasaClassifier(**SMALL), x, y, cv=3))


def test_arrow_labels():
    pa = pytest.importorskip("pyarrow")
    y = np.arange(60) % 3
    x = pa.table({"code": np.array(["a", "b", "c"])[y]})
    assert "code" in notices(lambda: mlp.MasaClassifier(**SMALL).fit(x, y))[0]


def test_original_validation_rows_before_zero_weights_are_removed():
    x = np.random.default_rng(4).normal(size=(120, 3))
    y = x.sum(axis=1)
    w = np.ones(len(x))
    w[-1] = 0
    model = mix(False).fit(x[:80], y[:80], w[:80], eval_set=[(x[80:], y[80:], w[80:])])
    assert len(notices(lambda: model.predict(x[80:]))) == 1
    assert not notices(lambda: model.predict(x[80:-1]))
    del model._validation_mark
    assert not notices(lambda: model.predict(x[80:]))


def test_decimal_target_before_conversion_to_float():
    y = [Decimal(i) / 10 for i in range(60)]
    x = pd.DataFrame({"amount": y})
    assert "amount" in notices(lambda: mlp.MasaRegressor(**SMALL).fit(x, y))[0]


def test_one_integer_lost_in_float_conversion():
    from masamlp.utils.validation import check_target_column

    y = np.arange(60, dtype=float)
    x = y.astype(np.int64).reshape(-1, 1)
    y[-1], x[-1, 0] = 2**53, 2**53 + 1
    assert not notices(lambda: check_target_column(x, y, classifier=False))
