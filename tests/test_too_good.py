"""Warnings about judging a model on answers it has seen."""

import json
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
    assert "amount" in notices(lambda: mix(False, validation_fraction=0.25).fit(x, y))[0]


def test_one_integer_lost_in_float_conversion():
    from masamlp.utils.validation import check_target_column

    y = np.arange(60, dtype=float)
    x = y.astype(np.int64).reshape(-1, 1)
    y[-1], x[-1, 0] = 2**53, 2**53 + 1
    assert not notices(lambda: check_target_column(x, y, classifier=False))


def target_notices(x, y, classifier):
    from masamlp.utils.validation import check_target_column

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_target_column(x, y, classifier=classifier)
    assert all("target in X" in str(w.message) for w in caught), [str(w.message) for w in caught]
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("kinds", [("float32", "float64"), ("float64", "float32")])
def test_a_copy_in_another_precision(kinds):
    y = np.arange(90) / 7
    x = np.column_stack([np.arange(90) ** 2, y])
    assert len(target_notices(x.astype(kinds[0]), y.astype(kinds[1]), False)) == 1
    x[40, 1] += 0.01
    assert not target_notices(x.astype(kinds[0]), y.astype(kinds[1]), False)


@pytest.mark.parametrize("classifier", [False, True])
def test_columns_that_start_alike_are_not_read_whole(classifier, monkeypatch):
    y = np.where(np.arange(3000) < 1500, 0.0, 1.0 + np.arange(3000) % 2)
    x = np.zeros((3000, 50), dtype="float32")
    x[2000:, 1:] = 1
    sizes = []
    for owner, name in ((np, "array_equal"), (pd, "factorize")):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda a, *args, real=real, **kw: (
            sizes.append(len(a)), real(a, *args, **kw))[1])
    assert not target_notices(x, y, classifier)
    assert max(sizes) <= 50  # a few rows, or the types of the columns


def test_two_rows_of_a_rare_class_match_by_chance():
    y = (np.arange(60) % 30 == 7).astype(int)
    x = np.column_stack([y, np.arange(60)])
    assert not target_notices(x, y, True)
    y[20] = x[20, 0] = 1
    assert len(target_notices(x, y, True)) == 1


def test_names_in_the_message():
    y = np.arange(40) % 2
    x = pd.DataFrame(np.column_stack([y] * 8), columns=np.arange(8))
    message, = target_notices(x, y, True)
    assert "0, 1, 2, 3, 4 and 3 more" in message


def test_targets_and_tables_of_other_kinds():
    y = pd.Series(np.arange(60) % 3)
    x = pd.DataFrame(dict(a=y, b=np.arange(60)))
    assert len(target_notices(x, y.to_frame(), True)) == 1
    holes = x.assign(hole=pd.Series(["u", pd.NA] * 30, dtype=object),
                     day=pd.Timestamp("2026-01-01"))
    assert len(target_notices(holes, y, True)) == 1
    assert len(target_notices([[1, 0.5 * i] for i in range(60)], [0.5 * i for i in range(60)],
                              False)) == 1
    words = np.array([["a", "1"], ["b", "2"]] * 30)
    assert not target_notices(words, np.arange(60) / 7, False)
    ids = np.arange(60)
    assert not target_notices(pd.DataFrame({"id": ids}), ids * 2, True)  # all labels differ
    assert not target_notices(x, np.column_stack([y, y]), True)


def test_refit_rows_with_text_and_dates(tmp_path):
    rng = np.random.default_rng(5)
    x = pd.DataFrame(dict(
        number=rng.normal(size=120), count=rng.integers(9, size=120),
        text=rng.choice(["u", "v"], 120), group=pd.Categorical(rng.choice(["p", "q"], 120)),
        day=pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(120), unit="D"),
    ))
    y = x.number.to_numpy()
    model = mix(False).fit(x[:80], y[:80] + 1, eval_set=[(x[80:], y[80:] + 1)])
    assert len(notices(lambda: model.predict(x[80:]))) == 1
    for name, value in (("text", "v"), ("group", "q"), ("number", 0.0)):
        other = x[80:].copy()
        other.iloc[3, other.columns.get_loc(name)] = value
        if not other.equals(x[80:]):
            assert not notices(lambda table=other: model.predict(table))
    model.save_model(tmp_path / "mix")
    file = next((tmp_path / "mix").glob("*.json"))
    stored = json.loads(file.read_text())
    del stored["validation_mark"]  # as an earlier state without it
    file.write_text(json.dumps(stored))
    old = type(model).load_model(tmp_path / "mix")
    assert not notices(lambda: old.predict(x[80:]))


@pytest.mark.parametrize("change", [lambda x: x.to_numpy(), lambda x: x.astype("float32")])
def test_refit_rows_in_other_types(change):
    rng = np.random.default_rng(6)
    x = pd.DataFrame(dict(a=rng.normal(size=120), b=rng.integers(9, size=120), c=1e300))
    model = mix(False).fit(x[:80], x.a[:80] * 2, eval_set=[(x[80:], x.a[80:] * 2)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = change(x[80:])
    assert len(notices(lambda: model.predict(other))) == 1


def answers(x, y, classifier=True):
    from masamlp.utils.validation import check_target_column

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_target_column(x, y, classifier=classifier)
    return [str(w.message) for w in caught if "answer in X" in str(w.message)]


def test_answer_in_x():
    y = np.repeat(["yes", "no", "later"], 10)
    x = pd.DataFrame(dict(cancelled_on=np.where(y == "no", np.nan, np.arange(30)), copy=y))
    with pytest.warns(UserWarning, match="Possible answer in X") as caught:
        mlp.MasaClassifier(**SMALL).fit(x.drop(columns="copy"), y)
    assert sum("answer in X" in str(w.message) for w in caught) == 1
    blank = np.where(y == "no", None, "x")
    message, = answers(x.assign(**{c: blank for c in "abcdef"}, design=y == "no"), y)
    assert "'cancelled_on' is blank in exactly the rows where y is 'no'" in message
    assert "'a', 'b', 'c', 'd' and 2 more" in message
    assert "copy" not in message and "design" not in message
    rows = [[i if label == "yes" else "none"] for i, label in enumerate(y)]
    assert not answers(rows, y)
    message, = answers(rows, np.where(y == "yes", "yes", "no"))
    assert "X[:, 0] is 'none' in exactly the rows where y is 'no'" in message


def test_answer_for_a_common_amount():
    y = np.arange(201, dtype=float)
    y[:10] = 0
    x = pd.DataFrame(dict(refund=y * 2))
    assert not answers(x, y, False)
    assert not answers(x[:200], y[:200], False)
    x.loc[:9, "refund"] = np.nan
    assert not answers(x, y, False)
    message, = answers(x[:200], y[:200], False)
    assert "'refund' is blank in exactly the rows where y is 0.0" in message
    x.iloc[199, 0] = np.nan
    assert not answers(x[:200], y[:200], False)


@pytest.mark.parametrize("classifier", [True, False])
def test_answer_matches_whole_columns(classifier):
    rng = np.random.default_rng(13)
    for _ in range(160):
        y = rng.integers(rng.choice([2, 3, 6]), size=rng.integers(20, 90))
        classes, counts = np.unique(y, return_counts=True)
        x = rng.integers(1, rng.choice([2, 6]), size=len(y)).astype(float)
        mask = y == rng.choice(classes)
        x[mask if rng.integers(2) else ~mask] = rng.choice([0, np.nan])
        if rng.integers(2):
            x[-1] = 1
        if rng.integers(2):
            x = x.astype("float32" if np.isnan(x).any() else rng.choice(["bool", "uint8"]))
        codes = pd.factorize(x)[0]
        expected = any(
            np.array_equal(codes == code, side)
            for c in (classes if classifier else [classes[counts.argmax()]])
            if 10 <= (y == c).sum() <= len(y) - 10
            for side in (y == c, y != c)
            for code in np.unique(codes)
            if code == -1 or classifier and len(classes) == 2
        )
        if classifier and len(y) >= 30 and not np.isnan(x[0]) and np.array_equal(
            codes, pd.factorize(y)[0]
        ):
            expected = False  # named by the older warning
        table = np.tile(x[:, None], (1, len(y) + 1)) if rng.integers(2) else x[:, None]
        if rng.integers(2):
            table = pd.DataFrame(table).assign(text="a", half=0.5)
        assert bool(answers(table, y, classifier)) == expected


def test_answer_with_nullable_columns():
    y = np.repeat(["a", "b", "b"], 10)
    n = 2**53
    x = pd.DataFrame(dict(bad=[[i] for i in y], value=pd.array(
        [n] * 10 + [n + 1, None] * 10, dtype="Int64"
    )))
    x.columns = ["value", "value"]
    message, = answers(x, y)
    assert f"is {n} in exactly the rows where y is 'a'" in message


def test_answer_edges_and_text():
    y = np.repeat([0, 1], [11, 10])
    x = np.where(y[:, None] == 0, "x" * 60, "other")
    assert not answers(x[:-1], y[:-1])
    message, = answers(np.tile(x, (1, 6)), y)
    assert "x" * 26 + "..." in message and "and 1 more" in message
    y = np.repeat(np.arange(3), 20)
    for mask in (y == 1, y != 1):
        x = np.where(mask, np.nan, np.arange(60))
        x[[50, 30]] = x[[30, 50]]
        assert not answers(x[:, None], y)
    y = np.where(y == 1, 10.9, np.arange(60)).astype("float32")
    message, = answers(np.where(y[:, None] == 10.9, 1, np.nan), y, False)
    assert "y is not 10.9." in message


def test_zero_weight_hides_a_blank():
    y = np.arange(60) % 2
    x = np.where(y, np.arange(60), np.nan)[:, None]
    x[0] = 1
    with pytest.warns(UserWarning, match="is blank.* y is 0. Rows of weight 0 .* not counted. If"):
        mlp.MasaClassifier(**SMALL).fit(x, y, np.arange(60) > 0)
