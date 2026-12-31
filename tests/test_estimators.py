from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

from conftest import ALL_MODELS, TINY_PARAMS, TRAIN_KWARGS
from masamlp import cross_fit
from masamlp.classifier import MasaClassifier
from masamlp.generative import sample
from masamlp.regressor import MasaRegressor


@pytest.mark.parametrize("name", ALL_MODELS)
def test_regression_beats_mean_baseline(name, reg_data):
    X, y, X_test, y_test = reg_data
    m = MasaRegressor(
        model=name, model_params=dict(TINY_PARAMS[name]), n_epochs=40,
        device="cpu", random_state=0, **TRAIN_KWARGS.get(name, {}),
    ).fit(X, y)
    rmse = float(np.sqrt(np.mean((m.predict(X_test) - y_test) ** 2)))
    baseline = float(np.sqrt(np.mean((y_test - y.mean()) ** 2)))
    assert rmse < 0.8 * baseline, f"{name}: rmse {rmse:.3f} vs baseline {baseline:.3f}"


@pytest.mark.parametrize("name", ALL_MODELS)
def test_binary_classification_beats_prior(name, clf_data):
    X, y, X_test, y_test = clf_data
    m = MasaClassifier(
        model=name, model_params=dict(TINY_PARAMS[name]), n_epochs=40,
        device="cpu", random_state=0, **TRAIN_KWARGS.get(name, {}),
    ).fit(X, y)
    acc = float((m.predict(X_test) == y_test).mean())
    assert acc > 0.8, f"{name}: accuracy {acc:.3f}"
    proba = m.predict_proba(X_test)
    assert proba.shape == (len(y_test), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_multiclass(multiclass_data):
    X, y, X_test, y_test = multiclass_data
    m = MasaClassifier(n_epochs=40, device="cpu", random_state=0,
                       model_params={"d": 32, "n_blocks": 1}).fit(X, y)
    assert m.predict_proba(X_test).shape == (len(y_test), 3)
    assert (m.predict(X_test) == y_test).mean() > 0.7
    assert m.evals_result_ == {}


@pytest.mark.parametrize("kind", [MasaClassifier, MasaRegressor])
@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, pd.NaT])
@pytest.mark.parametrize("validation", [False, True])
def test_missing_object_target(kind, missing, validation):
    X, y = np.arange(8)[:, None], np.arange(8) % 2
    bad = pd.Series([0, 1, missing, 0] * 2, dtype=object)
    model = kind(device="cpu", n_epochs=1)
    with pytest.raises(ValueError, match="y.*missing"):
        if validation:
            model.fit(X, y, eval_set=[(X, bad)])
        else:
            model.fit(X, bad)


@pytest.mark.parametrize("kind", [MasaClassifier, MasaRegressor])
@pytest.mark.parametrize("method", ["fit", "eval_set", "predict", "score"])
def test_zero_rows(kind, method):
    X, y = pd.DataFrame({"x": range(8)}), np.arange(8) % 2
    model = kind(device="cpu", n_epochs=1)
    if method in ("predict", "score"):
        model.fit(X, y)
    with pytest.raises(ValueError, match="at least one row"):
        if method == "fit":
            model.fit(X[:0], y[:0])
        elif method == "eval_set":
            model.fit(X, y, eval_set=[(X, y), (X[:0], y[:0])])
        elif method == "predict":
            model.predict(X[:0])
        else:
            model.score(X[:0], y[:0])


@pytest.mark.parametrize("table, message", [
    (None, "X must be 2-D"), (3.0, "X must be 2-D"),
    (scipy.sparse.eye(8, format="csr"), "sparse input is not supported"),
])  # fmt: skip
def test_what_is_no_table(table, message):
    X, y = np.arange(8)[:, None], np.arange(8) % 2
    model = MasaClassifier(device="cpu", n_epochs=1)
    with pytest.raises(ValueError, match=message):
        model.fit(table, y)
    with pytest.raises(ValueError, match=message):
        model.fit(X, y).predict(table)


def test_string_class_labels(clf_data):
    X, y, X_test, _ = clf_data
    labels = np.array(["neg", "pos"])[y]
    m = MasaClassifier(n_epochs=10, device="cpu", model_params={"d": 32, "n_blocks": 1})
    m.fit(X, labels)
    assert set(m.classes_) == {"neg", "pos"}
    assert set(m.predict(X_test)) <= {"neg", "pos"}


@pytest.mark.parametrize("train,valid", [(2, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("second", [False, True])
def test_eval_output_count(train, valid, second):
    X = np.arange(10)[:, None]
    y = np.column_stack([X % 2, X % 3, X % 4])
    pairs = [(X[:2], y[:2, :train])] if second else []
    pairs.append((X[8:], y[8:, :valid].squeeze()))
    with pytest.raises(ValueError, match=rf"eval_set.*{valid} output.*{train}"):
        MasaRegressor(n_epochs=1, device="cpu").fit(X[:8], y[:8, :train], eval_set=pairs)


def test_one_output_accepts_a_column_vector():
    X = np.arange(10)[:, None]
    MasaRegressor(n_epochs=1, device="cpu").fit(X[:8], X[:8, 0], eval_set=[(X[8:], X[8:])])


def test_multioutput_regression(rng):
    X = rng.normal(size=(400, 5))
    Y = np.stack([X[:, 0] * 2, -X[:, 1] + X[:, 2]], axis=1) + rng.normal(0, 0.1, (400, 2))
    m = MasaRegressor(n_epochs=40, device="cpu", random_state=0,
                      model_params={"d": 32, "n_blocks": 1}).fit(X[:300], Y[:300])
    pred = m.predict(X[300:])
    assert pred.shape == (100, 2)
    rmse = float(np.sqrt(np.mean((pred - Y[300:]) ** 2)))
    baseline = float(np.sqrt(np.mean((Y[300:] - Y[:300].mean(axis=0)) ** 2)))
    assert rmse < 0.8 * baseline


def test_mixed_dataframe_with_categoricals(mixed_df):
    df, y = mixed_df
    m = MasaRegressor(n_epochs=40, device="cpu", random_state=0,
                      model_params={"d": 32, "n_blocks": 1}).fit(df, y)
    rmse = float(np.sqrt(np.mean((m.predict(df) - y) ** 2)))
    baseline = float(y.std())
    assert rmse < 0.5 * baseline  # the categorical carries most signal
    assert list(m.feature_names_in_) == ["num1", "num2", "cat"]


def test_class_weight_balanced_helps_minority(rng):
    X = rng.normal(size=(600, 4))
    margin = X[:, 0] + 0.2 * rng.normal(size=600)
    y = (margin > 1.1).astype(int)  # rare positive class
    kwargs = dict(n_epochs=30, device="cpu", random_state=0,
                  model_params={"d": 32, "n_blocks": 1})
    m_plain = MasaClassifier(**kwargs).fit(X, y)
    m_bal = MasaClassifier(class_weight="balanced", **kwargs).fit(X, y)
    recall_plain = (m_plain.predict(X)[y == 1] == 1).mean()
    recall_bal = (m_bal.predict(X)[y == 1] == 1).mean()
    assert recall_bal >= recall_plain


def test_class_weight_dict_and_validation(clf_data):
    X, y, _, _ = clf_data
    m = MasaClassifier(class_weight={0: 1.0, 1: 5.0}, n_epochs=5, device="cpu",
                       model_params={"d": 32, "n_blocks": 1})
    m.fit(X, y)
    bad = MasaClassifier(class_weight={99: 1.0}, n_epochs=2, device="cpu")
    with pytest.raises(ValueError, match="training label"):
        bad.fit(X, y)


def test_eval_set_with_unseen_label_raises(clf_data):
    X, y, X_val, y_val = clf_data
    m = MasaClassifier(n_epochs=2, device="cpu", model_params={"d": 32, "n_blocks": 1})
    with pytest.raises(ValueError, match="labels"):
        m.fit(X, y, eval_set=[(X_val, y_val + 5)])


def test_label_smoothing_runs(clf_data):
    X, y, _, _ = clf_data
    m = MasaClassifier(label_smoothing=0.1, n_epochs=5, device="cpu",
                       model_params={"d": 32, "n_blocks": 1}).fit(X, y)
    assert np.isfinite(m.predict_proba(X)).all()


def test_quantile_objective_shifts_predictions(reg_data):
    from masamlp.core.objectives import Quantile

    X, y, X_test, _ = reg_data
    kwargs = dict(n_epochs=40, device="cpu", random_state=0,
                  model_params={"d": 32, "n_blocks": 1})
    m_hi = MasaRegressor(objective=Quantile(alpha=0.9), **kwargs).fit(X, y)
    m_lo = MasaRegressor(objective=Quantile(alpha=0.1), **kwargs).fit(X, y)
    assert m_hi.predict(X_test).mean() > m_lo.predict(X_test).mean()


def test_poisson_objective_skips_standardization_and_predicts_positive(rng):
    X = rng.normal(size=(300, 4))
    y = rng.poisson(np.exp(0.5 * X[:, 0] + 0.2))
    m = MasaRegressor(objective="poisson", n_epochs=20, device="cpu",
                      model_params={"d": 32, "n_blocks": 1}).fit(X, y)
    assert m.target_mean_ is None  # log-link: no target standardization
    assert (m.predict(X) >= 0).all()


def test_num_embedding_options(reg_data):
    X, y, X_test, y_test = reg_data
    for mode in ("plr", "periodic"):
        m = MasaRegressor(num_embedding=mode, n_epochs=20, device="cpu", random_state=0,
                          model_params={"d": 32, "n_blocks": 1}).fit(X, y)
        assert np.isfinite(m.predict(X_test)).all()


def test_eval_batch_size_reaches_training_eval_and_predict(monkeypatch, reg_data):
    import masamlp.core.trainer as trainer_mod
    import masamlp.sklearn as sklearn_mod

    X, y, X_val, y_val = reg_data
    seen: list[int] = []
    orig = trainer_mod.predict_transformed

    def spy(model, data, transform, batch_size=8192, **options):
        seen.append(batch_size)
        return orig(model, data, transform, batch_size, **options)

    monkeypatch.setattr(trainer_mod, "predict_transformed", spy)
    monkeypatch.setattr(sklearn_mod, "predict_transformed", spy)
    m = MasaRegressor(n_epochs=2, eval_batch_size=64, device="cpu", random_state=0,
                      model_params={"d": 32, "n_blocks": 1})
    m.fit(X, y, eval_set=[(X_val, y_val)])  # per-epoch eval batches
    m.predict(X_val)  # inference batches
    assert seen and set(seen) == {64}


FAST = dict(n_epochs=1, device="cpu", random_state=0)


def test_gnn_finds_the_same_neighbours():
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 40, 600)
    x = pd.DataFrame({"key": (101 + keys) / 10, "v": rng.normal(size=len(keys))})
    y = rng.normal(size=40)[keys] * 3 + x.v > 0
    model = MasaClassifier(model="gnn", numeric_scaler="standard", **FAST).fit(x, y)
    assert model.model_.connections()
    new = x.assign(key=x.key.astype("float32"))
    np.testing.assert_array_equal(model.predict_proba(x), model.predict_proba(new))


def test_sample_fills_object_gaps():
    x = pd.DataFrame({"a": np.arange(40.)})
    model = MasaClassifier(model="gpt", **FAST).fit(x, x.a > 20)
    given = pd.DataFrame({"a": pd.Series([1., pd.NA], dtype=object)})
    assert sample(model, 2, given=given).a.notna().all()


def test_sample_takes_one_label():
    x = np.arange(40.)[:, None]
    model = MasaClassifier(model="gpt", **FAST).fit(x, x[:, 0] > 20)
    with pytest.raises(ValueError, match="one label"):
        sample(model, 3, label=np.array([1, 0, 1]))


@pytest.mark.parametrize("what", ["y", "sample_weight"])
def test_masked_labels_and_weights(what):
    x = np.arange(40.)[:, None]
    data = dict(y=np.arange(40) % 2, sample_weight=np.ones(40))
    data[what] = np.ma.array(data[what], mask=x[:, 0] == 1)
    with pytest.raises(ValueError, match="missing|NaN|finite"):
        MasaClassifier(**FAST).fit(x, **data)


@pytest.mark.parametrize("labels", [["a", np.nan, "b"], ("a", np.nan, "b"), [1, "a", 1],
                                   pd.Series([1, "a", 1], dtype=object)])
def test_invalid_labels(labels):
    message = "y contains missing labels" if pd.isna(labels[1]) else "numbers and text"
    with pytest.raises(ValueError, match=message):
        MasaClassifier(**FAST).fit(np.arange(3)[:, None], labels)


@pytest.mark.parametrize("where", ["train", "eval", "folds"])
def test_regression_refuses_times(where):
    x = np.arange(40.)[:, None]
    y = pd.to_timedelta(x[:, 0], "h")
    est = MasaRegressor(**FAST)
    with pytest.raises(ValueError, match="dates or durations"):
        if where == "folds":
            cross_fit(est, x, y, cv=2)
        elif where == "eval":
            est.fit(x, x[:, 0], eval_set=[(x, y)])
        else:
            est.fit(x, pd.Timestamp("2024") + y)


def test_object_targets_of_numbers():
    x = np.arange(40.)[:, None]
    y = np.array([Decimal(str(v)) for v in x[:, 0]])
    a, b = MasaRegressor(**FAST).fit(x, y), MasaRegressor(**FAST).fit(x, y.astype(float))
    np.testing.assert_array_equal(a.predict(x), b.predict(x))
    with pytest.raises(ValueError, match="astype"):
        a.fit(x, y.astype(str).astype(object))


def test_lazy_table():
    class Lazy:
        def collect(self):
            return None

    with pytest.raises(ValueError, match="collect"):
        MasaRegressor(**FAST).fit(Lazy(), [1, 2])


def test_fold_seeds_leave_the_caller_alone():
    seed = np.array(3)
    x = np.arange(40.)[:, None]
    cross_fit(MasaRegressor(n_epochs=1, device="cpu", random_state=seed), x, x[:, 0], cv=2)
    assert seed == 3


def test_non_integer_seed():
    with pytest.raises(ValueError, match="random_state"):
        MasaRegressor(device="cpu", random_state=3.).fit([[1], [2]], [1, 2])


@pytest.mark.parametrize("folds", [True, False])
def test_masks_are_kept_when_rows_are_taken(folds):
    x = np.arange(320.).reshape(160, 2)
    masked = np.ma.array(x, mask=x % 5 == 0)
    y = x[:, 0]

    def predict(table):
        est = MasaRegressor(**FAST, restore_best=True, validation_fraction=.25)
        fitted = cross_fit(est, table, y, cv=2) if folds else est.fit(table, y)
        return fitted.predict(x)

    np.testing.assert_array_equal(predict(masked), predict(masked.filled(np.nan)))
