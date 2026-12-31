"""Weights on explicit and automatically held-out validation rows."""

import warnings
from functools import partial

import numpy as np
import pytest
from sklearn import metrics
from sklearn.base import clone

import masamlp as mlp
from masamlp.core.metrics import BaseMetric, Pinball, get_metric

NET = dict(model="realmlp", model_params={"hidden_sizes": [12]}, n_epochs=8,
           learning_rate=.05, device="cpu", random_state=7)


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("integer", [False, True])
def test_classification_metrics(classes, integer):
    y = np.arange(9) % classes
    p = np.array([[.2, .6, .2], [.5, .3, .2], [.2, .3, .5]] * 3)
    p[1] = p[0]
    if classes == 2:
        p = p[:, 1]
    w = np.array([1, 2, 0, 2, 1, 2, 0, 1, 2])
    if not integer:
        w = w * np.linspace(.3, 2, len(y))
    labels = p.argmax(1) if classes == 3 else p > .5
    for name, fn, values in [
        ("logloss", metrics.log_loss, p),
        ("multi_logloss", metrics.log_loss, p),
        ("accuracy", metrics.accuracy_score, labels),
        ("balanced_accuracy", metrics.balanced_accuracy_score, labels),
        ("auc", partial(metrics.roc_auc_score, multi_class="ovr"), p),
    ]:
        score = get_metric(name)(y, p, sample_weight=w)
        assert score == pytest.approx(fn(y, values, sample_weight=w), abs=1e-12)
        if integer:
            rows = np.repeat(np.arange(len(y)), w)
            assert score == pytest.approx(get_metric(name)(y[rows], p[rows]), abs=1e-12)


@pytest.mark.parametrize("name", ["logloss", "multi_logloss"])
@pytest.mark.parametrize("columns", [1, 2, 3])
def test_doubled_rows_of_a_sure_and_wrong_prediction(name, columns):
    y = np.array([0, 1, 1])
    p = np.float32([[1e-9, 1], [1, 1e-10], [0, 1]])
    p = p[:, 1] if columns == 1 else np.c_[p, np.zeros(3, "f")][:, :columns]
    score = get_metric(name)
    np.testing.assert_allclose(score(y, p, sample_weight=np.array([2, 1, 3])),
                               score(y.repeat([2, 1, 3]), p.repeat([2, 1, 3], axis=0)), rtol=1e-12)


def test_class_with_zero_weight_is_absent():
    y = np.array([0, 1, 2, 1])
    p = np.array([[.8, .1, .1], [.2, .6, .2], [.2, .7, .1], [.7, .1, .2]])
    for name in ("balanced_accuracy", "auc"):
        metric = get_metric(name)
        assert metric(y, p, sample_weight=[1, 1, 0, 1]) == metric(y[y != 2], p[y != 2])


@pytest.mark.parametrize("metric,fn", [
    (get_metric("rmse"), metrics.mean_squared_error),
    (get_metric("mae"), metrics.mean_absolute_error),
    (Pinball(.2), partial(metrics.mean_pinball_loss, alpha=.2)),
])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pooled_targets(metric, fn, dtype):
    y = np.arange(12, dtype=dtype).reshape(6, 2)
    p = y ** 2 / 7
    w = np.array([.7, 0, 2, 1, 1.1, .5])
    expected = fn(y, p, sample_weight=w)
    if metric.name == "rmse":
        expected = np.sqrt(expected)
    assert metric(y, p, sample_weight=w) == pytest.approx(expected, rel=np.finfo(dtype).eps * 4)


@pytest.mark.parametrize("bad", [np.ones((100, 1)), [1], [-1] * 100, [np.inf] * 100, [0] * 100])
def test_invalid_weights_name_the_table(reg_data, bad):
    x, y, u, v = reg_data
    with pytest.raises(ValueError, match=r"eval_set\[1\]"):
        mlp.MasaRegressor(**NET).fit(x, y, eval_set=[(u, v), (u, v, bad)])


def test_uniform_weights_are_a_pair(reg_data):
    x, y, u, v = reg_data
    a, b = [mlp.MasaRegressor(**NET, restore_best=True).fit(x, y, eval_set=[entry])
            for entry in [(u, v), (u, v, np.full(len(v), .3))]]
    assert a.evals_result_ == b.evals_result_
    np.testing.assert_array_equal(a.predict(u), b.predict(u))


@pytest.mark.parametrize("options", [{}, dict(n_ens=2, ens_mode="vectorized",
                                               epoch_selection="ensemble")])
def test_epoch_matches_doubled_rows(reg_data, options):
    x, y, u, v = reg_data
    w = np.where(v > 0, 2, 1)
    rows = np.repeat(np.arange(len(v)), w)
    a, b = [mlp.MasaRegressor(**NET, **options, early_stopping_rounds=2)
            .fit(x, y, eval_set=[entry]) for entry in [(u, v, w), (u[rows], v[rows])]]
    assert a.best_iterations_ == b.best_iterations_
    np.testing.assert_allclose(a.best_scores_, b.best_scores_, rtol=1e-6)
    for left, right in zip(a.member_evals_results_, b.member_evals_results_, strict=True):
        np.testing.assert_allclose(left["valid_0"]["rmse"], right["valid_0"]["rmse"], rtol=1e-6)


def test_weights_change_epoch_and_snapshots(reg_data):
    x, y, u, v = reg_data
    u = np.vstack([u, u])
    v = np.r_[v, -v]
    w = np.repeat([100, 1], len(v) // 2)
    a, b = [mlp.MasaRegressor(**NET, snapshots=[1, 4, 8], restore_best=True)
            .fit(x, y, eval_set=[(u, v, weight)]) for weight in (w, w[::-1])]
    assert a.best_iteration_ != b.best_iteration_
    assert a.snapshot_weights_ != b.snapshot_weights_


def test_zero_weight_rows_do_not_define_auc_or_count(reg_data):
    x, y, u, v = reg_data
    w = (v > 0).astype(float)
    with pytest.raises(ValueError, match="auc.*single class"):
        mlp.MasaClassifier(**NET, eval_metric="auc", restore_best=True).fit(
            x, y > 0, eval_set=[(u, v > 0, w)])
    with pytest.warns(UserWarning, match="only 3 rows"):
        mlp.MasaRegressor(**NET, restore_best=True).fit(
            x, y, eval_set=[(u, v, np.arange(len(v)) < 3)])


def test_partial_and_two_sets(reg_data):
    x, y, u, v = reg_data
    w = np.linspace(.1, 2, len(v))
    fn = partial(metrics.mean_pinball_loss, alpha=.2)
    model = mlp.MasaRegressor(**NET, eval_metric=mlp.make_metric(fn, "loss", True))
    model.fit(x, y, eval_set=[(u, v, w), (u, v, w[::-1])])
    for i, weight in enumerate([w, w[::-1]]):
        expected = fn(v, model.predict(u), sample_weight=weight)
        assert model.evals_result_[f"valid_{i}"]["loss"][-1] == pytest.approx(expected)


class Legacy(BaseMetric):
    name = "legacy"

    def __call__(self, y_true, y_pred):
        return 0.


@pytest.mark.parametrize("metric", [Legacy(), mlp.make_metric(lambda y, p: 0., "legacy", True)])
def test_legacy_metric_refused_before_training(reg_data, metric):
    x, y, u, v = reg_data
    model = mlp.MasaRegressor(**NET, eval_metric=["mae", metric])
    model.fit(x, y, eval_set=[(u, v, None)])
    with pytest.raises(ValueError, match="legacy.*sample_weight"):
        model.fit(x, y, eval_set=[(u, v, np.arange(len(v)))],
                  callbacks=[lambda info: pytest.fail("trained")])


def test_checkpoint_checks_eval_weight(reg_data, tmp_path):
    x, y, u, v = reg_data
    w = np.arange(1, len(v) + 1)
    model = mlp.MasaRegressor(**NET)
    model.fit(x, y, eval_set=[(u, v, w)], checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="another fit"):
        model.fit(x, y, eval_set=[(u, v, w[::-1])], checkpoint_dir=tmp_path)


def test_xrfm_evaluates_with_weights(reg_data):
    x, y, u, v = reg_data
    w = np.linspace(.1, 2, len(v))
    model = mlp.MasaRegressor(**mlp.xrfm_params(), device="cpu",
                              model_params=dict(n_rounds=0, max_centers=64))
    model.fit(x, y, eval_set=[(u, v, w)])
    expected = np.sqrt(metrics.mean_squared_error(v, model.predict(u), sample_weight=w))
    assert model.evals_result_["valid_0"]["rmse"] == pytest.approx([expected])


@pytest.mark.parametrize("competing", [True, False])
def test_survival_rejects_a_triple(reg_data, competing):
    x, y, _, _ = reg_data
    model = mlp.MasaSurvival(**NET)
    if competing:
        model = mlp.CompetingRisks(model, [1, 2])
    target = (np.abs(y), np.arange(len(y)) % (3 if competing else 2))
    with pytest.raises(ValueError, match="survival.*eval_set"):
        model.fit(x, target, eval_set=[(x, target, None)])


def test_zero_weight_labels_do_not_need_a_training_class(reg_data):
    x, y, u, v = reg_data
    labels = np.where(v > 0, 1, 0)
    labels[:20] = 99
    w = np.arange(len(v)) >= 20
    model = mlp.MasaClassifier(**NET).fit(x, y > 0, eval_set=[(u, labels, w)])
    expected = metrics.log_loss(labels[w], model.predict_proba(u[w]))
    assert model.evals_result_["valid_0"]["logloss"][-1] == pytest.approx(expected)


def test_unweighted_auc_subclass_can_delegate_multiclass():
    from masamlp.core.metrics import AUC

    class LegacyAUC(AUC):
        def __call__(self, y_true, y_pred):
            return super().__call__(y_true, y_pred)

    assert LegacyAUC()(np.arange(3), np.eye(3)) == 1


@pytest.mark.parametrize("classes", [2, 3])
def test_weighted_log_loss_in_prediction_dtype(classes):
    y = np.arange(12) % classes
    w = np.linspace(.1, 2, len(y))
    p = np.random.default_rng(0).dirichlet(np.ones(classes), len(y)).astype("float32")
    if classes == 2:
        p = p[:, 1]
    expected = metrics.log_loss(y, p, sample_weight=w)
    assert get_metric("logloss")(y, p, sample_weight=w) == pytest.approx(expected, rel=1e-6)


WAYS = ["fraction", "folds", "cross"]


def held_fit(way, x, y, w, **kw):
    opts = dict(NET, restore_best=True, numeric_scaler="none", target_standardize=False, **kw)
    if way == "fraction":
        return mlp.MasaRegressor(**opts, validation_fraction=.3).fit(x, y, w)
    if way == "folds":
        return mlp.MasaRegressor(**opts, validation_folds=2, n_ens=2).fit(x, y, w)
    return mlp.cross_fit(mlp.MasaRegressor(**opts), x, y, sample_weight=w, cv=2)


def first(way, fit):
    return fit.estimators_[0] if way == "cross" else fit


def first_split(way, fit, y, w):
    if way == "fraction":
        return fit._hold_out_indices(y, w)
    if way == "folds":
        draw = fit.validation_folds_[0]
        return np.flatnonzero(draw == 1), np.flatnonzero(draw == 0)
    return fit.splits_[0]


@pytest.mark.parametrize("way", WAYS)
def test_held_matches_triple_and_changes_epoch(reg_data, way):
    x, y, _, _ = reg_data
    w = np.linspace(.2, 2, len(y))
    train, held = first_split(way, held_fit(way, x, y, w), y, w)
    # Only a minority of the validation rows disagree with the training signal.
    y[held[::4]] *= -1
    w[held[::4]] *= 100
    model = first(way, held_fit(way, x, y, w))
    alone = clone(model).set_params(validation_fraction=None, validation_folds=None, n_ens=1)
    args = x[train], y[train], w[train]
    plain = clone(alone).fit(*args, eval_set=[(x[held], y[held])])
    alone.fit(*args, eval_set=[(x[held], y[held], w[held])])
    assert alone.best_iteration_ != plain.best_iteration_
    assert model.best_iteration_ == alone.best_iteration_
    assert model.evals_result_ == alone.evals_result_
    np.testing.assert_array_equal(model.predict_members(x)[:, 0], alone.predict(x))


@pytest.mark.parametrize("way", WAYS)
def test_held_constant_is_unweighted(reg_data, way):
    x, y, _, _ = reg_data
    a, b = [held_fit(way, x, y, w) for w in (None, np.full(len(y), .3))]
    if way == "cross":
        assert a.oof_score_ == b.oof_score_
        np.testing.assert_array_equal(a.fold_scores_, b.fold_scores_)
    assert first(way, a).member_evals_results_ == first(way, b).member_evals_results_
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


@pytest.mark.parametrize("way", WAYS)
def test_legacy_warns_once_and_all_scores_are_unweighted(reg_data, way):
    x, y, _, _ = reg_data
    w = np.linspace(.1, 2, len(y))
    with pytest.warns(UserWarning, match="legacy.*held-out.*without weights.*sample_weight") as ws:
        fit = held_fit(way, x, y, w, eval_metric=["mae", Legacy()])
    assert sum("legacy" in str(item.message) for item in ws) == 1
    if way == "cross":
        pred = fit.oof_prediction_
        assert fit.oof_score_ == pytest.approx(metrics.mean_absolute_error(y, pred))
        for score, (_, held) in zip(fit.fold_scores_, fit.splits_, strict=True):
            assert score == pytest.approx(metrics.mean_absolute_error(y[held], pred[held]))
    model = first(way, fit)
    _, held = first_split(way, fit, y, w)
    expected = metrics.mean_absolute_error(y[held], model.predict_members(x[held])[:, 0])
    assert model.best_score_ == pytest.approx(expected)


def test_vectorized_folds_keep_their_own_weights(reg_data):
    x, y, _, _ = reg_data
    y = y > 0
    w = np.linspace(.2, 2, len(y))
    w[0] = 0
    model = mlp.MasaClassifier(**NET, validation_folds=2, n_ens=2, restore_best=True,
                               ens_mode="vectorized", class_weight={1: 3}).fit(x, y, w)
    assert model.validation_folds_[0, 0] == -1
    for j, score in enumerate(model.best_scores_):
        held = model.validation_folds_[0] == j
        p = model.oof_prediction_[held, 1]
        assert score == pytest.approx(metrics.log_loss(y[held], p, sample_weight=w[held]))


@pytest.mark.parametrize("fraction", [None, .25])
def test_cross_fit_scores_positive_rows_and_predicts_every_row(reg_data, fraction):
    x, y, _, _ = reg_data
    w = np.linspace(.1, 2, len(y))
    w[::5] = 0
    est = mlp.MasaRegressor(**NET, validation_fraction=fraction, restore_best=True,
                            eval_metric="mae")
    fit = mlp.cross_fit(est, x, y, sample_weight=w, cv=2)
    pred = fit.oof_prediction_
    assert np.isfinite(pred).all()
    assert fit.oof_score_ == pytest.approx(metrics.mean_absolute_error(y, pred, sample_weight=w))
    for i, (train, held) in enumerate(fit.splits_):
        expected = metrics.mean_absolute_error(y[held], pred[held], sample_weight=w[held])
        assert fit.fold_scores_[i] == pytest.approx(expected)
        if fraction:
            model = fit.estimators_[i]
            _, rows = model._hold_out_indices(y[train], w[train])
            valid = train[rows]
            score = metrics.mean_absolute_error(y[valid], model.predict(x[valid]),
                                                sample_weight=w[valid])
            assert model.best_score_ == pytest.approx(score)


def test_fraction_checkpoint_detects_only_validation_weights_changed(reg_data, tmp_path):
    x, y, _, _ = reg_data
    model = mlp.MasaRegressor(**NET, validation_fraction=.25, restore_best=True)
    _, held = model._hold_out_indices(y, None)
    model.fit(x, y, checkpoint_dir=tmp_path)
    w = np.ones(len(y))
    w[held[0]] = 2
    with pytest.raises(ValueError, match="another fit"):
        model.fit(x, y, w, checkpoint_dir=tmp_path)


def test_survival_fraction_keeps_a_pair(reg_data, recwarn):
    x, y, _, _ = reg_data
    w = np.linspace(.1, 2, len(y))
    target = np.c_[abs(y), y > 0]
    est = mlp.MasaSurvival(**NET, restore_best=True, validation_fraction=.3)
    train, held = est._hold_out_indices(target, w)
    est.fit(x, target, w)
    assert not recwarn
    other = mlp.MasaSurvival(**NET, restore_best=True)
    other.fit(x[train], target[train], w[train], eval_set=[(x[held], target[held])])
    assert est.evals_result_ == other.evals_result_
    np.testing.assert_array_equal(est.predict(x), other.predict(x))


def test_realpack_fraction_still_uses_first_explicit_set(reg_data):
    x, y, u, v = reg_data
    est = mlp.MasaRegressor(**NET, validation_fraction=.2)
    pack = mlp.RealPackRegressor(est, n_members=2, top_k=1, selection="greedy",
                                 member_params=[{}, {"learning_rate": .01}], random_state=7)
    with pytest.raises(ValueError, match="eval_set"):
        pack.fit(x, y, eval_set=[])
    w = np.linspace(.1, 2, len(v))
    pack.fit(x, y, np.arange(len(y)), eval_set=[(u, v, w), (u, -v)])
    scores = [metrics.mean_squared_error(v, p, sample_weight=w)
              for p in pack.candidates_.predict_members(u).T]
    assert pack.selected_indices_ == [np.argmin(scores)]
    np.testing.assert_allclose(pack.candidates_.best_scores_, np.sqrt(scores), rtol=1e-6)


def test_plain_metric_keeps_one_direction_warning(reg_data, recwarn):
    def distance(y, p):
        return np.mean(abs(y - p))

    x, y, _, _ = reg_data
    held_fit("fraction", x, y, np.arange(len(y)), eval_metric=distance)
    assert sum("direction" in str(w.message) for w in recwarn) == 1
    assert sum("distance" in str(w.message) for w in recwarn) == 1


def test_fraction_counts_small_positive_weights_as_rows(reg_data):
    x, y, _, _ = reg_data
    w = np.zeros(len(y))
    w[:30] = np.linspace(1e-10, 2e-10, 30)
    with pytest.warns(UserWarning, match="only 9 rows"):
        held_fit("fraction", x, y, w)


@pytest.mark.parametrize("options", [dict(snapshots=[1, 4, 8]),
                                     dict(early_stopping_rounds=2, epoch_selection="ensemble")])
def test_fraction_uses_raw_weights_for_member_and_ensemble_selection(reg_data, options):
    x, y, _, _ = reg_data
    y = y > 0
    w = np.linspace(.1, 2, len(y))
    opts = dict(NET, **options, restore_best=True, class_weight={1: 3},
                n_ens=2, ens_mode="vectorized")
    model = mlp.MasaClassifier(**opts, validation_fraction=.3)
    train, held = model._hold_out_indices(y, w)
    model.fit(x, y, w[:, None])
    other = mlp.MasaClassifier(**opts).fit(x[train], y[train], w[train],
                                          eval_set=[(x[held], y[held], w[held])])
    assert model.member_evals_results_ == other.member_evals_results_
    assert model.snapshot_weights_ == other.snapshot_weights_
    assert model.best_iterations_ == other.best_iterations_
    np.testing.assert_array_equal(model.predict_proba(x), other.predict_proba(x))


UNEVEN = "only the weight of about 1 equal row"


def test_warns_if_one_row_holds_the_weight(reg_data):
    x, y, u, v = reg_data
    w = np.r_[1e6, np.ones(len(v) - 1)]
    with pytest.warns(UserWarning, match=UNEVEN):
        mlp.MasaRegressor(**NET, restore_best=True).fit(x, y, eval_set=[(u, v, w)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # one row in five weighs 5 times as much
        mlp.MasaRegressor(**NET, restore_best=True).fit(
            x, y, eval_set=[(u, v, np.where(np.arange(len(v)) % 5, 1, 5))])


@pytest.mark.parametrize("own", [None, mlp.make_metric(lambda y, p: 0., "legacy", True)])
def test_cross_fit_warns_once_of_uneven_weights_that_choose(reg_data, own):
    x, y, _, _ = reg_data
    w = np.r_[1e6, np.ones(len(y) - 1)]
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        mlp.cross_fit(mlp.MasaRegressor(**NET, restore_best=True, eval_metric=own), x, y,
                      sample_weight=w, cv=2)
    assert sum(UNEVEN in str(g.message) for g in given) == (own is None)


def test_triple_without_the_list_keeps_its_weights_in_the_advice(reg_data):
    x, y, u, v = reg_data
    with pytest.raises(ValueError, match=r"\[\(X_valid, y_valid, w_valid\)\]"):
        mlp.MasaRegressor(**NET).fit(x, y, eval_set=(u, v, np.arange(len(v))))


def test_treemix_with_a_metric_without_weights(reg_data, monkeypatch):
    lightgbm = pytest.importorskip("lightgbm")
    x, y, u, v = reg_data
    w = np.linspace(.2, 2, len(y))
    params = {**NET, "eval_metric": mlp.make_metric(lambda y, p: 0., "legacy", True),
              "restore_best": True, "snapshots": None, "early_stopping_rounds": None}
    for name in ("device", "random_state"):
        params.pop(name, None)
    mix = mlp.TreeMixRegressor(network_params=params, tree_params={"n_estimators": 5},
                               xrfm=False, device="cpu")
    with pytest.warns(UserWarning, match="legacy.*without weights"):
        clone(mix).set_params(validation_fraction=.3).fit(x, y, w)
    monkeypatch.setattr(lightgbm.LGBMRegressor, "fit", lambda *a, **k: pytest.fail("trained"))
    with pytest.raises(ValueError, match="legacy.*network_params"):
        mix.fit(x, y, w, eval_set=[(u, v, np.arange(1, len(v) + 1))])
