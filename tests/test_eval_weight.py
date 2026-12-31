"""Weights on explicit validation rows."""

from functools import partial

import numpy as np
import pytest
from sklearn import metrics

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
