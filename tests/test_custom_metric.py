import warnings
from functools import partial

import numpy as np
import pytest
from sklearn import metrics

from masamlp.core.metrics import make_metric
from masamlp.regressor import MasaRegressor

_KW = dict(
    model="resnet",
    model_params={"d": 32, "n_blocks": 1},
    n_epochs=40,
    device="cpu",
    random_state=1,
)


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def test_custom_metric_appears_in_evals_result(reg_data):
    X, y, X_val, y_val = reg_data
    metric = make_metric(_rmse, name="my_rmse", minimize=True)
    m = MasaRegressor(eval_metric=[metric, "mae"], **_KW)
    m.fit(X, y, eval_set=[(X_val, y_val)])
    assert set(m.evals_result_["valid_0"]) == {"my_rmse", "mae"}
    assert len(m.evals_result_["valid_0"]["my_rmse"]) == 40


def test_custom_metric_drives_early_stopping_both_directions(reg_data):
    X, y, X_val, y_val = reg_data
    kw = dict(_KW, early_stopping_rounds=5)

    min_metric = make_metric(_rmse, name="rmse_min", minimize=True)
    m_min = MasaRegressor(eval_metric=min_metric, **kw)
    m_min.fit(X, y, eval_set=[(X_val, y_val)])

    max_metric = make_metric(lambda t, p: -_rmse(t, p), name="neg_rmse", minimize=False)
    m_max = MasaRegressor(eval_metric=max_metric, **kw)
    m_max.fit(X, y, eval_set=[(X_val, y_val)])

    # Same training trajectory, mirrored metric: identical stopping decisions.
    assert m_min.best_iteration_ == m_max.best_iteration_
    assert m_min.best_score_ == -m_max.best_score_
    history = m_min.evals_result_["valid_0"]["rmse_min"]
    assert m_min.best_score_ == min(history)


def test_plain_callable_metric_is_wrapped(reg_data):
    X, y, X_val, y_val = reg_data

    def mean_abs(y_true, y_pred):
        return float(np.mean(np.abs(y_true - y_pred)))

    m = MasaRegressor(eval_metric=mean_abs, **_KW)
    with pytest.warns(UserWarning, match="direction"):
        m.fit(X, y, eval_set=[(X_val, y_val)])
    assert "mean_abs" in m.evals_result_["valid_0"]


@pytest.mark.parametrize("direction", [True, False])
def test_explicit_direction_is_kept_without_a_warning(direction, recwarn):
    metric = make_metric(lambda y, p: 0.5, minimize=direction)
    assert MasaRegressor(eval_metric=metric)._resolve_metrics(None)[0].minimize is direction
    assert len(recwarn) == 0


def test_undeclared_direction_warns_and_minimizes():
    with pytest.warns(UserWarning, match="direction"):
        assert make_metric(lambda y, p: 0.5).minimize is True
    with pytest.raises(ValueError, match="minimize"):
        make_metric(lambda y, p: 0.5, minimize="auto")


def test_the_names_of_scikit_learn_say_the_direction(reg_data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fn in (metrics.roc_auc_score, metrics.r2_score):
            assert make_metric(fn).minimize is False
        for fn in (metrics.log_loss, metrics.brier_score_loss, metrics.mean_absolute_error,
                   metrics.mean_poisson_deviance):
            assert make_metric(fn).minimize is True
        assert make_metric(metrics.r2_score, minimize=True).minimize is True
    for fn in (metrics.matthews_corrcoef, partial(metrics.fbeta_score, beta=2)):
        with pytest.warns(UserWarning, match="direction"):
            make_metric(fn)
    X, y, X_val, y_val = reg_data
    m = MasaRegressor(**{**_KW, "n_epochs": 5}, eval_metric=metrics.r2_score, restore_best=True)
    m.fit(X, y, eval_set=[(X_val, y_val)])
    assert m.best_score_ == max(m.evals_result_["valid_0"]["r2_score"])


@pytest.mark.parametrize("ens", [{}, {"n_ens": 2, "ens_mode": "vectorized"}])
def test_metrics_of_one_name_have_histories_of_their_own(reg_data, ens):
    X, y, X_val, y_val = reg_data

    def error(y_true, y_pred, sign):
        return sign * _rmse(y_true, y_pred)

    several = [make_metric(partial(error, sign=sign), minimize=True) for sign in (1, -1, 1)]
    several.append(make_metric(partial(error, sign=2), name="custom_metric_2", minimize=True))
    m = MasaRegressor(**{**_KW, "model": "realmlp", "model_params": None, "n_epochs": 12},
                      eval_metric=several, restore_best=True, learning_rate=0.05, **ens)
    m.fit(X, y, eval_set=[(X_val, y_val)])
    for history, best, score in zip(
        m.member_evals_results_, m.best_iterations_, m.best_scores_, strict=True
    ):
        history = history["valid_0"]
        assert list(history) == [
            "custom_metric", "custom_metric_3", "custom_metric_4", "custom_metric_2",
        ]
        first, second, third, fourth = history.values()
        assert len(first) == 12 and first == third
        assert second == [-v for v in first] and fourth == [2 * v for v in first]
        assert best == int(np.argmin(first)) and score == min(first)
