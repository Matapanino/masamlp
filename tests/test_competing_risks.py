"""CompetingRisks: one MasaSurvival per cause, put together to the probability of each."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from masamlp import CompetingRisks, MasaRegressor, MasaSurvival

# Its output layer starts at zero, so without training every raw output is 0.
UNTRAINED = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=0, device="cpu")
TRAINED = {**UNTRAINED, "n_epochs": 8, "learning_rate": 0.03, "batch_size": 64}


def table(rows=400, grid=4, seed=0):
    """Two causes with opposed effects of the first column, about a quarter censored."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, 3)).astype(np.float32)
    first = rng.exponential(np.exp(-X[:, 0]))
    second = rng.exponential(2 * np.exp(X[:, 0]))
    end = rng.exponential(2.0, rows)
    time = np.minimum(np.minimum(first, second), end)
    event = np.where(time == end, 0, np.where(time == first, 1, 2))
    return X, np.ceil(time * grid) / grid if grid else time, event


def aalen_johansen(time, event, causes, at, weight=None, start=None):
    """``(causes, len(at))``, step by step. Half a row outlives the last event."""
    weight = np.ones(len(time)) if weight is None else weight
    start = np.full(len(time), -1.0) if start is None else np.where(start > 0, start, -1.0)
    alive, out = 1.0, np.zeros((len(causes), len(at)))
    for t in np.unique(time[event > 0]):
        n = weight[(time >= t) & (start < t)].sum()
        died = np.array([weight[(time == t) & (event == cause)].sum() for cause in causes])
        if np.isclose(n, died.sum()):
            n += 0.5 * weight.mean()
        out += np.outer(alive * died / n, np.asarray(at) >= t)
        alive *= 1 - died.sum() / n
    return out


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("grid", [None, 4])
@pytest.mark.parametrize("objective", ["hazard", "cox"])
def test_without_effects_it_is_the_aalen_johansen_estimate(objective, grid, weighted):
    X, time, event = table(200, grid)
    weight = np.random.default_rng(1).integers(0, 3, 200).astype(float) if weighted else None
    model = CompetingRisks(MasaSurvival(objective=objective, **UNTRAINED), causes=[1, 2])
    model.fit(X, (time, event), sample_weight=weight)
    at = np.r_[0.0, np.unique(time), 99.0]
    seen = slice(None) if weight is None else weight > 0
    want = aalen_johansen(
        time[seen], event[seen], [1, 2], at, None if weight is None else weight[seen])
    got = model.predict_cumulative_incidence(X[:3], at)
    assert got.shape == (3, 2, len(at))
    np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), rtol=1e-6)
    np.testing.assert_allclose(
        model.predict_survival_function(X[:3], at), [1 - want.sum(axis=0)] * 3, atol=1e-6)


def test_six_rows_by_hand():
    time, event = np.array([1.0, 2, 2, 3, 4, 5]), np.array([1, 1, 2, 0, 2, 0])
    X = np.arange(6.0)[:, None]
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, event))
    np.testing.assert_allclose(
        model.predict_cumulative_incidence(X[:1], [1, 2, 3, 4])[0],
        [[1 / 6, 1 / 3, 1 / 3, 1 / 3], [0, 1 / 6, 1 / 6, 1 / 6 + 1 / 4]], rtol=1e-6)


@pytest.mark.parametrize("extra", [{}, {"n_ens": 2}, {"objective": "cox"}])
def test_the_probabilities_of_a_trained_model(extra):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED, **extra), causes=[1, 2]).fit(X, (time, event))
    at = np.linspace(0, time.max() + 1, 40)
    each = model.predict_cumulative_incidence(X, at)
    left = model.predict_survival_function(X, at)
    np.testing.assert_allclose(each.sum(axis=1) + left, 1.0, atol=1e-12)
    assert (np.diff(each, axis=2) >= 0).all() and (each[:, :, 0] == 0).all()
    for cause, own in zip([1, 2], model.estimators_, strict=True):
        alone = clone(model.estimator).fit(X, (time, event == cause))
        np.testing.assert_array_equal(own.predict(X), alone.predict(X))
    # The first column raises one risk and lowers the other.
    one, other = np.corrcoef(np.c_[X[:, 0], each[:, :, -1]].T)[0, 1:]
    assert one > 0.8 and other < -0.8


def test_it_is_near_the_truth_where_one_curve_alone_is_not():
    rng = np.random.default_rng(1)
    X, first, second = np.zeros((4000, 1)), rng.exponential(10, 4000), rng.exponential(10, 4000)
    time, event = np.minimum(first, second), np.where(first < second, 1, 2)
    late = time > 10
    time[late], event[late] = 10, 0
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, event))
    truth = (1 - np.exp(-0.2 * 10)) / 2  # 0.43
    got = model.predict_cumulative_incidence(X[:1], [10.0])[0, :, 0]
    np.testing.assert_allclose(got, truth, atol=0.02)
    assert 1 - model.estimators_[0].predict_survival_function(X[:1], [10.0]) > truth + 0.18


def test_rows_that_enter_late_and_rows_known_to_be_alive():
    X, time, event = table(600)
    start = np.floor(np.random.default_rng(3).uniform(0, 0.75, 600) * 4) / 4
    start[start >= time] = 0
    y = np.column_stack([start, time, event])
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, y)
    at = np.unique(time)
    want = aalen_johansen(time, event, [1, 2], at, start=start)
    got = model.predict_cumulative_incidence(X[:2], at)
    np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), rtol=1e-6)
    known = model.predict_cumulative_incidence(X[:2], at, alive_at=[0.0, 0.5])
    np.testing.assert_allclose(known[0], got[0], rtol=1e-12)
    then = want[:, at == 0.5]
    np.testing.assert_allclose(
        known[1], np.maximum(want - then, 0) / (1 - then.sum()), rtol=1e-6, atol=1e-12)


def test_times_of_its_own_for_each_row(monkeypatch):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, event))
    age = np.linspace(0, 1, 400)
    times = age[:, None] + [0.3, 0.8, 5.0]
    monkeypatch.setattr("masamlp.competing._VALUES_AT_ONCE", 500)
    for name in ("predict_cumulative_incidence", "predict_survival_function"):
        got = getattr(model, name)(X, times, alive_at=age)
        for i in (0, 17, 399):
            alone = getattr(model, name)(X[[i]], times[i], alive_at=age[i])[0]
            np.testing.assert_allclose(got[i], alone, rtol=1e-5)
    with pytest.raises(ValueError, match="one line for each of the 400 rows"):
        model.predict_cumulative_incidence(X, times[:3])
    with pytest.warns(UserWarning, match="399 of the 400 rows .* count from 0") as given:
        model.predict_cumulative_incidence(X, [0.0], alive_at=age)
    assert len(given) == 1 and given[0].filename == __file__


def test_a_stretch_of_time_that_nobody_was_watched_counts_for_all_causes():
    """Each cause alone would miss less than one event in a hundred rows, but not both."""
    time = 1 - 76 * np.log(1 - (np.arange(1000) + 0.5) / 1000)  # evenly spread
    event = np.where(time < 100, 1 + np.arange(1000) % 2, 0)
    y = np.ones(1000), np.minimum(time, 100), event
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(np.zeros((1000, 1)), y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for est in model.estimators_:
            est.predict_survival_function(np.zeros((5, 1)))
        model.predict_cumulative_incidence(np.zeros((5, 1)), alive_at=1)
    with pytest.warns(UserWarning, match="from 0.0 to 1.0: .* for 5 of the 5 rows") as given:
        model.predict_cumulative_incidence(np.zeros((5, 1)))
    assert len(given) == 1 and given[0].filename == __file__


def test_rows_in_parts_and_every_form_of_input(monkeypatch):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED), causes=(2, 1)).fit(X, (time, event))
    whole = model.predict_cumulative_incidence(X, alive_at=np.linspace(0, 1, 400))
    assert whole.shape == (400, 2, len(model.times_))
    monkeypatch.setattr("masamlp.competing._VALUES_AT_ONCE", 500)
    np.testing.assert_allclose(
        model.predict_cumulative_incidence(X, alive_at=np.linspace(0, 1, 400)), whole, rtol=1e-5)
    frame, y = pd.DataFrame(X, index=range(400, 0, -1)), pd.DataFrame({"t": time, "e": event})
    other = clone(model).fit(frame, y)
    np.testing.assert_allclose(
        other.predict_cumulative_incidence(frame, alive_at=np.linspace(0, 1, 400)), whole,
        rtol=1e-5)
    # causes gives the order.
    turned = CompetingRisks(MasaSurvival(**TRAINED), causes=(1, 2)).fit(X, (time, event))
    np.testing.assert_array_equal(
        turned.predict_cumulative_incidence(X), model.predict_cumulative_incidence(X)[:, ::-1])
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        again.predict_cumulative_incidence(X), model.predict_cumulative_incidence(X))


def test_every_cause_chooses_its_epoch_and_keeps_its_checkpoint(tmp_path):
    X, time, event = table()
    rows, held = slice(0, 300), slice(300, 400)
    estimator = MasaSurvival(**{**TRAINED, "n_epochs": 30}, restore_best=True)
    model = CompetingRisks(estimator, causes=[1, 2])
    call = dict(eval_set=[(X[held], (time[held], event[held]))], checkpoint_dir=tmp_path)
    model.fit(X[rows], (time[rows], event[rows]), **call)
    for cause, own in zip([1, 2], model.estimators_, strict=True):
        alone = clone(estimator).fit(X[rows], (time[rows], event[rows] == cause),
                                     eval_set=[(X[held], (time[held], event[held] == cause))])
        assert own.best_iteration_ == alone.best_iteration_
        np.testing.assert_array_equal(own.predict(X), alone.predict(X))
    seen = []
    again = clone(model).fit(X[rows], (time[rows], event[rows]), **call, callbacks=[seen.append])
    assert not seen
    np.testing.assert_array_equal(
        again.predict_cumulative_incidence(X), model.predict_cumulative_incidence(X))


def test_the_brier_score_of_each_cause():
    X, time, event = table(300)
    model = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, event))
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20_000, 3)).astype(np.float32)
    each = rng.exponential(np.exp(np.outer(X[:, 0], [-1, 1])) * [1, 2])
    time, event, at = each.min(axis=1), 1 + each.argmin(axis=1), np.array([0.5, 1.0, 1.5])
    # Nobody is censored: a plain squared error.
    got = model.evaluate(X, (time, event), times=at)
    curve = model.predict_cumulative_incidence(X, at)
    for k, cause in enumerate([1, 2]):
        had = (time[:, None] <= at) & (event[:, None] == cause)
        error = np.r_[0.0, ((curve[:, k] - had) ** 2).mean(axis=0)]
        want = np.sum(np.diff(np.r_[0.0, at]) * (error[1:] + error[:-1]) / 2) / at[-1]
        assert got[k] == pytest.approx(want, rel=1e-9)
    # Censored rows hardly change it.
    end = rng.exponential(2.0, 20_000)
    seen = np.minimum(time, end), np.where(time <= end, event, 0)
    np.testing.assert_allclose(model.evaluate(X, seen, times=at), got, rtol=0.03)


@pytest.mark.parametrize("causes, message", [
    ([1], "events must be 0 .censored. or 1, .* got 2"),
    ([1, 3], "events must be 0 .censored. or one of causes=.1, 3., .* got 2"),
    ([1, 2, 3], "no training row has the event 3"),
    ([], "causes must"),
    ([1, 1], "causes must"),
    ([0, 1], "causes must"),
    (["a"], "causes must"),
    (2, "causes must"),
])
def test_causes_have_to_be_named(causes, message):
    X, time, event = table(100)
    with pytest.raises(ValueError, match=message):
        CompetingRisks(MasaSurvival(**UNTRAINED), causes=causes).fit(X, (time, event))


def test_what_else_is_refused_or_warned_about():
    X, time, event = table(100)
    with pytest.raises(TypeError, match="needs a MasaSurvival"):
        CompetingRisks(MasaRegressor(), causes=[1, 2]).fit(X, (time, event))
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2])
    with pytest.warns(UserWarning, match="no row is censored"):  # 1 may mean that
        model.fit(X, (time, np.where(event == 0, 1, event)))
    with pytest.raises(ValueError, match="no training row has the event 2"):
        model.fit(X, (time, event), sample_weight=(event != 2).astype(float))
    with pytest.raises(ValueError, match="NaN"):
        model.fit(X, (time, event)).predict_cumulative_incidence(X, [np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(X, (time, event)).predict_cumulative_incidence(X, 1.0)
