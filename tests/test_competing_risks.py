"""CompetingRisks: one MasaSurvival per cause, put together to the probability of each."""

import pickle
import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV

from masamlp import CompetingRisks, MasaRegressor, MasaSurvival, make_metric
from masamlp.core.metrics import NonFiniteError, UndefinedMetricError
from masamlp.core.objectives import GroupedHazard
from masamlp.survival import as_survival_target
from test_survival import auc_by_pairs

# Its output layer starts at zero, so without training every raw output is 0.
UNTRAINED = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=0, device="cpu")
TRAINED = {**UNTRAINED, "n_epochs": 8, "learning_rate": 0.03, "batch_size": 64}
LEARNS = {**UNTRAINED, "n_epochs": 200, "learning_rate": 0.05, "batch_size": None}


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


def test_any_numbers_but_zero_can_stand_for_the_causes():
    X, time, event = table()
    at, found = [0.5, 1, 2], []
    for codes in ([1, 2], [-1, -2], [-1, 0.5]):
        y = time, np.array([0, *codes])[event]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = CompetingRisks(MasaSurvival(**TRAINED), causes=codes).fit(X, y)
        found.append((model.predict_cumulative_incidence(X, at), [str(w.message) for w in caught]))
    for curves, said in found[1:]:
        np.testing.assert_array_equal(curves, found[0][0])
        assert said == found[0][1]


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


def test_events_at_the_same_time_in_groups_that_differ():
    """Two in five of the first half have the event 1 at time 1, two the event 2, and none of
    the other half. What happened on average said that 0.92 of the first half were gone."""
    X = np.repeat([0.0, 1.0], 200)[:, None].astype(np.float32)
    event = np.where(X[:, 0] > 0, 0, np.tile([1, 1, 2, 2, 0], 80))
    time = np.where(event > 0, 1.0, 2.0)
    model = CompetingRisks(MasaSurvival(**LEARNS), causes=[1, 2]).fit(X, (time, event))
    each = model.predict_cumulative_incidence(X[[0, -1]], [1.0])[:, :, 0]
    np.testing.assert_allclose(each, [[0.4, 0.4], [0.0, 0.0]], atol=0.03)
    # A row at a risk that no two steps leave room for: something is left of it, not less.
    left = model.predict_survival_function(X, [1.0])
    assert (left > 0).all()


def test_steps_of_two_causes_that_do_not_fit_together(monkeypatch):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, event))
    for est in model.estimators_:  # every row at a risk of nearly 1 by both
        monkeypatch.setattr(est, "_mean_hazard", lambda out, steps, w: 5.0 * np.broadcast_to(
            steps, (len(out), steps.shape[-1])))
    each = model.predict_cumulative_incidence(X[:3])
    left = model.predict_survival_function(X[:3])
    assert (each >= 0).all() and (left > 0).all() and (left < 0.01).all()
    np.testing.assert_allclose(each.sum(axis=1) + left, 1.0, atol=1e-12)
    np.testing.assert_allclose(each[:, 0, -1], each[:, 1, -1], atol=0.05)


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


def test_a_time_with_few_rows_counts_by_what_happened_to_them_by_any_cause(tmp_path):
    """One of five has the event 2 before a thousand others come one by one, and the curve of
    the event 1 alone has nothing in that time. It is said once for all causes."""
    rng = np.random.default_rng(0)
    start = np.r_[np.zeros(5), np.linspace(1, 30, 1000)]
    time = np.r_[0.5, np.full(4, 200.0), np.minimum(start[5:] + rng.exponential(300, 1000), 200)]
    event = np.where(time < 200, 1 + np.arange(1005) % 2, 0)
    event[0] = 2
    X, y = np.zeros((1005, 1)), np.column_stack([start, time, event])
    model = CompetingRisks(MasaSurvival(**UNTRAINED, n_intervals=3), causes=[1, 2])
    said = r"^fewer than 10 .* from 0 to 1\.\d+: "
    with pytest.warns(UserWarning, match=said) as given:
        model.fit(X, y)
    assert [w.filename for w in given] == [__file__]
    seen = ((start < 40) & (time >= 40)).sum()
    assert model.n_at_risk([0, 0.5, 0.6, 40]).tolist() == [5, 5, 4, seen]
    np.testing.assert_array_equal(model.n_at_risk(), model.n_at_risk(model.times_))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MasaSurvival(**UNTRAINED).fit(X, (start, time, event == 1))
        model.predict_cumulative_incidence(X[:5], [50])
        model.predict_cumulative_incidence(X[:5])
    model.save_model(tmp_path / "m")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CompetingRisks.load_model(tmp_path / "m")
    chooses = clone(model).set_params(estimator__n_epochs=1, estimator__restore_best=True)
    with pytest.warns(UserWarning, match=said) as given:
        chooses.fit(X, y, eval_set=[(X[5:], y[5:] + [0, 0.1, 0])]).refit(X, y)
    assert [w.filename for w in given] == [__file__] * 2


def test_times_that_few_rows_reached():
    """Nine of two hundred are watched after 1, and all events of the cause 3 are theirs."""
    X = np.zeros((200, 1))
    time = np.r_[np.linspace(0.1, 1, 191), np.linspace(1.1, 1.9, 9)]
    event = np.r_[np.arange(191) % 3, np.full(8, 3), 0]
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2, 3])
    with pytest.warns(UserWarning, match="fewer than 10 training rows have the event 3 .8.: too"):
        model.fit(X, (time, event))
    assert model.estimators_[2].times_[0] > 1 == model.times_[-1]
    said = r"after 1 \(nobody after 1.9\).* up to 1.5 for 4 of the 4"
    for predict in (model.predict_cumulative_incidence, model.predict_survival_function):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            predict(X)
        with pytest.warns(UserWarning, match=said) as given:
            predict(X[:4], [0.5, 1.5], alive_at=[0, 0.5, 1, 1.4])
        assert [w.filename for w in given] == [__file__]
    model.estimator.times = [0.5, 1.5]
    with pytest.warns(UserWarning, match="up to 1.5 for 200 of the 200"):
        model.fit(X, (time, event)).predict_cumulative_incidence(X)
    assert model.times_.tolist() == [0.5, 1.5]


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


@pytest.mark.parametrize("late", [False, True])
def test_all_causes_validate_on_the_same_rows(late):
    """Each cause drew rows of its own, some of which the others had learned from."""
    X, time, event = table()
    y = np.column_stack([*[np.where(time > 0.25, 0.25, 0.0)] * late, time, event])
    estimator = MasaSurvival(**{**TRAINED, "n_epochs": 30}, restore_best=True, random_state=1)
    inside = CompetingRisks(clone(estimator).set_params(validation_fraction=0.25), causes=[1, 2])
    inside.fit(X, y, sample_weight=np.arange(400) % 3)
    seen = np.arange(400) % 3 > 0
    # The same as rows that are held out before, one share of each cause.
    held = clone(inside.estimator)._hold_out(X, as_survival_target(y, [1, 2]), np.arange(400) % 3)
    rows, _, weight, ((X_held, y_held),) = held
    assert len(X_held) == np.ceil(0.25 * seen.sum())
    share = [np.mean(y_held[:, -1] == c) - np.mean(event[seen] == c) for c in (1, 2)]
    np.testing.assert_allclose(share, 0, atol=0.02)
    kept = ~(X[:, None] == X_held).all(axis=2).any(axis=1)
    np.testing.assert_array_equal(X[kept], rows)
    before = CompetingRisks(estimator, causes=[1, 2]).fit(
        X[kept], y[kept], weight, eval_set=[(X_held, y_held)])
    for one, other in zip(inside.estimators_, before.estimators_, strict=True):
        assert one.best_iteration_ == other.best_iteration_
    np.testing.assert_array_equal(
        inside.predict_cumulative_incidence(X), before.predict_cumulative_incidence(X))


def test_a_folder_needs_the_same_validation_rows(tmp_path):
    X, time, event = table()
    estimator = MasaSurvival(**TRAINED, restore_best=True, validation_fraction=0.25,
                             random_state=None)
    with pytest.raises(ValueError, match="needs a random_state"):
        CompetingRisks(estimator, causes=[1, 2]).fit(X, (time, event), checkpoint_dir=tmp_path)


def test_a_start_from_a_model_of_the_same_causes():
    X, time, event = table()
    estimator = MasaSurvival(**TRAINED, n_intervals=3)
    first = CompetingRisks(estimator, causes=[1, 2]).fit(X, (time, event))
    second = clone(first).fit(X, (time, event), init_model=first)
    for k, cause in enumerate([1, 2]):
        alone = clone(estimator).fit(X, (time, event == cause), init_model=first.estimators_[k])
        np.testing.assert_array_equal(second.estimators_[k].predict(X), alone.predict(X))
    with pytest.raises(TypeError, match="init_model must be a fitted CompetingRisks"):
        clone(first).fit(X, (time, event), init_model=first.estimators_[0])
    with pytest.raises(ValueError, match="init_model must be fitted"):
        clone(first).fit(X, (time, event), init_model=clone(first))
    with pytest.raises(ValueError, match=r"init_model has causes=\[1, 2\]"):
        CompetingRisks(estimator, causes=[2, 1]).fit(X, (time, event), init_model=first)


def test_a_score_that_no_validation_row_of_a_cause_defines_says_so_first():
    X, time, event = table()
    estimator = MasaSurvival(**TRAINED, restore_best=True, eval_metric="c_index")
    model = CompetingRisks(estimator, causes=[1, 2])
    last = time[event == 2].max()  # nobody was watched for longer than the one event 2
    only = (time < last) & (event != 2) | (time == last) & (event == 2)
    with pytest.raises(ValueError, match="'c_index' is undefined on valid_0 for the cause 2"):
        model.fit(X, (time, event), eval_set=[(X[only], (time[only], event[only]))],
                  callbacks=[lambda _: pytest.fail("trained")])


@pytest.mark.parametrize("objective, metric", [
    ("cox", None), ("cox", "ibs"), ("hazard", "c_index"), ("hazard", None),
])
def test_validation_rows_without_a_cause_say_so_first(objective, metric):
    """They would choose the epoch that expects the fewest events of it."""
    X, time, event = table()
    estimator = MasaSurvival(**TRAINED, objective=objective, eval_metric=metric, restore_best=True)
    model, only, trained = CompetingRisks(estimator, causes=[1, 2]), event != 2, []
    fit = dict(eval_set=[(X[only], (time[only], event[only]))], callbacks=[trained.append])
    if (objective, metric) == ("hazard", None):
        with pytest.warns(UserWarning, match="valid_0 has no event 2.* fewest"):
            model.fit(X, (time, event), **fit)
        assert trained
        return
    with pytest.raises(ValueError, match="undefined on valid_0 for the cause 2.*more events"):
        model.fit(X, (time, event), **fit)
    assert not trained


def test_a_metric_of_ones_own_without_the_events_it_needs_says_so_first():
    X, time, event = table()
    needs = make_metric(lambda y, _: float(np.mean(y[y[:, 1] == 1][:, 0].max())), name="needs")
    empty = make_metric(lambda y, _: 1.0 if y[:, 1].any() else np.nan, name="empty")
    endless = make_metric(lambda y, _: 1.0 if y[:, 1].any() else np.inf, name="endless")
    fine = make_metric(lambda y, _: float(y[:, 1].sum()), name="fine")
    only, trained = event != 2, []
    whole, part = (X, (time, event)), (X[only], (time[only], event[only]))

    def fit(metric, *sets, best=True):
        estimator = MasaSurvival(**TRAINED, eval_metric=metric, restore_best=best)
        trained.clear()
        CompetingRisks(estimator, causes=[1, 2]).fit(
            X, (time, event), eval_set=list(sets), callbacks=[trained.append])

    for sets, best in (((part,), True), ((whole, part), True), ((whole, part), False)):
        with pytest.raises(ValueError, match=f"'needs' fails on valid_{len(sets) - 1}.*event 2"):
            fit(needs, *sets, best=best)
        assert not trained
    for metric in (empty, endless):
        with pytest.raises(ValueError, match=f"'{metric.name}' is undefined on valid_0 for the c"):
            fit(metric, part)
        assert not trained
    fit(empty, whole, part)  # it chooses on the first set, and nan is an answer for the others
    with pytest.warns(UserWarning, match="valid_0 has no event 2") as given:
        fit(fine, part)
    assert "fewest" not in str(given[0].message) and trained


def test_validation_rows_with_few_events_of_a_cause_say_so_first():
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED, restore_best=True), causes=[1, 2])

    def warned(n):
        rows, before = np.r_[np.flatnonzero(event != 2), np.flatnonzero(event == 2)[:n]], []
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            model.fit(X + 1, (time, event), eval_set=[(X[rows], (time[rows], event[rows]))],
                      callbacks=[lambda _: before.append(len(given))])
        assert before[0] == len(given)  # before the first cause is trained, and once
        return [str(w.message) for w in given]

    assert warned(10) == []
    (message,) = warned(9)
    assert "valid_0 has only 9 rows with the event 2" in message
    assert "fewest" in warned(0)[0]


def test_a_metric_of_ones_own_is_tried_before_the_first_cause_is_trained():
    """It gets predictions like those of a model: positive, not all the same, rising in time."""
    X, time, event = table()

    def pairs(y, pred):  # a c-index that knows nothing of rows without a pair
        first = [(a, b) for a in range(len(y)) for b in range(len(y))
                 if y[a, 1] and y[a, 0] < y[b, 0]]
        return sum(pred[a, -1] > pred[b, -1] for a, b in first) / len(first)

    trained = []
    estimator = MasaSurvival(**TRAINED, eval_metric=make_metric(pairs, name="pairs"))
    held = X[:4], (np.r_[1.0, 2, 3, 4], np.r_[1, 0, 1, 2])  # the last row has the only event 2
    with pytest.raises(ValueError, match="'pairs' fails on valid_0 for the cause 2, with made-up"):
        CompetingRisks(estimator, causes=[1, 2]).fit(
            X, (time, event), eval_set=[held], callbacks=[trained.append])
    assert not trained

    def exponential(y, pred):  # 0 log 0 at a prediction of 0, which no model gives
        assert (np.diff(pred, axis=1) > 0).all() and len(np.unique(pred[:, 0])) > 1
        rate = pred[:, -1] / y[:, 0].max()
        return float(np.mean(rate * y[:, 0] - y[:, 1] * np.log(rate)))

    estimator = MasaSurvival(
        **TRAINED, eval_metric=make_metric(exponential, name="exponential"), restore_best=True)
    only = event != 2
    with pytest.warns(UserWarning, match="valid_0 has no event 2"):
        CompetingRisks(estimator, causes=[1, 2]).fit(
            X, (time, event), eval_set=[(X[only], (time[only], event[only]))])


def test_a_brier_score_that_few_rows_of_a_cause_reach_says_so_first():
    """Its curve has steps only at times that hardly any validation row could reach."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2)).astype(np.float32)
    event = np.where(np.arange(400) % 25 < 2, 2, 1)
    time = np.where(event == 2, rng.uniform(5, 6, 400), rng.uniform(0, 5, 400))
    held, ends = slice(300, 400), np.where(np.arange(400) % 25 == 5, 0, event)
    ends[held] = event[held]
    estimator = MasaSurvival(**TRAINED, eval_metric="ibs", restore_best=True)
    trained = []
    with warnings.catch_warnings(), pytest.raises(ValueError, match="valid_0 for the cause 2"):
        warnings.simplefilter("ignore")
        CompetingRisks(estimator, causes=[1, 2]).fit(
            X[:300], (time[:300], ends[:300]), eval_set=[(X[held], (time[held], ends[held]))],
            callbacks=[trained.append])
    assert not trained


def test_a_brier_score_does_not_choose_epochs_well_here():
    X, time, event = table()
    estimator = MasaSurvival(**TRAINED, eval_metric="ibs", restore_best=True)
    with pytest.warns(UserWarning, match="'ibs' .* other causes .* 'survival_nll'"):
        CompetingRisks(estimator, causes=[1, 2]).fit(
            X, (time, event), eval_set=[(X, (time, event))])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # it only watches
        CompetingRisks(clone(estimator).set_params(restore_best=False), causes=[1, 2]).fit(
            X, (time, event), eval_set=[(X, (time, event))])


def test_callbacks_of_all_causes_or_of_each():
    X, time, event = table()
    model, seen = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]), {1: [], 2: []}

    def stops_after(epochs, cause):
        def callback(info):
            seen[cause].append(info.epoch)
            if len(seen[cause]) == epochs:
                info.stop()
        return callback

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(X, (time, event), callbacks={1: [stops_after(3, 1)], 2: [stops_after(2, 2)]})
        assert seen == {1: [0, 1, 2], 2: [0, 1]}
        model.fit(X, (time, event), callbacks={2: [stops_after(6, 2)]})  # and the 2 before it
        assert seen == {1: [0, 1, 2], 2: [0, 1, *range(4)]}
    total = []  # like one that stops when the time is up
    with pytest.warns(UserWarning, match="cause 2 after 1 of 8 epochs.*=.1: .*2: "):
        model.fit(X, (time, event),
                  callbacks=[lambda info: total.append(1) or (len(total) >= 9 and info.stop())])
    assert len(total) == 9
    with pytest.raises(ValueError, match=r"callbacks .* \[3\]"):
        model.fit(X, (time, event), callbacks={3: []})


def test_a_cause_that_a_callback_leaves_less_time_than_the_others(tmp_path):
    X, time, event = table()
    event = np.where((event == 2) & (X[:, 1] > 0), 3, event)
    model, planned = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2, 3]), [8, 3, 4]

    def fit(epochs, **kwargs):
        calls = {cause: [lambda info, n=n: info.epoch + 1 == n and info.stop()]
                 for cause, n in zip([1, 2, 3], epochs, strict=True)}
        return model.fit(X, (time, event), callbacks=calls, **kwargs)

    with pytest.warns(UserWarning) as given:  # one deadline for all ends them together
        fit(planned)
    assert [str(w.message).split(".")[0] for w in given] == [
        "a callback stopped the training for the cause 2 after 3 of 8 epochs"]
    assert "{1: [...], 2: [...], 3: [...]}" in str(given[0].message)
    assert given[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit([4, 3, 8])  # no cause has less than half of what one before it had
    both = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2, 3])
    total = []
    with pytest.warns(UserWarning, match="cause 2 after 5 of 8 .* before it got 8. If") as given:
        both.fit(X, (time, event),  # more than half, but its clock began with the first cause
                 callbacks=[lambda info: total.append(1) or (len(total) >= 13 and info.stop())])
    assert "cause 3 after 1 of 8" in str(given[1].message) and len(given) == 2
    with pytest.warns(UserWarning, match="cause 3 after 2 of 8 .* before it got 8. If"):
        both.fit(X, (time, event), callbacks={3: [lambda info: info.epoch == 1 and info.stop()]})
    early = clone(both).set_params(estimator__early_stopping_rounds=1, estimator__n_epochs=60,
                                   estimator__learning_rate=1.0)
    held = X[:150] + 1, (time[:150], event[:150])
    with warnings.catch_warnings():  # the first stopped by itself, long before the 20
        warnings.simplefilter("error")
        early.fit(X, (time, event), eval_set=[held], callbacks={
            3: [lambda info: info.epoch == 19 and info.stop()]})
    fit([8, 8, 8], checkpoint_dir=tmp_path)
    first = [path for path in (tmp_path / "cause2").rglob("*") if path.is_file()]
    assert first
    with pytest.warns(UserWarning, match="cause 2 after 2 of 8 epochs"):
        fit([8, 2, 8])
    for name in ("cause2", "cause3"):  # as if the first cause had been all until the time was up
        for path in (tmp_path / name).rglob("*.pt"):
            path.unlink()
    with pytest.warns(UserWarning, match="cause 2 after 2 of 8 .* before it got 8. If"):
        fit([8, 2, 8], checkpoint_dir=tmp_path)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_the_epochs_of_all_members_count(mode):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED, n_ens=2, ens_mode=mode), causes=[1, 2])

    def stops(*epochs):  # of each member; those that train together stop together
        return [lambda info: info.epoch + 1 == epochs[info.members[0]] and info.stop()]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if mode == "loop":  # 10 of 16 epochs each, in another order
            model.fit(X, (time, event), callbacks={1: stops(8, 2), 2: stops(2, 8)})
        model.fit(X, (time, event), callbacks={1: stops(5, 5), 2: stops(4, 4)})
    with pytest.warns(UserWarning, match="cause 2 after 4 of 16 epochs.*one before it got 10"):
        model.fit(X, (time, event), callbacks={1: stops(5, 5), 2: stops(2, 2)})


def test_epochs_that_the_members_were_not_to_get_do_not_count(tmp_path):
    X, time, event = table()
    for mode in ("loop", "vectorized"):
        est = MasaSurvival(**{**TRAINED, "n_epochs": 48}, n_ens=3, ens_mode=mode,
                           member_params=[{"stop_epoch": 2}, {"stop_epoch": 2}, {}])
        calls = {1: [], 2: [lambda info: info.epoch == 19 and info.stop()]}
        with pytest.warns(UserWarning, match="cause 2 after 24 of 52 epochs.*before it got 52"):
            CompetingRisks(est, causes=[1, 2]).fit(X, (time, event), callbacks=calls)
        calls[2] = [lambda info: info.epoch == 22 and info.stop()]  # 27, more than half
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            est.set_params(member_params=[{"stop_epoch": 2}, {"stop_epoch": 2}, {}])
            CompetingRisks(est, causes=[1, 2]).fit(X, (time, event), callbacks=calls)
    # A cause that was done before the interrupt had all 24 epochs, and its best one early.
    est = MasaSurvival(**{**TRAINED, "n_epochs": 24, "learning_rate": 1.0}, restore_best=True)
    model = CompetingRisks(est, causes=[1, 2])
    call = dict(eval_set=[(X[:200], (time[:200], event[:200]))], checkpoint_dir=tmp_path)
    late = {2: [lambda info: info.epoch == 9 and info.stop()]}
    with pytest.warns(UserWarning, match="cause 2 after 10 of 24 epochs.*before it got 24"):
        model.fit(X, (time, event), callbacks=late, **call)
    assert model.estimators_[0].best_iteration_ < 12
    for path in (tmp_path / "cause2").rglob("*.pt"):
        path.unlink()
    with pytest.warns(UserWarning, match="cause 2 after 10 of 24 epochs.*before it got 24"):
        model.fit(X, (time, event), callbacks=late, **call)


def test_a_cause_whose_training_diverges(tmp_path, monkeypatch):
    """The error names it, and what it advises works."""
    X, time, event = table()
    loss, broken, seen = GroupedHazard.per_sample_loss, [True], {1: [], 2: []}

    def diverges(self, y, raw):
        values = loss(self, y, raw)
        late = broken[0] and raw.requires_grad and len(seen[2]) >= 3
        return values * float("nan") if late else values

    monkeypatch.setattr(GroupedHazard, "per_sample_loss", diverges)
    model = CompetingRisks(MasaSurvival(**{**TRAINED, "batch_size": None}), causes=[1, 2])
    calls = {cause: [lambda info, cause=cause: seen[cause].append(info.epoch)] for cause in (1, 2)}
    with pytest.raises(NonFiniteError, match="^for the cause 2: .* epoch 3; .*, try amp=False$"):
        model.fit(X, (time, event), callbacks=calls)
    seen[2].clear()
    folder, y = tmp_path / "a", (time, event)
    with pytest.raises(NonFiniteError) as error:
        model.fit(X, y, callbacks=calls, checkpoint_dir=folder)
    said = str(error.value)
    assert "for the cause 2: " in said and "a new checkpoint_dir" in said
    # Another learning rate does not go on in this folder.
    broken[0], slower = False, clone(model).set_params(estimator__learning_rate=1e-3)
    with pytest.raises(ValueError, match="cause1.* belongs to another fit.*learning_rate"):
        slower.fit(X, y, checkpoint_dir=folder)
    slower.fit(X, y, checkpoint_dir=tmp_path / "b")
    # With a best epoch before, a cause keeps that, and the others are not lost.
    broken[0] = True
    seen[2].clear()
    model.set_params(estimator__restore_best=True)
    said = "^for the cause 2: the training diverged at epoch 3: .* The best epoch before"
    with pytest.warns(UserWarning, match=said) as given:
        model.fit(X, y, callbacks=calls, eval_set=[(X, y)])
    assert given[0].filename == __file__
    assert model.estimators_[1].best_iteration_ < 3 and seen[2] == [0, 1, 2]


def test_what_all_causes_have_to_say_is_said_once():
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**{**TRAINED, "n_epochs": 1, "compile": True,
                                           "ens_mode": "vectorized", "n_ens": 2,
                                           "model": "realmlp"}), causes=[1, 2])
    with pytest.warns(UserWarning, match="compile") as given:
        model.fit(X, (time, event))
    assert len(given) == 1


def test_a_cause_whose_refit_diverges_is_named(tmp_path, monkeypatch):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED, restore_best=True), causes=[1, 2])
    model.fit(X, (time, event), eval_set=[(X, (time, event))])
    refit = MasaSurvival.refit

    def diverges(self, X, y, *args, **kwargs):
        if y[:, 1].sum() == (event == 2).sum():
            raise NonFiniteError("Training loss became non-finite at epoch 12")
        return refit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(MasaSurvival, "refit", diverges)
    with pytest.raises(NonFiniteError, match="^for the cause 2: .*epoch 12$"):
        model.refit(X, (time, event))
    with pytest.raises(NonFiniteError, match="^for the cause 2: .*epoch 12.* new checkpoint_dir$"):
        model.refit(X, (time, event), checkpoint_dir=tmp_path)


def test_a_refit_that_diverges_asks_for_another_fit():
    X, time, event = table()
    model = MasaSurvival(**TRAINED, restore_best=True)
    model.fit(X, (time, event == 1), eval_set=[(X, (time, event == 1))])
    model.set_params(learning_rate=1e30, optimizer="sgd")
    with pytest.raises(NonFiniteError, match="non-finite at epoch .*fit again before the refit"):
        model.refit(X, (time, event == 1))


def test_causes_with_few_training_events_say_so_first():
    X, time, event = table()
    event = np.where((event == 2) & (np.cumsum(event == 2) > 60), 3, event)
    third = np.flatnonzero(event == 3)
    model, trained = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2, 3]), []

    def warned(n, weight=None):
        some = event.copy()
        some[third[n:]] = 0
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            model.fit(X, (time, some), weight, callbacks=[lambda _: trained.append(len(given))])
        assert trained[0] == len(given)  # before the first cause is trained, and once
        assert all(w.filename == __file__ for w in given)
        trained.clear()
        return [str(w.message) for w in given]

    assert warned(10) == []
    (message,) = warned(9)
    assert "fewer than 10 training rows have the event 3 (9): too few" in message
    weight = np.ones(400)
    weight[third[2:]] = weight[np.flatnonzero(event == 2)[5:]] = 0
    (message,) = warned(10, weight)
    assert "the event 2 (5), 3 (2): too few" in message


def test_events_after_the_last_one_of_the_training_rows():
    """The likelihood knows nothing of these, so a model that expects none is not worse."""
    X, time, event = table(600)
    known = np.where((event == 2) & (time > 0.75), 0, event)
    model = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, known))
    late = ((event == 2) & (time > 0.75)).sum()
    text = f"^for the cause 2: {late} of the {(event == 2).sum()} events came after 0.75, .* censor"
    with pytest.warns(UserWarning, match=text) as given:
        model.score(X, (time, event))
    assert len(given) == 1 and given[0].filename == __file__
    some = np.r_[np.flatnonzero(known == 2)[:36], np.flatnonzero((event == 2) & (time > 0.75))[:4]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.score(X[some], (time[some], event[some]))  # a tenth happens by chance
        model.score(X, (time, known))
        twelve = np.flatnonzero((event == 2) & (time > 0.75))[:12]
        rows = np.r_[np.flatnonzero(event != 2), twelve]
        held = [(X[rows] + 0.01, (time[rows], event[rows]))]
        by_order = clone(model).set_params(estimator__restore_best=True,
                                           estimator__eval_metric="c_index")
        by_order.fit(X, (time, known), eval_set=held)
        # So does the partial likelihood, which needs no curve of the training rows.
        by_order.set_params(estimator__objective="cox", estimator__eval_metric=None)
        by_order.fit(X, (time, known), eval_set=held)
    with pytest.warns(UserWarning, match="valid_0 has no event 2 until 0.75"):
        clone(model).set_params(estimator__restore_best=True).fit(X, (time, known), eval_set=held)


def test_an_auc_of_few_events_warns():
    X, time, event = table(400)
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, event))
    by_then = np.flatnonzero((event == 2) & (time <= 1.0))
    for n, few in ((10, False), (9, True), (1, True)):
        some = event.copy()
        some[by_then[n:]] = 0
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            assert np.isfinite(model.evaluate(X, (time, some), "auc", times=1.0)).all()
        assert len(given) == few
        if few:
            assert f"rests on only {n} row" in str(given[0].message)
            assert "event 2 until 1.0" in str(given[0].message)
            assert given[0].filename == __file__


def test_a_refit_with_other_settings():
    X, time, event = table()
    kw = {**TRAINED, "n_epochs": 6, "batch_size": "auto"}
    model = CompetingRisks(MasaSurvival(**kw, restore_best=True, validation_fraction=0.25),
                           causes=[1, 2]).fit(X, (time, event))
    kept = model.estimators_[0].batch_size_, model.estimators_[0]._n_intervals
    same = model.refit(X, (time, event)).estimators_[0]
    assert (same.batch_size_, same._n_intervals) == kept
    # Next month's refit starts from this one. More rows would choose other values.
    many = np.repeat(np.arange(400), 5)
    again = model.refit(X, (time, event)).refit(X[many], (time[many], event[many]))
    est = again.estimators_[0]
    assert (est.batch_size_, est._n_intervals) == kept
    assert (est.batch_size, est.n_intervals) == ("auto", None)
    model.set_params(estimator__batch_size=32, estimator__n_intervals=4)
    for est in model.refit(X, (time, event)).estimators_:
        assert est.batch_size_ == 32 and est._n_intervals == 4
    model.set_params(estimator__batch_size="auto", estimator__n_intervals=None)
    model.refit(X, (time, event)).refit(X, (time, event))
    for name, value in (("n_epochs", 9), ("n_ens", 3), ("lr_scheduler", "cosine"),
                        ("stop_epoch", 2), ("eval_metric", "ibs")):
        other = clone(model.estimator)
        model.estimator.set_params(**{name: value})
        with pytest.raises(ValueError, match=f"chosen with {name}=.*, not {value!r}: fit again"):
            model.refit(X, (time, event))
        model.estimator = other


def test_a_refit_with_another_metric(tmp_path):
    """The epochs are those that the first one chose."""
    X, time, event = table()
    y, own = (time, event), make_metric(lambda y, p: float(p.sum()), name="own")
    fit = {**TRAINED, "restore_best": True, "validation_fraction": 0.25}
    without_name = partial(lambda k, y, p: float(p.sum()), 1)
    for was, same, others in (
        (without_name, [without_name], [None, own]),
        (None, "survival_nll", ["c_index", own]),
        (["c_index", "ibs"], "c_index", [None, ["ibs", "c_index"]]),
        (own, [own, "ibs"], ["ibs", None]),
    ):
        model = CompetingRisks(MasaSurvival(**fit, eval_metric=was), causes=[1, 2]).fit(X, y)
        for one in (model, model.refit(X, y)):  # which chose none, and keeps the old epochs
            one.set_params(estimator__eval_metric=same).refit(X, y)
            for other in others:
                one.set_params(estimator__eval_metric=other)
                with pytest.raises(ValueError, match="chosen with eval_metric=.*: fit again, or"):
                    one.refit(X, y)
            one.set_params(estimator__eval_metric=was)
    with pytest.warns(UserWarning, match="eval_metric"):  # the last one, which gets lost
        model.save_model(tmp_path / "m")
    CompetingRisks.load_model(tmp_path / "m").set_params(estimator__eval_metric=own).refit(X, y)


def test_a_refit_with_other_members(tmp_path):
    X, time, event = table()
    y, chosen = (time, event), [{"stop_epoch": 6}, {"learning_rate": 0.01}]
    estimator = MasaSurvival(**TRAINED, restore_best=True, validation_fraction=0.25, n_ens=2,
                             member_params=chosen)
    model = CompetingRisks(estimator, causes=[1, 2]).fit(X, y)
    again = model.refit(X, y)
    again.save_model(tmp_path / "m")
    for one in (model, again, CompetingRisks.load_model(tmp_path / "m")):
        best = [est.best_iterations_ for est in one.estimators_]
        one.set_params(estimator__member_params=[{**chosen[0], "learning_rate": 0.02}, {}])
        assert [est.best_iterations_ for est in one.refit(X, y).estimators_] == best
        for other in (None, [{"stop_epoch": 7}, {}], [{"stop_epoch": 6}] * 2):
            one.set_params(estimator__member_params=other)
            with pytest.raises(ValueError, match="with the stop_epoch of member_params={0: 6}, no"):
                one.refit(X, y)


def test_a_refit_trains_every_cause_to_its_epoch_on_all_rows(tmp_path):
    X, time, event = table()
    estimator = MasaSurvival(**{**TRAINED, "n_epochs": 30}, restore_best=True, random_state=1,
                             validation_fraction=0.25)
    chosen = CompetingRisks(estimator, causes=[1, 2]).fit(X, (time, event))
    weight = np.arange(400) % 3
    whole = chosen.refit(X, (time, event), weight)
    epochs = [est.best_iteration_ for est in chosen.estimators_]
    assert epochs[0] != epochs[1]
    for est, own, cause in zip(chosen.estimators_, whole.estimators_, [1, 2], strict=True):
        alone = est.refit(X, (time, event == cause), weight)
        np.testing.assert_array_equal(own.predict(X), alone.predict(X))
    same = CompetingRisks(clone(estimator).set_params(n_epochs=0, validation_fraction=None,
                                                      restore_best=False), causes=[1, 2])
    same.fit(X, (time, event), weight)  # what the rows themselves say
    np.testing.assert_array_equal(whole._ties, same._ties)
    np.testing.assert_array_equal(whole._least, same._least)
    assert whole.estimator.get_params() == estimator.get_params()  # for another fit
    whole.save_model(tmp_path / "whole")
    loaded = CompetingRisks.load_model(tmp_path / "whole")
    assert loaded.estimator.get_params() == estimator.get_params()
    np.testing.assert_array_equal(
        loaded.predict_cumulative_incidence(X), whole.predict_cumulative_incidence(X))
    with pytest.raises(ValueError, match="no training row has the event 2"):
        chosen.refit(X[event != 2], (time[event != 2], event[event != 2]))
    with pytest.raises(ValueError, match="refit needs a best epoch"):
        CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, event)).refit(
            X, (time, event))
    second = CompetingRisks(estimator, causes=[1, 2]).fit(X, (time, event), init_model=whole)
    with pytest.raises(ValueError, match="pass it to refit"):
        second.refit(X, (time, event))
    second.refit(X, (time, event), init_model=whole, checkpoint_dir=tmp_path / "c")
    assert {path.name for path in (tmp_path / "c").iterdir()} == {"cause1", "cause2"}


def test_a_refit_has_the_settings_that_it_shows(tmp_path):
    """Such as another seed for each of several models that are averaged."""
    X, time, event = table()
    estimator = MasaSurvival(**TRAINED, restore_best=True, validation_fraction=0.25)
    chosen = CompetingRisks(estimator, causes=[1, 2]).fit(X, (time, event))
    curves = [chosen.set_params(estimator__random_state=s).refit(X, (time, event))
              .predict_cumulative_incidence(X) for s in (0, 1)]
    assert np.abs(curves[0] - curves[1]).max() > 1e-3
    assert chosen.estimators_[0].random_state == 42  # what was fitted stays
    own = CompetingRisks(clone(estimator).set_params(batch_transform=_as_it_is), causes=[1, 2])
    with pytest.warns(UserWarning, match="batch_transform"):
        own.fit(X, (time, event)).save_model(tmp_path / "m")
    loaded = CompetingRisks.load_model(tmp_path / "m")
    with pytest.raises(ValueError, match="batch_transform.* set them again"):
        loaded.refit(X, (time, event))
    again = loaded.set_params(estimator__batch_transform=_as_it_is).refit(X, (time, event))
    np.testing.assert_array_equal(
        again.predict_cumulative_incidence(X),
        own.refit(X, (time, event)).predict_cumulative_incidence(X))


def test_a_setting_that_cannot_be_saved_is_named(tmp_path):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, event))
    model.set_params(estimator__eval_metric=make_metric(lambda y, p: 0.0, name="own"))
    with pytest.warns(UserWarning, match="eval_metric"):
        model.save_model(tmp_path / "m")


def _as_it_is(batch):
    return batch


def test_settings_that_change_after_the_fit_are_for_the_next_one(tmp_path):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, event))
    want = model.score(X, (time, event)), model.evaluate(X, (time, event))
    model.set_params(causes=[2, 1])
    assert model.score(X, (time, event)) == want[0]
    np.testing.assert_array_equal(model.evaluate(X, (time, event)), want[1])
    model.save_model(tmp_path / "m")
    loaded = CompetingRisks.load_model(tmp_path / "m")
    assert loaded.causes_ == [1, 2] and loaded.score(X, (time, event)) == want[0]


def test_rows_that_are_certain_to_end_have_a_brier_score():
    """The parts of 1 can add up to a little more than 1, the score of which was nan."""
    rng = np.random.default_rng(0)
    X, time = np.zeros((4000, 1)), np.arange(4000) % 400 + 1.0
    event = rng.integers(1, 3, 4000)
    event[-1] = 0
    estimator = MasaSurvival(**UNTRAINED, n_intervals=30)
    model = CompetingRisks(estimator, causes=[1, 2]).fit(X, (time, event))
    factors = rng.uniform(0, 20, (4000, 1, 30)), np.full((4000, 1, 30), -40.0)  # hardly any 2
    for est, factor in zip(model.estimators_, factors, strict=True):
        est._predict_members_transformed = lambda X, f=factor: f
    assert model.predict_cumulative_incidence(X).max() <= 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(model.evaluate(X, (time, event))).all()


@pytest.mark.parametrize("causes", [[1, 2], np.array([2, 1]), (2.0, 1.0)])
def test_a_saved_model_predicts_the_same(tmp_path, causes):
    X, time, event = table()
    estimator = MasaSurvival(**TRAINED, n_ens=2, restore_best=True, validation_fraction=0.2)
    model = CompetingRisks(estimator, causes=causes).fit(X, (time, event))
    model.save_model(tmp_path / "model")
    (folder,) = (path for path in (tmp_path / "model").iterdir() if path.is_dir())
    assert {path.name for path in folder.iterdir()} == {"cause1", "cause2"}
    first = MasaSurvival.load_model(folder / "cause1")
    np.testing.assert_array_equal(
        first.predict(X), model.estimators_[list(causes).index(1)].predict(X))
    other = CompetingRisks.load_model(tmp_path / "model")
    assert list(other.causes) == list(causes)
    assert other.estimator.get_params() == estimator.get_params()
    np.testing.assert_array_equal(other.times_, model.times_)
    for age in (0.0, 0.5):
        np.testing.assert_array_equal(
            other.predict_cumulative_incidence(X, alive_at=age),
            model.predict_cumulative_incidence(X, alive_at=age))
    assert other.score(X, (time, event)) == model.score(X, (time, event))
    with pytest.raises(ValueError, match="CompetingRisks"):
        MasaSurvival.load_model(tmp_path / "model")
    with pytest.raises(ValueError, match="MasaSurvival"):
        CompetingRisks.load_model(folder / "cause2")
    with pytest.raises(NotFittedError):
        clone(model).save_model(tmp_path / "other")


def test_the_score_is_the_likelihood_of_when_and_why():
    X, time, event = table(600, grid=None)
    start = np.where(time > 0.2, 0.1, 0.0)
    good = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, event))
    poor = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, event))
    assert good.score(X, (time, event)) > poor.score(X, (time, event)) + 0.1
    each = [est.evaluate(X, (time, event == k)) for k, est in enumerate(good.estimators_, 1)]
    assert good.score(X, (time, event)) == pytest.approx(-sum(each))
    assert np.isfinite(good.score(X, (start, time, event)))
    grid = {"estimator__learning_rate": [1e-6, 0.03]}
    search = GridSearchCV(clone(good), grid, cv=3).fit(X, np.column_stack([time, event]))
    assert search.best_params_ == {"estimator__learning_rate": 0.03}


def test_every_network_runs_once_for_each_prediction(monkeypatch):
    X, time, event = table()
    model = CompetingRisks(MasaSurvival(**TRAINED, n_ens=2), causes=[1, 2]).fit(X, (time, event))
    whole, runs, sizes = model.predict_cumulative_incidence(X, [0.5]), [], []
    monkeypatch.setattr("masamlp.competing._VALUES_AT_ONCE", 500)
    for est in model.estimators_:
        run, mean = est._predict_members_transformed, est._mean_hazard
        monkeypatch.setattr(est, "_predict_members_transformed",
                            lambda X, run=run: runs.append(len(X)) or run(X))
        monkeypatch.setattr(est, "_mean_hazard", lambda out, steps, w, mean=mean: sizes.append(
            out.shape[0] * out.shape[1] * steps.shape[-1]) or mean(out, steps, w))
    np.testing.assert_allclose(model.predict_cumulative_incidence(X, [0.5]), whole, rtol=1e-12)
    assert runs == [400, 400]
    assert max(sizes) <= 500  # rows x members x the two steps until 0.5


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
        error = ((curve[:, k] - had) ** 2).mean(axis=0)
        want = np.sum(np.diff(at) * (error[1:] + error[:-1]) / 2) / (at[-1] - at[0])
        assert got[k] == pytest.approx(want, rel=1e-9)
        for i, t in enumerate(at):
            assert model.evaluate(X, (time, event), times=t)[k] == pytest.approx(error[i], rel=1e-9)
    # Censored rows hardly change it.
    end = rng.exponential(2.0, 20_000)
    seen = np.minimum(time, end), np.where(time <= end, event, 0)
    np.testing.assert_allclose(model.evaluate(X, seen, times=at), got, rtol=0.03)


def test_a_row_that_outlived_all_training_rows():
    X, time, event = table(300)
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, event))
    last = model.estimators_[0].last_time_
    for predict in (model.predict_cumulative_incidence, model.predict_survival_function):
        with pytest.warns(UserWarning, match="^1 of the 3 rows have an alive_at after") as given:
            got = predict(X[:3], [0.5, 1.0], alive_at=[0.0, last + 1, 0.2])
        assert np.isnan(got[1]).all() and not np.isnan(got[[0, 2]]).any()
        assert [w.filename for w in given] == [__file__]


def test_auc_of_each_cause():
    """A row that ended by the other cause will never have this one."""
    X, time, event = table(300)
    model = CompetingRisks(MasaSurvival(**TRAINED), causes=[1, 2]).fit(X, (time, event))
    got = model.evaluate(X, (time, event), "auc", times=1.0)
    risk = model.predict_cumulative_incidence(X, [1.0])[:, :, 0]
    for k, cause in enumerate([1, 2]):
        own = np.where(event == 0, 0, np.where(event == cause, 1, 2))
        assert got[k] == pytest.approx(auc_by_pairs(time, own, risk[:, k], 1.0), rel=1e-9)
        assert got[k] > 0.65
    with pytest.raises(ValueError, match="'auc' needs one time"):
        model.evaluate(X, (time, event), "auc")
    with pytest.raises(ValueError, match="Unknown metric 'c_index'.*'ibs', 'auc'"):
        model.evaluate(X, (time, event), "c_index")
    only = np.where(event == 2, 0, event)
    with pytest.warns(UserWarning, match="no row has its event 2 until 1.0: nan") as given:
        some = model.evaluate(X, (time, only), "auc", times=1.0)
    assert some[0] > 0.65 and np.isnan(some[1]) and given[0].filename == __file__
    with pytest.raises(UndefinedMetricError, match="no row has its event 1 until 1.0"):
        model.evaluate(X, (time, np.zeros(300)), "auc", times=1.0)


def test_times_of_the_brier_score():
    X, time, event = table(300)
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, event))
    for times in ([1.0, 0.5], [[0.5], [1.0]], [-1.0, 1.0], [np.inf], []):
        with pytest.raises(ValueError, match="times must rise, be finite and not negative"):
            model.evaluate(X, (time, event), "ibs", times)
    with pytest.raises(ValueError, match="X has 300 rows and y has 299"):
        model.evaluate(X, (time[1:], event[1:]))
    short = np.minimum(time, 1.0), np.where(time <= 1, event, 0)
    want = model.evaluate(X, short, times=[0.5, 1.0])
    with pytest.warns(UserWarning, match=r"goes without the times \[2.0\]") as given:
        np.testing.assert_array_equal(model.evaluate(X, short, times=[0.5, 1.0, 2.0]), want)
    assert len(given) == 1 and given[0].filename == __file__
    own = CompetingRisks(MasaSurvival(**UNTRAINED, times=[0.5, 1.0, 2.0]), causes=[1, 2])
    with pytest.warns(UserWarning, match=r"goes without the times \[2.0\]") as given:
        np.testing.assert_array_equal(own.fit(X, (time, event)).evaluate(X, short), want)
    assert len(given) == 1 and given[0].filename == __file__
    early = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, short)
    with pytest.warns(UserWarning, match=r"times \[2.0\] are after 1.0, the longest") as given:
        early.evaluate(X, (time, event), times=[0.5, 2.0])
    assert len(given) == 1 and given[0].filename == __file__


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


def test_a_bare_validation_pair_needs_a_list():
    X, time, event = table(60)
    with pytest.raises(ValueError, match=r"Pass eval_set=\[\(X_valid, y_valid\)\]"):
        CompetingRisks(MasaSurvival(**UNTRAINED), [1, 2]).fit(
            X, (time, event), eval_set=(X, (time, event))
        )


def test_a_sparse_table_with_validation_fraction_says_what_to_change():
    from scipy.sparse import csr_matrix

    model = CompetingRisks(MasaSurvival(n_epochs=1, restore_best=True, validation_fraction=0.25),
                           causes=[1, 2])
    y = np.column_stack([np.arange(40) + 1, np.arange(40) % 3])
    with pytest.raises(ValueError, match="sparse input is not supported"):
        model.fit(csr_matrix(np.eye(40)), y)


def test_a_strange_table_is_named_once_for_all_causes():
    X, time, cause = table()
    model = CompetingRisks(MasaSurvival(**UNTRAINED), causes=[1, 2]).fit(X, (time, cause))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model.predict_cumulative_incidence(np.full((50, 3), np.nan), [1.0])
    assert sum("is blank" in str(w.message) for w in said) == 3  # one for each column
