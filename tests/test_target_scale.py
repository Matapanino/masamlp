"""Only the first, user-supplied validation target is compared to training."""

import warnings

import numpy as np
import pandas as pd
import pytest

from masamlp import (
    CompetingRisks,
    MasaClassifier,
    MasaRegressor,
    MasaSurvival,
    cross_fit,
    interval_times,
)
from masamlp.survival import as_survival_target
from masamlp.utils.validation import warn_target_scale

X = np.random.default_rng(42).normal(size=(100, 3))
Y = np.arange(100, 120)
SMALL = dict(n_epochs=2, model_params={"d": 8, "n_blocks": 1}, random_state=3, device="cpu")


def notices(model, a, b, w=None, v=None, extra=()):
    pair = (X[50:50 + len(b)], b)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.fit(X[:len(a)], a, w, eval_set=[pair if v is None else (*pair, v), *extra])
    return [str(item.message) for item in seen if "same unit" in str(item.message)]


@pytest.mark.parametrize("b", [100 * Y, np.log1p(Y), (Y - Y.mean()) / Y.std()])
def test_one_transform(b):
    [message] = notices(MasaRegressor(**SMALL), Y, b)
    size = np.sort(np.abs(b))[9]
    assert "The targets of the first eval_set differ greatly in size from those of tr" in message
    assert f"(typical absolute value {size:.3g}, in training 109)" in message


def test_only_first_and_enough_positive_rows():
    model = MasaRegressor(**SMALL)
    assert not notices(model, Y, Y[::-1], extra=[(X[70:90], Y * 100)])
    for a, b in [(Y[:-1], Y * 100), (Y, Y[:-1] * 100)]:
        assert not notices(model, a, b)
    w = np.r_[np.ones(19), 0]
    assert not notices(model, Y, Y * 100, w=w)
    assert not notices(model, Y, Y * 100, v=w)
    w = np.repeat([1, 0], 20)
    assert len(notices(model, np.r_[Y, Y * 100], np.r_[Y * 100, Y], w, w)) == 1


def test_columns():
    x = np.arange(-10, 11)
    a = np.column_stack((x, x, x))
    model = MasaRegressor(**SMALL)
    assert not notices(model, a, a * 3)
    [message] = notices(model, a, a * [1, 100, 1])
    assert "first eval_set in column 1 differ" in message
    assert "value 500, in training 5)" in message
    [message] = notices(model, a, a * [1, 100, 100])
    assert "first eval_set in column 1 and 1 others differ" in message
    [message] = notices(model, x * 100, x)
    assert "first eval_set differ" in message


def test_ordinary_shifts_are_silent():
    """Later rows of a growing target, years, and a price that moves little beside its level."""
    model = MasaRegressor(**SMALL)
    growth = 100 * 2 ** np.linspace(0, 3, 100)
    for y in (growth, np.log1p(growth), np.linspace(1990, 2020, 100), 9.99 + np.arange(100) / 1e4):
        assert not notices(model, y[:80], y[80:])


def scale(y, valid, *weights, **kwargs):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        warn_target_scale(np.asarray(y, float), np.asarray(valid, float), *weights, **kwargs)
    return [str(item.message) for item in seen]


def test_limits():
    y = np.random.default_rng(0).permutation(np.arange(1, 101))
    assert scale(y, 3 * y) == [] and scale(3 * y, y) == []  # they overlap
    flat = np.ones(50)
    assert len(scale(flat, 3 * flat)) == len(scale(3 * flat, flat)) == 1
    assert scale(flat, 2.99 * flat) == scale(2.99 * flat, flat) == []
    for share, warns in ((0.79, 0), (0.80, 1)):
        other = np.where(np.arange(100) < 100 * share, 5, 1)[y - 1]
        assert len(scale(flat, other)) == len(scale(other, flat)) == warns
    with_gaps = np.r_[flat, np.nan, np.inf]
    assert len(scale(with_gaps, np.r_[9 * flat[:20], np.nan])) == 1
    assert scale(with_gaps, np.r_[9 * flat[:19], np.nan]) == []


def test_weights_count_by_their_size():
    light, own = np.arange(900) / 900, 10 + np.arange(100) / 100
    order = np.random.default_rng(0).permutation(1000)
    y, w = np.r_[light, own][order], np.r_[np.full(900, 0.001), np.ones(100)][order]
    assert scale(y, own, w) == [] and len(scale(y, own)) == 1
    assert scale(own, y, None, w) == [] and len(scale(own, y)) == 1
    [message] = scale(y, light, w)
    assert "typical absolute value 0.499, in training 10.5" in message
    # As many rows as 20 equal ones are needed, whatever the scale of the weights.
    for n, warns in ((19, 0), (20, 1)):
        w = np.r_[np.full(n, 0.3), np.full(40 - n, 1e-9)].astype("float32")
        assert len(scale(np.ones(40), 9 * np.ones(40), w)) == warns
        assert len(scale(np.ones(40), 9 * np.ones(40), None, w)) == warns


def test_ties_and_types():
    model = MasaRegressor(**SMALL)
    a = np.zeros((20, 1), dtype=bool)
    assert not notices(model, a, np.ones(20) * 0)
    assert not notices(model, a, np.arange(20) >= 5)
    assert len(notices(model, a, np.arange(20) >= 4)) == 1
    b = pd.Series(Y * 100, index=np.arange(20) * 3, dtype=object)
    assert len(notices(model, Y.astype("float16"), b)) == 1


def test_many_zeros_and_a_few_large_values():
    """The 90 % points of two draws of one distribution can lie far apart."""
    a, b = np.repeat([0.0, 1, 1000], [40, 6, 4]), np.repeat([0.0, 1, 1000], [16, 1, 3])
    assert np.percentile(a, 90) == 1 and np.percentile(b, 90) == 1000
    assert not notices(MasaRegressor(**SMALL), a, b)


def test_classifier_and_folds():
    assert not notices(MasaClassifier(**SMALL), np.arange(20) >= 19, np.ones(20))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        folds = [(np.arange(20), np.arange(20, 40)), (np.arange(20, 40), np.arange(20))]
        cross_fit(MasaRegressor(**SMALL), X[:40], np.r_[Y, Y * 100], cv=folds)
    assert not any("same unit" in str(item.message) for item in seen)


@pytest.mark.parametrize("competing", [False, True])
def test_observed_times(competing):
    model = MasaSurvival(**SMALL)
    event = np.tile([0, 1, 0, 2], 5)
    if competing:
        model = CompetingRisks(model, [1, 2])
    else:
        event = event > 0
    # Row by row: the light rows have the times of the other table.
    w = np.tile([1, 0.01], 20)
    times = np.where(w == 1, np.repeat(Y, 2), 100.0 * np.repeat(Y, 2))
    both = np.repeat(event, 2)
    with pytest.warns(UserWarning, match="same unit") as seen:
        sets = [(X[40:60], (100 * Y, event)), (X[60:80], (Y, event))]
        model.fit(X[:40], (times, both), w, eval_set=sets)
    [message] = [str(item.message) for item in seen if "same unit" in str(item.message)]
    assert "The observed times of the first eval_set differ" in message
    assert "value 1.09e+04, in training 110)" in message
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.fit(X[:40], (times, both), w, eval_set=[(X[40:60], (Y, event))])
        model.fit(X[:40], (times, both), w)
    assert not any("same unit" in str(item.message) for item in seen)


def test_predictions_unchanged(monkeypatch):
    def predict():
        model = MasaRegressor(**SMALL, restore_best=True)
        messages = notices(model, Y, Y * 100)
        return messages, model.predict(X[70:])

    messages, before = predict()
    assert messages
    monkeypatch.setattr("masamlp.sklearn.warn_target_scale", lambda *args, **kwargs: None)
    messages, after = predict()
    assert not messages
    assert before.tobytes() == after.tobytes()


@pytest.mark.parametrize("swap", [False, True])
def test_true_times_next_to_wide_intervals_are_no_other_scale(swap):
    """Most events are in the first weeks, and the visits are yearly: the middle is half a year."""
    rng = np.random.default_rng(0)
    time = rng.exponential(0.1, 600)
    wide = as_survival_target(interval_times(np.floor(time), np.ceil(time)))
    true = as_survival_target((time, np.ones(600)))
    sides = (true, wide) if swap else (wide, true)
    assert scale(*sides, survival=True) == []
    wide = as_survival_target(interval_times(np.floor(20 * time), np.ceil(20 * time)))
    days = as_survival_target((20 * time * 365, np.ones(600)))
    for other in ((days, wide), (wide, days)):  # days, where the visits count years
        assert len(scale(*other, survival=True)) == 1


def test_rows_that_no_visit_reached_have_no_size():
    """Most rows left before their first visit, so nothing is known of their times."""
    time = np.random.default_rng(0).exponential(0.1, 600)
    upper = np.where(np.arange(600) % 10, np.inf, 1.0)
    unknown = as_survival_target(interval_times(np.zeros(600), upper))
    assert scale(unknown, as_survival_target((time, np.ones(600))), survival=True) == []


@pytest.mark.parametrize("unit, said", [(1, 0), (365, 1)])
@pytest.mark.parametrize("both", [False, True])
def test_rows_without_a_visit_beside_others(unit, said, both):
    """Most rows left before their first visit, and the others were seen each quarter."""
    rng = np.random.default_rng(0)
    time = rng.exponential(1.5, 1000)
    lower, upper = np.floor(4 * time) / 4, np.ceil(4 * time) / 4
    left = rng.random(1000) < 0.85
    lower[left], upper[left] = 0, np.inf
    valid = np.floor(4 * time[:300]) / 4, np.ceil(4 * time[:300]) / 4
    train = as_survival_target(interval_times(unit * lower, unit * upper))
    valid = interval_times(*valid) if both else (time[:300], np.ones(300))
    valid = as_survival_target(valid)
    assert len(scale(train, valid, survival=True)) == said
    assert len(scale(valid, train, survival=True)) == said


def test_visits_beside_true_times_with_weights_and_few_events():
    """Rows of weight 0 do not count, and a row that is still watched has its last visit."""
    time = np.random.default_rng(0).exponential(1.5, 400)
    true = as_survival_target((time, np.ones(400)))
    years = as_survival_target(interval_times(np.floor(4 * time) / 4, np.ceil(4 * time) / 4))
    mixed = np.r_[true, as_survival_target((365 * time, np.ones(400)))]
    for days, said in ([0, 0], [1, 1]):
        weight = np.repeat([1 - days, days], 400)
        assert len(scale(years, mixed, None, weight, survival=True)) == said
        assert len(scale(mixed, years, weight, None, survival=True)) == said
    last = np.random.default_rng(1).uniform(3, 4, 400)
    watched = as_survival_target(interval_times(last, np.where(np.arange(400) % 40, np.inf, last)))
    for unit, said in ([1, 0], [365, 1]):
        other = as_survival_target((unit * last, np.arange(400) % 40 == 0))
        assert len(scale(watched, other, survival=True)) == said
        assert len(scale(other, watched, survival=True)) == said
