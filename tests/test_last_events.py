"""Rows with an event that are followed for longer than the rows without one."""

import warnings

import numpy as np
import pytest

from masamlp import CompetingRisks, MasaSurvival, cross_fit, interval_times
from masamlp.survival import as_survival_target, warn_of_last_events

SMALL = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=1, device="cpu")


def study(rows=1000, seed=0):
    """True times, and the planned visits, which end at about 6."""
    rng = np.random.default_rng(seed)
    visits = np.arange(1, 7) + rng.uniform(-0.3, 0.3, (rows, 6))
    return rng.normal(size=(rows, 2)), rng.exponential(5, rows), visits


def said(call, *args, **given):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args, **given)
    return [str(w.message) for w in caught if "end with an event" in str(w.message)]


@pytest.mark.parametrize("objective", ["hazard", "cox"])
def test_a_register_beside_visits(objective):
    X, event, visits = study()
    last = visits[:, -1]
    model = MasaSurvival(**SMALL, objective=objective)
    for until, told in ((last, 0), (np.full(1000, 7.0), 1)):
        known = event <= until
        y = np.where(known, event, last), known
        found = said(model.fit, X, y)
        assert len(found) == told
    end = last[~known].max()
    late = (known & (event > end)).sum()
    assert f"all {late} training rows that were watched beyond {end:.6g} end" in found[0]


def test_visits_after_the_end_of_the_study():
    X, event, visits = study()
    more = np.c_[visits, visits[:, -1:] + 1]
    for plan, told in ((visits, 0), (more, 1)):
        hit = plan >= event[:, None]
        found = hit.any(axis=1)
        first = hit.argmax(axis=1)
        before = np.c_[np.zeros(1000), plan][np.arange(1000), first]
        lower = np.where(found, before, visits[:, -1])
        upper = np.where(found, plan[np.arange(1000), first], np.inf)
        assert len(said(MasaSurvival(**SMALL).fit, X, interval_times(lower, upper))) == told


@pytest.mark.parametrize("seed", range(5))
def test_ordinary_studies_are_silent(seed):
    X, event, visits = study(seed=seed)
    rng = np.random.default_rng(seed)
    for end in (
        rng.exponential(5, 1000),  # leave at any time
        np.full(1000, 3.0),  # one end for all
        5 - rng.uniform(0, 3, 1000),  # enter over three years, one end
        np.where(rng.random(1000) < 0.05, rng.exponential(5, 1000), np.inf),  # few are lost
        np.r_[0.1, np.full(999, np.inf)],  # only one is, soon
    ):
        y = np.minimum(event, end), event <= end
        assert not said(MasaSurvival(**SMALL).fit, X, y)


@pytest.mark.parametrize("end, told", [(3.3, 0), (2.5, 1)])
def test_nothing_to_say_where_the_curve_is_low_already(end, told):
    event = np.random.default_rng(0).exponential(1, 5000)
    known = (event <= end) | (np.arange(5000) % 2 == 0)
    y = np.c_[np.where(known, event, end), known]
    assert len(said(warn_of_last_events, y)) == told


def test_losses_long_before_the_last_events_do_not_count():
    told = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        event = rng.exponential(5, 1000)
        end = np.where(rng.random(1000) < 0.1, rng.exponential(1, 1000), np.inf)  # soon or never
        told += len(said(warn_of_last_events, np.c_[np.minimum(event, end), event <= end]))
    assert told <= 2


def test_the_upper_end_of_an_interval_counts():
    lower = np.r_[np.arange(300) % 5, np.full(300, 5.0), np.full(300, 4.9)]
    upper = np.r_[np.arange(300) % 5 + 1, np.full(300, np.inf), np.full(300, 5.05)]
    found = said(warn_of_last_events, as_survival_target(interval_times(lower, upper)))
    assert len(found) == 1 and "all 300 training rows that were watched beyond 5 " in found[0]


def test_rows_of_weight_0_and_late_entries():
    X, event, visits = study()
    known = event <= 7
    time = np.where(known, event, visits[:, -1])
    model = MasaSurvival(**SMALL)
    assert not said(model.fit, X, (time, known), (time <= 5.7) | ~known)
    start = np.where(np.arange(1000) % 2, 0, 0.2 * time)
    assert len(said(model.fit, X, (start, time, known))) == 1


def test_said_once():
    X, event, visits = study()
    kind = np.where(event <= 7, 1 + np.arange(1000) % 2, 0)
    time = np.where(kind > 0, event, visits[:, -1])
    risks = CompetingRisks(MasaSurvival(**SMALL), causes=[1, 2])
    assert len(said(risks.fit, X, (time, kind))) == 1
    risks.estimator.set_params(restore_best=True)
    assert len(said(risks.fit, X, (time, kind), None, [(X, (time, kind))])) == 1
    assert len(said(risks.refit, X, (time, kind))) == 1
    assert len(said(cross_fit, MasaSurvival(**SMALL), X, (time, kind > 0))) == 1
    risks = CompetingRisks(MasaSurvival(**SMALL), causes=[-1, -2])
    assert len(said(risks.fit, X, (time, -kind))) == 1


def test_causes_that_come_early_and_late():
    X, event, visits = study()
    risks = CompetingRisks(MasaSurvival(**SMALL), causes=[1, 2])
    early = np.arange(1000) % 3 == 0
    time = np.where(early, 0.2 * event / event.max(), 1 + event)
    assert not said(risks.fit, X, (time, 1 + ~early))  # nobody without an event
    late = event <= 7
    time = np.where(late, event, visits[:, -1])
    found = said(risks.fit, X, (time, np.where(late, 1 + (event > 5), 0)))
    assert len(found) == 1 and "for the cause" not in found[0]


def test_last_fifty_and_weighted_curve():
    t = np.arange(1, 81)
    y = np.c_[t, (t <= 30) | (t > 60)]
    assert not said(warn_of_last_events, y[:-1])
    message, = said(warn_of_last_events, y)
    assert "30 of the 50 that ended from 11 to 60" in message
    late = np.where(t > 30, 30, 0)
    assert not said(warn_of_last_events, np.c_[y, late])
    y[10:60, 0] = 60
    for size, expected in ((39, 1), (60, 0)):
        found = said(warn_of_last_events, y, np.where((t > 10) & (t <= 30), size, 1))
        assert len(found) == expected
        if found:
            assert "from 0.06 to nearly" in found[0]
