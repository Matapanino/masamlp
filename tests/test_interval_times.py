"""Events known only between two visits."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from masamlp import CompetingRisks, MasaSurvival, cross_fit, interval_times
from masamlp.core.survival import (
    ConcordanceIndex,
    PopulationCurve,
    SurvivalNLL,
)

KW = dict(model="realmlp", model_params={"hidden_sizes": [8]}, device="cpu", n_epochs=4)
X = np.random.default_rng(3).normal(size=(80, 3))
T = np.tile([1, 2, 2, 2], 20)
D = np.tile([1, 1, 1, 0], 20)
Y = interval_times(np.tile([0, 1, 0, 2], 20), np.where(D, T, np.inf))


def hazard_at(curve, times):
    return np.r_[0, curve.total][curve.times.searchsorted(times, "right")]


def test_array():
    y = interval_times([[1], [2]], [1, np.nan])
    assert y.dtype == np.dtype([("lower", "f8"), ("upper", "f8")])
    assert y.tolist() == [(1, 1), (2, np.inf)]
    for none in ([3, None], pd.Series([3, pd.NA], dtype=object), np.ma.array([3, 9], mask=[0, 1])):
        assert interval_times([1, 2], none).tolist() == [(1, 3), (2, np.inf)]
        with pytest.raises(ValueError, match="lower must be finite"):
            interval_times(none, [4, 10])
    turned = Y[["upper", "lower"]]  # its fields have names
    model = MasaSurvival(**KW)
    np.testing.assert_array_equal(model._read_target(turned), model._read_target(Y))


@pytest.mark.parametrize("a,b,why", [
    ([np.nan], [1], "finite"), ([np.inf], [np.inf], "finite"),
    ([-1], [1], "negative"), ([1], [-np.inf], "negative"), ([2], [1], "upper"),
    ([], [], "row"), ([1], [1, 2], "length"), ([[1, 1]], [2], "column"),
    ([1], [[2, 3]], "column"), ([np.datetime64("2000")], [2], "dates"),
    ([1], [np.timedelta64(1, "D")], "durations"),
])
def test_bad_times(a, b, why):
    with pytest.raises(ValueError, match=why):
        interval_times(a, b)


def test_ic():
    # BETWEEN IC: equal expected counts 1.5 at each visit, one survivor.
    m = MasaSurvival(**KW, restore_best=True, early_stopping_rounds=2)
    y = m._read_target(Y[:4])
    obj, packed = m._setup_target(y)
    a, b = np.log(4 / 2.5), np.log(2.5)
    np.testing.assert_allclose(hazard_at(m._curve, [1, 2]), [a, a + b])
    np.testing.assert_array_equal(m._curve.cuts, [1, 2])
    raw = torch.tensor(np.log([[2., 3.]] * 4), requires_grad=True)
    loss = obj.per_sample_loss(torch.tensor(packed), raw)
    u, v = 2 * a, 3 * b
    expected = [-np.log(-np.expm1(-u) / a), u - np.log(-np.expm1(-v) / b),
                -np.log(-np.expm1(-u-v) / (a+b)), u+v]
    np.testing.assert_allclose(loss.detach(), expected)
    loss.sum().backward()
    np.testing.assert_allclose(raw.grad, [
        [-u / np.expm1(u), 0], [u, -v / np.expm1(v)],
        [-u / np.expm1(u+v), -v / np.expm1(u+v)], [u, v]])
    assert SurvivalNLL(m._curve)(y, np.tile([u, u+v], (4, 1))) == pytest.approx(
        np.mean(expected))
    m.fit(X, Y, eval_set=[(X, Y)])
    history = m.evals_result_["valid_0"]["survival_nll"]
    assert m.best_iteration_ == np.argmin(history)
    assert m.evaluate(X, Y) == pytest.approx(min(history), abs=1e-6)
    assert m.evaluate(X[:1], interval_times([0], [np.inf])) == 0
    # Three quarters have a visit at 2 ahead of them, where half of these had their event.
    assert m.n_at_risk([1, 2, 2.1]).tolist() == [80, 60, 0]


@pytest.mark.parametrize("width", [0, 1])
def test_known(width):
    y = interval_times(T - width * D, np.where(D, T, np.inf))
    a, b = (MasaSurvival(**KW).fit(X, target) for target in ((T, D), y))
    np.testing.assert_allclose(
        a.predict_survival_function(X, [1, 2]), b.predict_survival_function(X, [1, 2]), rtol=1e-5)
    np.testing.assert_array_equal(a._curve.cuts, b._curve.cuts)
    if not width:
        assert a.score(X, y) == a.score(X, (T, D))
        assert a.evaluate(X, y) == pytest.approx(a.evaluate(X, (T, D)))


def test_pairs():
    rng = np.random.default_rng(4)
    lower = rng.integers(0, 8, 100)
    r = np.where(rng.random(100) < .2, np.inf, lower + rng.integers(0, 4, 100))
    risk = rng.integers(0, 5, 100)
    y = MasaSurvival()._read_target(interval_times(lower, r))
    won = [0.5 if x == z else float(x > z) for t, x in zip(r, risk, strict=True)
           for a, b, z in zip(lower, r, risk, strict=True) if t <= a and t < b]
    assert ConcordanceIndex()(y, risk) == np.mean(won)


@pytest.mark.parametrize("params", [
    dict(n_ens=2, ens_mode="loop"), dict(n_ens=2, ens_mode="vectorized"),
    dict(model="tabm", model_params={"k": 3, "d": 8, "n_blocks": 1}),
    dict(snapshots="cycle", lr_scheduler="coslog4", n_epochs=15),
    dict(eval_metric="c_index"),
])
def test_paths(params, tmp_path):
    m = MasaSurvival(**{**KW, **params}, validation_fraction=.25, restore_best=True)
    m.fit(X, Y, sample_weight=np.arange(len(X)))
    assert np.isfinite(m.evaluate(X, Y))
    m.save_model(str(tmp_path / "model"))
    for other in (MasaSurvival.load_model(str(tmp_path / "model")), pickle.loads(pickle.dumps(m))):
        np.testing.assert_array_equal(other.predict(X), m.predict(X))
    assert np.isfinite(m.refit(X, Y).predict(X)).all()
    assert clone(m).get_params() == m.get_params()


def test_mixed_and_cross_fit():
    for train, held in ((Y, (T, D)), ((T, D), Y)):
        m = MasaSurvival(**KW).fit(X, train, eval_set=[(X, held)])
        assert np.isfinite(m.evaluate(X, held))
    assert np.isfinite(cross_fit(MasaSurvival(**KW), X, Y, cv=2).fold_scores_).all()


def test_unsupported():
    m = MasaSurvival(**KW).fit(X, (T, D))
    with pytest.raises(ValueError, match="init_model"):
        clone(m).fit(X, Y, init_model=m)
    with pytest.raises(ValueError, match="hazard"):
        MasaSurvival(**KW, objective="cox").fit(X, Y)
    with pytest.raises(ValueError, match="start"):
        m.fit(X, (T * 0, Y))
    with pytest.raises(ValueError, match="CompetingRisks"):
        CompetingRisks(m, [1, 2]).fit(X, Y)
    for metric in ("ibs", "ipa", "auc"):
        with pytest.raises(ValueError, match="time, event"):
            m.evaluate(X, Y, metric)
    with pytest.raises(ValueError, match="time, event"):
        MasaSurvival(**KW, eval_metric="ibs").fit(X, Y, eval_set=[(X, Y)])


def test_no_comparable_pair():
    with pytest.raises(ValueError, match="concordance"):
        MasaSurvival(**KW).fit(X, Y).score(X, interval_times(T, T * np.inf))


def test_single_cause_is_also_competing():
    with pytest.raises(ValueError, match="CompetingRisks"):
        CompetingRisks(MasaSurvival(**KW), [1]).fit(X, Y)


def test_validation_only():
    with pytest.raises(ValueError, match="time, event"):
        MasaSurvival(**KW, eval_metric="ibs").fit(X, (T, D), eval_set=[(X, Y)])
    with pytest.raises(ValueError, match="hazard"):
        MasaSurvival(**KW, objective="cox").fit(X, (T, D), eval_set=[(X, Y)])
    with pytest.raises(ValueError, match="init_model"):
        MasaSurvival(**KW).fit(X, (T, D), init_model=MasaSurvival(**KW).fit(X, Y))


def test_custom_metric():
    seen = []

    def metric(y, hazard):
        seen.append(y)
        return hazard.mean()

    MasaSurvival(**KW, eval_metric=metric).fit(X, Y, eval_set=[(X, Y)])
    np.testing.assert_array_equal(seen[-1][:4], [
        [.5, 1, 0, 1], [1.5, 1, 1, 2], [1, 1, 0, 2], [2, 0, 2, np.inf]])


def test_weighted_counts_and_terminal_step():
    m = MasaSurvival(**KW)
    # 2 events at 1 and 1 at 2, and 3 at either. Half a row with the mean weight outlives all.
    m.fit(X[:3], Y[:3], sample_weight=[2, 1, 3])
    alive = np.exp(-hazard_at(m._curve, [1, 2]))
    assert 7 * alive[0] - 1 == pytest.approx(2.2, abs=0.3)  # between an even share and the most
    assert 7 * alive[1] == pytest.approx(1)  # likely one, which gives two of the three to 1
    assert m.last_time_ == m.watched_until_ == 2


def test_information_and_zero():
    m = MasaSurvival(**KW)
    y = interval_times([0, 0, 1], [0, np.inf, 2])
    m.fit(X[:3], y)
    assert m.evaluate(X[1:2], y[1:2]) == 0
    obj, packed = m._setup_target(m._read_target(y))
    raw = torch.zeros((3, len(m._curve.cuts)), requires_grad=True)
    losses = obj.per_sample_loss(obj.prepare_target(packed), raw)
    losses.sum().backward()
    assert losses[1] == 0 and not raw.grad[1].any()
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("seed", range(5))
def test_loss_is_the_chance_of_the_interval(seed):
    """By the definition, from the curve of all rows and the factors of its time intervals."""
    _, lower, upper = visits(seed, 200, 20, 0.2)
    y = interval_times(lower, upper)
    model = MasaSurvival(n_intervals=4)
    obj, target = model._setup_target(model._read_target(y))
    curve, raw = model._curve, np.random.default_rng(seed).normal(size=(200, 4))
    starts = np.r_[0, hazard_at(curve, curve.cuts)]

    def hazard(times):  # of each row at its own time
        gained = np.clip(hazard_at(curve, times)[:, None] - starts[:-1], 0, np.diff(starts))
        return (gained * np.exp(raw)).sum(1)

    known, seen = lower == upper, np.isfinite(upper)
    before = np.where(known, np.nextafter(lower, -1), lower)
    first, last = hazard(before), hazard(np.where(seen, upper, lower))
    size = hazard_at(curve, np.where(seen, upper, lower)) - hazard_at(curve, before)
    some = ~seen | (size > 0)  # else the next step counts
    assert some.mean() > 0.95
    expected = first + np.where(seen, -np.log(-np.expm1(first - last) / size), 0)
    loss = obj.per_sample_loss(torch.tensor(target), torch.tensor(raw)).numpy()
    np.testing.assert_allclose(loss[some], expected[some], rtol=1e-6, atol=1e-6)
    total = np.cumsum(curve.hazard * np.exp(raw), axis=1)
    assert SurvivalNLL(curve)(model._read_target(y), total) == pytest.approx(loss.mean())


def test_many_intervals():
    y = interval_times(np.r_[np.arange(30), 0], np.r_[np.arange(1, 31), 30])
    m = MasaSurvival(n_intervals=30)
    obj, target = m._setup_target(m._read_target(y))
    assert target.shape == (31, 5)
    raw = torch.linspace(-1., 1., 30).repeat(31, 1)
    total = m._curve.total[-1]
    jump = np.dot(m._curve.hazard, raw[-1].exp().numpy())
    expected = -np.log(-np.expm1(-jump) / total)
    assert obj.per_sample_loss(obj.prepare_target(target), raw)[-1] == pytest.approx(expected)


def test_score_uses_bounds():
    m = MasaSurvival(**KW).fit(X, Y)
    risk = m.predict(X)
    # Only visits at 1 versus rows alive at 1, and events at 2 versus
    # censoring at 2. A midpoint would also compare overlapping intervals.
    won = [0.5 if risk[i] == risk[j] else float(risk[i] > risk[j])
           for i in range(len(Y)) for j in range(len(Y)) if Y["upper"][i] <= Y["lower"][j]]
    assert m.score(X, Y) == m.evaluate(X, Y, "c_index") == np.mean(won)


def test_published_curve():
    """Breast retraction after radiotherapy (Finkelstein and Wolfe 1985), and Turnbull's curve
    of it in the literature."""
    seen = [(6, 10), (0, 7), (7, 16), (7, 14), (37, 44), (0, 8), (4, 11), (11, 15), (25, 37),
            (26, 40), (27, 34), (36, 44), (36, 48), (17, 25), (11, 18), (5, 12), (0, 5), (5, 11),
            (19, 35), (17, 25), (19, 26)]
    left = [45, 46, 46, 17, 15, 22, 46, 46, 46, 46, 46, 37, 40, 46, 38, 37, 18, 24, 36, 24, 32,
            33, 37, 34, 36]
    lower, upper = np.r_[np.array(seen), np.c_[left, np.full(25, np.nan)]].T
    m = MasaSurvival()
    m._setup_target(m._read_target(interval_times(lower, upper)))
    at = [5, 7, 8, 12, 25, 34, 40, 46]
    published = 1 - np.cumsum([0.0463, 0.0334, 0.0887, 0.0708, 0.0926, 0.0818, 0.1209, 0])
    # Its standard errors are about 0.07.
    np.testing.assert_allclose(np.exp(-hazard_at(m._curve, at)), published, atol=0.05)


def visits(seed, n, scale, exact=0.0):
    """Visits every 3 months, a fifth of them missed, up to month 24."""
    rng = np.random.default_rng(seed)
    event = rng.exponential(scale, n)
    went = rng.random((n, 8)) > 0.2
    at = 3.0 * np.arange(1, 9)
    lower = np.where(went & (at < event[:, None]), at, 0).max(axis=1)
    upper = np.where(went & (at >= event[:, None]), at, np.inf).min(axis=1)
    known = (rng.random(n) < exact) & (event < 24)
    lower[known] = upper[known] = event[known]
    return event, lower, upper


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("scale", [20, 400])
@pytest.mark.parametrize("exact", [0, 0.3])
def test_curve_at_the_visits(weighted, scale, exact):
    """Within its standard error, as if all times were known, in tables of three sizes."""
    at, off = 3.0 * np.arange(1, 9), []
    for seed in range(12):
        n = (100, 1000, 10000)[seed % 3]
        _, lower, upper = visits(seed, n, scale, exact)
        weight = np.random.default_rng(seed).lognormal(0, 1, n) if weighted else np.ones(n)
        y = np.c_[lower, np.isfinite(upper), lower, upper]
        alive = np.exp(-hazard_at(PopulationCurve.from_intervals(y, weight, 6), at))
        truth = np.exp(-at / scale)
        rows = weight.sum() ** 2 / (weight**2).sum()
        off.append((alive - truth) / np.sqrt(truth * (1 - truth) / rows))
    assert np.sqrt(np.mean(np.square(off))) < 1.5


@pytest.mark.parametrize("case", ["scatter", "one late", "exact at first", "one exact"])
def test_no_reason_for_a_sudden_fall(case):
    """A visit some days late or one exact time says little of when the others had their event.
    The curve with the largest likelihood puts all events of the second year there."""
    rng = np.random.default_rng(1)
    event = rng.exponential(900, 10_000)
    at = np.tile([365.0, 730, 1095], (10_000, 1))
    if case == "scatter":
        at += np.round(rng.normal(0, 14, at.shape))
    if case == "one late":
        at[np.flatnonzero(event < 370)[0], 0] = 372
    lower = np.where(at < event[:, None], at, 0).max(axis=1)
    upper = np.where(at >= event[:, None], at, np.inf).min(axis=1)
    one = np.arange(10_000) == (event < 100).argmax()
    known = {"exact at first": event < 365, "one exact": one}
    if case in known:
        lower[known[case]] = upper[known[case]] = np.ceil(event[known[case]])
    y = np.c_[lower, np.isfinite(upper), lower, upper]
    curve = PopulationCurve.from_intervals(y, None, 4)
    days = np.array([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    np.testing.assert_allclose(np.exp(-hazard_at(curve, days)), np.exp(-days / 900), atol=0.03)
    assert len(curve.times) < 2500


@pytest.mark.parametrize("unit", [1, 7, 24, 365.25, 1e-9])
@pytest.mark.parametrize("n", [4, 8, 30])
def test_unit_of_time_does_not_matter(unit, n):
    """A visit keeps its place, also if one of the bins nearly ends there."""
    event = np.random.default_rng(0).exponential(n, 1000)
    lower, upper = np.minimum(np.floor(event), n), np.where(event < n, np.ceil(event), np.inf)
    curve = PopulationCurve.from_intervals(
        np.c_[lower, np.isfinite(upper), lower / unit, upper / unit], None, 4
    )
    # The quarters of the events, at the closest visit.
    ends = {4: [1, 2, 3, 4], 8: [2, 3, 5, 8], 30: [6, 12, 20, 30]}[n]
    np.testing.assert_allclose(curve.cuts * unit, ends)
    at = np.arange(1, n + 1)
    alive = np.exp(-hazard_at(curve, at / unit))
    np.testing.assert_allclose(alive, [(event > t).mean() for t in at], atol=1e-6)


def test_even_between_visits_that_get_rarer():
    event = np.exp(np.random.default_rng(0).normal(np.log(20), 1.5, 2000))
    at = np.array([0, 1, 7, 30, 90, 365, 3650.0])
    lower = at[at.searchsorted(event) - 1]
    upper = np.r_[at, np.inf][at.searchsorted(event)]
    curve = PopulationCurve.from_intervals(np.c_[lower, upper < np.inf, lower, upper], None, 6)
    days = np.r_[0.5, 2:7, 8:30, 40:90:10, 100:365:50, 500:3650:500]
    expected = np.interp(days, at, [(event > t).mean() for t in at])
    np.testing.assert_allclose(np.exp(-hazard_at(curve, days)), expected, atol=0.006)


@pytest.mark.parametrize("far", [1e3, 1e8])
def test_one_late_event_leaves_the_rest(far):
    _, lower, upper = visits(3, 2000, 20)
    y = np.c_[lower, np.isfinite(upper), lower, upper]
    late = np.array([[far / 2, 1, far / 2, far]])
    a, b = (PopulationCurve.from_intervals(rows, None, 6) for rows in (y, np.r_[y, late]))
    at = np.arange(1, 25)
    chances = np.exp(-hazard_at(a, at)), np.exp(-hazard_at(b, at))
    np.testing.assert_allclose(*chances, atol=0.01)


@pytest.mark.parametrize("seed", range(3))
def test_rows_that_were_asked_once(seed):
    """Most events are early, and the questions come at any time up to 100."""
    rng = np.random.default_rng(seed)
    event, asked = rng.exponential(5, 5000), rng.uniform(0, 100, 5000)
    lower, upper = np.where(event > asked, asked, 0), np.where(event > asked, np.inf, asked)
    curve = PopulationCurve.from_intervals(np.c_[asked, event <= asked, lower, upper], None, 6)
    at = np.arange(1, 90)
    assert np.abs(np.exp(-hazard_at(curve, at)) - np.exp(-at / 5)).mean() < 0.012


def test_long_tail_of_times():
    rng = np.random.default_rng(0)
    event = np.exp(rng.normal(0, 2.5, 5000))
    at = np.cumsum(rng.exponential(np.geomspace(0.05, 50, 12), (5000, 12)), axis=1)
    lower = np.where(at < event[:, None], at, 0).max(axis=1)
    upper = np.where(at >= event[:, None], at, np.inf).min(axis=1)
    y = np.c_[lower, np.isfinite(upper), lower, upper]
    curve, times = PopulationCurve.from_intervals(y, None, 6), np.geomspace(0.05, 100, 50)
    expected = [(event > t).mean() for t in times]
    assert np.abs(np.exp(-hazard_at(curve, times)) - expected).mean() < 0.01


def test_rows_known_by_heart():
    """The middle of the time up to one question says little of the order of the events."""
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(200, 20))
    event, asked = rng.exponential(12, 200), rng.uniform(1, 24, 200)
    y = interval_times(np.where(event > asked, asked, 0), np.where(event > asked, np.inf, asked))
    model = MasaSurvival(**{**KW, "n_epochs": 100}, learning_rate=0.01, random_state=0)
    model.set_params(model_params={"hidden_sizes": [128]})
    with pytest.warns(UserWarning, match="by heart"):
        model.fit(noise, y)


def test_size_of_weights_does_not_matter():
    _, lower, upper = visits(5, 300, 20, 0.1)
    y = np.c_[lower, np.isfinite(upper), lower, upper]
    weight = np.random.default_rng(5).lognormal(0, 1, 300)
    a, b = (PopulationCurve.from_intervals(y, weight * size, 6) for size in (1, 1e6))
    np.testing.assert_allclose(a.total, b.total)
    np.testing.assert_array_equal(a.cuts, b.cuts)


def test_rare_events_of_low_weight():
    """An event counts for little beside many heavy rows without one, but not for nothing."""
    lower, upper = np.r_[0, 6, 12, np.full(997, 18)], np.r_[6, 12, 18, np.full(997, np.inf)]
    weight = np.r_[1, 1, 1, np.full(997, 1e5)]
    m = MasaSurvival()
    m._setup_target(m._read_target(interval_times(lower, upper)), weight)
    assert m._curve.cuts[-1] == 18 and len(m._curve.cuts) == 2
    np.testing.assert_allclose(m._curve.total[-1], 3 / weight.sum(), rtol=1e-3)


def test_events_are_spread_over_the_time_between_visits():
    """Nobody knows when they were, and at the later visit all of them would be too late."""
    event, lower, upper = visits(0, 4000, 20)
    for visit in (3, 9, 15, 21):  # only every second of them
        lower = np.where(lower == visit, visit - 3, lower)
        upper = np.where(upper == visit, visit + 3, upper)
    m = MasaSurvival(model="realmlp", n_epochs=0, device="cpu")
    m.fit(np.zeros((4000, 1)), interval_times(lower, upper))
    at = np.arange(1, 24.0)
    alive = m.predict_survival_function(np.zeros((1, 1)), at)[0]
    np.testing.assert_allclose(alive, [(event > t).mean() for t in at], atol=0.03)
    assert m.times_[-1] == 24  # the ends of the time intervals are still visits
    assert abs(m.predict_quantile(np.zeros((1, 1)))[0] - np.median(event)) < 1


def test_cross_fit_compares_at_the_visits():
    risk = np.random.default_rng(0).normal(size=(400, 1))
    sick = risk[:, 0] + np.random.default_rng(1).normal(size=400) > 0.5
    y = interval_times(np.where(sick, 0, 12), np.where(sick, 12, np.inf))
    found = cross_fit(MasaSurvival(**{**KW, "n_epochs": 20}), risk, y, cv=3)
    assert all(m.times_.tolist() == [12] for m in found.estimators_)
    assert abs(np.corrcoef(found.oof_prediction_, risk[:, 0])[0, 1]) > 0.9


def test_held_out_rows_keep_their_intervals(monkeypatch):
    seen = []
    call = SurvivalNLL.__call__
    monkeypatch.setattr(
        SurvivalNLL, "__call__", lambda self, y, p: seen.append(y.shape[1]) or call(self, y, p))
    MasaSurvival(**KW, validation_fraction=0.25).fit(X, Y)
    cross_fit(MasaSurvival(**KW, restore_best=True), X, Y, cv=2)
    assert set(seen) == {4}


def test_late_events_warn():
    m = MasaSurvival(**KW).fit(X, Y)
    with pytest.warns(UserWarning, match="5 of the 5 events came after 2"):
        m.evaluate(X[:5], interval_times(np.full(5, 3), np.full(5, 4)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # these can have come before 2
        m.evaluate(X[:5], interval_times(np.full(5, 1), np.full(5, 5)))


def test_loaded_model_is_no_start(tmp_path):
    MasaSurvival(**KW).fit(X, Y).save_model(tmp_path / "m")
    loaded = MasaSurvival.load_model(tmp_path / "m")
    with pytest.raises(ValueError, match="init_model cannot be used with interval_times"):
        MasaSurvival(**KW).fit(X, (T, D), init_model=loaded)


def test_rows_in_two_orders_warn():
    a = pd.Series(np.arange(5.0))
    with pytest.warns(UserWarning, match="lower and upper have the same index labels in another"):
        interval_times(a, (a + 1)[::-1].sort_index(ascending=False) + 9)
    with pytest.raises(ValueError, match="0 where"):
        interval_times([np.nan], [1])


def test_hand_made_target_is_checked():
    wrong = np.array([(2.0, 1.0)], dtype=Y.dtype)
    with pytest.raises(ValueError, match="later than upper"):
        MasaSurvival(**KW).fit(X[:1], wrong)


def test_rows_without_weight_say_nothing():
    weight = np.r_[np.ones(40), np.zeros(40)]
    late = Y.copy()
    late[40:] = (1 / 3, 5 / 3)
    a = MasaSurvival(**KW).fit(X[:40], Y[:40])._curve
    b = MasaSurvival(**KW).fit(X, late, sample_weight=weight)._curve
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_allclose(a.total, b.total)


def test_later_of_two_times_is_no_event():
    with pytest.raises(ValueError, match=r"interval_times\(earlier, later\)"):
        MasaSurvival(**KW).fit(X, (Y["lower"], Y["lower"] + 2))


def test_loss_of_exact_times_is_the_one_of_time_and_event():
    """Also far above the limit of the outputs, where both go on in a straight line."""
    m, results = MasaSurvival(n_intervals=3), []
    rng = np.random.default_rng(2)
    time, event = rng.integers(1, 30, 200), rng.random(200) < 0.7
    raw = np.tile(rng.normal(size=(50, 3)), (4, 1)) * np.repeat([1, 5, 20, 60], 50)[:, None]
    for y in ((time, event), interval_times(time, np.where(event, time, np.inf))):
        obj, packed = m._setup_target(m._read_target(y))
        out = torch.tensor(raw, dtype=torch.float32, requires_grad=True)
        loss = obj.per_sample_loss(obj.prepare_target(packed), out)
        loss.sum().backward()
        results.append((loss.detach().numpy(), out.grad.numpy()))
    for a, b in zip(*results, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


def test_event_between_two_steps_counts_at_the_next():
    m = MasaSurvival(**KW).fit(X, interval_times(T, np.where(D, T, np.inf)))
    a = m.evaluate(X[:4], interval_times(np.full(4, 1.2), np.full(4, 1.7)))
    assert a == pytest.approx(m.evaluate(X[:4], (np.full(4, 2), np.ones(4))))
    assert a > 0.1


def test_ibs_says_what_to_do_instead():
    with pytest.raises(ValueError, match="'survival_nll' or 'c_index'.*evaluate"):
        MasaSurvival(**KW, eval_metric="ibs").fit(X, Y, eval_set=[(X, (T, D))])


def test_exact_times_say_nothing_of_the_time_after_them():
    """Most events are known to be at 1, so those between 0.5 and 1 were probably close to it.
    Those between 1 and 1.5 can still be anywhere there."""
    lower, upper = np.repeat([[1, 0.5, 1], [1, 1, 1.5]], [800, 100, 100], axis=1)
    y = interval_times(lower, upper)
    curve = PopulationCurve.from_intervals(np.c_[lower, np.ones(1000), y["lower"], y["upper"]],
                                           None, 2)
    alive = np.exp(-hazard_at(curve, [0.99, 1.0, 1.25]))
    np.testing.assert_allclose(alive, [1, 0.1, 0.05], atol=0.02)


def test_events_at_zero_leave_the_rest():
    """A first visit on day 0 finds them. An event of the first year was still not then."""
    _, lower, upper = visits(3, 2000, 20)
    y = np.c_[lower, np.isfinite(upper), lower, upper]
    zero = np.tile([0.0, 1, 0, 0], (200, 1))
    a, b = (PopulationCurve.from_intervals(rows, None, 6) for rows in (y, np.r_[y, zero]))
    at = np.r_[0.01, 0.5, np.arange(1, 25)]
    alive, others = np.exp(-hazard_at(b, at)), np.exp(-hazard_at(a, at))
    np.testing.assert_allclose(alive, 2000 / 2200 * others, atol=0.003)
