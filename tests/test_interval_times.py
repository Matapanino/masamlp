"""Events known only between two visits."""

import pickle

import numpy as np
import pytest
import torch
from sklearn.base import clone

from masamlp import CompetingRisks, MasaSurvival, cross_fit, interval_times
from masamlp.core.survival import ConcordanceIndex, SurvivalNLL, interval_bounds

KW = dict(model="realmlp", model_params={"hidden_sizes": [8]}, device="cpu", n_epochs=4)
X = np.random.default_rng(3).normal(size=(80, 3))
T = np.tile([1, 2, 2, 2], 20)
D = np.tile([1, 1, 1, 0], 20)
Y = interval_times(np.tile([0, 1, 0, 2], 20), np.where(D, T, np.inf))


def test_array():
    y = interval_times([[1], [2]], [1, np.nan])
    assert y.dtype == np.dtype([("lower", "f8"), ("upper", "f8")])
    assert y.tolist() == [(1, 1), (2, np.inf)]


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
    np.testing.assert_allclose(m._curve.total, [a, a + b])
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
    np.testing.assert_array_equal(a._curve.total, b._curve.total)
    np.testing.assert_array_equal(a.predict_survival_function(X, [1, 2]),
                                  b.predict_survival_function(X, [1, 2]))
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
    # 2 events at 1 and 1 at 2. Of the three uncertain ones, two go to 1.
    # The half survivor weighs half the mean weight of the original rows.
    m.fit(X[:3], Y[:3], sample_weight=[2, 1, 3])
    np.testing.assert_allclose(m._curve.total, [np.log(3), np.log(9)], atol=3e-7)
    assert m.last_time_ == m.watched_until_ == 2
    assert set(m.predict_quantile(X)).issubset({1, 2, np.inf})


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


def test_between_reference():
    # Frozen from BETWEEN's turnbull, population, pack and Interval.nll.
    lower = [0, 0, 1, 1, 2, 2, 3, 4, 0, 0, 3, 2]
    upper = [1, 2, 2, 3, 3, 4, 4, np.inf, 1, 3, np.inf, 4]
    model = MasaSurvival()
    y = model._read_target(interval_times(lower, upper))
    obj, target = model._setup_target(y)
    curve = model._curve
    np.testing.assert_array_equal(curve.cuts, [2, 4])
    np.testing.assert_allclose(curve.total, [
        0.28244161236830256, 0.5425479106909079, 1.1207844362823578, 2.1897232538112457], rtol=1e-6)
    raw = np.tile([[0., 0.], [.25, -.5], [-.75, .25]], (4, 1))
    loss = obj.per_sample_loss(torch.tensor(target), torch.tensor(raw))
    assert loss.mean().item() == pytest.approx(0.8869325182829314, abs=1e-6)
    hazard = np.cumsum(curve.hazard * np.exp(raw), axis=1)
    assert SurvivalNLL(curve)(y, hazard) == pytest.approx(0.8869325182829314, abs=1e-6)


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
    """Breast retraction after radiotherapy (Finkelstein and Wolfe 1985). The steps are those in
    the literature, up to the last one, after which some rows had no event."""
    seen = [(6, 10), (0, 7), (7, 16), (7, 14), (37, 44), (0, 8), (4, 11), (11, 15), (25, 37),
            (26, 40), (27, 34), (36, 44), (36, 48), (17, 25), (11, 18), (5, 12), (0, 5), (5, 11),
            (19, 35), (17, 25), (19, 26)]
    left = [45, 46, 46, 17, 15, 22, 46, 46, 46, 46, 46, 37, 40, 46, 38, 37, 18, 24, 36, 24, 32,
            33, 37, 34, 36]
    lower, upper = np.r_[np.array(seen), np.c_[left, np.full(25, np.nan)]].T
    m = MasaSurvival()
    m._setup_target(m._read_target(interval_times(lower, upper)))
    share = np.diff(1 - np.exp(-m._curve.total), prepend=0)[:-1]
    at = share > 1e-4
    assert m._curve.times[:-1][at].tolist() == [5, 7, 8, 12, 25, 34, 40]
    np.testing.assert_allclose(
        share[at], [0.0463, 0.0334, 0.0887, 0.0708, 0.0926, 0.0818, 0.1209], atol=6e-5)


def test_curve_is_the_most_likely_one():
    """Against the plain EM algorithm on all cells between the ends of the rows."""
    rng = np.random.default_rng(1)
    for n, digits in ((60, 1), (200, 0), (200, 8)):
        lower = np.round(rng.exponential(5, n), digits)
        upper = lower + np.round(rng.exponential(3, n), digits)
        upper[rng.random(n) < 0.3] = np.inf
        weight = rng.integers(1, 4, n).astype(float)
        left, _ = interval_bounds(np.c_[lower, upper, lower, upper])
        ends = np.unique(np.r_[left, upper, np.inf])
        ends = ends[ends > left.min()]
        covers = (ends > left[:, None]) & (ends <= upper[:, None])
        p = np.full(len(ends), 1 / len(ends))
        for _ in range(20_000):
            p = p * (weight / (covers @ p) @ covers) / weight.sum()
        m = MasaSurvival()
        m._setup_target(m._read_target(interval_times(lower, upper)), weight)
        at = np.linspace(0, np.sort(upper[np.isfinite(upper)])[-2], 50)
        curve = np.exp(-np.r_[0, m._curve.total][m._curve.times.searchsorted(at, "right")])
        step = ends.searchsorted(at, "right")
        bounds = 1 - np.r_[0, p.cumsum()][step], 1 - np.r_[0, p.cumsum(), 1][step + 1]
        # Within a cell nobody knows when the events were.
        assert (curve < bounds[0] + 2e-3).all() and (curve > bounds[1] - 2e-3).all()


def test_later_of_two_times_is_no_event():
    with pytest.raises(ValueError, match=r"interval_times\(earlier, later\)"):
        MasaSurvival(**KW).fit(X, (Y["lower"], Y["lower"] + 2))
