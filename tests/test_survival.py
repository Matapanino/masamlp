"""MasaSurvival: right-censored times. Known answers come from plain loops, not from the library."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score

from masamlp import MasaRegressor, MasaSurvival, make_metric
from masamlp.core.metrics import UndefinedMetricError
from masamlp.core.objectives import CoxPartialLikelihood, ExpectedEvents
from masamlp.core.survival import (
    ConcordanceIndex,
    IntegratedBrier,
    PopulationCurve,
    SurvivalNLL,
    censoring_curve,
    concordance_index,
    hazard_from_probabilities,
)

OBJECTIVES = ("hazard", "proportional_hazards", "cox")
# No dropout, no batch normalization, all rows in one batch: rows are independent.
STILL = dict(model="lnn", model_params={"d_hidden": 16, "n_steps": 2, "d_backbone": 16,
                                               "dropout": 0.0},
             numeric_scaler="none", n_epochs=15, learning_rate=1e-2, batch_size=None,
             device="cpu", random_state=3)  # fmt: skip
# Its output layer starts at zero, so without training every raw output is 0.
UNTRAINED = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=0, device="cpu")


def table(rows=300, seed=0, grid=None):
    """Exponential times whose rate depends on the first column, about 35% censored."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, 3)).astype(np.float32)
    rate = np.exp(X[:, 0])
    failure, censoring = rng.exponential(1 / rate), rng.exponential(2.0, rows)
    time, event = np.minimum(failure, censoring), failure <= censoring
    if grid is not None:  # ties
        time = np.ceil(time * grid) / grid
    return X, time, event.astype(float), rate


def pair(time, event):
    return np.column_stack([time, event])


def nelson_aalen(time, event, t, weight=None):
    weight = np.ones(len(time)) if weight is None else weight
    return sum(
        weight[(time == s) & (event == 1)].sum() / weight[time >= s].sum()
        for s in np.unique(time[event == 1]) if s <= t
    )


def kaplan_meier_of_censoring(time, event, t, before=False):
    """P(censored after t), or not before t. Events come first at a common time."""
    value = 1.0
    for s in np.unique(time[event == 0]):
        if s < t or (s == t and not before):
            at_risk = np.sum(time > s) + np.sum((time == s) & (event == 0))
            value *= 1 - np.sum((time == s) & (event == 0)) / at_risk
    return value


# --------------------------------------------------------------------------- #
# The curve of the training rows
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("objective", ["hazard", "proportional_hazards"])
@pytest.mark.parametrize("grid", [None, 4])
def test_output_zero_is_the_curve_of_the_training_rows(objective, grid):
    X, time, event, _ = table(grid=grid)
    model = MasaSurvival(objective=objective, **UNTRAINED).fit(X, (time, event))
    expected = [np.exp(-nelson_aalen(time, event, t)) for t in model.times_]
    survival = model.predict_survival_function(X[:4])
    np.testing.assert_allclose(survival, np.tile(expected, (4, 1)), rtol=1e-12)
    np.testing.assert_allclose(
        model.predict_cumulative_hazard(X[:4]), -np.log(survival), rtol=1e-12
    )


def test_the_curve_is_straight_between_the_cuts_and_flat_after_the_last():
    X, time, event, _ = table()
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    cuts = np.r_[0.0, model.times_]
    middle = (cuts[1:] + cuts[:-1]) / 2
    at_cuts = np.c_[np.zeros(2), model.predict_cumulative_hazard(X[:2])]
    np.testing.assert_allclose(
        model.predict_cumulative_hazard(X[:2], middle), (at_cuts[:, 1:] + at_cuts[:, :-1]) / 2
    )
    late = model.predict_cumulative_hazard(X[:2], [0.0, cuts[-1], 10 * cuts[-1], np.inf])
    assert (late[:, 0] == 0).all() and (late[:, 1:] == at_cuts[:, -1:]).all()


def test_cuts_are_event_times_and_every_interval_has_an_event():
    for rows, grid, n_intervals in [(300, None, None), (300, 2, None), (40, None, None),
                                    (300, None, 12), (300, 3, 50)]:
        _, time, event, _ = table(rows, grid=grid)
        model = MasaSurvival(n_intervals=n_intervals, **UNTRAINED).fit(
            np.zeros((rows, 1)), (time, event)
        )
        events = np.unique(time[event == 1])
        assert np.isin(model.times_, events).all() and model.times_[-1] == events[-1]
        assert (np.diff(model.times_) > 0).all()
        wanted = n_intervals or max(5, min(30, int(event.sum()) // 10))
        assert len(model.times_) <= min(wanted, len(events))
        if grid is None:
            assert len(model.times_) == wanted


def test_expected_events_sum_to_the_observed_ones():
    _, time, event, _ = table(grid=5)
    curve = PopulationCurve.fit(time, event, None, 12)
    expected, observed = curve.expected(time, event)
    np.testing.assert_allclose(expected.sum(axis=0), observed.sum(axis=0))
    np.testing.assert_array_equal(observed.sum(axis=1), event)
    np.testing.assert_allclose(
        expected.sum(axis=1), [nelson_aalen(time, event, t) for t in time]
    )


def test_weights_count_as_copies_in_the_curves():
    _, time, event, _ = table(120, grid=4)
    weight = np.random.default_rng(1).integers(0, 4, 120)
    copies = np.repeat(np.arange(120), weight)
    a = PopulationCurve.fit(time, event, weight.astype(np.float32), 8)
    b = PopulationCurve.fit(time[copies], event[copies], None, 8)
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_allclose(a.hazard, b.hazard)
    seen = weight > 0
    for x, y in zip(censoring_curve(time[seen], event[seen], weight[seen]),
                    censoring_curve(time[copies], event[copies]), strict=True):
        np.testing.assert_allclose(x, y)


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def test_the_loss_is_the_likelihood_of_a_piecewise_constant_hazard():
    time = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 5.0])
    event = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    curve = PopulationCurve.fit(time, event, None, 10)
    np.testing.assert_array_equal(curve.times, [1, 2, 3, 5])
    np.testing.assert_allclose(curve.hazard, [1 / 6, 1 / 5, 1 / 3, 1 / 2])
    raw = np.random.default_rng(0).normal(size=(6, 4))
    objective = ExpectedEvents(curve.hazard)
    y = np.hstack(curve.expected(time, event))
    loss = objective.per_sample_loss(objective.prepare_target(y), torch.tensor(raw)).numpy()
    width = np.array([1.0, 1.0, 1.0, 2.0])
    rate = curve.hazard * np.exp(raw) / width  # per unit of time
    for i in range(6):
        lived = [max(0.0, min(time[i], end) - (end - w))
                 for end, w in zip(curve.times, width, strict=True)]
        last = int(np.flatnonzero(curve.times == time[i])[0])
        likelihood = -np.dot(rate[i], lived)
        constant = 0.0
        if event[i]:
            likelihood += np.log(rate[i, last])
            constant = np.log(curve.hazard[last] / width[last])
        np.testing.assert_allclose(loss[i], constant - likelihood, rtol=1e-6)


def test_the_loss_follows_the_steps_of_the_curve_inside_an_interval():
    _, time, event, _ = table(60)
    curve = PopulationCurve.fit(time, event, None, 4)
    raw = np.random.default_rng(0).normal(size=(60, 4))
    objective = ExpectedEvents(curve.hazard)
    y = objective.prepare_target(np.hstack(curve.expected(time, event)))
    loss = objective.per_sample_loss(y, torch.tensor(raw)).numpy()
    steps = np.unique(time[event == 1])
    jump = [np.sum((time == s) & (event == 1)) / np.sum(time >= s) for s in steps]
    for i in range(60):
        total = sum(j * np.exp(raw[i, np.searchsorted(curve.times, s)])
                    for s, j in zip(steps, jump, strict=True) if s <= time[i])
        own = raw[i, np.searchsorted(curve.times, time[i])] if event[i] else 0.0
        np.testing.assert_allclose(loss[i], total - own, rtol=1e-5)


def brute_partial_likelihood(time, event, score, weight):
    return [
        event[i] * (np.log(sum(weight[j] * np.exp(score[j])
                               for j in range(len(time)) if time[j] >= time[i])) - score[i])
        for i in range(len(time))
    ]


@pytest.mark.parametrize("weighted", [False, True])
def test_the_cox_loss_is_the_partial_likelihood_with_ties(weighted):
    rng = np.random.default_rng(0)
    time, event = rng.integers(0, 5, 14).astype(float), rng.integers(0, 2, 14).astype(float)
    score = rng.normal(size=14) * 3
    weight = rng.uniform(0.5, 2, 14) if weighted else np.ones(14)
    y = torch.tensor(np.stack([time, event, weight], axis=1), dtype=torch.float32)
    raw = torch.tensor(score[:, None], dtype=torch.float32, requires_grad=True)
    loss = CoxPartialLikelihood().per_sample_loss(y, raw)
    expected = brute_partial_likelihood(time, event, score, weight)
    np.testing.assert_allclose(loss.detach().numpy(), expected, rtol=1e-5, atol=1e-6)
    loss.sum().backward()
    step = 1e-5
    slope = [
        (sum(brute_partial_likelihood(time, event, score + step * (np.arange(14) == i), weight))
         - sum(brute_partial_likelihood(time, event, score - step * (np.arange(14) == i), weight)))
        / (2 * step) for i in range(14)
    ]
    np.testing.assert_allclose(raw.grad[:, 0].numpy(), slope, atol=1e-4)


def test_extreme_outputs_keep_losses_and_gradients_finite():
    _, time, event, _ = table(50)
    curve = PopulationCurve.fit(time, event, None, 5)
    width = len(curve.times)
    y = np.hstack(curve.expected(time, event))
    cox = np.stack([np.unique(time, return_inverse=True)[1], event, np.ones(50)], axis=1)
    for objective, target, outputs in [
        (ExpectedEvents(curve.hazard), y, width),
        (ExpectedEvents(curve.hazard, proportional=True), y, 1),
        (CoxPartialLikelihood(), cox, 1),
    ]:
        for size in (1e2, 1e4):
            raw = size * torch.randn(50, outputs, generator=torch.Generator().manual_seed(0))
            raw.requires_grad_(True)
            loss = objective.per_sample_loss(objective.prepare_target(target), raw)
            loss.sum().backward()
            assert torch.isfinite(loss).all() and torch.isfinite(raw.grad).all()
            assert np.isfinite(objective.transform(raw.detach()).numpy()).all()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def brute_concordance(time, event, risk):
    right = pairs = 0.0
    for i in range(len(time)):
        for j in range(len(time)):
            if event[i] and (time[j] > time[i] or (time[j] == time[i] and not event[j])):
                pairs += 1
                right += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return right / pairs


@pytest.mark.parametrize("seed", range(5))
def test_the_concordance_index_equals_all_pairs(seed):
    rng = np.random.default_rng(seed)
    time, event = rng.integers(1, 12, 80).astype(float), rng.integers(0, 2, 80).astype(float)
    for risk in (rng.normal(size=80), rng.integers(0, 6, 80), np.zeros(80), -time):
        np.testing.assert_allclose(
            concordance_index(time, event, risk), brute_concordance(time, event, risk)
        )


@pytest.mark.parametrize("grid", [None, 3])
def test_the_brier_score_equals_plain_loops(grid):
    _, time, event, _ = table(150, grid=grid)
    _, new_time, new_event, _ = table(60, seed=1, grid=grid)
    curve = PopulationCurve.fit(time, event, None, 7)
    metric = IntegratedBrier(curve.times, censoring_curve(time, event))
    rng = np.random.default_rng(0)
    hazard = np.cumsum(rng.exponential(0.2, (60, len(curve.times))), axis=1)
    scores = [0.0]
    for k, t in enumerate(curve.times):
        total = 0.0
        for i in range(60):
            alive = np.exp(-hazard[i, k])
            if new_time[i] <= t and new_event[i]:
                total += alive**2 / kaplan_meier_of_censoring(
                    time, event, new_time[i], before=True)
            elif new_time[i] > t:
                total += (1 - alive) ** 2 / kaplan_meier_of_censoring(time, event, t)
        scores.append(total / 60)
    edges = np.r_[0.0, curve.times]
    area = sum((edges[k + 1] - edges[k]) * (scores[k] + scores[k + 1]) / 2
               for k in range(len(curve.times)))
    np.testing.assert_allclose(metric(pair(new_time, new_event), hazard), area / edges[-1])


def test_the_brier_score_of_a_cox_score_uses_breslow_of_the_scored_rows():
    _, time, event, _ = table(90, grid=5)
    curve = PopulationCurve.fit(time, event, None, 6)
    metric = IntegratedBrier(curve.times, censoring_curve(time, event))
    score = np.random.default_rng(0).normal(size=90)
    ratio = np.exp(score)
    base = [sum(np.sum((time == s) & (event == 1)) / ratio[time >= s].sum()
                for s in np.unique(time[event == 1]) if s <= t) for t in curve.times]
    np.testing.assert_allclose(
        metric(pair(time, event), score), metric(pair(time, event), np.outer(ratio, base))
    )


def test_the_likelihood_metric_is_the_training_loss():
    X, time, event, _ = table(200)
    curve = PopulationCurve.fit(time, event, None, 6)
    raw = torch.randn(200, 6, generator=torch.Generator().manual_seed(0))
    objective = ExpectedEvents(curve.hazard)
    y = objective.prepare_target(np.hstack(curve.expected(time, event)))
    hazard = hazard_from_probabilities(objective.transform(raw).numpy())
    np.testing.assert_allclose(hazard, np.cumsum(curve.hazard * np.exp(raw.numpy()), axis=1),
                               rtol=1e-5)
    loss = float(objective.per_sample_loss(y, raw).mean())
    np.testing.assert_allclose(SurvivalNLL(curve)(pair(time, event), hazard), loss, rtol=1e-5)
    score = raw[:, 0].numpy().astype(float)
    np.testing.assert_allclose(
        SurvivalNLL(curve)(pair(time, event), score),
        np.mean(brute_partial_likelihood(time, event, score, np.ones(200))),
    )


def test_metrics_without_a_comparable_pair_are_undefined():
    y = pair([1.0, 2.0], [0.0, 0.0])
    with pytest.raises(UndefinedMetricError):
        ConcordanceIndex()(y, np.array([1.0, 2.0]))


# --------------------------------------------------------------------------- #
# Fits
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_fit_comes_closer_to_the_truth_than_the_curve_of_all_rows(objective):
    X, time, event, _ = table(2000)
    new_X, _, _, rate = table(500, seed=1)
    model = MasaSurvival(
        objective=objective, model="realmlp", model_params={"hidden_sizes": [32]}, n_epochs=8,
        batch_size=128, learning_rate=0.03, optimizer="adam", device="cpu",
    ).fit(X, (time, event))
    times = np.quantile(time, np.linspace(0.1, 0.9, 9))
    truth = np.exp(-np.outer(rate, times))
    error = np.mean((model.predict_survival_function(new_X, times) - truth) ** 2)
    base = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    of_all = np.mean((base.predict_survival_function(new_X, times) - truth) ** 2)
    assert error < 0.1 * of_all
    assert np.corrcoef(np.argsort(np.argsort(model.predict(new_X))),
                       np.argsort(np.argsort(rate)))[0, 1] > 0.95
    assert model.score(X, pair(time, event)) > 0.7


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("architecture", ["realmlp", "tabm"])
def test_members_average_their_survival(objective, architecture):
    X, time, event, _ = table(200)
    params = {"realmlp": {"hidden_sizes": [16], "zero_init_output": False},
              "tabm": {"d": 16, "k": 3, "n_blocks": 1}}[architecture]
    model = MasaSurvival(objective=objective, model=architecture, model_params=params, n_ens=2,
                         n_epochs=5, learning_rate=0.02, device="cpu").fit(X, (time, event))
    raw = []
    for net in model.models_:
        with torch.no_grad():
            out = net.eval()(*map(torch.from_numpy, model.preprocessor_.transform(X))).double()
        raw += [out[:, j].numpy() for j in range(out.shape[1])] if out.ndim == 3 else [out.numpy()]
    curves = []
    for out in raw:
        if objective == "cox":  # Breslow, by loops
            f = np.exp(out[:, 0])
            jump = {s: np.sum((time == s) & (event == 1)) / f[time >= s].sum()
                    for s in np.unique(time[event == 1])}
            base = np.array([sum(j for s, j in jump.items() if s <= t) for t in model.times_])
            curves.append(np.exp(-np.outer(f, base)))
        else:
            steps = [nelson_aalen(time, event, t) for t in model.times_]
            curves.append(np.exp(-np.cumsum(np.diff(steps, prepend=0.0) * np.exp(out), axis=1)))
    assert len(curves) == (6 if architecture == "tabm" else 2)
    survival = model.predict_survival_function(X)
    np.testing.assert_allclose(survival, np.mean(curves, axis=0), rtol=1e-4)
    np.testing.assert_allclose(model.predict(X), -np.log(survival).mean(axis=1), rtol=1e-6)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_quantiles_invert_the_survival_function(objective):
    X, time, event, _ = table()
    model = MasaSurvival(objective=objective, n_ens=2, **STILL).fit(X, (time, event))
    for q in (0.1, 0.5, 0.9):
        at = model.predict_quantile(X, q)
        reached = np.isfinite(at)
        assert (model.predict_survival_function(X)[~reached, -1] > 1 - q).all()
        curve = np.array([model.predict_survival_function(X[[i]], [at[i]])[0, 0]
                          for i in np.flatnonzero(reached)[:40]])
        np.testing.assert_allclose(curve, 1 - q, rtol=1e-6)
    assert np.isinf(model.predict_quantile(X, 0.999999)).any()
    for q in (0.0, 1.0, "half"):
        with pytest.raises(ValueError, match="q must be a number between 0 and 1"):
            model.predict_quantile(X, q)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_vectorized_members_equal_those_of_the_loop(objective):
    X, time, event, _ = table(150)
    fits = [
        MasaSurvival(objective=objective, n_ens=3, ens_mode=mode, restore_best=True, **STILL)
        .fit(X[:100], pair(time, event)[:100], eval_set=[(X[100:], pair(time, event)[100:])])
        for mode in ("loop", "vectorized")
    ]
    a, b = (fit.predict_survival_function(X) for fit in fits)
    np.testing.assert_allclose(a, b, atol=1e-4)
    np.testing.assert_allclose(fits[0].best_scores_, fits[1].best_scores_, atol=1e-4)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_weight_counts_like_copies_of_the_row(objective):
    X, time, event, _ = table(80, grid=6)
    weight = np.random.default_rng(1).integers(0, 4, 80)
    copies = np.repeat(np.arange(80), weight)
    time[weight == 0], event[weight == 0] = 1e30, 1.0  # never read
    params = dict(objective=objective, n_intervals=6, **{**STILL, "n_epochs": 8})
    a = MasaSurvival(**params).fit(X, (time, event), sample_weight=weight)
    b = MasaSurvival(**params).fit(X[copies], (time[copies], event[copies]))
    np.testing.assert_array_equal(a.times_, b.times_)
    np.testing.assert_allclose(
        a.predict_survival_function(X), b.predict_survival_function(X), atol=1e-4
    )
    constant = MasaSurvival(**params).fit(X, (a_time := np.minimum(time, 9.0), event),
                                          sample_weight=np.full(80, 2.0))
    plain = MasaSurvival(**params).fit(X, (a_time, event))
    np.testing.assert_array_equal(constant.predict(X), plain.predict(X))


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_only_the_order_of_the_times_reaches_the_network(objective):
    X, time, event, _ = table(120)
    rank = np.argsort(np.argsort(time)) + 1.0
    close = 1e9 + 1e-3 * rank  # all equal in float32
    assert len(np.unique(close.astype(np.float32))) == 1
    a, b = (MasaSurvival(objective=objective, **STILL).fit(X, (t, event)) for t in (rank, close))
    np.testing.assert_allclose(b.times_, 1e9 + 1e-3 * a.times_)
    np.testing.assert_array_equal(a.predict_survival_function(X), b.predict_survival_function(X))


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_inner_members_with_batches_of_their_own(objective):
    X, time, event, rate = table(300)
    model = MasaSurvival(objective=objective, model="tabm", n_epochs=12, learning_rate=0.02,
                         model_params={"d": 16, "k": 3, "n_blocks": 1}, batch_size=50,
                         share_training_batches=False, device="cpu").fit(X, (time, event))
    assert model.score(X, (time, event)) > 0.65


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_model_survives_saving_pickling_cloning_and_refitting(objective, tmp_path):
    X, time, event, _ = table(150)
    y = pair(time, event)
    model = MasaSurvival(objective=objective, n_ens=2, n_intervals=8, restore_best=True, **STILL)
    model.fit(X[:100], y[:100], eval_set=[(X[100:], y[100:])])
    model.save_model(str(tmp_path / "m"))
    loaded = MasaSurvival.load_model(str(tmp_path / "m"))
    for other in (loaded, pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(other.times_, model.times_)
        for name in ("predict", "predict_survival_function", "predict_quantile"):
            np.testing.assert_array_equal(getattr(other, name)(X), getattr(model, name)(X))
    copied = clone(model).fit(X[:100], y[:100], eval_set=[(X[100:], y[100:])])
    np.testing.assert_array_equal(copied.predict(X), model.predict(X))
    np.testing.assert_array_equal(loaded.refit(X, y).predict(X), model.refit(X, y).predict(X))
    with pytest.raises(ValueError, match="MasaSurvival"):
        MasaRegressor.load_model(str(tmp_path / "m"))


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_init_model_keeps_what_its_weights_mean(objective):
    X, time, event, _ = table(200)
    first = MasaSurvival(objective=objective, **STILL).fit(X, (time, event))
    new_X, new_time, new_event, _ = table(90, seed=1)
    still = {**STILL, "learning_rate": 0.0}
    second = MasaSurvival(objective=objective, **still).fit(
        new_X, (3 * new_time, new_event), init_model=first
    )
    if objective == "cox":  # a new baseline for the same scores
        assert second.times_[-1] == 3 * new_time[new_event == 1].max()
        order = np.argsort(first.predict(X))
        assert (np.diff(second.predict(X)[order]) >= 0).all()
    else:
        np.testing.assert_array_equal(second.times_, first.times_)
        np.testing.assert_allclose(second.predict(X), first.predict(X), rtol=1e-5)
    with pytest.raises(ValueError, match="other values of .*n_intervals"):
        MasaSurvival(objective=objective, n_intervals=7, **STILL).fit(
            X, (time, event), init_model=first)
    other = "cox" if objective == "hazard" else "hazard"
    with pytest.raises(ValueError, match="other values of .*objective"):
        MasaSurvival(objective=other, **STILL).fit(X, (time, event), init_model=first)
    with pytest.raises(TypeError, match="init_model must be a fitted MasaRegressor"):
        MasaRegressor(**STILL).fit(X, time, init_model=first)
    with pytest.raises(TypeError, match="init_model must be a fitted MasaSurvival"):
        MasaSurvival(**STILL).fit(X, (time, event), init_model=MasaRegressor(**STILL).fit(X, time))


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_fit_continues_from_its_checkpoint(objective, tmp_path):
    X, time, event, _ = table(100)
    model = MasaSurvival(objective=objective, **STILL)
    once = model.fit(X, (time, event)).predict(X)
    calls = []
    model.fit(X, (time, event), checkpoint_dir=tmp_path,
              callbacks=[lambda info: info.stop() if info.epoch == 5 else None])
    model.fit(X, (time, event), checkpoint_dir=tmp_path,
              callbacks=[lambda info: calls.append(info.epoch)])
    assert calls[0] == 6
    np.testing.assert_array_equal(model.predict(X), once)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_predictions_in_bf16_stay_close(objective):
    X, time, event, _ = table()
    model = MasaSurvival(objective=objective, **STILL).fit(X, (time, event))
    exact = model.predict_survival_function(X)
    model.set_params(amp_predict=True)
    np.testing.assert_allclose(model.predict_survival_function(X), exact, atol=0.03)


# --------------------------------------------------------------------------- #
# Validation rows
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_every_metric_can_choose_the_epoch(objective):
    X, time, event, _ = table(300)
    y = pair(time, event)
    for name, larger in [("survival_nll", False), ("c_index", True), ("ibs", False)]:
        model = MasaSurvival(objective=objective, eval_metric=[name, "survival_nll"],
                             early_stopping_rounds=4, **{**STILL, "learning_rate": 0.05})
        model.fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])])
        history = model.evals_result_["valid_0"][name]
        assert np.isfinite(history).all()
        assert model.best_score_ == (max if larger else min)(history)
    np.testing.assert_allclose(model.set_params(eval_metric="c_index").fit(
        X[:200], y[:200], eval_set=[(X[200:], y[200:])]).best_score_,
        model.score(X[200:], y[200:]))


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
def test_metrics_see_the_curve_that_is_predicted(ens_mode):
    X, time, event, _ = table(300)
    y = pair(time, event)
    seen = []

    def keep(y_true, y_pred):
        seen.append((y_true, y_pred))
        return 0.0

    model = MasaSurvival(
        model="tabm", model_params={"d": 16, "k": 4, "n_blocks": 1}, n_epochs=4,
        learning_rate=0.02, device="cpu", eval_metric=make_metric(keep, "keep", minimize=True),
    ) if ens_mode == "loop" else MasaSurvival(
        n_ens=3, ens_mode="vectorized", epoch_selection="ensemble", early_stopping_rounds=99,
        eval_metric=make_metric(lambda a, b: keep(a, b) - len(seen), "keep", minimize=True),
        **STILL)
    model.fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])])
    np.testing.assert_array_equal(seen[-1][0], y[200:])
    # The last epoch; with a shared epoch, the average comes before the members.
    scored = seen[-1] if ens_mode == "loop" else seen[-4]
    np.testing.assert_allclose(scored[1], model.predict_cumulative_hazard(X[200:]), rtol=1e-4)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_model_selection_with_held_out_rows(objective):
    X, time, event, _ = table(160)
    y = np.array(list(zip(event == 1, time, strict=True)), dtype=[("dead", "?"), ("days", "<f8")])
    model = MasaSurvival(objective=objective, validation_fraction=0.2, early_stopping_rounds=3,
                         **{**STILL, "n_epochs": 4})
    assert (cross_val_score(model, X, y, cv=2) > 0.4).all()
    search = GridSearchCV(model, {"learning_rate": [1e-3, 1e-2]}, cv=2)
    assert np.isfinite(search.fit(X, pair(time, event)).best_score_)


def test_the_share_held_out_has_its_part_of_the_events():
    X, time, _, _ = table(120)
    X[:, 0] = np.arange(120)
    event = (np.arange(120) % 6 == 0).astype(float)
    seen = set()

    def record(batch):
        seen.update(batch.x_num[:, 0].int().tolist())
        return batch

    MasaSurvival(validation_fraction=0.25, restore_best=True, batch_transform=record,
                 **{**STILL, "n_epochs": 1}).fit(X, (time, event))
    held = np.setdiff1d(np.arange(120), list(seen))
    assert len(held) == 30 and event[held].sum() == 5


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_validation_rows_without_an_event(objective):
    X, time, event, _ = table(200)
    X_censored, late = X[:20], pair(time[:20], np.zeros(20))
    fit = dict(X=X, y=pair(time, event), eval_set=[(X, pair(time, event)), (X_censored, late)])
    model = MasaSurvival(objective=objective, eval_metric=["survival_nll", "c_index", "ibs"],
                         restore_best=True, **STILL)
    model.fit(**fit)
    scores = model.evals_result_["valid_1"]
    assert np.isnan(scores["c_index"]).all() and np.isfinite(scores["ibs"]).all()
    assert np.isnan(scores["survival_nll"]).all() == (objective == "cox")
    model.set_params(eval_metric="c_index")
    with pytest.raises(ValueError, match="'c_index' was never finite"):
        model.fit(X, pair(time, event), eval_set=[(X_censored, late)])


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("case", ["one event", "one time", "few times"])
def test_tables_with_few_events_or_many_ties(objective, case):
    X, time, event, _ = table(100)
    if case == "one event":
        event = (np.arange(100) == np.argsort(time)[50]).astype(float)
    elif case == "one time":
        time = np.full(100, 2.0)
    else:
        time = np.ceil(time)
    model = MasaSurvival(objective=objective, restore_best=True, **STILL)
    model.fit(X, (time, event), eval_set=[(X, (time, event))])
    assert len(model.times_) == (1 if case != "few times" else len(np.unique(time[event == 1])))
    survival = model.predict_survival_function(X, [0.0, 1.0, 2.0, 50.0])
    assert ((survival >= 0) & (survival <= 1)).all() and (np.diff(survival, axis=1) <= 0).all()
    assert np.isfinite(model.predict(X)).all() and not np.isnan(model.predict_quantile(X)).any()


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
def test_every_form_of_the_target_gives_the_same_model():
    X, time, event, _ = table(80)
    dead = event == 1
    forms = [
        (time, event), (time.tolist(), dead), pair(time, event), pair(time, event).tolist(),
        pd.DataFrame({"days": time, "dead": dead}), (pd.Series(time), pd.Series(dead)),
        np.array(list(zip(dead, time, strict=True)), dtype=[("e", "?"), ("t", "<f8")]),
        np.array(list(zip(time, dead, strict=True)), dtype=[("t", "<f8"), ("e", "?")]),
    ]
    fits = [MasaSurvival(**{**STILL, "n_epochs": 2}).fit(X, y).predict(X) for y in forms]
    for fit in fits[1:]:
        np.testing.assert_array_equal(fit, fits[0])


@pytest.mark.parametrize("y, message", [
    (np.arange(1.0, 7), "a pair .time, event."),
    (np.ones((6, 3)), "a pair .time, event."),
    ((np.arange(1.0, 7), np.ones(5)), "6 times and 5 events"),
    ((np.arange(6.0), np.ones(6)), "times must be positive and finite"),
    (([1, 2, 3, 4, 5, np.nan], np.ones(6)), "times must be positive and finite"),
    (([1, 2, 3, 4, 5, np.inf], np.ones(6)), "times must be positive and finite"),
    ((["a", "b", "c", "d", "e", "f"], np.ones(6)), "times must be numbers"),
    ((np.arange(1.0, 7), [0, 1, 2, 0, 1, 0]), "events must be 0 .censored. or 1"),
    ((np.arange(1.0, 7), [0, 1, np.nan, 0, 1, 0]), "events must be 0 .censored. or 1"),
    ((np.arange(1.0, 7), np.zeros(6)), "no event"),
    (np.zeros(6, dtype=[("a", "<f8"), ("b", "<f8")]), "one boolean field .* one numeric"),
    (np.ones(6, dtype=[("e", "?"), ("t", "<f8"), ("u", "<f8")]), "one boolean field"),
    ((np.arange(1.0, 6), np.ones(5)), "X has 6 rows but y has 5"),
])
def test_a_wrong_target_says_what_is_wrong(y, message):
    with pytest.raises(ValueError, match=message):
        MasaSurvival(**STILL).fit(np.zeros((6, 2)), y)


@pytest.mark.parametrize("params, message", [
    ({"objective": "poisson"}, "objective must be one of .*'hazard'.*'cox'"),
    ({"objective": lambda y, raw: raw[:, 0]}, "objective must be one of"),
    ({"objective": None}, "objective must be one of"),
    ({"n_intervals": 0}, "n_intervals must be None or a positive int"),
    ({"n_intervals": 2.5}, "n_intervals must be None or a positive int"),
    ({"eval_metric": "rmse"}, "Unknown survival metric 'rmse'.*c_index"),
    *(({"model": name}, f"model={name!r} .*MasaSurvival")
      for name in ("tabr", "modernnca", "gnn", "gpt")),
])
def test_a_setting_that_does_not_fit_raises(params, message):
    X, time, event, _ = table(60)
    with pytest.raises(ValueError, match=message):
        MasaSurvival(**{**STILL, "model_params": None, **params}).fit(X, (time, event))


def test_wrong_calls_of_a_model_raise():
    X, time, event, _ = table(60)
    for name in ("predict", "predict_survival_function", "predict_quantile"):
        with pytest.raises(NotFittedError):
            getattr(MasaSurvival(), name)(X)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    assert model.predict_survival_function(X, 1.0).shape == (60, 1)
    with pytest.raises(ValueError, match="times must not contain NaN"):
        model.predict_survival_function(X, [1.0, np.nan])
