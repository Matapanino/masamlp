"""MasaSurvival: right-censored times. Known answers come from plain loops, not from the library."""

from __future__ import annotations

import copy
import math
import pickle
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score

import masamlp.survival as survival_module
from masamlp import (
    CompetingRisks,
    MasaClassifier,
    MasaRegressor,
    MasaSurvival,
    RealPackRegressor,
    cross_fit,
    make_metric,
)
from masamlp.core.metrics import UndefinedMetricError, get_metric
from masamlp.core.objectives import CoxPartialLikelihood, GroupedHazard
from masamlp.core.snapshots import choose_weights
from masamlp.core.survival import (
    ConcordanceIndex,
    IntegratedBrier,
    PopulationCurve,
    SurvivalNLL,
    censoring_curve,
    concordance_index,
    cox_baseline,
    entries,
    event_auc,
    hazard_from_probabilities,
)
from masamlp.models import _MODEL_REGISTRY, register_model
from masamlp.presets import realm_td_params, realmlp_params, realmlp_td_params
from masamlp.survival import as_survival_target

OBJECTIVES = ("hazard", "cox")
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


def kaplan_meier(time, event, t):
    """-log of the Kaplan-Meier curve at t. If nobody outlives the last event, half a row does."""
    value = 0.0
    for s in np.unique(time[event == 1]):
        if s <= t:
            died, at_risk = np.sum((time == s) & (event == 1)), np.sum(time >= s)
            value -= np.log(max(at_risk - died, 0.5) / (max(at_risk - died, 0.5) + died))
    return value


def cox_steps(time, event, ratio):
    """Each step of the baseline of a Cox model by bisection, for the hazard ratios of the rows."""
    steps = {}
    for s in np.unique(time[event == 1]):
        died, at_risk = ratio[(time == s) & (event == 1)], ratio[time >= s]
        whole = at_risk.sum() * (1 if len(died) < len(at_risk) else 1 + 0.5 / len(at_risk))
        low, high = 0.0, 1e6
        for _ in range(200):
            middle = (low + high) / 2
            above = np.sum(died / -np.expm1(-middle * died)) > whole
            low, high = (middle, high) if above else (low, middle)
        steps[s] = low
    return steps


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
@pytest.mark.parametrize("grid", [None, 4])
def test_output_zero_is_the_curve_of_the_training_rows(grid):
    X, time, event, _ = table(grid=grid)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    for times in (None, np.linspace(0, 1.2 * time.max(), 50)):
        at = model.times_ if times is None else times
        expected = [np.exp(-kaplan_meier(time, event, t)) for t in at]
        survival = model.predict_survival_function(X[:4], times)
        np.testing.assert_allclose(survival, np.tile(expected, (4, 1)), rtol=1e-6)
        np.testing.assert_allclose(
            model.predict_cumulative_hazard(X[:4], times), -np.log(survival), atol=1e-12
        )


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_the_curves_step_at_the_events_of_the_training_rows_only(objective):
    X, time, event, _ = table(80)
    model = MasaSurvival(objective=objective, n_ens=2, **STILL).fit(X, (time, event))
    steps = np.unique(time[event == 1])
    at, before = (model.predict_cumulative_hazard(X[:3], t)
                  for t in (steps, np.nextafter(steps, 0)))
    assert (before[:, 0] == 0).all() and (at > before).all()
    np.testing.assert_allclose(before[:, 1:], at[:, :-1], rtol=1e-12)
    late = model.predict_cumulative_hazard(X[:3], [-1.0, 0.0, steps[-1], 10 * steps[-1], np.inf])
    assert (late[:, :2] == 0).all()
    np.testing.assert_allclose(late[:, 2:], np.tile(at[:, -1:], 3), rtol=1e-12)


def test_everybody_dies_at_the_same_time():
    X = np.zeros((100, 1))
    model = MasaSurvival(**UNTRAINED).fit(X, (np.full(100, 2.0), np.ones(100)))
    np.testing.assert_allclose(
        model.predict_survival_function(X[:1], [1.9, 2.0]), [[1.0, 0.5 / 100.5]], rtol=1e-6
    )


def test_intervals_end_at_events_and_share_them_evenly():
    for rows, grid, n_intervals in [(300, None, None), (300, 2, None), (12, None, None),
                                    (300, None, np.int64(12)), (300, 3, 50)]:
        _, time, event, _ = table(rows, grid=grid)
        model = MasaSurvival(n_intervals=n_intervals, **UNTRAINED).fit(
            np.zeros((rows, 1)), (time, event)
        )
        events = np.unique(time[event == 1])
        cuts = model._curve.cuts
        assert np.isin(cuts, events).all() and cuts[-1] == events[-1]
        assert (np.diff(cuts) > 0).all()
        wanted = n_intervals or max(2, min(6, int(event.sum()) // 10))
        assert len(cuts) <= min(wanted, len(events))
        if grid is None:
            assert len(cuts) == wanted
            inside = np.bincount(np.searchsorted(cuts, time[event == 1]))
            assert inside.max() - inside.min() <= 1


def test_one_long_life_does_not_take_the_intervals():
    """At equal steps of the Kaplan-Meier curve, which the last row takes to 0, half of the
    intervals would end there."""
    time = np.r_[np.arange(1.0, 101), 1000.0]
    event = np.r_[np.arange(100) % 2 == 0, True].astype(float)
    curve = PopulationCurve.fit(time, event, None, 10)
    assert len(curve.ends) == 10 and curve.cuts[-2] < 100


def test_weights_count_as_copies_in_the_curves():
    _, time, event, _ = table(120, grid=4)
    weight = np.random.default_rng(1).integers(0, 4, 120)
    time[0], event[0], weight[0] = 99.0, 0.0, 2  # somebody outlives the last event
    copies = np.repeat(np.arange(120), weight)
    a = PopulationCurve.fit(time, event, weight.astype(np.float32), 8)
    b = PopulationCurve.fit(time[copies], event[copies], None, 8)
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_array_equal(a.ends, b.ends)
    np.testing.assert_allclose(a.total, b.total)
    c = PopulationCurve.fit(time[1:], event[1:], np.full(119, 0.5), 8)
    np.testing.assert_allclose(c.total, PopulationCurve.fit(time[1:], event[1:], None, 8).total)
    seen = weight > 0
    for x, y in zip(censoring_curve(time[seen], event[seen], weight=weight[seen]),
                    censoring_curve(time[copies], event[copies]), strict=True):
        np.testing.assert_allclose(x, y)


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def grouped_loss(curve, time, event, raw):
    objective = GroupedHazard(curve.hazard)
    y = objective.prepare_target(curve.locate(time, event))
    return objective.per_sample_loss(y, raw)


def brute_loss(curve, time, event, raw):
    """-log of the probability of what was seen of one row, if its hazard is exp(raw) times
    that of the curve; an event at step j counts relative to the size of that step."""
    size = np.diff(curve.total, prepend=0.0)
    own = size * np.exp(raw[np.searchsorted(curve.cuts, curve.times)])
    later = np.flatnonzero(curve.times >= time)
    if event and len(later):
        j = later[0]
        return own[:j].sum() - np.log(1 - np.exp(-own[j])) + np.log(size[j])
    return own[curve.times <= time].sum()


@pytest.mark.parametrize("n_intervals", [1, 4, 99])
@pytest.mark.parametrize("grid", [None, 3])
def test_the_loss_is_the_likelihood_of_the_steps(n_intervals, grid):
    _, time, event, _ = table(60, grid=grid)
    curve = PopulationCurve.fit(time, event, None, n_intervals)
    raw = np.random.default_rng(0).normal(size=(60, len(curve.ends))) * 2
    # Rows of another table: between the steps, before the first and after the last.
    _, new_time, new_event, _ = table(57, seed=1)
    new_time = np.r_[new_time, 1e-9, 99.0, 99.0]
    new_event = np.r_[new_event, 1.0, 1.0, 0.0]
    for t, e in [(time, event), (new_time, new_event)]:
        loss = grouped_loss(curve, t, e, torch.tensor(raw))
        expected = [brute_loss(curve, *row) for row in zip(t, e, raw, strict=True)]
        np.testing.assert_allclose(loss.numpy(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("grid", [None, 3])
def test_the_curve_of_all_rows_is_the_best_common_output(grid):
    _, time, event, _ = table(200, grid=grid)
    time[0], event[0] = 99.0, 0.0
    curve = PopulationCurve.fit(time, event, None, 6)
    raw = torch.zeros(1, len(curve.ends), dtype=torch.float64, requires_grad=True)
    grouped_loss(curve, time, event, raw.expand(200, -1)).sum().backward()
    np.testing.assert_allclose(raw.grad.numpy(), 0.0, atol=1e-4)


def test_the_best_outputs_of_a_group_are_its_own_kaplan_meier_curve():
    """Groups with hazards 4 : 1. An interval for each step leaves the network free."""
    rng = np.random.default_rng(0)
    group = np.arange(400) % 2
    time = np.ceil(rng.exponential(1 / np.where(group, 4.0, 1.0)) * 10)
    event = (rng.random(400) < 0.8).astype(float)
    curve = PopulationCurve.fit(time, event, None, 400)
    for g in (0, 1):
        own = np.diff([kaplan_meier(time[group == g], event[group == g], t)
                       for t in curve.times], prepend=0.0)
        inside = (own > 0) & (curve.times < time[group == g].max())
        factor = np.where(own > 0, own, 1.0) / curve.hazard
        raw = torch.tensor(np.log(factor)[None], requires_grad=True)
        rows = group == g
        grouped_loss(curve, time[rows], event[rows], raw.expand(200, -1)).sum().backward()
        assert inside.sum() > 3
        np.testing.assert_allclose(raw.grad[0].numpy()[inside], 0.0, atol=1e-3)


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
    cox = np.stack([np.unique(time, return_inverse=True)[1], event, np.ones(50)], axis=1)
    for objective, target, outputs in [
        (GroupedHazard(curve.hazard), curve.locate(time, event), len(curve.ends)),
        (CoxPartialLikelihood(), cox, 1),
    ]:
        for size in (1e2, 1e4):
            raw = size * torch.randn(50, outputs, generator=torch.Generator().manual_seed(0))
            raw.requires_grad_(True)
            loss = objective.per_sample_loss(objective.prepare_target(target), raw)
            loss.sum().backward()
            assert torch.isfinite(loss).all() and torch.isfinite(raw.grad).all()
            assert np.isfinite(objective.transform(raw.detach()).numpy()).all()


def test_the_loss_has_the_right_slope_for_steps_of_any_size():
    for size in (1e-7, 1e-3, 0.0999, 0.1001, 1.0, 5.0):
        raw = torch.linspace(-20, 20, 41, dtype=torch.float32)[:, None].requires_grad_(True)
        y = torch.tensor([[0.0, 0.0, size]]).expand(41, 3)
        GroupedHazard([size]).per_sample_loss(y, raw).sum().backward()
        x = size * np.exp(raw.detach().numpy().astype(np.float64))
        np.testing.assert_allclose(raw.grad.numpy(), -x / np.expm1(np.minimum(x, 700)),
                                   rtol=1e-4, atol=1e-6)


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
    new_time[0], new_event[0] = np.sort(time[event == 1])[-3], 0.0  # censored at a cut
    curve = PopulationCurve.fit(time, event, None, 99)
    cuts = np.r_[curve.cuts, 99.0]  # nobody was seen at the last
    metric = IntegratedBrier(cuts)
    rng = np.random.default_rng(0)
    hazard = np.cumsum(rng.exponential(0.2, (60, len(cuts))), axis=1)
    reach = [60 * kaplan_meier_of_censoring(new_time, new_event, t, before=True) for t in cuts]
    scores, kept = [], cuts[np.array(reach) >= 6]
    assert new_time[0] in kept and len(kept) < len(cuts)
    for k, t in enumerate(kept):
        total = 0.0
        for i in range(60):
            alive = np.exp(-hazard[i, k])
            if new_time[i] <= t and new_event[i]:
                total += alive**2 / kaplan_meier_of_censoring(
                    new_time, new_event, new_time[i], before=True)
            elif new_time[i] >= t:  # a row censored at t has lived until then
                total += (1 - alive) ** 2 / kaplan_meier_of_censoring(
                    new_time, new_event, t, before=True)
        scores.append(total / 60)
    area = sum((kept[k + 1] - kept[k]) * (scores[k] + scores[k + 1]) / 2
               for k in range(len(kept) - 1))
    y = pair(new_time, new_event)
    np.testing.assert_allclose(metric(y, hazard), area / (kept[-1] - kept[0]))
    for k, t in enumerate(kept):  # at one time it is the Brier score
        one = IntegratedBrier(np.array([t]))(y, hazard[:, [k]])
        np.testing.assert_allclose(one, scores[k])


def test_the_brier_score_ends_where_no_scored_row_can_be_observed():
    metric = IntegratedBrier(np.array([1.0, 2.0, 3.0]))
    y = pair([1.0, 2.0, 2.0], [1.0, 1.0, 0.0])
    a, b = np.array([[0.4, 0.9, 1.0]] * 3), np.array([[0.4, 0.9, 60.0]] * 3)
    assert metric(y, a) == metric(y, b)
    with pytest.raises(UndefinedMetricError, match="could be seen at the first"):
        metric(pair([0.5, 0.9], [1.0, 0.0]), a[:2])
    for time, event in ([1.5, 2.5], [0.0, 0.0]), ([3.5, 4.0], [1.0, 0.0]):
        with pytest.raises(UndefinedMetricError, match="needs an event"):
            metric(pair(time, event), np.zeros(2))


@pytest.mark.parametrize("last", ["lives on", "leaves"])
def test_no_curve_beats_the_true_one_in_expectation(last):
    """Of 1000 rows, 480 leave at 4 and 20 are left: each dies at 7 in half of all samples and
    else is seen until 11, or leaves at 9, so that nobody can be seen at the last cut."""
    metric = IntegratedBrier(np.array([1.0, 10.0]))
    first, died = np.r_[np.ones(500), np.full(480, 4.0)], np.r_[np.ones(500), np.zeros(480)]
    def expected(value):
        curve, total = np.tile(-np.log([0.5, value]), (1000, 1)), 0.0
        for dead in range(21):
            gone = np.arange(20) < dead
            time = np.r_[first, np.where(gone, 7.0, 11.0 if last == "lives on" else 9.0)]
            total += math.comb(20, dead) / 2**20 * metric(pair(time, np.r_[died, gone]), curve)
        return total
    values = {value: expected(value) for value in (0.05, 0.15, 0.25, 0.35, 0.45)}
    if last == "lives on":
        assert min(values, key=values.get) == 0.25
    else:  # the cut does not count, but in the one sample of 2**20 in which all 20 die
        assert max(values.values()) - min(values.values()) < 1e-6


def test_a_cut_needs_ten_rows_that_could_reach_it():
    """The last row dies at 7 or leaves at 9. It must not matter which."""
    metric = IntegratedBrier(np.array([1.0, 10.0]))
    for time, event in ((7.0, 1.0), (9.0, 0.0), (11.0, 0.0)):
        y = pair(np.r_[np.ones(50), np.full(49, 4.0), time],
                 np.r_[np.ones(50), np.zeros(49), event])
        curves = [np.tile(-np.log([0.5, value]), (100, 1)) for value in (1e-9, 0.25)]
        assert metric(y, curves[0]) == metric(y, curves[1]) == pytest.approx(0.25)


def test_a_shorter_follow_up_does_not_reward_a_curve_that_falls_too_low():
    """490 rows left at 4, ten live on: by their own censoring nobody died after time 1."""
    y = pair(np.r_[np.ones(500), np.full(490, 4.0), np.full(10, 11.0)],
             np.r_[np.ones(500), np.zeros(500)])
    metric, half = IntegratedBrier(np.array([1.0, 10.0])), np.full(1000, np.log(2))
    assert metric(y, np.stack([half, half], 1)) < metric(y, np.stack([half, half + 5], 1))


def test_a_brier_score_needs_a_time_after_zero():
    y = pair([0.0, 0.0, 2.0, 3.0], [1.0, 0.0, 1.0, 0.0])
    hazard = np.tile([0.3, 0.9], (4, 1))
    assert np.isfinite(IntegratedBrier(np.array([0.0, 2.0]))(y, hazard))
    with pytest.raises(UndefinedMetricError, match="after time 0"):
        IntegratedBrier(np.array([0.0]))(y, hazard[:, :1])


def test_rows_censored_at_the_last_cut_have_lived_until_then():
    y = pair([1.0, 2, 2, 2], [1.0, 1, 0, 0])
    metric = IntegratedBrier(np.array([1.0, 2.0]))
    good, low = (np.tile([np.log(4 / 3), h], (4, 1)) for h in (np.log(2), 9.0))
    assert metric(y, good) < metric(y, low)


def test_the_brier_score_of_a_cox_score_uses_the_baseline_of_the_scored_rows():
    _, time, event, _ = table(90, grid=5)
    cuts = PopulationCurve.fit(time, event, None, 6).cuts
    metric = IntegratedBrier(cuts)
    score = np.random.default_rng(0).normal(size=90)
    base = np.exp(cox_baseline(time, event, score, None, cuts))
    np.testing.assert_allclose(
        metric(pair(time, event), score), metric(pair(time, event), np.outer(np.exp(score), base))
    )


# --------------------------------------------------------------------------- #
# The baseline of a Cox score
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("grid", [None, 3, 1])
def test_the_baseline_of_equal_scores_is_the_curve_of_all_rows(grid):
    _, time, event, _ = table(120, grid=grid)
    curve = PopulationCurve.fit(time, event, None, 5)
    for score in (0.0, 7.0):
        base = np.exp(score + cox_baseline(time, event, np.full(120, score), None, curve.times))
        np.testing.assert_allclose(base, curve.total, rtol=1e-9)


@pytest.mark.parametrize("grid", [None, 2])
def test_the_baseline_makes_the_rows_most_likely(grid):
    """Every step solves its own equation; the last event has a later row here."""
    _, time, event, _ = table(120, grid=grid)
    time, event = np.r_[time, 99.0], np.r_[event, 0.0]
    score = np.random.default_rng(1).normal(size=121) * 1.5
    ratio, times = np.exp(score), np.unique(time[event == 1])
    steps = np.diff(np.exp(cox_baseline(time, event, score, None, times)), prepend=0.0)

    def loss(steps):
        total = 0.0
        for t, d, f in zip(time, event, ratio, strict=True):
            total += f * steps[times < t if d else times <= t].sum()
            if d:
                total -= np.log(-np.expm1(-f * steps[times == t][0]))
        return total

    best = loss(steps)
    for j in range(0, len(steps), 7):
        for factor in (0.99, 1.01):
            other = steps.copy()
            other[j] *= factor
            assert loss(other) > best


def test_weights_count_as_copies_in_the_baseline():
    _, time, event, _ = table(80, grid=3)
    score, copies = np.random.default_rng(2).normal(size=80), np.arange(80) % 3 + 1
    times = np.unique(time[event == 1])
    inside = times < time.max()  # the last step knows the number of rows, not of copies
    one = cox_baseline(time, event, score, copies.astype(float), times)
    many = cox_baseline(*(np.repeat(v, copies) for v in (time, event, score)), None, times)
    np.testing.assert_allclose(one[inside], many[inside], rtol=1e-9)


def test_a_row_censored_at_the_last_event_outlives_it():
    time, event = np.array([1.0, 2.0, 2.0]), np.array([1.0, 1.0, 0.0])
    base = np.exp(cox_baseline(time, event, np.zeros(3), None, np.array([1.0, 2.0])))
    np.testing.assert_allclose(np.exp(-base), [2 / 3, 1 / 3])


def test_the_baseline_of_scores_that_lie_far_apart():
    time, event = np.array([1.0, 1.0, 2.0]), np.array([1.0, 1.0, 0.0])
    for far in (-40.0, -400.0):  # the second row and the third one: 1 of 2 has the event
        log_base = cox_baseline(time, event, np.array([0.0, far, far]), None, np.array([1.0]))
        assert np.exp(-np.exp(far + log_base[0])) == pytest.approx(0.5)
    log_base = cox_baseline(time, event, np.array([600.0, 600.0, 0.0]), None, np.array([1.0]))
    assert np.exp(-np.exp(log_base[0])) == pytest.approx(1.0)  # the third row lives


def test_the_baseline_stands_extreme_scores():
    _, time, event, _ = table(100, grid=4)
    for size in (50.0, 1000.0):
        score = np.random.default_rng(3).normal(size=100) * size
        base = cox_baseline(time, event, score, None, np.unique(time[event == 1]))
        assert np.isfinite(base).all() and (np.diff(base) >= 0).all()


def test_two_groups_with_common_event_times():
    """Interval-censored to one visit: 80% and 40% events, and a ratio that says so."""
    ratio = np.log(1 - 0.8) / np.log(1 - 0.4)
    time, score = np.full(200, 2.0), np.repeat([np.log(ratio), 0.0], 100)
    event = np.r_[np.arange(100) < 80, np.arange(100) < 40].astype(float)
    time[event == 0] = 3.0
    base = np.exp(cox_baseline(time, event, score, None, np.array([2.0])))
    np.testing.assert_allclose(np.exp(-base * np.exp(score[[0, -1]])), [0.2, 0.6], rtol=1e-9)


def test_the_likelihood_metric_is_the_training_loss():
    X, time, event, _ = table(200)
    curve = PopulationCurve.fit(time, event, None, 6)
    raw = torch.randn(200, 6, generator=torch.Generator().manual_seed(0))
    objective = GroupedHazard(curve.hazard)
    y = objective.prepare_target(curve.locate(time, event))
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
    X, time, event, _ = table(200, grid=8)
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
        if objective == "cox":
            f = np.exp(out[:, 0])
            jump = cox_steps(time, event, f)
            base = np.array([sum(j for s, j in jump.items() if s <= t) for t in model.times_])
            curves.append(np.exp(-np.outer(f, base)))
        else:
            steps = [kaplan_meier(time, event, t) for t in model.times_]
            curves.append(np.exp(-np.cumsum(np.diff(steps, prepend=0.0) * np.exp(out), axis=1)))
    assert len(curves) == (6 if architecture == "tabm" else 2)
    survival = model.predict_survival_function(X)
    np.testing.assert_allclose(survival, np.mean(curves, axis=0), rtol=1e-4)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_quantile_is_the_first_time_at_which_the_curve_is_low_enough(objective):
    X, time, event, _ = table()
    model = MasaSurvival(objective=objective, n_ens=2, **STILL).fit(X, (time, event))
    for q in (0.1, 0.5, 0.9):
        at = model.predict_quantile(X, q)
        reached = np.isfinite(at)
        assert (model.predict_survival_function(X)[~reached, -1] > 1 - q).all()
        assert reached.any() and np.isin(at[reached], time[event == 1]).all()
        for i in np.flatnonzero(reached)[:40]:
            before, then = model.predict_survival_function(
                X[[i]], [np.nextafter(at[i], 0), at[i]])[0]
            assert then <= 1 - q + 1e-9 and before > 1 - q - 1e-9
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
    time[0], event[0], weight[0] = 8.0, 0.0, 2  # somebody outlives the last event
    copies = np.repeat(np.arange(80), weight)
    time[weight == 0], event[weight == 0] = 1e30, 1.0  # never read
    params = dict(objective=objective, n_intervals=6, **{**STILL, "n_epochs": 8})
    a = MasaSurvival(**params).fit(X, (time, event), sample_weight=weight)
    b = MasaSurvival(**params).fit(X[copies], (time[copies], event[copies]))
    np.testing.assert_array_equal(a._curve.cuts, b._curve.cuts)
    assert a.times_[-1] < b.times_[-1]  # one row is one that was watched, whatever its weight
    np.testing.assert_allclose(a.predict_survival_function(X, a._curve.cuts),
                               b.predict_survival_function(X, a._curve.cuts), atol=1e-4)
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
        assert second._curve.cuts[-1] == 3 * new_time[new_event == 1].max()
        order = np.argsort(first.predict(X))
        assert (np.diff(second.predict(X)[order]) >= 0).all()
    else:  # the same factors in the same intervals, on the curve of the new rows
        # but for one number per interval, with which the new rows are most likely.
        cuts = first._curve.cuts
        base = np.diff([kaplan_meier(time, event, at) for at in np.r_[0, cuts]])
        factor, own = (
            np.diff(first.predict_cumulative_hazard(rows, cuts), axis=1, prepend=0) / base
            for rows in (X, new_X))
        at = np.sort(3 * new_time[new_event == 1])
        steps = np.diff([kaplan_meier(3 * new_time, new_event, t) for t in at], prepend=0)
        place = np.searchsorted(np.r_[0, cuts[:-1], np.inf], at) - 1
        lived = steps * (3 * new_time[:, None] > at) @ np.eye(len(base))[place]
        lived += steps * ((3 * new_time[:, None] == at) & (new_event[:, None] == 0)) @ np.eye(
            len(base))[place]
        died = steps * ((3 * new_time[:, None] == at) & (new_event[:, None] == 1))
        for i in np.unique(place):
            def loss(level, i=i):
                own_i = np.exp(np.log(own[:, i]) - level)
                step = died[:, place == i].sum(axis=1) * own_i
                return (lived[:, i] * own_i).sum() - np.log(-np.expm1(-step[step > 0])).sum()

            factor[:, i] /= np.exp(minimize_scalar(loss, (-1, 1), options={"xtol": 1e-10}).x)
        want = np.cumsum(steps * factor[:, place], axis=1)
        got, last = second.predict_cumulative_hazard(X, at), place == len(base) - 1
        np.testing.assert_allclose(got[:, ~last], want[:, ~last], rtol=1e-4)
        # Not quite in the last one: there the curve ends in a finite step, so by itself it is
        # not the most likely one, and a row counts up to a hazard of 3 only.
        np.testing.assert_allclose(got, want, rtol=0.02)
        np.testing.assert_array_equal(second._curve.cuts[:-1], cuts[:-1])
        assert second._curve.cuts[-1] == 3 * new_time[new_event == 1].max()
    other = MasaSurvival(objective=objective, n_intervals=7, **STILL)
    if objective == "cox":  # nothing that was learned belongs to an interval
        assert len(other.fit(X, (time, event), init_model=first)._curve.cuts) == 7
    else:
        with pytest.raises(ValueError, match="other values of .*n_intervals"):
            other.fit(X, (time, event), init_model=first)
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
    model.set_params(eval_metric="c_index").fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])])
    model.set_params(times=model._curve.cuts)  # a fit scores at the ends of all intervals
    np.testing.assert_allclose(model.best_score_, model.score(X[200:], y[200:]))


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
    np.testing.assert_allclose(
        scored[1], model.predict_cumulative_hazard(X[200:], model._curve.cuts), rtol=1e-4)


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
    model = MasaSurvival(objective=objective, eval_metric=["survival_nll", "c_index", "ibs"],
                         restore_best=True, **STILL)
    with pytest.warns(UserWarning, match="undefined on valid_1.*its score there is nan"):
        model.fit(X, pair(time, event), eval_set=[(X, pair(time, event)), (X_censored, late)])
    scores = model.evals_result_["valid_1"]
    assert np.isnan(scores["c_index"]).all()
    for name in ("survival_nll", "ibs"):
        assert np.isnan(scores[name]).all() == (objective == "cox")
    started = []
    for name in ("c_index", "ibs", "survival_nll"):
        if name == "c_index" or objective == "cox":
            with pytest.raises(ValueError, match=f"'{name}' is undefined on valid_0.*events"):
                model.set_params(eval_metric=name).fit(
                    X, pair(time, event), eval_set=[(X_censored, late)],
                    callbacks=[lambda info: started.append(info.epoch)])
    assert not started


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
    if case != "few times":
        assert len(model.times_) == 1
    survival = model.predict_survival_function(X, [0.0, 1.0, 2.0, 50.0])
    assert ((survival >= 0) & (survival <= 1)).all() and (np.diff(survival, axis=1) <= 0).all()
    if case == "one time":  # as many outlive it as were censored there
        assert survival[:, 2].mean() == pytest.approx(1 - event.mean(), abs=0.03)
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


@pytest.mark.parametrize("column", [0, 1, 2])
@pytest.mark.parametrize("validation", [False, True])
def test_missing_object_target(column, validation):
    X, time, event, _ = table()
    bad = np.column_stack([np.zeros(len(X)), time, event]).astype(object)
    bad[0, column] = pd.NA
    model = MasaSurvival(**UNTRAINED)
    with pytest.raises(ValueError, match="y.*missing"):
        if validation:
            model.fit(X, (time, event), eval_set=[(X, bad)])
        else:
            model.fit(X, bad)


@pytest.mark.parametrize("y, message", [
    (np.arange(1.0, 7), "a tuple .time, event."),
    (np.ones((6, 4)), "a tuple .time, event."),
    (np.ones((6, 3)), "start comes first, .* 6 of the 6 rows"),
    ((np.r_[0.0, 0, 0, 0, 0, -1], np.arange(1.0, 7), np.ones(6)),
     "start must not be negative, .* 1 of the 6 rows"),
    ((np.r_[0.0, 0, 0, 0, 0, np.nan], np.arange(1.0, 7), np.ones(6)), "1 of the 6 rows"),
    ((np.zeros(5), np.arange(1.0, 7), np.ones(6)), "5 starts and 6 times"),
    ((["a"] * 6, np.arange(1.0, 7), np.ones(6)), "starts must be numbers"),
    ((np.arange(1.0, 7), np.zeros(6), np.arange(2.0, 8)), "events must be 0"),
    ((np.arange(1.0, 7), np.ones(5)), "6 times and 5 events"),
    ((np.arange(6.0) - 1, np.ones(6)), "times must be finite and not negative"),
    (([1, 2, 3, 4, 5, np.nan], np.ones(6)), "times must be finite and not negative"),
    (([1, 2, 3, 4, 5, np.inf], np.ones(6)), "times must be finite and not negative"),
    ((["a", "b", "c", "d", "e", "f"], np.ones(6)), "times must be numbers"),
    ((np.arange(1.0, 7), [0, 1, 2, 0, 1, 0]), "events must be 0 .censored. or 1"),
    ((np.arange(1.0, 7), [0, 1, np.nan, 0, 1, 0]), "events must be 0 .censored. or 1"),
    ((np.arange(1.0, 7), np.zeros(6)), "no event"),
    (np.zeros(6, dtype=[("a", "<f8"), ("b", "<f8")]), "one boolean field .* one numeric"),
    (np.ones(6, dtype=[("e", "?"), ("t", "<f8"), ("u", "?")]), "one boolean field"),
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
    ({"n_intervals": True}, "n_intervals must be None or a positive int"),
    ({"eval_metric": "rmse"}, "Unknown survival metric 'rmse'.*c_index"),
    *(({"model": name}, f"model={name!r} .*MasaSurvival")
      for name in ("tabr", "modernnca", "gnn", "gpt")),
])
def test_a_setting_that_does_not_fit_raises(params, message):
    X, time, event, _ = table(60)
    with pytest.raises(ValueError, match=message):
        MasaSurvival(**{**STILL, "model_params": None, **params}).fit(X, (time, event))


@pytest.mark.parametrize("params", [
    {"model_params": {"variant": "full", "k": 3, "brier_coefficient": 0.1}},
    {"model_params": {"variant": "full", "k": 3},
     "member_params": [{"model_params": {"brier_coefficient": 0.1}}]},
    {"n_ens": 2, "member_params": [{}, {"model_params": {"variant": "full", "k": 3,
                                                          "mixture_alpha": 0.5}}]},
])
def test_a_term_that_reads_classes_raises(params):
    X, time, event, _ = table(60)
    with pytest.raises(ValueError, match="_(coefficient|alpha) is for classes"):
        MasaSurvival(model="tabm", objective="cox", **params).fit(X, (time, event))


def test_wrong_member_params_get_the_message_of_the_other_estimators():
    X, time, event, _ = table(60)
    messages = []
    for estimator, y in ((MasaSurvival, (time, event)), (MasaRegressor, time)):
        with pytest.raises((TypeError, ValueError)) as caught:
            estimator(member_params={"learning_rate": 0.01}, n_epochs=1).fit(X, y)
        messages.append(str(caught.value))
    assert messages[0] == messages[1]


def test_realpack_has_no_survival_kind():
    X, time, event, _ = table(60)
    alone = MasaSurvival(**STILL)
    for est in (alone, CompetingRisks(alone, causes=[1, 2])):
        with pytest.raises(TypeError, match=f"no kind for {type(est).__name__}"):
            RealPackRegressor(est).fit(X, pair(time, event), eval_set=[(X, time)])
    with pytest.raises(ValueError, match="'xrfm' does not work with MasaSurvival.*squared error"):
        MasaSurvival(**{**STILL, "model": "xrfm"}).fit(X, pair(time, event))


@pytest.mark.parametrize("preset", [realmlp_params, realmlp_td_params, realm_td_params])
def test_the_presets_have_a_survival_kind(preset):
    X, time, event, _ = table(600)
    params = {**preset("survival"), "n_epochs": 4, "device": "cpu"}
    for objective in OBJECTIVES:
        model = MasaSurvival(objective=objective, **params).fit(X, (time, event))
        assert model.score(X, (time, event)) > 0.65


@pytest.mark.parametrize("preset", [realmlp_params, realmlp_td_params, realm_td_params])
def test_the_survival_presets_build_the_network_of_the_classifier(preset):
    X, time, event, _ = table(100)
    short = {"n_epochs": 1, "device": "cpu"}
    ours = MasaSurvival(**preset("survival"), **{}).set_params(**short).fit(X, (time, event))
    theirs = MasaClassifier(**preset("classification")).set_params(**short).fit(X, event)
    kinds = [[type(part) for part in model.model_.modules()] for model in (ours, theirs)]
    assert kinds[0] == kinds[1]


def test_swapped_columns_and_a_list_of_two_get_a_hint():
    X, time, event, _ = table(60)
    for flags in (event, np.ones(60)):
        with pytest.raises(ValueError, match="time comes first"):
            MasaSurvival(**STILL).fit(X, (flags, time))
    with pytest.raises(ValueError, match="a tuple .time, event."):
        MasaSurvival(**STILL).fit(X, [time, event])


def test_wrong_calls_of_a_model_raise():
    X, time, event, _ = table(60)
    for name in ("predict", "predict_survival_function", "predict_quantile"):
        with pytest.raises(NotFittedError):
            getattr(MasaSurvival(), name)(X)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    assert model.predict_survival_function(X, 1.0).shape == (60, 1)
    with pytest.raises(ValueError, match="times must not contain NaN"):
        model.predict_survival_function(X, [1.0, np.nan])


# --------------------------------------------------------------------------- #
# The number of intervals, risk, and a start from another model
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("objective, events, expected", [
    ("hazard", 8, 2), ("hazard", 40, 4), ("hazard", 400, 6), ("cox", 8, 5), ("cox", 60, 6),
    ("cox", 400, 30),
])
def test_the_default_number_of_intervals(objective, events, expected):
    rng = np.random.default_rng(0)
    X, time = rng.normal(size=(500, 2)), rng.exponential(size=500)
    model = MasaSurvival(objective=objective, **STILL).set_params(n_epochs=1)
    assert len(model.fit(X, (time, np.arange(500) < events)).times_) == expected


def test_the_last_event_does_not_decide_the_order_of_the_rows():
    """The step of the last event is large if no row outlives it. Row 0 has 4 times the
    hazard of row 1 or more, until almost everybody has left."""
    time = np.r_[np.arange(1.0, 50), np.linspace(50, 999, 950), 1000.0]
    event = np.r_[np.ones(49), np.zeros(950), 1.0]
    curve = PopulationCurve.fit(time, event, None, 5)
    factors = np.array([[4, 4, 4, 4, 0.9], [0.25, 0.25, 0.25, 0.25, 1.6]])
    hazard = np.cumsum(factors * curve.hazard, axis=1)
    assert ConcordanceIndex()(np.array([[1.0, 1], [2.0, 0]]), hazard) == 1.0


def test_rows_that_die_at_once_are_still_ordered():
    """1 - S is 1 for all of them in float64."""
    hazard = np.outer([60.0, 50.0, 40.0], [1.0, 2.0])
    assert ConcordanceIndex()(pair([1.0, 2.0, 3.0], np.ones(3)), hazard) == 1.0
    X, time, event, _ = table(60)
    model = MasaSurvival(n_intervals=1, **UNTRAINED).fit(X, (time, event))
    model._predict_members_transformed = lambda X: np.exp(np.asarray(X)[:, :1, None] + 6)
    high = np.linspace(0, 1, 5)[:, None]
    assert (model.predict(high) == 1).sum() > 1
    assert model.score(high, (np.arange(5.0, 0, -1), np.ones(5))) == 1.0


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_the_risk_is_the_mean_probability_of_the_event(objective):
    X, time, event, _ = table(200)
    model = MasaSurvival(objective=objective, n_ens=2, **STILL).fit(X, (time, event))
    risk = model.predict(X)
    np.testing.assert_allclose(risk, 1 - model.predict_survival_function(X).mean(axis=1))
    assert ((risk > 0) & (risk < 1)).all()


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_refit_keeps_the_number_of_intervals(objective):
    X, time, event, _ = table(400)
    model = MasaSurvival(objective=objective, validation_fraction=0.4, restore_best=True, **STILL)
    model.fit(X, (time, event))
    again = model.refit(X, (time, event))
    assert len(again.times_) == len(model.times_) < int(event.sum()) // 10
    start = MasaSurvival(objective=objective, **STILL).fit(X, (time, event))
    model.fit(X, (time, event), init_model=start)
    kept = start if objective == "hazard" else model
    assert len(model.times_) == len(kept.times_)
    assert len(model.refit(X, (time, event), init_model=start).times_) == len(kept.times_)


def test_refit_does_not_lose_intervals_to_equal_times():
    X, time, event, _ = table(400, grid=3)
    model = MasaSurvival(n_intervals=12, validation_fraction=0.2, restore_best=True, **STILL)
    model.fit(X, (time, event))
    assert len(model.times_) < 12
    assert model.refit(X, (time, event)).n_intervals == 12


def test_a_loaded_model_refits_with_the_number_of_intervals_it_chose(tmp_path):
    X, time, event, _ = table(400, grid=3)
    model = MasaSurvival(validation_fraction=0.4, restore_best=True, **STILL)
    model.fit(X, (time, event)).save_model(str(tmp_path / "m"))
    chosen = model.refit(X, (time, event)).n_intervals
    assert len(model.times_) < chosen < int(event.sum()) // 10
    loaded = MasaSurvival.load_model(str(tmp_path / "m"))
    assert loaded.refit(X, (time, event)).n_intervals == chosen


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_refitted_model_is_a_start_too(objective):
    X, time, event, _ = table(300)
    model = MasaSurvival(objective=objective, validation_fraction=0.4, restore_best=True, **STILL)
    final = model.fit(X, (time, event)).refit(X, (time, event))
    MasaSurvival(objective=objective, **STILL).fit(X, (time, event), init_model=final)


@pytest.mark.parametrize("extra", [
    {}, {"n_ens": 2}, {"model": "tabm", "model_params": {"k": 3, "d": 16, "dropout": 0.0}},
])
def test_a_start_for_rows_whose_risk_a_column_explains(extra):
    """Their higher risk is in the new curve already, and must not count twice."""
    rng = np.random.default_rng(0)
    group = np.repeat([0.0, 1.0], 300)
    X = np.column_stack([group, rng.normal(size=600)]).astype(np.float32)
    time, event = np.ceil(rng.exponential(np.where(group > 0, 1.0, 4.0)) * 5) / 5, np.ones(600)
    late = time > 3
    time[late], event[late] = 3, 0
    kw = {**STILL, "n_epochs": 60, "n_intervals": 3, **extra}
    first = MasaSurvival(**kw).fit(X, (time, event))
    for one in (0, 1):
        rows = group == one
        own = X[rows], (time[rows], event[rows])
        second = MasaSurvival(**{**kw, "learning_rate": 0.0}).fit(*own, init_model=first)
        at = [0.4, 1.0, 2.0, 3.0]
        want = np.exp([-kaplan_meier(time[rows], event[rows], t) for t in at])
        curve = second.predict_survival_function(X[rows], at)
        np.testing.assert_allclose(curve.mean(axis=0), want, atol=0.02)
        # The rows still differ as they did.
        assert np.corrcoef(second.predict(own[0]), first.predict(own[0]))[0, 1] > 0.95


def test_a_start_for_rows_most_of_which_die_at_one_time():
    """The mean curve is that of the rows, although the mean factor is not 1 there."""
    group = np.repeat([0.0, 1.0], 100)
    X = np.column_stack([group, np.zeros(200)]).astype(np.float32)
    event = np.repeat([1, 0, 1, 0], [10, 90, 90, 10])
    y = np.where(event, 1.0, 2.0), event
    kw = {**STILL, "n_epochs": 400}
    first = MasaSurvival(**kw).fit(X, y)
    second = MasaSurvival(**{**kw, "learning_rate": 0.0}).fit(X, y, init_model=first)
    for model in (first, second):
        np.testing.assert_allclose(model.predict_survival_function(X[::100], [1.0]),
                                   [[0.9], [0.1]], atol=0.02)


def test_one_strange_row_does_not_move_the_start_of_the_others():
    X, time, event, _ = table(400)
    kw = {**UNTRAINED, "numeric_scaler": "none", "n_epochs": 20, "n_intervals": 3}
    first = MasaSurvival(**kw).fit(X, (time, event))
    odd = X.copy()
    odd[-1, 0], time[-1], event[-1] = 999.0, time.max(), 0  # high risk, and yet no event
    curves = [
        MasaSurvival(**{**kw, "learning_rate": 0.0}).fit(table, (time, event), init_model=first)
        .predict_survival_function(X[:-1], [0.2, 1.0, 2.0]) for table in (X, odd)
    ]
    assert first.predict(odd[-1:]) > 0.999 and first.predict(X[:-1]).max() < 0.99
    np.testing.assert_allclose(*curves, atol=0.02)


@pytest.mark.parametrize("n_intervals", [2, 3])
@pytest.mark.parametrize("late", [False, True])
def test_a_start_on_the_same_rows_changes_little(n_intervals, late):
    """Rows at high risk leave first, so in a long interval they are watched for less time."""
    rng = np.random.default_rng(0)
    group = np.repeat([0.0, 1.0], 1000)
    X, y = group[:, None].astype(np.float32), (
        rng.exponential(np.where(group > 0, 1 / 3, 1 / 0.3)), np.ones(2000))
    if late:  # each row from a random part of its time on
        y = (np.where(np.arange(2000) % 3, rng.uniform(0, y[0]), 0.0), *y)
    kw = {**STILL, "n_epochs": 60, "n_intervals": n_intervals}
    first = MasaSurvival(**kw).fit(X, y)
    second = MasaSurvival(**{**kw, "learning_rate": 0.0}).fit(X, y, init_model=first)
    factor = [np.diff(m.predict_cumulative_hazard(X[::1000]), prepend=0) for m in (second, first)]
    np.testing.assert_allclose(np.log(factor[0] / factor[1]), 0.0, atol=0.05)


def test_the_start_of_late_intervals_has_enough_rows(monkeypatch):
    rng = np.random.default_rng(0)
    group = np.tile([0.0, 1.0], 1500)
    X = np.column_stack([group, rng.normal(size=3000)]).astype(np.float32)
    y = rng.exponential(np.where(group > 0, 0.5, 1.0)), np.ones(3000)
    kw = {**STILL, "n_epochs": 20, "n_intervals": 30}
    first = MasaSurvival(**kw).fit(X, y)
    curves = []
    for rows in (300, 10**6):
        monkeypatch.setattr("masamlp.survival._ROWS_OF_A_LEVEL", rows)
        second = MasaSurvival(**{**kw, "learning_rate": 0.0}).fit(X, y, init_model=first)
        curves.append(np.diff(second.predict_cumulative_hazard(X[:1]), prepend=0)[0])
    off = np.log(curves[0] / curves[1])
    assert np.abs(off).max() < 0.1
    np.testing.assert_allclose(off[-3:], 0.0, atol=1e-4)  # 300 rows or fewer reach these


def test_the_rows_that_the_start_is_computed_on_have_no_pattern(monkeypatch):
    monkeypatch.setattr("masamlp.survival._ROWS_OF_A_LEVEL", 1000)
    rng = np.random.default_rng(0)
    group = np.tile([0.0, 1.0], 1000)  # every second row
    X = np.column_stack([group, rng.normal(size=2000)]).astype(np.float32)
    y = np.minimum(rng.exponential(np.where(group > 0, 0.25, 1.0)), 1.0), np.ones(2000)
    y[1][y[0] == 1] = 0
    kw = {**STILL, "n_epochs": 60, "n_intervals": 3}
    first = MasaSurvival(**kw).fit(X, y)
    second = MasaSurvival(**{**kw, "learning_rate": 0.0}).fit(X, y, init_model=first)
    want = np.exp(-kaplan_meier(*y, 0.3))
    assert second.predict_survival_function(X, [0.3]).mean() == pytest.approx(want, abs=0.03)


def test_a_start_whose_common_risk_cannot_be_taken_out():
    class NoOutputLayer(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding, self.last = embedding, torch.nn.Linear(embedding.d_out, out_dim)

        def forward(self, x_num, x_cat):
            return self.last(self.embedding(x_num, x_cat))

    X, time, event, _ = table()
    register_model("no_output_layer")(NoOutputLayer)
    model = MasaSurvival(model="no_output_layer", n_epochs=1, device="cpu")
    try:
        first = clone(model).fit(X, (time, event))
        with pytest.warns(UserWarning, match="output_layer .* counts twice"):
            clone(model).fit(X, (time, event), init_model=first)
    finally:
        del _MODEL_REGISTRY["no_output_layer"]


@pytest.mark.parametrize("objective", ["hazard", "cox"])
def test_a_start_that_knew_the_hazard_for_longer(objective):
    """The curve is that of the new rows, so the predictions say where these know nothing."""
    rng = np.random.default_rng(0)
    X, time = table(1000)[0], rng.exponential(1 / 0.3, 1000)
    model = MasaSurvival(objective=objective, **UNTRAINED)
    first = clone(model).fit(X, (np.minimum(time, 10), time <= 10))
    short = clone(model).fit(X, (np.minimum(time, 5), time <= 5), init_model=first)
    np.testing.assert_array_equal(
        short.n_at_risk([0, 5, 5.1]), [1000, (time >= 5).sum(), 0])
    said = r"after 5 \(nobody after 5\).* for 1000 of the 1000"
    for times in ([5.1], [1, 10]):
        with pytest.warns(UserWarning, match=said):
            short.predict_survival_function(X, times)
    if objective == "hazard":  # the intervals of init_model, of which no new row reached the last
        assert short.times_[-1] == 5 < short._curve.cuts[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        short.predict_survival_function(X, [1, 5])
        short.predict_survival_function(X)
        # Each interval has one time, so one factor per interval loses nothing.
        years = np.repeat([1.0, 2.0, 3.0], [600, 250, 150]), np.ones(1000)
        first = clone(model).fit(X, years)
        assert len(clone(model).fit(X, years, init_model=first).times_) == 3


def test_a_start_that_knows_later_times_than_the_new_rows():
    X, time, event, _ = table(300)
    first = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    short = np.minimum(time, 0.5), event * (time <= 0.5)
    model = MasaSurvival(**UNTRAINED)
    model.fit(X, short, init_model=first)
    assert model.last_time_ == 0.5 < model._curve.cuts[-1] and first.last_time_ == time.max()
    with pytest.warns(UserWarning, match="flat there"):
        model.evaluate(X, (time, event), "ibs", times=model._curve.cuts)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.times_[-1] == 0.5
        model.evaluate(X, (time, event), "ibs")
        # The last interval ends where these rows do, if they reach it at all.
        end = first._curve.cuts[-2:].mean()
        most = np.minimum(time, end), event * (time <= end)
        model.fit(X, most, init_model=first)
        assert model._curve.cuts[-1] == model.last_time_ == end
        model.evaluate(X, most, "ibs")


def test_most_events_in_one_interval_of_a_start():
    """Such as days instead of months, where the first few events still find others."""
    X, *_ = table(300)
    days = np.arange(4.0, 1204.0, 4.0)
    first = MasaSurvival(**UNTRAINED).fit(X, (days / 30, np.ones(300)))
    with pytest.warns(UserWarning, match="97% of the events .* one of the 6 time intervals"):
        MasaSurvival(**UNTRAINED).fit(X, (days, np.ones(300)), init_model=first)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MasaSurvival(**UNTRAINED).fit(X[::2], (days[::2] / 30, np.ones(150)), init_model=first)
    # Two intervals hold half of the events each, or nearly all of them in the wrong unit.
    years = np.ceil(np.random.default_rng(0).exponential(1 / 0.3, 300))
    first = MasaSurvival(n_intervals=2, **UNTRAINED).fit(X, (years, np.ones(300)))
    with pytest.warns(UserWarning, match="9.% of the events .* one of the 2 time intervals"):
        MasaSurvival(**UNTRAINED).fit(X, (12 * years - np.arange(300) % 12, np.ones(300)),
                                      init_model=first)


@pytest.mark.parametrize("factor", [1 / 365, 365])
def test_a_start_whose_intervals_are_in_another_unit(factor):
    """They do not fit, but the curve is right all the same."""
    X, time, event, _ = table(200)
    start = MasaSurvival(n_intervals=4, **STILL).fit(X, (time, event))
    model = MasaSurvival(**{**STILL, "learning_rate": 0.0})
    with pytest.warns(UserWarning, match="one of the 4 time intervals of init_model"):
        model.fit(X, (factor * time + 100 * (factor > 1), event), init_model=start)
    scale = factor * time + 100 * (factor > 1)
    at = np.quantile(scale, [0.3, 0.5, 0.8])
    hazard = model.predict_cumulative_hazard(X, at)
    factor = hazard / [kaplan_meier(scale, event, t) for t in at]
    np.testing.assert_allclose(factor, np.tile(factor[:, :1], 3), rtol=1e-5)


def test_intervals_of_a_start_without_an_event_of_the_new_rows():
    """Also the first and the last one: training, metrics and curves do without them."""
    X, time, event, _ = table(400)
    start = MasaSurvival(n_intervals=8, **STILL).fit(X, (time, event))
    cuts = start._curve.cuts
    some = (event == 0) | ((time > cuts[1]) & (time < cuts[3])) | (time > cuts[4])
    some &= time < cuts[6]
    rows = X[some], (time[some], event[some])
    for metric in ("survival_nll", "c_index", "ibs"):
        model = MasaSurvival(**{**STILL, "n_epochs": 5}, eval_metric=metric, restore_best=True)
        model.fit(*rows, eval_set=[rows], init_model=start)
        assert np.isfinite(model.evals_result_["valid_0"][metric]).all()
    assert len(model._curve.cuts) == 8 and (np.diff(model._curve.cuts) > 0).all()
    curve = model.predict_survival_function(X, np.r_[0.0, cuts])
    assert (curve[:, :3] == 1.0).all() and (curve[:, 3] < 1.0).all()
    np.testing.assert_allclose(curve[:, 4], curve[:, 5], rtol=1e-12)
    np.testing.assert_allclose(curve[:, 7], curve[:, 8], rtol=1e-12)
    assert np.isfinite([model.evaluate(*rows, name) for name in ("survival_nll", "ibs")]).all()


# --------------------------------------------------------------------- #
# Mean time and evaluate
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_the_mean_time_is_the_area_under_the_curve(objective, monkeypatch):
    X, time, event, _ = table(200, grid=20)
    model = MasaSurvival(objective=objective, n_ens=2, **STILL).fit(X, (time, event))
    steps = np.unique(time[event == 1])
    enough = np.sort(time)[-10]  # until then ten rows were watched
    for until in (enough, steps[-1], steps[7], (steps[7] + steps[8]) / 2, steps[0] / 2):
        edges = np.r_[0.0, steps[steps < until], until]
        area = model.predict_survival_function(X, edges[:-1]) @ np.diff(edges)
        mean = model.predict_mean_time(X, until)
        assert mean.shape == (200,) and (mean > 0).all() and (mean <= until * (1 + 1e-12)).all()
        np.testing.assert_allclose(mean, area, rtol=1e-9)
    whole = model.predict_mean_time(X, enough)
    monkeypatch.setattr("masamlp.survival._VALUES_AT_ONCE", 3 * 2 * len(X))  # three steps
    np.testing.assert_allclose(model.predict_mean_time(X, enough), whole, rtol=1e-12)


def test_the_mean_time_of_a_curve_like_that_of_all_rows():
    X, time, event, _ = table(80)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    steps = np.unique(time[event == 1])
    height = [1.0] + [math.exp(-kaplan_meier(time, event, s)) for s in steps[:-1]]
    area = float(np.sum(np.diff(steps, prepend=0.0) * height))
    np.testing.assert_allclose(model.predict_mean_time(X, steps[-1]), area, rtol=1e-6)


def test_the_mean_time_goes_on_while_rows_are_observed(tmp_path):
    """One event at 1 and 99 rows that are known to have none up to 10: not 1 for everybody."""
    X, *_ = table(100)
    time, event = np.r_[1.0, np.full(98, 10.0), 1e6], np.r_[1, np.zeros(99, dtype=int)]
    weight = np.r_[np.ones(99), 0.0]
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event), weight)
    np.testing.assert_allclose(model.predict_mean_time(X, 10), 1 + 9 * 97.5 / 98.5, rtol=2e-2)
    model.save_model(str(tmp_path / "m"))
    again = MasaSurvival.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(again.predict_mean_time(X, 10), model.predict_mean_time(X, 10))
    with pytest.raises(ValueError, match="at most 10.0, how long"):
        model.predict_mean_time(X, 10.1)


@pytest.mark.parametrize("until", [0, -1.0, "end", float("nan"), float("inf"), 1e9, True, None])
def test_the_mean_time_ends_where_the_curve_is_known(until):
    X, time, event, _ = table(80)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    with pytest.raises(ValueError, match="until must be a number above 0 and at most"):
        model.predict_mean_time(X, until)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_evaluate_by_hand(objective):
    X, time, event, _ = table(400, grid=8)
    model = MasaSurvival(objective=objective, n_ens=2, **STILL)
    model.fit(X[:300], (time[:300], event[:300]))
    new, y = X[300:], pair(time, event)[300:].copy()
    y[0] = [time.max() + 1, 1]  # after the last event of the training rows
    y[1] = [time.max() + 1, 0]
    steps = np.unique(time[:300][event[:300] == 1])
    want = []
    for x, (at, died) in zip(new, y, strict=True):
        curve = np.r_[1.0, model.predict_survival_function(x[None], steps)[0]]
        step = np.searchsorted(steps, at)  # an event counts at the first step not before it
        if died and step < len(steps):
            all_rows = np.diff([0.0, *(kaplan_meier(time[:300], event[:300], s) for s in steps)])
            want.append(-np.log((curve[step] - curve[step + 1]) / all_rows[step]))
        else:
            want.append(-np.log(curve[np.searchsorted(steps, at, side="right")]))
    assert model.evaluate(new, y) == pytest.approx(np.mean(want), rel=1e-6)
    assert model.evaluate(new, y, "survival_nll") == model.evaluate(new, y)
    assert model.evaluate(new, y, "c_index") == model.score(new, y)
    grid = [0.25, 0.5, 1.0]
    brier = IntegratedBrier(np.array(grid))(y, model.predict_cumulative_hazard(new, grid))
    assert model.evaluate(new, y, "ibs", times=grid) == pytest.approx(brier, rel=1e-12)
    assert model.evaluate(new, y, "ibs") == model.evaluate(new, y, "ibs", times=model.times_)


def test_evaluate_of_one_member_is_the_score_of_its_epoch():
    X, time, event, _ = table(400)
    rest = (X[300:], pair(time, event)[300:])
    for metric in ("survival_nll", "ibs", "c_index"):
        model = MasaSurvival(eval_metric=metric, restore_best=True, **STILL)
        model.fit(X[:300], pair(time, event)[:300], eval_set=[rest])
        model.set_params(times=model._curve.cuts)  # a fit scores at the ends of all intervals
        assert model.evaluate(*rest, metric) == pytest.approx(model.best_score_, rel=1e-5)


def test_evaluate_compares_fits_on_one_grid_in_a_search():
    X, time, event, _ = table(200)
    y, grid = pair(time, event), np.quantile(time[event == 1], [0.2, 0.4, 0.6])
    search = GridSearchCV(
        MasaSurvival(**{**STILL, "n_epochs": 3}),
        {"objective": OBJECTIVES, "n_intervals": [2, 6]}, cv=2,
        scoring=lambda model, X, y: -model.evaluate(X, y, "ibs", times=grid),
    ).fit(X, y)
    scores = search.cv_results_["mean_test_score"]
    assert np.isfinite(scores).all() and (scores < 0).all() and len(set(scores)) > 2


def test_evaluate_names_the_times_that_too_few_rows_could_reach():
    X, *_ = table(100)
    time, event = np.r_[np.ones(50), np.full(46, 4.0), np.full(4, 11.0)], np.repeat([1, 0], 50)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    with pytest.warns(UserWarning, match=r"without the times \[10\.0\].* 100 rows"):
        ended = model.evaluate(X, (time, event), "ibs", times=[1.0, 10.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.evaluate(X, (time, event), "ibs", times=[1.0]) == ended


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_ipa_is_the_share_of_the_error_of_the_population_curve_that_is_gone(objective):
    X, time, event, _ = table(400)
    grid = np.quantile(time[event == 1], [0.2, 0.4, 0.6])
    model = MasaSurvival(objective=objective, **STILL).fit(X[:300], (time[:300], event[:300]))
    new = X[300:], (time[300:], event[300:])
    everybody = np.array([kaplan_meier(time[:300], event[:300], at) for at in grid])
    error = IntegratedBrier(grid)(pair(*new[1]), np.tile(everybody, (100, 1)))
    want = 1 - model.evaluate(*new, "ibs", times=grid) / error
    assert model.evaluate(*new, "ipa", times=grid) == pytest.approx(want, rel=1e-9) and want > 0
    with pytest.raises(ValueError, match="Unknown survival metric 'ipa'"):
        MasaSurvival(**{**UNTRAINED, "eval_metric": "ipa"}).fit(*new, eval_set=[new])


@pytest.mark.parametrize("ends", [1.0, 40.0])
def test_a_model_that_goes_on_from_another_knows_its_own_rows_only(tmp_path, ends):
    """Whether they were observed for longer or shorter, with events at other times."""
    X, *_ = table(100)
    before = np.r_[np.ones(10), np.full(50, ends), np.full(40, 50.0)], np.repeat([1, 0], [60, 40])
    own = np.r_[np.ones(20), np.full(40, 2.0), np.full(40, 10.0)], np.repeat([1, 0], [60, 40])
    first = MasaSurvival(**UNTRAINED).fit(X, before)
    second = MasaSurvival(**UNTRAINED).fit(X, own, init_model=first)
    third = MasaSurvival(**UNTRAINED).fit(X, own, init_model=second)
    second.save_model(str(tmp_path / "m"))
    alone = MasaSurvival(**UNTRAINED).fit(X, own)
    grid = [1.0, 2.0, 10.0]
    for one in (second, third, MasaSurvival.load_model(str(tmp_path / "m")),
                pickle.loads(pickle.dumps(second))):
        np.testing.assert_allclose(one.predict_survival_function(X, [0.9, 1, 2, 9]),
                                   [[1.0, 0.8, 0.4, 0.4]] * 100, rtol=1e-6)
        np.testing.assert_allclose(one.predict_mean_time(X, 10), 1 + 0.8 + 8 * 0.4, rtol=1e-6)
        assert (one.predict_quantile(X) == 2.0).all()
        with pytest.raises(ValueError, match="at most 10.0, "):
            one.predict_mean_time(X, 10.1)
        for metric in ("survival_nll", "ibs"):
            times = None if metric == "survival_nll" else grid
            want = alone.evaluate(X, own, metric, times=times)
            assert one.evaluate(X, own, metric, times=times) == pytest.approx(want, rel=1e-6)
        assert one.evaluate(X, own, "ipa", times=grid) == pytest.approx(0, abs=1e-6)


def test_evaluate_names_the_times_that_no_training_row_has_seen():
    X, *_ = table(100)
    train = np.r_[np.ones(50), np.full(50, 2.0)], np.repeat([1, 0], 50)
    model = MasaSurvival(**UNTRAINED).fit(X, train)
    longer = np.r_[np.ones(50), np.full(50, 11.0)], np.ones(100, dtype=int)
    with pytest.warns(UserWarning, match=r"times \[10\.0\] are after 2\.0, the longest time"):
        model.evaluate(X, longer, "ibs", times=[1.0, 10.0])
    with pytest.warns(UserWarning, match=r"without the times \[10\.0\]"):
        ipa = model.evaluate(X, longer, "ipa", times=[1.0, 10.0])
    assert ipa == model.evaluate(X, longer, "ipa", times=[1.0])


def test_ipa_needs_an_error_to_take_away():
    X, *_ = table(100)
    y = np.r_[np.ones(50), np.full(50, 2.0)], np.repeat([1, 0], 50)
    model = MasaSurvival(**UNTRAINED).fit(X, y)
    assert model.evaluate(X, y, "ibs", times=[0.5]) == 0
    with pytest.raises(UndefinedMetricError, match="'ipa' is undefined"):
        model.evaluate(X, y, "ipa", times=[0.5])


def auc_by_pairs(time, event, risk, at):
    """Over all pairs of a row with the event 1 until ``at`` and one without. A row counts for
    those like it that were censored before: the inverse of the censoring curve."""
    alive = np.where(event > 0, time, np.nextafter(time, np.inf)) > at
    had = (time <= at) & (event == 1)
    rest = alive | (time <= at) & (event == 2)

    def uncensored(t):  # Kaplan-Meier of the censoring just before t
        left = 1.0
        for end in np.unique(time[(event == 0) & (time < t)]):
            here = time == end
            left *= 1 - (here & (event == 0)).sum() / ((time > end) | here & (event == 0)).sum()
        return left

    weight = np.array([1 / uncensored(at if a else t) for a, t in zip(alive, time, strict=True)])
    pairs = np.outer(weight * had, weight * rest)
    right = (risk[:, None] > risk) + 0.5 * (risk[:, None] == risk)
    return (pairs * right).sum() / pairs.sum()


@pytest.mark.parametrize("grid", [None, 4])
def test_auc_is_about_the_event_until_a_time(grid):
    X, time, event, _ = table(300)
    time = time if grid is None else np.ceil(time * grid) / grid
    model = MasaSurvival(**STILL).fit(X, (time, event))
    at = float(np.median(time))
    risk = np.round(model.predict_cumulative_hazard(X, [at])[:, 0], 1)
    assert event_auc(pair(time, event), risk, at) == pytest.approx(
        auc_by_pairs(time, event, risk, at), rel=1e-9)
    risk = model.predict_cumulative_hazard(X, [at])[:, 0]
    got = model.evaluate(X, (time, event), "auc", times=at)
    assert got == model.evaluate(X, (time, event), "auc", times=[at])
    assert got == pytest.approx(auc_by_pairs(time, event, risk, at), rel=1e-9) and got > 0.6
    # Nobody is censored: that of a classifier.
    everybody = np.ones(300, dtype=int)
    want = get_metric("auc")((time <= at).astype(float), risk)
    got = model.evaluate(X, (time, everybody), "auc", times=at)
    assert got == pytest.approx(want, rel=1e-9)


def test_auc_prefers_the_true_risk_where_the_concordance_index_does_not():
    """Half of the rows have their event early or never, the others all have it, but later."""
    rng = np.random.default_rng(0)
    group = rng.integers(0, 2, 20_000)
    early = np.where(rng.random(20_000) < 0.4, rng.uniform(0, 1, 20_000), 10.0)
    time = np.where(group == 1, early, rng.uniform(0.9, 2, 20_000))
    end = rng.uniform(0, 12, 20_000)
    y = pair(np.minimum(time, end), (time <= end).astype(int))
    truth, wrong = group.astype(float), 1.0 - group  # by 1.0: .4 against .09
    assert event_auc(y, truth, 1.0) > 0.6 > 0.4 > event_auc(y, wrong, 1.0)
    index = [concordance_index(y[:, 0], y[:, 1], risk) for risk in (truth, wrong)]
    assert index[0] < index[1]
    full = event_auc(pair(time, np.ones(20_000)), truth, 1.0)
    assert event_auc(y, truth, 1.0) == pytest.approx(full, abs=0.01)


def test_when_there_is_no_auc():
    X, time, event, _ = table(300)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    for times in (None, [0.5, 1.0], [[0.5]], -1.0, np.nan):
        with pytest.raises(ValueError, match="'auc' needs one time"):
            model.evaluate(X, (time, event), "auc", times=times)
    first = time[event == 1].min()
    with pytest.raises(UndefinedMetricError, match="no row has its event until"):
        model.evaluate(X, (time, event), "auc", times=first / 2)
    ends = np.minimum(time, 0.5), np.ones(300, dtype=int)
    with pytest.raises(UndefinedMetricError, match="every row has its event until 0.5"):
        model.evaluate(X, ends, "auc", times=0.5)
    short = np.minimum(time, 0.5), np.where(time <= 0.5, event, 0)
    with pytest.raises(UndefinedMetricError, match="too few of the 300 rows"):
        model.evaluate(X, short, "auc", times=1.0)
    late = MasaSurvival(**UNTRAINED).fit(X, short)
    with pytest.warns(UserWarning, match=r"times \[1.0\] are after 0.5, the longest") as given:
        late.evaluate(X, (time, event), "auc", times=1.0)
    assert len(given) == 1 and given[0].filename == __file__


def test_evaluate_says_what_it_cannot_do():
    X, time, event, _ = table(80)
    model = MasaSurvival(**UNTRAINED)
    for metric in ("survival_nll", "c_index", "ibs"):
        with pytest.raises(NotFittedError):
            model.evaluate(X, (time, event), metric)
    with pytest.raises(NotFittedError):
        model.predict_mean_time(X, 1.0)
    model.fit(X, (time, event))
    with pytest.raises(ValueError, match="Unknown survival metric 'brier'"):
        model.evaluate(X, (time, event), "brier")
    with pytest.raises(ValueError, match='times is for "ibs", "ipa" and "auc"'):
        model.evaluate(X, (time, event), "c_index", times=[1.0])
    for times in ([], [1.0, 1.0], [2.0, 1.0], [-1.0, 1.0], [np.nan], [np.inf], [[1.0, 2.0]]):
        with pytest.raises(ValueError, match="times must rise"):
            model.evaluate(X, (time, event), "ibs", times=times)
    with pytest.raises(ValueError, match="X has 50 rows and y has 80"):
        model.evaluate(X[:50], (time, event))


# --------------------------------------------------------------------------- #
# Rows that come under observation late
# --------------------------------------------------------------------------- #
FOUR = (np.r_[0.0, 1, 2, 0], np.r_[2.0, 3, 4, 4], np.r_[1.0, 1, 1, 0])
_CURVES = ("predict_survival_function", "predict_cumulative_hazard", "predict_quantile",
           "predict_mean_time")


def late_table(n=400, seed=0, grid=None):
    """Rows that enter at a random time, those that had their event before left out."""
    X, time, event, _ = table(4 * n, seed=seed, grid=grid)
    start = np.random.default_rng(seed + 100).exponential(np.median(time), 4 * n)
    start[::3] = 0.0
    if grid is not None:
        start = np.floor(start * grid) / grid
    at = np.flatnonzero(start < time)[:n]
    return X[at], (start[at], time[at], event[at])


def curve_of(y, n_intervals=99, weight=None):
    y = as_survival_target(y)
    return PopulationCurve.fit(y[:, 0], y[:, 1], weight, n_intervals, entry=entries(y))


def test_a_row_is_at_risk_after_its_start_only():
    curve = curve_of(FOUR)  # at risk: A D B at 2 (not C, which enters then), B C D at 3, C D at 4
    np.testing.assert_allclose(np.exp(-curve.total), [2 / 3, 4 / 9, 2 / 9])
    X = np.zeros((4, 1))
    model = MasaSurvival(**UNTRAINED).fit(X, FOUR)
    np.testing.assert_allclose(
        model.predict_survival_function(X, [1, 2, 3, 4, 9]), [[1, 2 / 3, 4 / 9, 2 / 9, 2 / 9]] * 4,
        rtol=1e-6,
    )
    # A: 1 step; B: alive at 2, then a step; C: alive at 3, then a step; D: alive at 4.
    size = np.log([1.5, 1.5, 2])
    share = np.log(np.r_[1 / 3, 1 / 3, 1 / 2] / size)
    want = [-share[0], size[0] - share[1], size[1] - share[2], size.sum()]
    losses = [model.evaluate(X[[i]], tuple(part[[i]] for part in FOUR)) for i in range(4)]
    np.testing.assert_allclose(losses, want, rtol=1e-6)
    assert model.evaluate(X, FOUR) == pytest.approx(np.mean(want), rel=1e-6)


@pytest.mark.parametrize("weighted", [False, True])
def test_a_row_cut_in_two_says_the_same(weighted):
    """The curve, the loss with its gradient, and the metric, for any output. Few rows are at
    risk only when nobody enters any more."""
    _, time, event, weight = table(60, grid=4)
    weight = weight if weighted else np.ones(60)
    at = np.random.default_rng(2).choice(np.r_[0.0, 0.25, 0.5, 0.75], 60)
    at = np.where(at < time, at, 0.0)
    cut = np.flatnonzero(at > 0)
    parts = (np.r_[np.zeros(60), at[cut]], np.r_[time, time[cut]], np.r_[event, event[cut]])
    parts[1][cut], parts[2][cut] = at[cut], 0.0
    rows = np.r_[np.arange(60), cut]
    whole = as_survival_target((time, event))
    cutted = as_survival_target(parts)
    a = PopulationCurve.fit(*whole.T, weight, 4)
    b = PopulationCurve.fit(*cutted[:, :2].T, weight[rows], 4, a.cuts, entries(cutted))
    np.testing.assert_allclose(a.total, b.total, rtol=1e-12)
    raw = torch.from_numpy(np.random.default_rng(3).normal(size=(60, len(a.ends)))).requires_grad_()
    loss, grads = GroupedHazard(a.hazard), []
    for y, place in ((a.locate(*whole.T), np.arange(60)),
                     (a.locate(*cutted[:, :2].T, entries(cutted)), rows)):
        each = loss.per_sample_loss(torch.from_numpy(y), raw[place])
        total = (each * torch.from_numpy(weight[place])).sum()
        grads.append(torch.autograd.grad(total, raw)[0])
        grads.append(total)
    torch.testing.assert_close(grads[0], grads[2], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grads[1], grads[3], rtol=1e-6, atol=0)
    hazard = np.cumsum(np.exp(raw.detach().numpy()) * a.hazard, axis=1)
    metric = SurvivalNLL(a)
    assert metric(cutted, hazard[rows]) * len(rows) == pytest.approx(metric(whole, hazard) * 60)


def test_cutting_rows_does_not_reach_the_end_of_the_curve():
    """There few rows outlive a step because the others are gone, not because they are late."""
    time = np.repeat([1.0, 8, 9, 10], [88, 3, 7, 2])
    event = np.repeat([1.0, 1, 1, 0], [88, 3, 7, 2])
    late = np.flatnonzero(time > 8)
    cut = (np.r_[np.zeros(100), np.full(9, 8.0)], np.r_[np.minimum(time, 8), time[late]],
           np.r_[np.where(time > 8, 0, event), event[late]])
    np.testing.assert_allclose(curve_of(cut).total, curve_of((time, event)).total, rtol=1e-12)
    np.testing.assert_allclose(np.exp(-curve_of(cut).total), [0.12, 0.09, 0.02])


@pytest.mark.parametrize("always", [0, 3])
def test_the_curve_of_late_rows_equals_plain_loops(always):
    """A step with few rows at risk, while there are enough of them later, is one size with its
    neighbors; if these do not come to ten, the next step lends what is missing."""
    _, (start, time, event) = late_table(300)
    start = np.where(start == 0, 0.7 * time, start)  # few are there early
    start[:always] = 0.0
    curve = curve_of((start, time, event))
    died = [np.sum((time == t) & (event == 1)) for t in curve.times]
    outlived = [np.sum(((start < t) | (start == 0)) & ((time > t) | ((time == t) & (event == 0))))
                for t in curve.times]
    there = [d + r for d, r in zip(died, outlived, strict=True)]
    last = max(i for i, rows in enumerate(there) if rows >= 10)
    want, together = [], 0
    while len(want) < len(died):
        i = j = len(want)
        d = r = 0.0
        while j < last and r < 10 and there[j] < 10:
            d, r, j = d + died[j], r + there[j], j + 1
        if j == i:  # as in the Kaplan-Meier curve
            d, r, j = died[i], died[i] + max(outlived[i], 0.5), i + 1
        elif r < 10:
            d, r = d + died[j] * (10 - r) / there[j], 10
        together += j > i + 1
        want += [-np.log1p(-d / r)] * (j - i)
    assert together
    np.testing.assert_allclose(np.diff(curve.total, prepend=0), want, rtol=1e-9)


def test_a_step_that_few_rows_outlive_while_others_still_enter():
    """One row has its event at 1, with nobody else there. A half that outlives it would take
    two thirds of the curve of all later rows."""
    start = np.r_[0.0, np.full(99, 1.0)]
    time, event = np.r_[1.0, np.arange(2.0, 101)], np.ones(100)
    curve = curve_of((start, time, event))
    size = np.diff(curve.total, prepend=0)
    np.testing.assert_allclose(np.exp(-size[:3]), [1 - (1 + 9 / 99) / 10, 98 / 99, 97 / 98])
    assert size[-1] == pytest.approx(np.log(3))  # at the end nobody enters any more
    twice = curve_of((start, time, event), weight=np.full(100, 2.0))
    np.testing.assert_allclose(twice.total, curve.total)


def test_many_later_rows_do_not_hide_what_happened_early():
    """Three of three rows, or one of ten, have had their event before the others come."""
    late = np.full(997, 5.0)
    few = curve_of((np.r_[np.zeros(3), late], np.r_[1.0, 2, 3, 6, np.full(996, 7)],
                    np.r_[np.ones(4), np.zeros(996)]))
    np.testing.assert_allclose(np.exp(-few.total[2]), (1 - (3 + 4 / 997) / 10) ** 3)
    start = np.r_[np.zeros(10), np.ones(1000)]
    time = np.r_[1.0, np.full(9, 3.0), np.full(500, 2.0), np.full(500, 3.0)]
    ten = curve_of((start, time, (time < 3).astype(float)))
    np.testing.assert_allclose(np.exp(-ten.total), [0.9, 0.9 * 509 / 1009])


def test_a_step_that_most_of_ten_rows_do_not_outlive_keeps_its_size():
    """Ten were watched, so what happened to them is known, even if a thousand come then."""
    start = np.r_[np.zeros(10), np.ones(1000)]
    time = np.r_[np.ones(9), 20.0, np.full(5, 2.0), np.full(995, 20.0)]
    curve = curve_of((start, time, (time < 20).astype(float)))
    np.testing.assert_allclose(np.exp(-curve.total), [0.1, 0.1 * 996 / 1001])


def test_a_step_at_which_most_rows_die_lends_nothing():
    """Of ten rows, four leave at 2 and one has its event at 3. At 12 most of the thousand
    that have come since die: ten of those would make the step at 3 thirteen times as large."""
    start = np.r_[np.zeros(10), np.full(1000, 11.0)]
    time = np.r_[np.full(4, 2.0), 3.0, np.full(5, 20.0), np.full(800, 12.0), np.full(200, 20.0)]
    event = np.r_[np.zeros(4), 1.0, np.zeros(5), np.ones(800), np.zeros(200)]
    curve = curve_of((start, time, event))
    np.testing.assert_allclose(np.exp(-curve.total), [5 / 6, 5 / 6 * 205 / 1005])


def test_the_fit_names_a_time_at_which_nobody_was_watched():
    """A hundred rows from 0 to 5, and a hundred others from 10 to 20."""
    r = np.random.default_rng(0)
    first, then = r.exponential(10, 100), 10 + r.exponential(10, 100)
    start = np.repeat([0.0, 10.0], 100)
    time = np.r_[np.minimum(first, 5), np.minimum(then, 20)]
    event = np.r_[first < 5, then < 20].astype(float)
    X = np.zeros((200, 1))
    said = "^fewer than 10 training rows were under observation from 5 to 10: .* their alive_at, or"
    with pytest.warns(UserWarning, match=said) as given:
        model = MasaSurvival(**UNTRAINED).fit(X, (start, time, event))
    assert len(given) == 1 and given[0].filename == __file__
    np.testing.assert_array_equal(model._curve.gaps, [[5, 10]])
    np.testing.assert_array_equal(
        model.n_at_risk([0, 5, 7, 10, 10.1]), [100, (first >= 5).sum(), 0, 0, 100])
    with warnings.catch_warnings():  # the predictions do not repeat it
        warnings.simplefilter("error")
        model.predict_survival_function(X, [2, 6, 12])
        model.predict(X), model.score(X, (start, time, event))
        model.predict_survival_function(X), model.predict_cumulative_hazard(X)
        model.predict_mean_time(X, 12)
    with pytest.warns(UserWarning, match=said):
        twice = clone(model).fit(X, (start, time, event), sample_weight=np.full(200, 0.1))
    np.testing.assert_array_equal(twice._curve.gaps, model._curve.gaps)


def test_the_error_of_a_gap_does_not_fade():
    """All rows join after three days, and who died before is not in the table. That is as wrong
    at day 250 as at day 59, so the fit says it, and not a prediction for one of them."""
    time = 3 + np.random.default_rng(0).exponential(300, 1000)
    X = np.zeros((1000, 1))
    for end in (250, 4000):  # however long the others are watched
        with pytest.warns(UserWarning, match="from 0 to 3: .* flat .* at all later times"):
            model = MasaSurvival(**UNTRAINED).fit(
                X, (np.full(1000, 3.0), np.minimum(time, end), time < end))
        assert model.predict_survival_function(X[:1], [3]) == 1


def test_rows_that_come_one_by_one_are_no_gap():
    """Somebody is always the first. With ten rows that come at random, it seldom takes five
    times as long until they are there as until the next ten are."""
    r, said = np.random.default_rng(0), 0
    for _ in range(500):
        start = r.uniform(0, 100, 30)
        curve = curve_of((start, start + 1000 + r.random(30), np.ones(30)))
        said += len(curve.gaps)
        assert curve.n_at_risk(np.array([start.min()])) == 0  # nobody was there before
    assert said <= 5
    for later, gaps in ((11.0, [[0, 11]]), (13.1, [[0, 11]]), (13.3, [])):
        start = np.r_[4.0, np.full(9, 11.0), np.full(20, later)]
        assert curve_of((start, start + 1000, np.ones(30))).gaps.tolist() == gaps
        # Without a second ten, the most that ever come.
        assert curve_of(tuple(v[:15] for v in (start, start + 1000, np.ones(30)))).few == 8


def test_a_time_with_nobody_at_all_has_no_error_to_allow_for():
    """The curve is flat there whatever happened, so what it can miss is measured right after."""
    start = 100.0 + 10 * np.arange(300)
    end, event = np.full(300, 5000.0), np.zeros(300)
    end[:2], event[:2] = [245, 355], 1  # one of 15 rows, and one of 25
    curve = curve_of((start, end, event))
    assert curve.gaps.tolist() == [[0, 190]] and np.exp(-curve.total[-1]) < 0.9
    # The same two, too late to say anything about 100 days.
    end[:2] = [345, 455]
    assert curve_of((start, end, event)).gaps.tolist() == []


def test_the_last_rows_of_a_table_are_no_gap():
    """At the end the rows get fewer for good. One that joins just then makes ten once more."""
    end = np.r_[np.linspace(1, 500, 291), np.linspace(502, 600, 10)]
    start = np.r_[np.zeros(300), 501.0]
    assert curve_of((start, end, np.zeros(301) + (end < 400))).gaps.tolist() == []
    start[-1], end[-10:] = 540, np.linspace(541, 600, 10)  # and here for a long time
    assert curve_of((start, end, np.zeros(301) + (end < 400))).gaps.tolist() == [[500, 540]]


def test_what_happened_to_the_few_who_were_watched_counts():
    """Eight of nine have their event before a thousand others come. That takes four fifths of
    the curve of all of them away, and in the time after it hardly anything happens."""
    start = np.r_[np.zeros(9), np.ones(1000)]
    time = np.r_[np.ones(8), 100, np.arange(2.0, 100, 2), np.full(951, 100.0)]
    X, y = np.zeros((1009, 1)), (start, time, (time < 100).astype(float))
    with pytest.warns(UserWarning, match="from 0 to 1: "):
        model = MasaSurvival(**UNTRAINED).fit(X, y)
    assert model.predict_survival_function(X[:1], [1.0], alive_at=0.0) < 0.3
    assert model.predict_survival_function(X[:1], [50.0], alive_at=1.0) > 0.95


def test_a_few_rows_without_an_event_do_not_fill_a_gap():
    """One or two rows from 0 and three hundred from day 40 on, all at once or one by one. In the
    next 40 days a third of them have their event, or one in a hundred. What the first 40 days
    are like is not known in either case."""
    r = np.random.default_rng(0)
    for first in (1, 2):
        for joined in (np.full(300, 40.0), 40 + np.arange(300) / 3):
            start = np.r_[np.zeros(first), joined]
            for mean in (100, 4000):
                time = np.r_[np.full(first, 400.0), joined + r.exponential(mean, 300)]
                curve = curve_of((start, np.minimum(time, 400), time < 400))
                assert curve.times[0] > 40  # up to then the curve is flat
                assert len(curve.gaps) == 1 and curve.gaps[0, 0] == 0 and curve.gaps[0, 1] >= 40


def test_the_gaps_of_a_table():
    """Counted by hand, in tables where rows come and go at whole times."""
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(300):
        n = int(rng.integers(2, 40))
        start = rng.integers(0, 12, n) * (rng.random(n) < rng.random())
        time = start + rng.integers(1, 15, n)
        time[(start == 0) & (rng.random(n) < 0.1)] = 0
        event = (rng.random(n) < rng.random()).astype(float)
        event[0] = 1
        curve = curve_of((start.astype(float), time.astype(float), event))
        assert curve.few == min(10, np.ceil(n / 2)) and curve.seen == time.max()
        whole = range(32)  # t stands for the time from t - 1 to t, and a start of 0 is before 0
        rows = [((np.where(start > 0, start, -1) < t) & (time >= t)).sum() for t in whole]
        np.testing.assert_array_equal(curve.n_at_risk(np.array(whole)), rows)
        assert curve.enough_until == max([t for t in whole if rows[t] >= curve.few], default=0)
        want, gap = [], []
        for t in range(int(curve.enough_until) + 1):
            if rows[t] < curve.few:
                gap.append(t)
                continue
            here = any(((time == i) & (event == 1)).any() for i in gap)
            if gap:  # what happened in as long a time after it
                a, b = max(gap[0] - 1, 0), gap[-1]
                late = (curve.times > b) & (curve.times <= 2 * b - a)
                rise = np.diff(np.r_[0.0, curve.total])[late]
                at_risk = np.array([rows[int(t)] for t in curve.times[late]])
                here |= rise.sum() - (rise / at_risk).sum() ** 0.5 >= 0.05
                nobody = sum(rows[i] == 0 for i in gap if i)
                here |= rise[curve.times[late] <= b + nobody].sum() >= 0.05
            if gap:  # how long until twice as many are there, or the most that ever come
                many = min(2 * curve.few, max(rows[t:]))
                until = next(i for i in range(t, 32) if rows[i] >= many)
                here |= b - a > max(5 * (until - 1 - b), b / 20)
            if here:
                want.append([max(gap[0] - 1, 0), gap[-1]])
            gap = []
        assert curve.gaps.tolist() == want
        seen.add(len(want))
    assert seen >= {0, 1, 2}


def test_the_fit_names_three_gaps_at_most():
    """Five groups of a hundred rows, and for ten days between two of them nobody."""
    group = np.repeat(np.arange(5.0), 100)
    y = 20 * group, 20 * group + 10, np.arange(500) % 2
    said = "from 10 to 20, from 30 to 40, from 50 to 60 and 1 more: "
    with pytest.warns(UserWarning, match=said):
        MasaSurvival(**UNTRAINED).fit(np.zeros((500, 1)), y)


def test_a_short_time_with_few_rows_counts_if_something_happened_in_it():
    """Four of nine have the event at 0, or one of them a while before a thousand others come."""
    for few, joined, gap in ((np.r_[0, 0, 0, 0, np.full(5, 61.0)], 1.0, 10.0),
                             (np.r_[2, np.full(8, 9000.0)], 100.0, 1000.0)):
        start = np.r_[np.zeros(9), np.full(1000, joined)]
        time = np.r_[few, joined + gap * np.arange(1, 61), np.full(940, joined + gap * 61)]
        event = (time < joined + gap * 61).astype(float)
        event[:9] = few < 60
        with pytest.warns(UserWarning, match=f"from 0 to {joined:.6g}: "):
            MasaSurvival(**UNTRAINED).fit(np.zeros((1009, 1)), (start, time, event))


def test_the_end_of_a_curve():
    """Few machines are as old as the oldest: after their last failure it seems to be safe, and
    if the very oldest failed, a third of a machine is left of it."""
    r = np.random.default_rng(0)
    time = np.r_[np.sort(r.uniform(0, 3000, 980)), np.linspace(3010, 3900, 18), 4000, 4000]
    event = np.r_[np.ones(998), 0, 0]
    X = np.zeros((1000, 1))
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    tenth = float(time[-10])  # until then ten were watched, and nine after it
    assert model.watched_until_ == tenth
    assert model.n_at_risk([tenth, tenth + 1e-6, 4000, 4001]).tolist() == [10, 9, 2, 0]
    said = rf"^fewer than 10 .* after {tenth:.6g} \(nobody after 4000\).* up to {{}} for {{}} rows"
    with pytest.warns(UserWarning, match=said.format(3980, "2 of the 3")) as given:
        got = model.predict_survival_function(
            X[:3], [[1030], [tenth + 40], [3980]], alive_at=[1000, tenth - 30, 3950])
    assert got[2] == 1 and len(given) == 1 and given[0].filename == __file__
    event[-1], time[-2] = 1, 3990
    model.fit(X, (time, event))
    with pytest.warns(UserWarning, match=said.format(4000, "1 of the 1")):
        assert model.predict_survival_function(X[:1], [4000], alive_at=3990) < 0.4
    # Of a row whose time is over nothing is asked, but the others share the end of a mean.
    for name, asked, rows in zip(_CURVES, ([[[tenth], [4000], [3000]]], [[[tenth], [4000], [3000]]],
                                           [], [4000]), (1, 1, 1, 3), strict=True):
        with pytest.warns(UserWarning, match=said.format(4000, f"{rows} of the 3")) as given:
            getattr(model, name)(X[:3], *asked, alive_at=[0, 3995, 100])
        assert [w.filename for w in given] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict_survival_function(X[:3], [3000, tenth])
        model.predict_quantile(X[:3], alive_at=[0, 0, 100])
        model.predict_quantile(X[:3], 0.9999)  # inf: no time that would rest on few


def test_most_rows_of_a_table_leave_before_its_last_events():
    """Five events, and 186 of 200 rows go at 1000 days. The last eight events are of nine rows,
    whose curve falls to a ninth, also seen from 0."""
    time = np.r_[np.arange(200.0, 1001, 200), np.full(186, 1000.0),
                 np.arange(1125.0, 2001, 125), 2100]
    event = np.r_[np.ones(5), np.zeros(186), np.ones(8), 0]
    X = np.zeros((200, 1))
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    assert model.watched_until_ == 1000 == model.times_[-1] < model._curve.cuts[-1]
    for ask in (lambda: model.predict_survival_function(X, [2000]),
                lambda: model.predict_quantile(X),
                lambda: model.predict_survival_function(X, [2090], alive_at=2010),
                lambda: model.predict_mean_time(X, 2050)):
        with pytest.warns(UserWarning, match=r"after 1000 \(nobody after 2100\)"):
            ask()
    with pytest.warns(UserWarning, match="200 of the 200 rows .* without the event at all"):
        assert (model.predict_survival_function(X, alive_at=2010) == 1).all()  # all times_ are over
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict_mean_time(X, 1000), model.predict(X), model.predict_survival_function(X)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_the_times_of_a_model_end_where_few_rows_are_left(objective):
    """In small tables, too. So what nobody asked for never warns."""
    rng = np.random.default_rng(0)
    for n in [*range(1, 21), 60, 200]:
        for share in (0.3, 0.7, 1.0):
            X, time = np.zeros((n, 1)), rng.exponential(1.0, n)
            event = rng.random(n) < share
            event[time.argmin()] = 1  # so that there is one until then
            model = MasaSurvival(objective=objective, **UNTRAINED).fit(X, (time, event))
            times, cuts, until = model.times_, model._curve.cuts, model.watched_until_
            assert until == np.sort(time)[-min(10, -(-n // 2))]
            np.testing.assert_array_equal(times[:-1], cuts[: len(times) - 1])
            assert times[-1] == min(cuts[-1], until) and (np.diff(times) > 0).all()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                risk = model.predict(X)
                curve = model.predict_survival_function(X)
                model.predict_cumulative_hazard(X), model.predict_mean_time(X, until)
            assert curve.shape == (n, len(times)) and (risk > 0).all()


def test_without_an_event_until_few_rows_are_left_the_times_go_on():
    """All curves are 1 as long as ten rows are there, and would make all risks 0."""
    X, time = np.zeros((100, 1)), np.r_[np.ones(95), 2.0, 3, 4, 5, 6]
    model = MasaSurvival(**UNTRAINED).fit(X, (time, time > 1))
    assert model.watched_until_ == 1 and model.times_.tolist() == [4, 6]
    for ask in (model.predict, model.predict_survival_function):
        with pytest.warns(UserWarning, match=r"after 1 \(nobody after 6\).* up to 6 for 100 of"):
            assert (0 < ask(X)).all() and (ask(X) < 1).all()
    # Ten rows until 0, where some have the event: no metric can do with time 0 alone.
    model.fit(X[:10], (np.repeat([0.0, 2], [6, 4]), np.ones(10)))
    assert model.watched_until_ == 0 and model.times_.tolist() == [0, 2]


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_risk_until_a_time_that_nobody_reached(objective):
    """"The first year" of rows that were watched for 90 days is their risk of 90 days."""
    X, time = np.zeros((100, 1)), np.r_[np.full(10, 50.0), np.full(90, 90.0)]
    y = time, time < 90
    model = MasaSurvival(objective=objective, times=[30, 365], **UNTRAINED).fit(X, y)
    said = r"after 90 \(nobody after 90\).* up to 365 for 100 of the 100"
    for ask in (lambda: model.predict(X), lambda: model.score(X, y),
                lambda: model.evaluate(X, y, "c_index"),
                lambda: model.predict_survival_function(X)):
        with pytest.warns(UserWarning, match=said) as given:
            ask()
        assert [w.filename for w in given] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for times in ([30, 90], None):
            model.set_params(times=times)
            model.predict(X), model.score(X, y)


def test_the_mean_time_of_rows_that_are_under_way():
    """The time left until a common end is short for a row that is near to it."""
    X, time = np.zeros((20, 1)), np.arange(1.0, 21)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, np.ones(20)))
    assert model.watched_until_ == 11 and model.last_time_ == 20
    ages = np.arange(20.0)
    with pytest.warns(UserWarning, match=r"after 11 \(nobody after 20\).* for 20 of the 20 "):
        mean = model.predict_mean_time(X, 20, alive_at=ages)
    left = [np.mean(time[time > a] - a) for a in ages]
    np.testing.assert_allclose(mean - ages, left, rtol=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert 10 < model.predict_mean_time(X[:1], 11, alive_at=10) <= 11
    with pytest.warns(UserWarning, match="2 of the 3 rows are known to be without the event") as g:
        assert model.predict_mean_time(X[:3], 11, alive_at=[10, 11, 15]).tolist()[1:] == [11, 11]
    assert len(g) == 1


@pytest.mark.parametrize("snapshots", [[1, 2], "cycle"])
def test_cox_refuses_snapshots_before_training(snapshots):
    X, time, event, _ = table(80)
    model = MasaSurvival(**STILL, objective="cox", snapshots=snapshots, lr_scheduler="coslog4")
    with pytest.raises(ValueError, match="snapshots needs objective=.hazard.*baseline"):
        model.fit(X, (time, event), callbacks=[lambda info: pytest.fail("trained")])


def test_snapshots_set_after_fit():
    X, time, event, _ = table(80)
    model = MasaSurvival(**STILL, validation_fraction=0.25, restore_best=True).fit(X, (time, event))
    before = model.predict(X)
    model.set_params(snapshots=[1, 2])
    assert clone(model).get_params()["snapshots"] == [1, 2]
    np.testing.assert_array_equal(before, model.predict(X))
    with pytest.raises(ValueError, match="fitted without snapshots"):
        model.refit(X, (time, event))


def test_exact_snapshot_likelihood_of_an_epoch_with_large_hazards(monkeypatch):
    rng = np.random.default_rng(39)
    X = rng.normal(size=(2300, 4))
    failure = rng.exponential(np.exp(-X[:, 0] + 0.5 * X[:, 1]))
    censor = rng.exponential(2, len(X))
    y = pair(np.minimum(failure, censor), failure <= censor)
    valid = X[200:300], y[200:300]
    kw = dict(model="realmlp", n_epochs=8, learning_rate=0.2, random_state=39,
              device="cpu", n_intervals=1)
    scored = {}

    def choose(preds, score, minimize):
        scored.update({e: score(pred) for e, pred in preds.items()})
        return choose_weights(preds, score, minimize)

    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", choose)
    best = MasaSurvival(**kw, restore_best=True).fit(X[:200], y[:200], eval_set=[valid])
    mixed = MasaSurvival(**kw, snapshots=list(range(1, 9))).fit(X[:200], y[:200], eval_set=[valid])
    assert mixed.evals_result_ == best.evals_result_
    assert mixed.best_iteration_ == best.best_iteration_
    assert mixed.evaluate(*valid) <= best.evaluate(*valid) + 1e-9
    assert len(scored) == 8 and np.isfinite(list(scored.values())).all()
    assert scored[1] == pytest.approx(best.evals_result_["valid_0"]["survival_nll"][0])
    second = MasaSurvival(**kw, stop_epoch=2).fit(X[:200], y[:200])
    assert scored[2] == pytest.approx(second.evaluate(*valid))


@pytest.mark.parametrize("late", [False, True])
def test_exact_snapshot_likelihood_with_inner_members(monkeypatch, late):
    X, time, event, _ = table()
    y = pair(time, event)
    if late:
        y = np.column_stack([0.4 * time, y])
    valid = X[180:], y[180:]
    scores = []

    def choose(preds, score, minimize):
        scores.append(score(0.3 * preds[1] + 0.7 * preds[5]))
        return {1: 0.3, 5: 0.7}

    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", choose)
    model = MasaSurvival(
        model="tabm", model_params={"k": 3, "d": 16, "n_blocks": 1}, device="cpu",
        n_epochs=5, learning_rate=0.03, snapshots=[1, 5],
    ).fit(X[:180], y[:180], eval_set=[valid])
    assert scores == pytest.approx([model.evaluate(*valid)], abs=1e-12)


@pytest.mark.parametrize("metric", ["ibs", "c_index"])
def test_snapshot_weights_use_the_probabilities_scored_during_fit(metric, monkeypatch):
    X, time, event, _ = table()
    y = pair(time, event)
    states, scored = {}, []

    def record(info):
        assert info.epoch == len(states)  # one pass through the epochs
        states[info.epoch + 1] = info.state_dict(0)

    def choose(preds, score, minimize):
        scored.append({e: score(pred) for e, pred in preds.items()})
        return choose_weights(preds, score, minimize)

    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", choose)
    model = MasaSurvival(
        model="tabm", model_params={"k": 3, "d": 16, "n_blocks": 1}, device="cpu",
        n_epochs=6, learning_rate=0.03, snapshots=list(range(1, 7)), eval_metric=metric,
    ).fit(X[:180], y[:180], eval_set=[(X[180:], y[180:])], callbacks=[record])
    history = model.evals_result_["valid_0"][metric]
    assert len(states) == len(history) == 6
    assert scored == [{e: history[e - 1] for e in states}]
    net = copy.deepcopy(model.model_).eval()
    inputs = tuple(map(torch.from_numpy, model.preprocessor_.transform(X[180:])))
    best = model.best_iteration_ + 1
    preds = {}
    with torch.no_grad():
        for e in [best, *sorted(states.keys() - {best})]:
            net.load_state_dict(states[e])
            preds[e] = model.objective_.transform(net(*inputs)).numpy()
    measure = model._get_metric(metric)

    def score(probabilities):
        return measure(y[180:], hazard_from_probabilities(probabilities))

    assert model.snapshot_weights_ == [choose_weights(preds, score, measure.minimize)]


@pytest.fixture
def two_epochs(monkeypatch):
    # Keep both even where the best epoch alone wins, and give them different weights.
    def choose(preds, score, minimize):
        return {1: 0.3, 5: 0.7} if 5 in preds else {1: 1.0}

    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", choose)


@pytest.mark.parametrize("late", [False, True])
def test_snapshots_mix_curves_before_conditioning_or_scoring(monkeypatch, late, tmp_path):
    weights = [{1: 0.3, 5: 0.7}, {1: 0.8, 5: 0.2}]
    choices = iter(weights)
    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", lambda *args: next(choices))
    X, time, event, _ = table(240, grid=10)
    y = pair(time, event)
    if late:
        y = np.column_stack([np.where(np.arange(len(X)) % 2, time * 0.4, 0), y])
    w = np.linspace(0.5, 2, 180)
    kw = dict(model="tabm", model_params={"k": 3, "d": 16, "n_blocks": 1}, n_ens=2,
              n_epochs=5, learning_rate=0.03, device="cpu", times=[0.3, 0.6, 0.9])
    model = MasaSurvival(**kw, snapshots=[1, 5]).fit(
        X[:180], y[:180], w, eval_set=[(X[180:], y[180:])]
    )
    assert model.snapshot_weights_ == weights
    stops = {e: MasaSurvival(**kw, stop_epoch=e).fit(X[:180], y[:180], w) for e in (1, 5)}
    X, y = X[:180], y[:180]
    steps = model._curve.times
    start = np.linspace(0.1, 0.4, len(X))
    grid = start[:, None] + [0.1, 0.3]
    S = np.zeros((len(X), len(steps)))
    for member, mixture in enumerate(weights):
        for epoch, weight in mixture.items():
            single = copy.copy(stops[epoch])
            single.models_ = [single.models_[member]]  # still averages its three inner curves
            S += weight * np.exp(-single._cumulative_hazard(X, steps)) / len(weights)
    S = np.column_stack([np.ones(len(X)), S])

    def at(t):
        return S[np.arange(len(X))[:, None], np.searchsorted(steps, t, side="right")]

    conditional = np.minimum(1, S / at(start[:, None]))
    want = at(grid) / at(start[:, None])
    np.testing.assert_allclose(model.predict_survival_function(X, grid, alive_at=start), want)
    np.testing.assert_allclose(model.predict_cumulative_hazard(X, grid, alive_at=start),
                               -np.log(want), atol=1e-14)
    median = np.where(conditional[:, 1:] <= 0.5, steps, np.inf).min(axis=1)
    np.testing.assert_array_equal(model.predict_quantile(X, alive_at=start), median)
    widths = np.diff(np.minimum(np.r_[0, steps, np.inf], 1.0))
    np.testing.assert_allclose(model.predict_mean_time(X, 1, alive_at=start), conditional @ widths)
    curve = at(model.times_)
    risk = 1 - curve.mean(axis=1)
    np.testing.assert_allclose(model.predict(X), risk)
    target = as_survival_target(y)
    t, d = target.T[:2]
    c = concordance_index(t, d, risk, entries(target))
    assert model.score(X, y) == model.evaluate(X, y, "c_index") == c
    before = np.searchsorted(steps, t)
    left = S[np.arange(len(X)), before]
    right = at(t[:, None])[:, 0]
    size = np.diff(model._curve.total, prepend=0, append=np.inf)[before]
    likelihood = np.where(d, (left - right) / size, right)
    if late:
        likelihood /= at(y[:, :1])[:, 0]
    else:
        brier = IntegratedBrier(model.times_)
        error = brier(y, -np.log(curve))
        base = np.r_[0, model._curve.total][np.searchsorted(steps, model.times_, side="right")]
        assert model.evaluate(X, y, "ibs") == pytest.approx(error)
        assert model.evaluate(X, y, "ipa") == pytest.approx(1 - error / brier(y, base + 0 * curve))
        assert model.evaluate(X, y, "auc", 0.6) == event_auc(y, 1 - curve[:, 1], 0.6)
    assert model.evaluate(X, y) == pytest.approx(-np.log(likelihood).mean())
    model.save_model(tmp_path)
    loaded = MasaSurvival.load_model(tmp_path)
    assert loaded.snapshot_weights_ == model.snapshot_weights_
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    loaded.set_params(snapshots=None)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    assert loaded.refit(X, y, w).snapshot_weights_ is None


def test_snapshot_refit_on_new_times_and_start_from_the_best(two_epochs, tmp_path):
    X, time, event, _ = table()
    y = pair(time, event)
    model = MasaSurvival(**STILL, snapshots=[1, 5], validation_fraction=0.25).fit(X, y)
    model.save_model(tmp_path)
    loaded = MasaSurvival.load_model(tmp_path)
    new = pair(time * 2, event)
    again = loaded.refit(X, new)
    assert again.snapshot_weights_ == [{1: 0.3, 5: 0.7}]
    assert again.best_iteration_ == 4 and not again.evals_result_
    stops = [MasaSurvival(**STILL, stop_epoch=e).fit(X, new) for e in (1, 5)]
    np.testing.assert_array_equal(again._curve.times, stops[0]._curve.times)
    want = 0.3 * stops[0].predict(X) + 0.7 * stops[1].predict(X)
    np.testing.assert_allclose(again.predict(X), want)
    best = clone(model).set_params(snapshots=None, restore_best=True).fit(X, y)
    continued = clone(model).fit(X, y, init_model=loaded)
    expected = clone(model).fit(X, y, init_model=best)
    np.testing.assert_array_equal(continued.predict(X), expected.predict(X))


def test_snapshots_do_not_repeat_training(monkeypatch):
    X, time, event, _ = table()
    steps = []
    step = torch.optim.AdamW.step

    def count(self, *args, **kwargs):
        steps.append(1)
        return step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", count)
    for snapshots in (None, [1, 5]):
        steps.clear()
        est = MasaSurvival(**STILL, snapshots=snapshots, restore_best=True, validation_fraction=0.2)
        est.fit(X, (time, event))
        assert len(steps) == est.n_epochs  # full batches


def test_snapshot_checkpoint_keeps_earlier_epochs(two_epochs, tmp_path):
    X, time, event, _ = table()
    y = pair(time, event)
    model = MasaSurvival(**STILL, snapshots=[1, 5], validation_fraction=0.25)
    once = clone(model).fit(X, y)
    model.fit(X, y, checkpoint_dir=tmp_path,
              callbacks=[lambda info: info.stop() if info.epoch == 2 else None])
    ran = []
    model.fit(X, y, checkpoint_dir=tmp_path, callbacks=[lambda info: ran.append(info.epoch)])
    assert ran == list(range(3, model.n_epochs))
    assert model.snapshot_weights_ == once.snapshot_weights_ == [{1: 0.3, 5: 0.7}]
    np.testing.assert_array_equal(model.predict(X), once.predict(X))


def test_snapshot_cross_fit_with_validation_fraction():
    X, time, event, _ = table()

    def average(y, hazard):
        return hazard.mean()

    model = MasaSurvival(**STILL, snapshots="cycle", lr_scheduler="coslog4",
                         validation_fraction=0.2, eval_metric=make_metric(average, minimize=True))
    result = cross_fit(model, X, pair(time, event), cv=3)
    for est, (train, held), score in zip(
        result.estimators_, result.splits_, result.fold_scores_, strict=True
    ):
        assert est.snapshot_weights_[0] and est.n_at_risk([0])[0] < len(train)
        np.testing.assert_allclose(result.oof_prediction_[held], est.predict(X[held]))
        assert score == pytest.approx(est._cumulative_hazard(X[held], est._curve.cuts).mean())


def test_competing_snapshot_curves(two_epochs, tmp_path):
    X, time, event, _ = table(400)
    y = pair(time, event * (1 + (np.arange(len(X)) % 2)))
    est = MasaSurvival(**STILL, snapshots=np.array([1, 5]), validation_fraction=0.25)
    model = CompetingRisks(est, [1, 2]).fit(X, y)
    grid = [0.2, 0.5, 0.8]
    alive = model.predict_survival_function(X, grid)
    incidence = model.predict_cumulative_incidence(X, grid)
    np.testing.assert_allclose(incidence.sum(axis=1) + alive, 1)
    # No tied events: survival is the product of the two cause-specific mixtures.
    a, b = model.estimators_
    np.testing.assert_allclose(alive, a.predict_survival_function(X, grid)
                               * b.predict_survival_function(X, grid))
    model.save_model(tmp_path)
    loaded = CompetingRisks.load_model(tmp_path)
    np.testing.assert_array_equal(incidence, loaded.predict_cumulative_incidence(X, grid))
    assert loaded.estimator.snapshots == [1, 5]
    for cause in loaded.refit(X, y).estimators_:
        assert cause.snapshot_weights_ == [{1: 0.3, 5: 0.7}]
    model.set_params(estimator__snapshots=None)
    model.save_model(tmp_path)
    loaded = CompetingRisks.load_model(tmp_path)
    np.testing.assert_array_equal(incidence, loaded.predict_cumulative_incidence(X, grid))
    assert loaded.estimator.snapshots is None


def test_what_is_known_before_alive_at_is_not_unsure():
    """Twenty rows until 1, 2, ..., 20, so nine after 11."""
    X = np.zeros((20, 1))
    model = MasaSurvival(**UNTRAINED).fit(X, (np.arange(1.0, 21), np.ones(20)))
    assert model.times_.tolist() == [10, 11] and model._curve.cuts.tolist() == [10, 20]
    said = r"after 11 \(nobody after 20\)\. .* up to {} for {} rows"
    with pytest.warns(UserWarning, match=said.format(20, "20 of the 20")):
        model.predict_survival_function(X, [4, 8, 12, 16, 20], alive_at=10)
    with pytest.warns(UserWarning, match=said.format(12.5, "1 of the 2")):
        model.predict_survival_function(X[:2], [[12.5], [16]], alive_at=[12, 16])
    with pytest.warns(UserWarning, match="1 of the 2 rows are known") as given:
        model.predict_survival_function(X[:2], [11], alive_at=[0, 15])
    assert len(given) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        curve = model.predict_survival_function(X[:1], alive_at=10)  # ten were left at 11
    np.testing.assert_allclose(curve, [[1, 0.9]])
    with pytest.warns(UserWarning, match="20 of the 20 rows are known"):
        model.predict_survival_function(X, alive_at=11)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_an_age_beyond_all_training_rows(objective):
    """The oldest customer is a day older than on the day of the fit. That is no reason to say
    nothing of all others."""
    X, time, event, _ = table(300)
    model = MasaSurvival(objective=objective, **STILL).fit(X, (time, event))
    last = model.last_time_
    age = np.r_[last + 0.01, last, np.linspace(0, float(np.quantile(time, 0.5)), 298)]
    ask = {
        "predict_survival_function": (age[:, None] + [0.1, 0.2],),
        "predict_cumulative_hazard": ([0.1, last + 1],),
        "predict_quantile": (),
        "predict_mean_time": (last,),
    }
    for name, given in ask.items():
        with pytest.warns(UserWarning, match=rf"^1 of the 300 rows .* after {last:.6g}, .* NaN"):
            got = getattr(model, name)(X, *given, alive_at=age)
        assert np.isnan(got[0]).all() and not np.isnan(got[1:]).any()
        others = tuple(g[1:] if np.ndim(g) == 2 else g for g in given)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alone = getattr(model, name)(X[1:], *others, alive_at=age[1:])
        # The network counts in float32, and the last digits depend on how many rows it gets.
        np.testing.assert_allclose(got[1:], alone, rtol=1e-5, atol=1e-6)
    with pytest.warns(UserWarning) as said:  # and not that they are without the event at 0.1
        assert np.isnan(model.predict_survival_function(X[:2], 0.1, alive_at=last + 1)).all()
    assert len(said) == 1 and said[0].filename == __file__


def test_the_end_of_a_small_table_changes_no_step():
    """Eighteen leave one by one, and then one more joins the last eight."""
    start, time = np.r_[np.zeros(18), 10.5], np.r_[np.arange(1.0, 19), 30]
    plain = curve_of((time[:18], np.ones(18))).total
    np.testing.assert_allclose(curve_of((start, time, np.ones(19))).total[:10], plain[:10])


def test_few_rows_of_a_small_table():
    """Five of fifty are watched from 0, and one has its event before the others come."""
    start, time = np.r_[np.zeros(5), np.ones(45)], np.r_[1.0, np.linspace(2, 9, 49)]
    X, y = np.zeros((50, 1)), (start, time, np.ones(50))
    model = MasaSurvival(**UNTRAINED)
    with pytest.warns(UserWarning, match="fewer than 10 .* from 0 to 1: "):
        model.fit(X, y)
    np.testing.assert_allclose(model._curve.total[0], -np.log(1 - (1 + 5 / 49) / 10))
    # Few of twelve rows are fewer than six.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(X[:12], tuple(
            v[:12] for v in (np.r_[np.zeros(9), np.ones(41)], time + 1, y[2])))
        model.predict_survival_function(X, [2.5])
    with pytest.warns(UserWarning, match="fewer than 6 .* after 4"):
        model.predict_survival_function(X, [4.2])


def test_times_after_those_of_the_training_rows():
    """The next 30 days of the oldest machine come after all that the training rows say."""
    X, (start, time, event) = late_table(300)
    model = MasaSurvival(**UNTRAINED).fit(X, (start, time, event))
    last = model.last_time_
    said = rf"after .* \(nobody after {last:.6g}\)\. .* for {{}} of the 300 rows"
    with pytest.warns(UserWarning, match=said.format(10)):  # the tenth last, too, has nine then
        got = model.predict_survival_function(X, time[:, None] + 1e-6, alive_at=time)
    assert got[time.argmax()] == 1
    with pytest.warns(UserWarning, match=said.format(300)) as given:
        model.predict_survival_function(X, [0.1, last, last + 1], alive_at=0.05)
    assert given[0].filename == __file__


def test_every_fit_of_a_table_with_a_gap_says_so_once(tmp_path):
    X, (start, time, event) = late_table(600)
    late = start > 0.3
    X, y = X[late], (start[late], time[late], event[late])
    model = MasaSurvival(**STILL, validation_fraction=0.3, restore_best=True)
    said = r"^fewer than 10 training rows .* from 0 to 0\.\d+: "
    with pytest.warns(UserWarning, match=said) as given:
        model.fit(X, y)
    assert len(given) == 1 and given[0].filename == __file__
    with pytest.warns(UserWarning, match=said) as given:
        model.refit(X, y)
    assert len(given) == 1
    model.save_model(tmp_path / "m")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = MasaSurvival.load_model(tmp_path / "m")
        MasaSurvival(**UNTRAINED).fit(X, y[1:])  # nobody enters late
        for saved in (model, loaded):
            np.testing.assert_array_equal(saved._curve.gaps, model._curve.gaps)
            saved.predict(X), saved.score(X, y), saved.evaluate(X, y)
            saved.predict_survival_function(X), saved.predict_mean_time(X, 1.0)
    with pytest.raises(ValueError, match="alive_at must be a number or"):
        model.predict_quantile(X, alive_at=[1.0, 2.0])


def test_rows_that_enter_soon_after_the_start_say_enough_about_it():
    rng = np.random.default_rng(0)
    start, time = rng.uniform(0, 0.5, 2000), rng.exponential(1.0, 2000)
    at = start < time
    X = np.zeros((at.sum(), 1))
    model = MasaSurvival(**UNTRAINED)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for unit in (1.0, 365.0):
            model.fit(X, (unit * start[at], unit * time[at], np.ones(at.sum())))
            assert model.predict_survival_function(X[:1], [unit])[0, 0] == pytest.approx(
                np.exp(-1), abs=0.04)


@pytest.mark.parametrize("vectorized", [False, True])
def test_the_metric_of_a_fit_reaches_far_beyond_float32(vectorized):
    """A row that entered at a hazard above 87, where a float32 probability is 0, counts like
    the others. Left out, the worst errors would make an epoch look good."""
    X, y = late_table(100)
    X[:, 1] = 0.0
    params = {**UNTRAINED, "restore_best": True, "n_intervals": 4}
    if vectorized:
        params.update(n_ens=2, ens_mode="vectorized")
    first = MasaSurvival(**{**params, "n_epochs": 1, "learning_rate": 0.0})
    start = MasaSurvival(**{**params, "restore_best": False}).fit(X, y)
    with torch.no_grad():
        for model in start.models_:
            model.output_layer.bias.copy_(torch.tensor([2.0, 5.0, 3.0, 6.0]))
    start._adapt_start = first._adapt_start = lambda *_: None
    first.fit(X, y, eval_set=[(X, y)], init_model=start)
    hazard = first.predict_cumulative_hazard(X)
    assert 100 < hazard[:, -1].min() and hazard.max() < 700
    for scores, model in zip(first.member_evals_results_, first.models_, strict=True):
        first.models_ = [model]
        want = first.evaluate(X, y)
        assert scores["valid_0"]["survival_nll"] == [pytest.approx(want, rel=1e-4)]


def test_a_row_that_entered_beyond_the_reach_of_the_metric_is_an_error_of_the_model():
    """The model was sure that nobody lives until then. It counts as if watched from 0."""
    curve = curve_of((np.zeros(4), np.arange(1.0, 5), np.ones(4)), n_intervals=4)
    metric, y = SurvivalNLL(curve), np.array([[2.0, 1, 0], [4.0, 1, 3], [4.0, 0, 3]])
    hazard = np.repeat([[0.1, 0.2, 705.0, 708.0]], 3, axis=0)
    since_0 = y * [1, 1, 0]
    assert metric(y, hazard) == pytest.approx(metric(since_0, hazard))
    assert metric(y, hazard / 2) < metric(since_0, hazard / 2) - 200


def test_stretches_of_one_subject_need_an_eval_set():
    """Drawn by row, stretches of a subject would be on both sides."""
    X, time, event, _ = table(200)
    half = time / 2
    X = np.r_[X, X]
    y = np.column_stack([np.r_[np.zeros(200), half], np.r_[half, time],
                         np.r_[np.zeros(200), event]])
    kw = {**STILL, "n_epochs": 2, "restore_best": True}
    subject = np.tile(np.arange(200), 2)
    fold = np.random.default_rng(0).random(400) < 0.8  # by row: some starts are without their end
    for rows in (slice(None), fold):
        with pytest.warns(UserWarning, match="stretches of the same subjects"):
            MasaSurvival(**kw, validation_fraction=0.3).fit(X[rows], y[rows])
    X_late, y_late = late_table(200)  # 137 of them enter late; 40 subjects more in stretches
    cut = np.r_[:40, 200:240]
    mixed = np.r_[X[cut], X_late], np.r_[y[cut], np.column_stack(y_late)]
    with pytest.warns(UserWarning, match="^2.% of the rows that enter late"):
        MasaSurvival(**kw, validation_fraction=0.3).fit(*mixed)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MasaSurvival(**kw).fit(X[subject < 140], y[subject < 140],
                               eval_set=[(X[subject >= 140], y[subject >= 140])])
        MasaSurvival(**kw, validation_fraction=0.3).fit(*(np.r_[part] for part in (X, y[:, 1:])))
        MasaSurvival(**kw, validation_fraction=0.3).fit(*late_table(200))
        # GroupKFold can hold out both stretches of several subjects below the training min.
        warnings.filterwarnings("ignore", "in .* rows, column '1' is below .*larger loss")
        scores = cross_val_score(MasaSurvival(**{**STILL, "n_epochs": 2}), X, y,
                                 cv=GroupKFold(4), groups=subject)
    assert np.isfinite(scores).all()


def test_starts_at_zero_change_nothing():
    X, time, event, _ = table(200, grid=3)
    time[:3] = 0.0  # they have no time before
    one = MasaSurvival(**STILL).fit(X, (time, event))
    for y in ((np.zeros(200), time, event), np.column_stack([np.zeros(200), time, event])):
        other = MasaSurvival(**STILL).fit(X, y)
        np.testing.assert_array_equal(one.predict(X), other.predict(X))
        assert one.evaluate(X, y, "ibs") == other.evaluate(X, (time, event), "ibs")


def test_every_form_of_a_start_fits_the_same():
    X, (start, time, event) = late_table(60)
    dead = event.astype(bool)
    forms = [
        (start, time, event), np.column_stack([start, time, event]),
        pd.DataFrame({"from": start, "to": time, "dead": dead}),
        np.array(list(zip(start, time, dead, strict=True)), dtype="f8,f8,?"),
        np.array(list(zip(dead, start, time, strict=True)), dtype="?,f8,f8"),
    ]
    fits = [MasaSurvival(**{**STILL, "n_epochs": 2}).fit(X, y).predict(X) for y in forms]
    for fit in fits[1:]:
        np.testing.assert_array_equal(fit, fits[0])


def test_late_rows_teach_the_hazard():
    """Hazards 1 and 3, all rows followed from a random time on: without the starts, they would
    look as if they had outlived the time before."""
    rng = np.random.default_rng(0)
    group, start = np.repeat([0.0, 1.0], 6000), rng.uniform(0, 0.8, 12000)
    time = rng.exponential(1 / (1 + 2 * group))
    end = start + rng.exponential(0.7, 12000)
    at = np.flatnonzero(time > start)
    y = start[at], np.minimum(time, end)[at], (time <= end)[at]
    X = group[at, None]
    kw = {**STILL, "n_epochs": 150, "learning_rate": 2e-2}
    model = MasaSurvival(**kw).fit(X, y)
    curve = model.predict_survival_function(np.array([[0.0], [1.0]]), [0.3, 0.6])
    np.testing.assert_allclose(curve, np.exp(-np.array([[0.3, 0.6], [0.9, 1.8]])), atol=0.05)
    wrong = MasaSurvival(**kw).fit(X, y[1:])
    assert (wrong.predict_survival_function(X[:1], [0.3]) > curve[0, 0] + 0.05).all()


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("n_ens", [1, 2])
def test_predictions_for_a_row_that_is_alive_at_a_time(objective, n_ens):
    X, time, event, _ = table(200)
    model = MasaSurvival(objective=objective, **STILL, n_ens=n_ens).fit(X, (time, event))
    v = np.quantile(time, np.random.default_rng(0).uniform(0, 0.8, 200))
    grid = np.quantile(time, [0.1, 0.4, 0.7, 0.9])
    alone = np.array([model.predict_survival_function(X[[i]], [v[i]])[0, 0] for i in range(200)])
    want = np.minimum(model.predict_survival_function(X, grid) / alone[:, None], 1.0)
    got = model.predict_survival_function(X, grid, alive_at=v)
    np.testing.assert_allclose(got, want, rtol=1e-4)
    assert (got[grid[None] <= v[:, None]] == 1.0).all()
    np.testing.assert_allclose(
        model.predict_cumulative_hazard(X, grid, alive_at=v), -np.log(got), atol=1e-9
    )
    one = model.predict_survival_function(X, grid, alive_at=grid[1])
    np.testing.assert_array_equal(
        one, model.predict_survival_function(X, grid, alive_at=np.full(200, grid[1]))
    )
    steps = np.unique(time[event == 1])
    curves = model.predict_survival_function(X, steps, alive_at=v)
    median = model.predict_quantile(X, alive_at=v)
    first = np.array([steps[row <= 0.5][0] if (row <= 0.5).any() else np.inf for row in curves])
    np.testing.assert_array_equal(median, first)
    until = float(np.quantile(time, 0.9))
    fine = np.linspace(0, until, 20001)
    middle = (fine[1:] + fine[:-1]) / 2
    area = model.predict_survival_function(X, middle, alive_at=v).mean(axis=1) * until
    np.testing.assert_allclose(model.predict_mean_time(X, until, alive_at=v), area, rtol=1e-3)
    with pytest.warns(UserWarning, match="200 of the 200 rows"):
        whole = model.predict_mean_time(X, until, alive_at=until)
    np.testing.assert_array_equal(whole, np.full(200, until))


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_times_of_its_own_for_each_row(objective):
    """The probability of 30 more days for machines of different ages."""
    X, time, event, _ = table(200)
    model = MasaSurvival(objective=objective, **STILL, n_ens=2).fit(X, (time, event))
    age = np.quantile(time, np.random.default_rng(0).uniform(0, 0.5, 200))
    times = age[:, None] + np.quantile(time, [0.1, 0.4])
    for name in ("predict_survival_function", "predict_cumulative_hazard"):
        got = getattr(model, name)(X, times, alive_at=age)
        alone = [getattr(model, name)(X[[i]], times[i], alive_at=age[i])[0] for i in range(200)]
        np.testing.assert_allclose(got, alone, rtol=1e-5)
        same = getattr(model, name)(X, np.tile(times[:1], (200, 1)))
        np.testing.assert_array_equal(same, getattr(model, name)(X, times[0]))
    for wrong in (times.T, times[:3], times[:, :, None]):
        with pytest.raises(ValueError, match=r"times must be .* 200 rows"):
            model.predict_survival_function(X, wrong)


def test_times_before_alive_at_are_a_mistake():
    """"The next 30 days" of a machine that has run for 400: both count from 0."""
    X, time, event, _ = table(200)
    time = 1000 * time
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    age = np.r_[np.full(50, 0.0), np.full(150, 400.0)]
    said = r"150 of the 200 rows .* count from 0.* alive_at\[:, None\] \+ 30"
    with pytest.warns(UserWarning, match=said):
        assert (model.predict_survival_function(X, [30], alive_at=age)[50:] == 1).all()
    with pytest.warns(UserWarning, match=said):
        model.predict_cumulative_hazard(X, 30, alive_at=age)
    with pytest.warns(UserWarning, match="150 of the 200 rows"):
        model.predict_mean_time(X, 30, alive_at=age)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict_survival_function(X, [30, 500], alive_at=age)
        model.predict_survival_function(X, age[:, None] + 30, alive_at=age)
        model.predict_survival_function(X, [0, 30])
        model.predict_mean_time(X, 500, alive_at=age)
    with pytest.warns(UserWarning, match=r"takes alive_at \+ 30 as"):
        model.predict_survival_function(X, 30, alive_at=400)


def test_alive_at_zero_is_before_the_events_there():
    X = np.zeros((10, 1))
    y = np.repeat([0.0, 1, 2], [5, 2, 3]), np.repeat([1, 0], [7, 3])
    model = MasaSurvival(**UNTRAINED).fit(X, y)
    np.testing.assert_allclose(model.predict_survival_function(X[:1], [0, 1]), [[0.5, 0.3]])
    np.testing.assert_allclose(
        model.predict_survival_function(X[:1], [0, 1], alive_at=0), [[0.5, 0.3]]
    )
    assert model.predict_quantile(X[:1])[0] == 0.0
    assert model.predict_mean_time(X[:1], until=2)[0] == pytest.approx(0.5 + 0.3)
    model.fit(X, (np.repeat([0.0, 2], [6, 4]), np.ones(10)))  # and here no time has enough
    with pytest.warns(UserWarning, match="fewer than 5 .* after 0"):
        assert model.predict_mean_time(X[:1], 2)[0] == pytest.approx(0.4 * 2)


@pytest.mark.parametrize("wrong", [-1.0, np.nan, [1.0, 2.0], "a"])
def test_a_wrong_alive_at(wrong):
    X, time, event, _ = table(50)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    for name, given in (("predict_survival_function", ()), ("predict_quantile", ()),
                        ("predict_mean_time", (0.5,))):
        with pytest.raises(ValueError, match="alive_at|could not convert"):
            getattr(model, name)(X, *given, alive_at=wrong)


def test_the_mean_of_several_curves_is_scored_where_the_row_was_watched():
    """Of S(entry) = .9, .1 and S(end) = .8, .01 the row says .405 / .5. The mean of the two
    conditional likelihoods would be .704 instead of .211."""
    known = np.r_[1.0, 2]
    curve = PopulationCurve(known, known, known, np.r_[1, 2], (known, known), 1)
    mean = -np.log([[0.5, 0.405]])
    assert SurvivalNLL(curve)(np.array([[2.0, 0, 1]]), mean) == pytest.approx(0.2107, abs=1e-4)


def test_the_concordance_of_late_rows_equals_plain_loops():
    risk = np.r_[3.0, 1, 2, 4]
    y = as_survival_target((np.r_[0.0, 2, 0, 1], np.r_[2.0, 5, 4, 6], np.r_[1.0, 0, 1, 0]))
    assert concordance_index(*y[:, :2].T, risk, entries(y)) == 0.5  # 0.6 with the pair A, B
    rng = np.random.default_rng(0)
    for grid in (None, 4):
        X, (start, time, event) = late_table(120, grid=grid)
        risk = np.round(rng.normal(size=120), 1)
        right = pairs = 0.0
        for i in np.flatnonzero(event):
            for j in range(120):
                later = time[j] > time[i] or (time[j] == time[i] and event[j] == 0)
                if later and (start[j] < time[i] or start[j] == 0):
                    pairs += 1
                    right += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
        y = as_survival_target((start, time, event))
        assert concordance_index(time, event, risk, entries(y)) == pytest.approx(right / pairs)
        model = MasaSurvival(**{**STILL, "n_epochs": 2}).fit(X, (start, time, event))
        own = concordance_index(time, event, model.predict(X), entries(y))
        assert model.score(X, (start, time, event)) == pytest.approx(own)


def test_a_fit_with_late_rows_end_to_end(tmp_path):
    X, y = late_table(400)
    y = np.column_stack(y)
    model = MasaSurvival(**STILL, n_ens=2, eval_metric=["survival_nll", "c_index"],
                         validation_fraction=0.3, restore_best=True)
    model.fit(X, y, sample_weight=np.random.default_rng(0).uniform(0.5, 2, 400))
    assert np.isfinite(model.evals_result_["valid_0"]["survival_nll"]).all()
    model.save_model(str(tmp_path / "m"))
    again = MasaSurvival.load_model(str(tmp_path / "m"))
    for one in (again, pickle.loads(pickle.dumps(model))):
        for name in ("survival_nll", "c_index"):
            assert one.evaluate(X, y, name) == model.evaluate(X, y, name)
    assert np.isfinite(again.refit(X, y).predict(X)).all()
    assert np.isfinite(MasaSurvival(**STILL, n_ens=2).fit(X, y, init_model=model).predict(X)).all()
    assert np.isfinite(cross_val_score(MasaSurvival(**{**STILL, "n_epochs": 2}), X, y)).all()


def test_the_metric_of_a_fit_equals_evaluate_with_late_rows():
    X, y = late_table(300)
    new, new_y = late_table(200, seed=1)
    for y_eval in (new_y, new_y[1:]):  # rows from the start can score a model of late ones
        model = MasaSurvival(**STILL, n_ens=2).fit(X, y, eval_set=[(new, y_eval)])
        last = [r["valid_0"]["survival_nll"][-1] for r in model.member_evals_results_]
        one = MasaSurvival(**STILL).fit(X, y, eval_set=[(new, y_eval)])
        assert one.evaluate(new, y_eval) == pytest.approx(last[0], rel=1e-5)
        assert model.evaluate(new, y_eval) <= np.mean(last)


def test_late_rows_in_intervals_without_an_event():
    X, time, event, _ = table(400)
    first = MasaSurvival(n_intervals=8, **STILL).fit(X, (time, event))
    cuts = first.times_
    some = (event == 0) | ((time > cuts[1]) & (time < cuts[3])) | (time > cuts[4])
    rng = np.random.default_rng(1)
    start = np.where(rng.random(400) < 0.6, rng.random(400) * time, 0.0)
    assert np.sum(start[some] <= cuts[1]) > 50 and np.any(start[some] > cuts[3])
    rows = X[some], (start[some], time[some], event[some])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = MasaSurvival(**{**STILL, "n_epochs": 5}).fit(
            *rows, eval_set=[rows], init_model=first
        )
        assert np.isfinite(model.evals_result_["valid_0"]["survival_nll"]).all()
        assert np.isfinite(model.evaluate(*rows))


def test_a_late_row_without_weight_says_nothing():
    X, (start, time, event) = late_table(200)
    weight = (start == 0).astype(float)
    one, other = (
        MasaSurvival(**STILL).fit(X, (s, time, event), sample_weight=weight).predict(X)
        for s in (start, np.zeros(200))
    )
    np.testing.assert_allclose(one, other, rtol=1e-6)


def test_what_late_rows_cannot_have():
    X, y = late_table(100)
    with pytest.raises(ValueError, match='start after 0 need objective="hazard"'):
        MasaSurvival(objective="cox", **STILL).fit(X, y)
    model = MasaSurvival(**STILL).fit(X, y)
    for metric in ("ibs", "ipa", "auc"):
        with pytest.raises(ValueError, match="observed from time 0"):
            model.evaluate(X, y, metric, times=0.5 if metric == "auc" else None)
    with pytest.raises(ValueError, match="observed from time 0"):
        MasaSurvival(**STILL, eval_metric="ibs", restore_best=True).fit(X, y, eval_set=[(X, y)])
    cox = MasaSurvival(objective="cox", **STILL, restore_best=True)
    with pytest.raises(ValueError, match="observed from time 0"):  # it would ignore the start
        cox.fit(X, y[1:], eval_set=[(X, y)])
    with pytest.raises(ValueError, match="0 .censored. or 1, and the start comes first"):
        model.evaluate(X, (y[1], y[2], y[0]))
    with pytest.raises(ValueError, match="the start comes first, .* 100 of the 100 rows"):
        model.evaluate(X, (y[1], y[0], y[2]))
    with pytest.raises(ValueError, match="in 1 of the 3 rows"):
        model.evaluate(X[:3], ([0, 2, 0], [1, 2, 3], [0, 1, 1]))
    seen = []
    metric = make_metric(lambda y_true, pred: seen.append(y_true.shape[1]) or 0.0, "shape")
    MasaSurvival(**{**STILL, "n_epochs": 1}, eval_metric=metric).fit(X, y, eval_set=[(X, y)])
    assert seen == [3]


@pytest.mark.parametrize("events, found", [(0, "no event"), (1, "only 1 event"), (9, "only 9 eve")])
def test_few_validation_events_choose_an_epoch_by_chance(events, found):
    X, time, event, _ = table(200)
    rows = np.r_[np.flatnonzero(event == 0), np.flatnonzero(event)[:events]]
    held = X[rows], (time[rows], event[rows])
    X, time, event, _ = table(200, seed=1)
    kw = {**STILL, "n_epochs": 2}
    with pytest.warns(UserWarning, match=f"valid_0 has {found}.*Hold out more rows") as given:
        MasaSurvival(**kw, restore_best=True).fit(X, (time, event), eval_set=[held])
    assert given[0].filename == __file__ and len(given) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MasaSurvival(**kw).fit(X, (time, event), eval_set=[held])  # it chooses none
        MasaSurvival(**kw, restore_best=True).fit(
            X[:140], (time[:140], event[:140]),
            eval_set=[(X[140:], (time[140:], event[140:])), held])


def test_score_of_an_event_in_a_quiet_interval_after_a_large_hazard():
    X, time, event, _ = table()
    model = MasaSurvival(model="resnet", n_epochs=2, device="cpu", n_intervals=2)
    model.fit(X, (time, event))
    y = pair([model._curve.times[-1]], [1.0])  # an event at the last step
    output = np.array([[[90.0, 1e-17]]])  # beside 90, the hazard of the last interval rounds to 0
    before, step = model._curve.total[[-2, -1]]
    at = model._curve.within(np.array([0.0, before, before + (step - before)]))
    lived, own = output[0, 0] @ at[1], output[0, 0] @ (at[2] - at[1])
    expected = -lived + np.log(own / (step - before))
    np.testing.assert_allclose(model._log_likelihood(y, output, warn_late=False), expected)


def _texts(run, word):
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        run()
    return [str(w.message) for w in given if word in str(w.message)]


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_a_network_that_knows_its_rows_by_heart_says_so(objective):
    X, time, event, _ = table(200)
    noise = np.random.default_rng(1).normal(size=(200, 8))
    y = (time, event)
    kw = dict(model="realmlp", model_params={"hidden_sizes": [128, 128]}, learning_rate=0.02,
              n_epochs=150, objective=objective, device="cpu", random_state=0)
    model = MasaSurvival(**kw)
    (text,) = _texts(lambda: model.fit(noise, y), "by heart")
    assert model.score(noise, y) > 0.95
    assert "validation_fraction=0.2, restore_best=True, and then refit(X, y)" in text
    # Which times it answers for changes nothing in the network.
    few_times = MasaSurvival(**kw, times=np.quantile(time, [0.2, 0.4]))
    assert _texts(lambda: few_times.fit(noise, y), "by heart") == [text]
    assert objective == "cox" or few_times.score(noise, y) < 0.95
    stop = lambda info: info.stop() if info.epoch == 148 else None  # noqa: E731
    assert not _texts(lambda: MasaSurvival(**kw).fit(noise, y, callbacks=[stop]), "by heart")

    class Rows:  # all that a table has to have
        shape = noise.shape
        __len__ = lambda self: len(noise)  # noqa: E731
        __array__ = lambda self, dtype=None, copy=None: noise  # noqa: E731

    assert _texts(lambda: MasaSurvival(**kw).fit(Rows(), y), "by heart") == [text]
    assert not _texts(lambda: MasaSurvival(**kw, stop_epoch=150).fit(noise, y), "by heart")
    chosen = MasaSurvival(**kw, restore_best=True, validation_fraction=0.2)
    assert not _texts(lambda: chosen.fit(noise, y).refit(noise, y), "by heart")
    assert not _texts(lambda: MasaSurvival(**{**kw, "n_epochs": 2}).fit(noise, y), "by heart")
    frame = pd.DataFrame(np.repeat(noise, 25, axis=0))  # 5,000 rows, of which it looks at some
    y = pair(time, event).repeat(25, 0)
    assert _texts(lambda: MasaSurvival(**kw).fit(frame, y), "by heart")
    few = time, np.where(np.cumsum(event) > 9, 0, event)  # of these it can order all by chance
    assert not _texts(lambda: MasaSurvival(**kw).fit(noise, few), "by heart")


def test_dates_and_durations_are_no_times():
    X, time, event, _ = table(60)
    days = pd.to_timedelta(np.ceil(time * 100), unit="D")
    model = MasaSurvival(**UNTRAINED)
    for wrong in (days, pd.Series(days), pd.Timestamp("2024-01-01") + days):
        for y in ((wrong, event), pd.DataFrame({"t": wrong, "e": event})):
            with pytest.raises(ValueError, match=r"times must be numbers, not .*Timedelta"):
                model.fit(X, y)
    with pytest.raises(ValueError, match=r"starts must be numbers, not .*Timedelta"):
        model.fit(X, (days, days.days + 1, event))
    model.fit(X, (days.days, event))
    with pytest.raises(ValueError, match="times must be numbers, not"):
        model.predict_survival_function(X, days[:2])
    with pytest.raises(ValueError, match="alive_at must be numbers, not"):
        model.predict_survival_function(X, [900], alive_at=days)
    with_zone = pd.Series(pd.date_range("2024-01-01", periods=60, tz="UTC"))
    whole = days.to_numpy().astype("m8[D]")
    for wrong in (with_zone, whole, list(days), list(days.to_pytimedelta())):
        with pytest.raises(ValueError, match="^times must be numbers, not"):
            model.fit(X, (wrong, event))
    for ask in (model.n_at_risk, lambda t: MasaSurvival(**UNTRAINED, times=t).fit(X, (time, event)),
                lambda t: model.evaluate(X, (days.days, event), "ibs", times=t)):
        for wrong in (days[:2], list(days[:2])):
            with pytest.raises(ValueError, match="^times must be numbers, not"):
                ask(wrong)


def test_a_sparse_table_is_refused_by_every_question():
    from scipy.sparse import csr_matrix

    X, time, event, _ = table(60)
    y, wrong = (time, event), csr_matrix(X)
    model = MasaSurvival(**UNTRAINED).fit(X, y)
    risks = CompetingRisks(MasaSurvival(**UNTRAINED), [1]).fit(X, y)
    for ask in (model.predict, model.predict_survival_function, model.predict_cumulative_hazard,
                lambda t: model.evaluate(t, y), lambda t: model.score(t, y),
                risks.predict_cumulative_incidence, lambda t: risks.evaluate(t, y, "ibs")):
        with pytest.raises(ValueError, match="sparse input is not supported"):
            ask(wrong)


def test_a_list_of_times_as_long_as_the_table_is_pointed_out():
    X, time, event, _ = table(60)
    model = MasaSurvival(**UNTRAINED).fit(X, (time, event))
    age = np.linspace(0.1, 0, 60)
    later = lambda times, at: lambda: model.predict_survival_function(X, times, alive_at=at)  # noqa
    (text,) = _texts(later(age + 0.1, age), "[:, None]")
    assert "(60, 60)" in text
    for times, at in ((age[:, None] + 0.1, age), (age + 0.1, 0.0), (age[:9] + 0.1, age),
                      (np.sort(age) + 0.1, age)):  # that is a list for all rows
        assert not _texts(later(times, at), "[:, None]")
    assert not _texts(lambda: model.predict_survival_function(X, age), "[:, None]")


@pytest.mark.parametrize("members", [1, 6])
def test_the_check_of_a_finished_fit_needs_little_memory(members):
    """It asked for the curves of 2,000 rows at all event times in one table."""
    rng = np.random.default_rng(0)
    X, time = rng.normal(size=(12_000, 1)), rng.exponential(size=12_000)
    tracemalloc.start()
    model = MasaSurvival(**{**UNTRAINED, "n_epochs": 1, "n_ens": members})
    model.fit(X, (time, rng.random(12_000) < 0.8))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 300e6


def test_the_check_of_a_finished_fit_looks_at_one_table():
    """In parts of it, a column that was measured from some year on would be blank."""
    rng = np.random.default_rng(0)
    X, time = rng.normal(size=(12_000, 2)), rng.exponential(size=12_000)
    X[:6_000, 1] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MasaSurvival(**{**UNTRAINED, "n_epochs": 1}).fit(X, (time, rng.random(12_000) < 0.8))


@pytest.mark.parametrize("objective", ["hazard", "cox"])
def test_the_check_of_a_finished_fit_looks_at_few_times(monkeypatch, objective):
    seen = []
    index = survival_module.ConcordanceIndex.__call__
    monkeypatch.setattr(survival_module.ConcordanceIndex, "__call__",
                        lambda self, y, risk, *a: seen.append(risk) or index(self, y, risk, *a))
    X, time, event, _ = table(300)
    for size in (1000, 50):
        monkeypatch.setattr(survival_module, "_TIMES_TO_RANK", size)
        model = MasaSurvival(**{**UNTRAINED, "n_epochs": 2, "n_ens": 2}, objective=objective)
        model.fit(X, (time, event))
    everywhere, few = seen[0], seen[-1]
    assert len(everywhere) == len(few) == 300 and (everywhere != few).any()
    assert np.corrcoef(rankdata(everywhere), rankdata(few))[0, 1] > 0.999

    sizes = []  # many members need the rows in parts, which changes nothing
    hazard = MasaSurvival._hazard_since
    monkeypatch.setattr(MasaSurvival, "_hazard_since",
                        lambda self, out, *a: sizes.append(len(out)) or hazard(self, out, *a))
    monkeypatch.setattr(survival_module, "_VALUES_AT_ONCE", 70 * 2 * 50)
    model.fit(X, (time, event))
    assert sizes == [70, 70, 70, 70, 20]
    np.testing.assert_array_equal(seen[-1], few)
