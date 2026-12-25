"""Right-censored survival times: the curves of the training rows, and the metrics.

A target is an ``(n, 2)`` array: the time, and 1 if the event happened then or 0 if the row
was only observed until then (censored). At a common time events come before censoring, so a
row censored at the time of an event was still at risk of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from masamlp.core.metrics import BaseMetric, UndefinedMetricError
from masamlp.core.objectives import _MAX_LOG

_TINY = float(np.finfo(np.float32).tiny)

#: A curve that jumps at some times and is constant in between: ``(times, values from there)``.
Steps = tuple[np.ndarray, np.ndarray]


def read_steps(curve: Steps, at: np.ndarray, start: float, before: bool = False) -> np.ndarray:
    """The curve at the times ``at``, or just ``before`` them; ``start`` before its first."""
    times, values = curve
    side = "left" if before else "right"
    return np.r_[start, values][np.searchsorted(times, at, side=side)]


def _counts(
    time: np.ndarray, event: np.ndarray, weight: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The distinct times, and the weight of the events, of the censored rows and of all
    later rows at each."""
    weight = np.ones(len(time)) if weight is None else np.asarray(weight, dtype=np.float64)
    times, place = np.unique(time, return_inverse=True)
    events = np.bincount(place, weight * (event > 0), len(times))
    censored = np.bincount(place, weight * (event <= 0), len(times))
    later = np.r_[np.cumsum((events + censored)[:0:-1])[::-1], 0.0]
    return times, events, censored, later


def censoring_curve(
    time: np.ndarray, event: np.ndarray, weight: np.ndarray | None = None
) -> Steps:
    """Kaplan-Meier curve of the censoring: the probability to be observed beyond a time."""
    times, _, censored, later = _counts(time, event, weight)
    at = censored > 0
    return times[at], np.cumprod(later[at] / (later[at] + censored[at]))


@dataclass(frozen=True)
class PopulationCurve:
    """The Kaplan-Meier curve of all training rows together, as a cumulative hazard H0: it
    steps up to ``total`` at ``times``, the times of their events. ``ends`` are the places
    among these of the last step of each time interval."""

    times: np.ndarray
    total: np.ndarray
    ends: np.ndarray

    @classmethod
    def fit(
        cls, time: np.ndarray, event: np.ndarray, weight: np.ndarray | None, n_intervals: int
    ) -> PopulationCurve:
        """Every interval gets the same share of the events, as far as equal times allow,
        because an interval says as much about the hazard as it has events."""
        times, events, censored, later = _counts(time, event, weight)
        at = events > 0
        times, events, outlived = times[at], events[at], (censored + later)[at]
        if outlived[-1] == 0:  # the curve would end at 0 and H0 at infinity
            outlived[-1] = 0.5 if weight is None else 0.5 * np.mean(weight, dtype=np.float64)
        share = np.cumsum(events)
        wanted = share[-1] * np.arange(1, n_intervals) / n_intervals
        ends = np.searchsorted(share, wanted * (1.0 - 1e-12))  # rounding must not skip a step
        ends = np.unique(np.r_[ends, len(times) - 1])
        return cls(times, np.cumsum(np.log1p(events / outlived)), ends)

    @property
    def cuts(self) -> np.ndarray:
        """The times at which the intervals end."""
        return self.times[self.ends]

    @property
    def hazard(self) -> np.ndarray:
        """The increase of H0 in each interval."""
        return np.diff(self.total[self.ends], prepend=0.0)

    def within(self, total: np.ndarray) -> np.ndarray:
        """The parts of the values ``total`` of H0 that it gained in each interval, which
        become a new last axis."""
        start = np.r_[0.0, self.total[self.ends[:-1]]]
        return np.clip(total[..., None] - start, 0.0, self.hazard)

    def observe(self, time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each row and interval, the size of the steps that the row outlived, and of the
        step at which it had its event. An event between two steps counts at the later one:
        the curve cannot tell when in between it was. After the last step nothing is known,
        and a row that goes on counts as censored there."""
        step = np.searchsorted(self.times, time)
        died = (event > 0) & (step < len(self.times))
        outlived = np.where(died, step, np.searchsorted(self.times, time, side="right"))
        exposure = self.within(np.r_[0.0, self.total][outlived])
        size = np.zeros_like(exposure)
        rows = np.flatnonzero(died)
        step = step[rows]
        size[rows, np.searchsorted(self.ends, step)] = np.diff(self.total, prepend=0.0)[step]
        return exposure, size


def hazard_from_probabilities(probability: np.ndarray) -> np.ndarray:
    """The cumulative hazard at the end of each interval, from the probability of the event
    in each and, in the last column, after them all. Sums of positive numbers only, so small
    hazards keep their digits. The hazard ends at 87, where a float32 probability does."""
    probability = probability.astype(np.float64)
    survival = np.cumsum(probability[:, :0:-1], axis=1)[:, ::-1]
    return np.cumsum(np.log1p(probability[:, :-1] / np.maximum(survival, _TINY)), axis=1)


def _log_at_risk(time: np.ndarray, score: np.ndarray, weight: np.ndarray | None) -> np.ndarray:
    """For each row, the log of the summed ``weight * exp(score)`` of the rows at risk at
    its time."""
    order = np.argsort(-time, kind="stable")
    terms = score[order].astype(np.float64)
    if weight is not None:
        terms += np.log(weight[order].astype(np.float64))
    total = np.logaddexp.accumulate(terms)
    return total[np.searchsorted(-time[order], -time, side="right") - 1]


def _over_probability(x: np.ndarray) -> np.ndarray:
    """``x / (1 - exp(-x))`` for ``x >= 0``."""
    small = x < 1e-5
    return np.where(small, 1.0 + x / 2, x / -np.expm1(-np.where(small, 1.0, x)))


def cox_baseline(
    time: np.ndarray,
    event: np.ndarray,
    score: np.ndarray,
    weight: np.ndarray | None,
    cuts: np.ndarray,
) -> np.ndarray:
    """The baseline for the log hazard ratios ``score``: the log of its cumulative hazard at
    ``cuts``. ``weight`` must be positive.

    It rises at each event time by the ``h`` that makes the rows most likely (Kalbfleisch and
    Prentice), the solution of ``sum of w * f / (1 - exp(-h * f)) = sum of w * f``, on the
    left over the events at that time, on the right over the rows at risk, with
    ``f = exp(score)``. Breslow's ``h`` is the first step of Newton's method below. It is too
    small where many of the rows at risk have their event at once. For equal scores the
    result is the :class:`PopulationCurve`."""
    weight = np.ones(len(time)) if weight is None else weight.astype(np.float64)
    rows = np.flatnonzero(event > 0)
    steps, first, place = np.unique(time[rows], return_index=True, return_inverse=True)
    log_risk = _log_at_risk(time, score, weight)[rows[first]]
    if steps[-1] == time.max():  # half a row outlives it, as in PopulationCurve
        log_risk[-1] += np.log1p(0.5 * weight.mean() / weight[time == steps[-1]].sum())
    part = np.exp(score[rows].astype(np.float64) - log_risk[place])
    weight = weight[rows]
    size = np.bincount(place, weight)  # h times the sum at risk
    for _ in range(100):  # from the left on a falling convex function: never too far
        x = part * size[place]
        ratio = _over_probability(x)
        excess = np.bincount(place, weight * ratio) / size - 1.0
        slope = np.bincount(place, weight * ratio**2 * np.exp(-x)) / size**2
        change = np.where(excess > 1e-14, excess / np.maximum(slope, _TINY), 0.0)
        size += change
        if (change <= 1e-12 * size).all():
            break
    interval = np.searchsorted(cuts, steps)
    inside = interval < len(cuts)
    increase = np.full(len(cuts), -np.inf)
    np.logaddexp.at(increase, interval[inside], (np.log(size) - log_risk)[inside])
    return np.logaddexp.accumulate(increase)


def cox_hazard(score: np.ndarray, log_base: np.ndarray) -> np.ndarray:
    """The cumulative hazard, from log hazard ratios and :func:`cox_baseline`."""
    return np.exp(np.minimum(score + log_base, _MAX_LOG))


def _lower_after(rank: np.ndarray) -> np.ndarray:
    """For each number, how many of the later ones are lower. Two numbers compare as the
    highest bit in which they differ, so each pass looks at one bit, among the numbers that
    share all higher ones."""
    count = np.zeros(len(rank), dtype=np.int64)
    order = np.arange(len(rank))  # by the bits above, then by position
    for bit in reversed(range(int(rank.max()).bit_length())):
        group, own = rank[order] >> (bit + 1), (rank[order] >> bit) & 1
        zeros = np.r_[0, np.cumsum(own == 0)]
        end = np.searchsorted(group, group, side="right")
        count[order] += np.where(own == 1, zeros[end] - zeros[1:], 0)
        order = order[np.argsort(rank[order] >> bit, kind="stable")]
    return count


def concordance_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C: among the pairs of which it is known who had the event first, the share
    in which that row has the higher risk. Equal risks count one half; two events at the same
    time are no pair."""
    rank = np.unique(risk, return_inverse=True)[1]
    # Events before the rows censored at their time. Events at one time by rising risk, so
    # that no later one of them is lower.
    order = np.lexsort((rank, event <= 0, time))
    time, event, rank = time[order], event[order] > 0, rank[order]
    died, events = np.unique(time[event], return_counts=True)
    pairs = np.sum(events * (len(time) - np.searchsorted(time, died) - events))
    if pairs == 0:
        raise UndefinedMetricError("the concordance index is undefined: no event has a later row")
    lower = _lower_after(rank)[event].sum()
    by_rank = np.argsort(rank, kind="stable")
    equal = np.empty(len(rank), dtype=np.int64)  # later rows of the same risk
    equal[by_rank] = np.searchsorted(rank[by_rank], rank[by_rank], "right") - np.arange(len(rank))
    same = np.unique(np.stack([time[event], rank[event]]), axis=1, return_counts=True)[1]
    tied = (equal[event] - 1).sum() - (same * (same - 1) // 2).sum()
    return float((lower + 0.5 * tied) / pairs)


class SurvivalNLL(BaseMetric):
    """Mean negative log-likelihood, the loss of ``"hazard"``.

    With ``objective="cox"`` it is the Cox partial likelihood of the scored rows. Unless
    many events share a time, that is their full likelihood, up to a constant, with the
    baseline that suits them best. So it needs no baseline before the training has ended, and
    it is a proper loss where the concordance index only sees the order of the rows."""

    name = "survival_nll"

    def __init__(self, curve: PopulationCurve) -> None:
        self.curve = curve

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        time, event = y_true.T
        if y_pred.ndim == 1:
            if not event.any():
                raise UndefinedMetricError("the partial likelihood needs an event")
            return float(np.mean(event * (_log_at_risk(time, y_pred, None) - y_pred)))
        exposure, step = self.curve.observe(time, event)
        factor = np.diff(y_pred, axis=1, prepend=0.0) / self.curve.hazard
        died = step > 0
        share = -np.expm1(-step * factor) / np.where(died, step, 1.0)
        loss = exposure * factor - died * np.log(np.maximum(share, _TINY))
        return float(loss.sum(axis=1).mean())


class ConcordanceIndex(BaseMetric):
    """Harrell's C of the risk that ``MasaSurvival.predict`` returns. With ``"cox"`` and
    members that share an epoch, it is that of their mean score."""

    name = "c_index"
    minimize = False

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        risk = y_pred if y_pred.ndim == 1 else -np.expm1(-y_pred).mean(axis=1)
        return concordance_index(y_true[:, 0], y_true[:, 1], risk)


class IntegratedBrier(BaseMetric):
    """Integrated Brier score: the squared error of the survival curve against 1 (still
    without the event) or 0, averaged over the time from 0 to the last cut by the trapezoidal
    rule on the cuts. A row censored before a time does not count there; the censoring curve
    of the scored rows gives its weight to the others (Graf et al. 1999). Only cuts at which a
    scored row is known to be alive count: no other could show that a curve fell too low.

    With ``objective="cox"``, the baseline is that of the scored rows."""

    name = "ibs"

    def __init__(self, times: np.ndarray) -> None:
        self.times = times

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        time, event = y_true.T
        # At a common time events come first: a row censored there has lived until then.
        alive = np.where(event > 0, time, np.nextafter(time, np.inf))[:, None] > self.times
        kept = alive.any(axis=0)
        if not kept.any():
            raise UndefinedMetricError("no scored row outlives the first interval")
        if y_pred.ndim == 1:
            if not (event * (time <= self.times[kept][-1])).any():
                raise UndefinedMetricError(
                    "the baseline of the scored rows needs an event before the last of times_ "
                    "that one of them outlives"
                )
            base = cox_baseline(time, event, y_pred, None, self.times)
            y_pred = cox_hazard(y_pred[:, None], base)
        times = self.times[kept]
        survival = np.exp(-y_pred[:, kept])
        censoring = censoring_curve(time, event)
        own = np.maximum(read_steps(censoring, time, 1.0, before=True), _TINY)
        observed = read_steps(censoring, times, 1.0, before=True)
        gone = (time[:, None] <= times) & (event[:, None] > 0)
        error = gone * survival**2 / own[:, None]
        error += alive[:, kept] * (1.0 - survival) ** 2 / observed
        brier = np.r_[0.0, error.mean(axis=0)]
        width = np.diff(times, prepend=0.0)
        return float(np.sum(width * (brier[1:] + brier[:-1]) / 2) / times[-1])
