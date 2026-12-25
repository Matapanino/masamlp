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
    """The cumulative hazard H0 of all training rows together (Nelson-Aalen), and the cuts
    of the time axis into the intervals ``(times[k-1], times[k]]``, the first one from 0."""

    times: np.ndarray
    steps: Steps

    @classmethod
    def fit(
        cls, time: np.ndarray, event: np.ndarray, weight: np.ndarray | None, n_intervals: int
    ) -> PopulationCurve:
        """Cuts at equal steps of the Kaplan-Meier curve. Each is the time of an event, so
        every interval has one; cuts that fall on the same time are one cut."""
        times, events, censored, later = _counts(time, event, weight)
        at = events > 0
        times, events = times[at], events[at]
        at_risk = events + (censored + later)[at]
        died = 1.0 - np.cumprod(1.0 - events / at_risk)
        shares = died[-1] * np.arange(1, n_intervals) / n_intervals
        cuts = np.searchsorted(died, shares * (1.0 - 1e-12))  # rounding must not skip a time
        cuts = np.unique(np.r_[cuts, len(times) - 1])
        return cls(times[cuts], (times, np.cumsum(events / at_risk)))

    @property
    def hazard(self) -> np.ndarray:
        """The increase of H0 in each interval."""
        return np.diff(read_steps(self.steps, self.times, 0.0), prepend=0.0)

    def expected(self, time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each row and interval, the events that H0 expects while the row was observed,
        and those that happened (0 or 1). After the last cut the training rows know no event:
        a row that goes on counts as censored there."""
        ends = np.r_[0.0, read_steps(self.steps, self.times, 0.0)]
        lived = np.minimum(read_steps(self.steps, time, 0.0)[:, None], ends)
        observed = np.zeros((len(time), len(self.times)))
        interval = np.searchsorted(self.times, time)
        rows = np.flatnonzero((event > 0) & (interval < len(self.times)))
        observed[rows, interval[rows]] = 1.0
        return np.diff(lived, axis=1), observed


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


def breslow(
    time: np.ndarray,
    event: np.ndarray,
    score: np.ndarray,
    weight: np.ndarray | None,
    cuts: np.ndarray,
) -> np.ndarray:
    """Breslow's baseline for the log hazard ratios ``score``: the log of its increase in
    each interval. ``weight`` must be positive."""
    log_jump = -_log_at_risk(time, score, weight)
    if weight is not None:
        log_jump += np.log(weight.astype(np.float64))
    interval = np.searchsorted(cuts, time)
    rows = np.flatnonzero((event > 0) & (interval < len(cuts)))
    increase = np.full(len(cuts), -np.inf)
    np.logaddexp.at(increase, interval[rows], log_jump[rows])
    return increase


def cox_hazard(score: np.ndarray, log_base: np.ndarray) -> np.ndarray:
    """The cumulative hazard at the end of each interval (last axis), from log hazard ratios
    and the output of :func:`breslow`."""
    return np.cumsum(np.exp(np.minimum(score + log_base, _MAX_LOG)), axis=-1)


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
    """Mean negative log-likelihood, the loss of ``"hazard"`` and ``"proportional_hazards"``.

    With ``objective="cox"`` it is the Cox partial likelihood of the scored rows. That is
    their full likelihood, up to a constant, with the baseline that suits them best, so it
    needs no baseline before the training has ended, and it is a proper loss where the
    concordance index only sees the order of the rows."""

    name = "survival_nll"

    def __init__(self, curve: PopulationCurve) -> None:
        self.curve = curve

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        time, event = y_true.T
        if y_pred.ndim == 1:
            if not event.any():
                raise UndefinedMetricError("the partial likelihood needs an event")
            return float(np.mean(event * (_log_at_risk(time, y_pred, None) - y_pred)))
        expected, observed = self.curve.expected(time, event)
        factor = np.diff(y_pred, axis=1, prepend=0.0) / self.curve.hazard
        loss = expected * factor - observed * np.log(np.maximum(factor, _TINY))
        return float(loss.sum(axis=1).mean())


class ConcordanceIndex(BaseMetric):
    """Harrell's C of the risk that ``MasaSurvival.predict`` returns."""

    name = "c_index"
    minimize = False

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        risk = y_pred if y_pred.ndim == 1 else y_pred.mean(axis=1)
        return concordance_index(y_true[:, 0], y_true[:, 1], risk)


class IntegratedBrier(BaseMetric):
    """Integrated Brier score: the squared error of the survival curve against 1 (still
    without the event) or 0, averaged over the time from 0 to the last cut by the trapezoidal
    rule on the cuts. A row censored before a time does not count there; ``censoring``, the
    curve of the training rows, gives its weight to the others (Graf et al. 1999). Cuts that
    no training row was observed beyond are left out.

    With ``objective="cox"``, the baseline is that of the scored rows."""

    name = "ibs"

    def __init__(self, times: np.ndarray, censoring: Steps) -> None:
        self.times = times
        self.censoring = censoring

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        time, event = y_true.T
        if y_pred.ndim == 1:
            base = breslow(time, event, y_pred, None, self.times)
            y_pred = cox_hazard(y_pred[:, None], base)
        observed = read_steps(self.censoring, self.times, 1.0)
        kept = observed > 0
        if not kept.any():
            raise UndefinedMetricError("no training row was observed beyond the first event")
        times = self.times[kept]
        survival = np.exp(-y_pred[:, kept])
        own = np.maximum(read_steps(self.censoring, time, 1.0, before=True), _TINY)
        gone = (time[:, None] <= times) & (event[:, None] > 0)
        alive = time[:, None] > times
        error = gone * survival**2 / own[:, None] + alive * (1.0 - survival) ** 2 / observed[kept]
        brier = np.r_[0.0, error.mean(axis=0)]
        width = np.diff(times, prepend=0.0)
        return float(np.sum(width * (brier[1:] + brier[:-1]) / 2) / times[-1])
