"""Censored survival times: the curves of the training rows, and the metrics.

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
_MOST_OUTLIVED = 3.0  # as a cumulative hazard: 5% of the rows do

#: A curve that jumps at some times and is constant in between: ``(times, values from there)``.
Steps = tuple[np.ndarray, np.ndarray]


def read_steps(curve: Steps, at: np.ndarray, start: float, before: bool = False) -> np.ndarray:
    """The curve at the times ``at``, or just ``before`` them; ``start`` before its first."""
    times, values = curve
    side = "left" if before else "right"
    return np.r_[start, values][np.searchsorted(times, at, side=side)]


def entries(y: np.ndarray) -> np.ndarray | None:
    """When each row of ``y`` came under observation, if any did after the start. A row that
    was there from the start, at 0, is at risk at an event at time 0 too."""
    return np.where(y[:, 2] > 0, y[:, 2], -np.inf) if y.shape[1] == 3 else None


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


def _put_together(
    sizes: np.ndarray, events: np.ndarray, at_risk: np.ndarray, ten: float
) -> None:
    """Give one size to the steps with too few rows ``at_risk``, although a later one has
    enough, and to their neighbors: that of the sums over them. Enough is the weight of ``ten``
    rows, or half of the most that there are at a later step. If the sums do not come to enough,
    the next step lends the part of its events and rows that is missing. It keeps its own size,
    and so do the last steps, where few rows are left because the others are gone. Nothing
    changes where the sizes would come to more than before: then most rows had
    their event at the next step, which says nothing about the time before it."""
    most, stop = np.maximum.accumulate(at_risk[::-1])[::-1], 0
    few = at_risk < np.minimum(ten, 0.5 * most)
    for start in np.flatnonzero(few):
        if start < stop:
            continue
        stop, d, n, enough = start, 0.0, 0.0, min(ten, 0.5 * most[start])
        while n < enough and few[stop]:
            d, n, stop = d + events[stop], n + at_risk[stop], stop + 1
        if n < enough:
            d, n = d + events[stop] * (enough - n) / at_risk[stop], enough
        size = -np.log1p(-d / n) if d < n * (1.0 - 1e-9) else np.inf
        if (stop - start) * size < sizes[start:stop].sum():
            sizes[start:stop] = size


def censoring_curve(
    time: np.ndarray, event: np.ndarray, *, weight: np.ndarray | None = None
) -> Steps:
    """Kaplan-Meier curve of the censoring: the probability to be observed beyond a time."""
    times, _, censored, later = _counts(time, event, weight)
    at = censored > 0
    return times[at], np.cumprod(later[at] / (later[at] + censored[at]))


def interval_bounds(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Open left ends, including for an exact event at zero."""
    lower, upper = y[:, 2:].T
    return np.where(lower == upper, np.nextafter(lower, -np.inf), lower), upper


def _when(
    lower: np.ndarray, upper: np.ndarray, weight: np.ndarray, marks: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Times, and how much weight of the events that are known only to lie between two times
    fell at each. ``upper`` is infinite for a row without event.

    Turnbull's curve has the largest likelihood, but between visits the likelihood hardly tells
    one curve from another, and that one puts the events of a year on the few days on which visits
    of some rows happen to overlap. So here the chance of an event is the same all over at first,
    and even within each bin. These are 1/1000 of the last time wide, or 1/100 of the time that
    they stand for if that is less, and end at each of the ``marks`` as well. Each round of the
    EM algorithm shares a row out over the bins in its interval by their chances. An event at 0,
    such as at a first visit on that day, is in no interval, and says nothing of the later ones.
    The rounds end when one adds less than 0.3 to the log likelihood of all rows, as what
    is left would say little about when the events were."""
    seen = np.isfinite(upper)
    last = marks[-1]
    start = max(marks[marks > 0.0][0], 1e-12 * last)
    fine = np.geomspace(start, last, int(100.0 * np.log(last / start)) + 2)
    grid = np.r_[np.linspace(0.0, start, 101), np.linspace(0.0, last, 1001), fine]
    edges = np.union1d(grid[grid < last], marks)
    near = np.r_[False, np.diff(edges) <= 1e-9 * edges[1:], False]
    edges = edges[np.isin(edges, marks) | ~(near[1:] | near[:-1])]  # a mark keeps its place
    width = np.diff(edges)
    m = len(width)
    exact = seen & (lower >= (1.0 - 1e-9) * np.where(seen, upper, 0.0))

    def place(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = np.clip(edges.searchsorted(x, "right") - 1, 0, m - 1)
        return at, np.clip((x - edges[at]) / width[at], 0.0, 1.0)

    (first, skipped), (end, part) = place(lower), place(np.where(seen, upper, last))
    # An exact time says as much as its whole bin.
    first[exact] = end[exact] = np.maximum(edges.searchsorted(upper[exact]) - 1, 0)
    skipped[exact], part[exact] = 0.0, 1.0

    def share(p: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What each bin and the time after them get for a chance of 1, and that of the rows."""
        until = np.r_[0.0, np.cumsum(p)]
        chance = until[end] + part * p[end] - until[first] - skipped * p[first]
        chance = np.maximum(np.where(seen, chance, chance + p[-1]), 1e-300)
        ratio = size / chance
        whole = np.bincount(end, ratio, m) - np.bincount(first, ratio, m)
        parts = np.bincount(end, ratio * part, m) - np.bincount(first, ratio * skipped, m)
        bins = whole[::-1].cumsum()[::-1] - whole + parts
        return np.r_[np.maximum(bins, 0.0), ratio[~seen].sum()], chance

    later = np.where(upper > 0.0, weight, 0.0)
    shares, rows = later / later.sum(), later.sum() ** 2 / (later**2).sum()
    p = np.r_[width / last, 1.0] / 2.0
    before = -np.inf
    for _ in range(1000):
        ratio, chance = share(p, shares)
        fit = rows * (shares @ np.log(chance))
        if fit - before < 0.3:
            break
        before, p = fit, p * ratio
    size = (p * share(p, weight * (seen & ~exact))[0])[:-1]
    some = size > 1e-9 * size.sum() / m
    return np.r_[edges[1:][some], upper[exact]], np.r_[size[some], weight[exact]]


@dataclass(frozen=True)
class PopulationCurve:
    """The Kaplan-Meier curve of all training rows together, as a cumulative hazard H0: it
    steps up to ``total`` at ``times``, the times of their events. ``cuts`` are the ends of the
    time intervals, and ``ends`` the numbers of steps up to these. ``watched`` are the times at
    which rows came under observation or left it, first of all ``-inf``, and how many there were
    after each. What less than ``few`` rows say is little."""

    times: np.ndarray
    total: np.ndarray
    cuts: np.ndarray
    ends: np.ndarray
    watched: Steps
    few: int

    @classmethod
    def fit(
        cls,
        time: np.ndarray,
        event: np.ndarray,
        weight: np.ndarray | None,
        n_intervals: int,
        cuts: np.ndarray | None = None,
        entry: np.ndarray | None = None,
        *,
        observed: tuple[np.ndarray, float] | None = None,
    ) -> PopulationCurve:
        """Every interval gets the same share of the events, as far as equal times allow,
        because an interval says as much about the hazard as it has events. Or the intervals
        end at ``cuts``; some may have no step, and the last one gets all later steps.

        A row counts at the events after its ``entry``. Before most rows have entered, few may
        be at risk, and one step there could take most of the curve away for all later times.
        So such steps share one size, see :func:`_put_together`."""
        times, events, censored, later = _counts(time, event, weight)
        at = events > 0
        times, events, outlived = times[at], events[at], (censored + later)[at]
        one = 1.0 if weight is None else float(np.mean(weight, dtype=np.float64))  # row
        if observed is not None:  # of the rows themselves, where an event is shared out
            time, one = observed
        if entry is not None:
            order = np.argsort(entry)
            size = np.ones(len(entry)) if weight is None else weight[order].astype(np.float64)
            entered = np.r_[0.0, np.cumsum(size)]
            first = np.searchsorted(entry[order], times)  # of the rows that enter then or later
            outlived = outlived - (entered[-1] - entered[first])
        # Else the curve would end at 0 and H0 at infinity.
        sizes = np.log1p(events / np.where(outlived < 1e-9 * one, 0.5 * one, outlived))
        if entry is None:
            entry = np.full(len(time), -np.inf)
        else:
            _put_together(sizes, events, events + outlived, 10.0 * one)
        changes = np.unique(np.r_[-np.inf, entry, time])
        come, gone = (np.bincount(np.searchsorted(changes, x), minlength=len(changes))
                      for x in (entry, time))
        watched = changes, np.cumsum(come - gone)
        if cuts is None:
            share = np.cumsum(events)
            wanted = share[-1] * np.arange(1, n_intervals) / n_intervals
            last = np.searchsorted(share, wanted * (1.0 - 1e-12))  # rounding must not skip a step
            cuts = times[np.unique(np.r_[last, len(times) - 1])]
        else:
            last = max(times[-1], min(cuts[-1], changes[-1]))
            if last > np.r_[-np.inf, cuts][-2]:  # else no row reaches the last interval
                cuts = np.r_[cuts[:-1], last]
        ends = np.searchsorted(times, cuts, side="right")
        few = min(10, -(-len(time) // 2))
        return cls(times, np.cumsum(sizes), cuts, ends, watched, few)

    @classmethod
    def from_intervals(
        cls, y: np.ndarray, weight: np.ndarray | None, n_intervals: int
    ) -> PopulationCurve:
        """The curve of Kaplan and Meier for :func:`interval_times`, with the weight of an event
        shared out over the time within its interval, see :func:`_when`. A row was under
        observation until the visit that found its event.

        The time intervals end at visits or exact times, where the data say most of the curve."""
        lower, upper = y[:, 2:].T
        w = np.ones(len(y)) if weight is None else weight.astype(np.float64)
        cens = ~np.isfinite(upper)
        t, counts, marks = upper[~cens], w[~cens], None
        if (lower < upper)[~cens].any():
            ends = np.sort(np.r_[lower[~cens], t])
            marks = np.unique(ends)
            if len(marks) > 501:
                marks = np.unique(ends[np.linspace(0, len(ends) - 1, 501).astype(int)])
            marks = marks[np.r_[np.diff(marks) > 1e-9 * marks[1:], True]]
            t, counts = _when(lower, upper, w, marks)
        # If no row outlives the last event, half a row does, as in ``fit``. There it only meets the
        # last step, which is small here.
        half = 0.0 if marks is None or (lower[cens] >= t.max()).any() else 0.5 * w.mean()
        rows = (
            np.r_[t, lower[cens], t.max()],
            np.r_[np.ones(len(t)), np.zeros(cens.sum() + 1)],
            np.r_[counts, w[cens], half],
            n_intervals,
        )
        observed = np.where(cens, lower, upper), float(w.mean())
        curve = cls.fit(*rows, observed=observed)
        if marks is None:
            return curve
        marks = np.union1d(marks[np.isin(marks, curve.times)], curve.cuts[-1])
        cuts = np.unique(marks[np.abs(marks - curve.cuts[:, None]).argmin(axis=1)])
        return cls.fit(*rows, cuts, observed=observed)

    def bounds(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Steps outlived and reached. As for exact events, use the next step if
        the validation interval falls entirely between steps."""
        lower, upper = interval_bounds(y)
        left = self.times.searchsorted(lower, "right")
        right = self.times.searchsorted(upper, "right")
        # A row without follow-up contributes nothing even with events at zero.
        left = np.where((lower == 0) & np.isinf(upper), 0, left)
        right = np.minimum(len(self.times), np.maximum(left + 1, right))
        return left, np.where(np.isfinite(upper), right, left)

    def interval_log_likelihood(self, y: np.ndarray, factors: np.ndarray) -> np.ndarray:
        """Per member, keeping the interval increment separate from earlier exposure."""
        left, right = self.bounds(y)
        total = np.r_[0., self.total]
        before = self.within(total[left])
        inside = self.within(total[right]) - before
        size = total[right] - total[left]
        jump = (factors @ inside[:, :, None])[:, :, 0]
        share = -np.expm1(-jump) / np.where(size > 0, size, 1.)[:, None]
        log = np.log(np.maximum(share, _TINY))
        lived = (factors @ before[:, :, None])[:, :, 0]
        return np.where(size[:, None] > 0, log, 0.) - lived

    def pack(self, y: np.ndarray) -> np.ndarray:
        """Only the first and last intervals may be covered in part."""
        left, right = self.bounds(y)
        first = np.minimum(self.ends.searchsorted(left, "right"), len(self.ends) - 1)
        last = np.maximum(first, self.ends.searchsorted(right))
        total, starts = np.r_[0., self.total], self._starts
        lived = total[left] - starts[first]
        head = total[np.minimum(right, self.ends[first])] - total[left]
        tail = total[right] - starts[last]
        return np.column_stack([first, lived, head, last, tail])

    @property
    def seen(self) -> float:
        """The longest time of all rows."""
        return float(self.watched[0][-1])

    def n_at_risk(self, times: np.ndarray) -> np.ndarray:
        """How many rows were under observation just before each time, or at time 0."""
        return read_steps(self.watched, times, 0.0, before=True).astype(np.int64)

    @property
    def enough_until(self) -> float:
        """The last time that ``few`` rows reached, or 0."""
        at, n_rows = self.watched
        return float(np.max(at[1:][n_rows[:-1] >= self.few], initial=0.0))

    @property
    def gaps(self) -> np.ndarray:
        """From when to when, before ``enough_until``, less than ``few`` rows were under
        observation, ``(k, 2)``, if one of them had its event then, if ``H0`` rises by 0.05 or
        more in as long a time right after it, less one standard error, which so few rows could
        have failed to show, or in as long a time as nobody at all was there, or if it was five
        times as long as it then took until twice as many were there, but not a moment only. A
        large table whose rows come at random seldom has such a gap. All that is said of later
        times rests on these."""
        at, n_rows = np.maximum(self.watched[0], 0.0), self.watched[1]
        # Where less than few begin, and where they end. The last ones are the end of the curve.
        turns = np.flatnonzero(np.diff(n_rows < self.few, prepend=False))
        counts = np.zeros(len(at), dtype=bool)
        # n_rows were at risk at this event.
        counts[np.searchsorted(self.watched[0], self.times) - 1] = True
        found = np.logical_or.reduceat(counts, turns)[:-1:2]
        start, end = at[turns[:-1]].reshape(-1, 2).T
        # If never twice as many, then the most that came.
        most = n_rows == np.maximum.accumulate(n_rows[::-1])[::-1]
        many = np.flatnonzero(most | (n_rows >= 2 * self.few))
        doubled = at[many[np.searchsorted(many, turns[1::2])]]
        found |= end - start > np.maximum(5 * (doubled - end), 0.05 * end)
        alone = np.cumsum(np.r_[0.0, np.diff(at) * (n_rows[:-1] == 0)])[turns[:-1]]
        nobody = np.diff(alone.reshape(-1, 2))[:, 0]
        steps = np.diff(self.total, prepend=0.0)
        sums = np.cumsum([steps, steps / self.n_at_risk(self.times)], axis=1)  # H0, its variance
        until = [end, 2 * end - start, end + nobody]
        after = np.c_[np.zeros(2), sums][:, np.searchsorted(self.times, until, side="right")]
        rise, variance = after[:, 1] - after[:, 0]
        found |= (rise - np.sqrt(variance) >= 0.05) | (after[0, 2] - after[0, 0] >= 0.05)
        return np.stack([start, end], axis=1)[found]

    @property
    def _starts(self) -> np.ndarray:
        """H0 where each interval begins, and at the end of the last one."""
        return np.r_[0.0, self.total][np.r_[0, self.ends]]

    @property
    def hazard(self) -> np.ndarray:
        """The increase of H0 in each interval."""
        return np.diff(self._starts)

    def within(self, total: np.ndarray) -> np.ndarray:
        """The parts of the values ``total`` of H0 that it gained in each interval, which
        become a new last axis."""
        return np.clip(total[..., None] - self._starts[:-1], 0.0, self.hazard)

    def locate(
        self, time: np.ndarray, event: np.ndarray, entry: np.ndarray | None = None
    ) -> np.ndarray:
        """Where each row was last seen, ``(n, 3)``: the interval, the size of the steps in it
        that the row outlived, and of the step at which it had its event, 0 if censored. It
        has outlived all earlier intervals. An event between two steps counts at the later
        one: the curve cannot tell when in between it was. After the last step nothing is
        known, and a row that goes on counts as censored there.

        With ``entry`` two more columns say the same of the time before it: the interval, and
        the size of the steps in it that came before the row did."""
        if entry is not None:
            before = self.locate(entry, np.zeros(len(entry)))[:, :2]
            return np.column_stack([self.locate(time, event), before])
        step = np.searchsorted(self.times, time)
        died = (event > 0) & (step < len(self.times))
        outlived = np.where(died, step, np.searchsorted(self.times, time, side="right"))
        # Of a censored row the interval of the last step that it outlived.
        last = np.maximum(np.where(died, step, outlived - 1), 0)
        interval = np.searchsorted(self.ends, last, side="right")
        total = np.r_[0.0, self.total]
        lived = total[outlived] - self._starts[interval]
        size = np.where(died, np.diff(total, append=0.0)[step], 0.0)
        return np.column_stack([interval, lived, size])

    def at_risk(self, located: np.ndarray) -> np.ndarray:
        """The size of the steps in each interval at which a row was under observation, from
        what :meth:`locate` says of it. ``(n, intervals)``."""
        interval = np.arange(len(self.cuts))

        def until(last: np.ndarray, size: np.ndarray) -> np.ndarray:
            return np.where(interval < last, self.hazard, (interval == last) * size)

        last, lived, size, *before = located.T[:, :, None]
        return until(last, lived + size) - (until(*before) if before else 0.0)


def common_level(
    log_factor: np.ndarray,
    lived: np.ndarray,
    step: np.ndarray,
    weight: np.ndarray | None = None,
) -> np.ndarray:
    """What to subtract from ``log_factor`` ``(n, members, intervals)``: the number per member
    and interval that leaves the smallest training loss, ``(members, intervals)``. Of each row
    and interval ``lived`` ``(n, intervals)`` is the hazard that it outlived there, by the curve
    of all rows, and ``step`` that of the step of its event, or 0.

    Each row counts until its hazard in the interval comes to ``_MOST_OUTLIVED``, as if it was
    censored then. By its own factor a row hardly gets that far. So one without an event and
    with an absurd factor does not make all others immortal."""
    size = 1.0 if weight is None else weight[:, None]

    def slope(factor: np.ndarray) -> np.ndarray:  # of the loss by the log factor
        outlived, own = lived * factor, step * factor
        event = np.where(step > 0, own / np.expm1(np.clip(own, _TINY, 100.0)), 0.0)
        return (size * np.where(outlived < _MOST_OUTLIVED, outlived - event, _MOST_OUTLIVED)).sum(0)

    # The curve suits all rows, so this is 0 for them. For a part of them it is not, by chance,
    # and most of the same chance is in the slopes at the other factors.
    wanted = slope(np.ones(()))
    level = np.empty(log_factor.shape[1:])
    for member, factors in enumerate(np.moveaxis(log_factor, 1, 0)):  # one at a time: they are big
        low, high = factors.min(axis=0), factors.max(axis=0)
        while (high - low).max() > 1e-6:
            middle = (low + high) / 2
            more = slope(np.exp(factors - middle)) > wanted
            low, high = np.where(more, middle, low), np.where(more, high, middle)
        level[member] = (low + high) / 2
    return level


def hazard_from_probabilities(probability: np.ndarray) -> np.ndarray:
    """The cumulative hazard at the end of each interval, from the probability of the event
    in each and, in the last column, after them all. Sums of positive numbers only, so small
    hazards keep their digits. The hazard ends at 708, where a float64 probability does."""
    survival = np.cumsum(probability[:, :0:-1], axis=1)[:, ::-1]
    tiny = np.finfo(np.float64).tiny
    return np.cumsum(np.log1p(probability[:, :-1] / np.maximum(survival, tiny)), axis=1)


def _log_at_risk(time: np.ndarray, score: np.ndarray, weight: np.ndarray | None) -> np.ndarray:
    """For each row, the log of the summed ``weight * exp(score)`` of the rows at risk at
    its time."""
    order = np.argsort(-time, kind="stable")
    terms = score[order].astype(np.float64)
    if weight is not None:
        terms += np.log(weight[order].astype(np.float64))
    total = np.logaddexp.accumulate(terms)
    return total[np.searchsorted(-time[order], -time, side="right") - 1]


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
    Prentice), the solution of ``sum of w * f / (exp(h * f) - 1) = sum of w * f``, on the left
    over the events at that time, on the right over the rows that outlive it, with
    ``f = exp(score)``. For equal scores the result is the :class:`PopulationCurve`."""
    weight = np.ones(len(time)) if weight is None else weight.astype(np.float64)
    # Latest first, and the rows censored at a time before the events there, so that all rows
    # in front of the events of a time outlive it.
    order = np.lexsort((event > 0, -time))
    rows = np.flatnonzero(event[order] > 0)
    time, score, log_weight = time[order], score[order].astype(np.float64), np.log(weight[order])
    first = np.flatnonzero(np.diff(time[rows], prepend=np.inf))
    steps, in_front = time[rows[first]], rows[first]
    log_outlive = np.logaddexp.accumulate(score + log_weight)[in_front - 1]
    score, log_weight = score[rows], log_weight[rows]
    log_events = np.log(np.add.reduceat(np.exp(log_weight), first))
    log_died = np.logaddexp.reduceat(score + log_weight, first)
    if in_front[0] == 0:  # half a row outlives the last event, as in PopulationCurve
        log_outlive[0] = log_died[0] + np.log(0.5 * weight.mean()) - log_events[0]
    # Newton's method for log(h) on the log of the equation. Between Breslow's h and the h
    # for tiny hazard ratios there is one solution; halve this range where Newton is slow.
    low, high = log_events - np.logaddexp(log_outlive, log_died), log_events - log_outlive
    place = np.repeat(np.arange(len(first)), np.diff(first, append=len(rows)))
    log_h, change, done = low, high - low, np.zeros(len(first), dtype=bool)
    for _ in range(200):
        log_x = np.minimum(score + log_h[place], 690.0)
        x = np.exp(np.maximum(log_x, -30.0))
        share = score + log_weight - np.where(log_x < -30.0, log_x, x + np.log(-np.expm1(-x)))
        total = np.logaddexp.reduceat(share, first)
        slope = np.add.reduceat(np.exp(share - total[place]) * x / -np.expm1(-x), first)
        excess = total - log_outlive
        low, high = np.where(excess > 0, log_h, low), np.where(excess > 0, high, log_h)
        better = log_h + excess / slope
        slow = (better < low) | (better > high) | (np.abs(better - log_h) > change / 2)
        better = np.where(done, log_h, np.where(slow, (low + high) / 2, better))
        change = np.abs(better - log_h)
        log_h = better
        done |= change <= 1e-12 * np.maximum(1.0, np.abs(log_h))
        if done.all():
            break
    interval = np.searchsorted(cuts, steps)
    inside = interval < len(cuts)
    increase = np.full(len(cuts), -np.inf)
    np.logaddexp.at(increase, interval[inside], log_h[inside])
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


def concordance_index(
    time: np.ndarray, event: np.ndarray, risk: np.ndarray, entry: np.ndarray | None = None
) -> float:
    """Harrell's C: among the pairs of which it is known who had the event first, the share
    in which that row has the higher risk. Equal risks count one half; two events at the same
    time are no pair, nor is an event with a row that enters then or later."""
    pairs, right = _ordered_pairs(time, event, risk)
    if pairs and entry is not None:
        died = event > 0
        some, ones = (time[died], risk[died]), np.ones(died.sum())
        both = np.r_[some[0], entry], np.r_[ones, np.zeros(len(entry))], np.r_[some[1], risk]
        for sign, rows in ((-1, both), (1, (some[0], ones, some[1]))):
            change = _ordered_pairs(*rows)
            pairs, right = pairs + sign * change[0], right + sign * change[1]
    if pairs == 0:
        raise UndefinedMetricError("the concordance index is undefined: no event has a later row")
    return float(right / pairs)


def _ordered_pairs(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> tuple[int, float]:
    """The number of pairs of an event and a row that goes on for longer, and of those in
    which the event has the higher risk."""
    rank = np.unique(risk, return_inverse=True)[1]
    # Events before the rows censored at their time. Events at one time by rising risk, so
    # that no later one of them is lower.
    order = np.lexsort((rank, event <= 0, time))
    time, event, rank = time[order], event[order] > 0, rank[order]
    died, events = np.unique(time[event], return_counts=True)
    pairs = np.sum(events * (len(time) - np.searchsorted(time, died) - events))
    lower = _lower_after(rank)[event].sum()
    by_rank = np.argsort(rank, kind="stable")
    equal = np.empty(len(rank), dtype=np.int64)  # later rows of the same risk
    equal[by_rank] = np.searchsorted(rank[by_rank], rank[by_rank], "right") - np.arange(len(rank))
    same = np.unique(np.stack([time[event], rank[event]]), axis=1, return_counts=True)[1]
    tied = (equal[event] - 1).sum() - (same * (same - 1) // 2).sum()
    return int(pairs), lower + 0.5 * tied


class SurvivalNLL(BaseMetric):
    """Mean negative log-likelihood, the loss of ``"hazard"``.

    With ``objective="cox"`` it is the Cox partial likelihood of the scored rows. Unless
    many events share a time, that is their full likelihood, up to a constant, with the
    baseline that suits them best. So it needs no baseline before the training has ended, and
    it is a proper loss where the concordance index only sees the order of the rows.

    Of a mean of several curves only the values at the cuts are known. In between it is taken
    to rise like the curve of all training rows. During a fit no cumulative hazard is above
    708. A row that entered when it should be higher counts as if watched from the start: the
    curve said that nobody lives until then. The values at the cuts also lose a small hazard
    that follows a very large one, which ``MasaSurvival.evaluate`` keeps."""

    name = "survival_nll"

    def __init__(self, curve: PopulationCurve) -> None:
        self.curve = curve

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        time, event = y_true.T[:2]
        if y_pred.ndim == 1:
            if entries(y_true) is not None:
                raise UndefinedMetricError(
                    "the partial likelihood here needs rows that were observed from time 0"
                )
            if not event.any():
                raise UndefinedMetricError("the partial likelihood needs an event")
            return float(np.mean(event * (_log_at_risk(time, y_pred, None) - y_pred)))
        if y_true.shape[1] == 4:
            increments = np.diff(y_pred, axis=1, prepend=0.)
            base = self.curve.hazard
            factor = np.divide(increments, base, out=np.zeros_like(increments), where=base > 0)
            return -float(self.curve.interval_log_likelihood(y_true, factor[:, None]).mean())
        interval, lived, step = self.curve.locate(time, event).T
        lived, factor = self._lived(y_pred, interval, lived)
        died = step > 0
        share = -np.expm1(-step * factor) / np.where(died, step, 1.0)
        loss = lived - died * np.log(np.maximum(share, _TINY))
        if (entry := entries(y_true)) is not None:
            before = self._lived(y_pred, *self.curve.locate(entry, np.zeros(len(entry))).T[:2])[0]
            loss = loss - np.where(before < 700.0, before, 0.0)
        return float(np.mean(loss))

    def _lived(
        self, hazard: np.ndarray, interval: np.ndarray, lived: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The cumulative hazard of each row up to its place in the curve, and its factor
        there, from its ``hazard`` at the cuts."""
        rows, interval = np.arange(len(hazard)), interval.astype(np.int64)
        before = np.where(interval > 0, hazard[rows, interval - 1], 0.0)
        factor = (hazard[rows, interval] - before) / self.curve.hazard[interval]
        return before + lived * factor, factor


def mean_log_odds(hazard: np.ndarray) -> np.ndarray:
    """The log odds that the event has happened, by its probability averaged over the last axis
    of the cumulative ``hazard``. They order rows like that average, but do not round to one
    value where all probabilities are close to 0 or to 1."""
    with np.errstate(divide="ignore"):
        happened = np.log(-np.expm1(-hazard).sum(axis=-1))
    return happened - np.logaddexp.reduce(-hazard, axis=-1)


class ConcordanceIndex(BaseMetric):
    """Harrell's C of the risk that ``MasaSurvival.predict`` returns. With ``"cox"`` and
    members that share an epoch, it is that of their mean score."""

    name = "c_index"
    minimize = False

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        risk = y_pred if y_pred.ndim == 1 else mean_log_odds(y_pred.astype(np.float64))
        if y_true.shape[1] == 4:
            lower, upper = interval_bounds(y_true)
            event = np.isfinite(upper)
            # Pair event ends with left ends only. Remove event-event pairs
            # counted by the ordinary sweep, including its risk tie correction.
            t, r = upper[event], risk[event]
            flags = np.ones(len(t))
            pairs, won = _ordered_pairs(
                np.r_[t, lower], np.r_[flags, np.zeros(len(lower))], np.r_[r, risk]
            )
            extra, wins = _ordered_pairs(t, flags, r) if len(t) else (0, 0.)
            if pairs == extra:
                raise UndefinedMetricError("the concordance index needs a surely earlier event")
            return float((won - wins) / (pairs - extra))
        return concordance_index(y_true[:, 0], y_true[:, 1], risk, entries(y_true))


def event_auc(
    y_true: np.ndarray, risk: np.ndarray, at: float, event_name: str = "event"
) -> float:
    """The area under the ROC curve for the question whether a row has its event until ``at``:
    how often one that has it gets a higher ``risk`` than one that has not, ties count one
    half. An event 2, one of another cause, says that this one will never happen. A row
    censored before does not count; the others get the weights of :class:`IntegratedBrier`."""
    time, event = y_true.T
    alive = np.where(event > 0, time, np.nextafter(time, np.inf)) > at
    had = ~alive & (event == 1)
    censoring = censoring_curve(time, event)
    left = read_steps(censoring, np.where(alive, at, time), 1.0, before=True)
    weight = (alive | (event > 0)) / np.maximum(left, _TINY)
    rank = np.unique(risk, return_inverse=True)[1]
    cases, others = (np.bincount(rank, weight * rows) for rows in (had, ~had))
    if not cases.any() or not others.any():
        which = "no row" if others.any() else "every row"
        raise UndefinedMetricError(f"'auc' is undefined: {which} has its {event_name} until {at!r}")
    return float(cases @ (np.cumsum(others) - others / 2) / (cases.sum() * others.sum()))


class IntegratedBrier(BaseMetric):
    """Integrated Brier score: the squared error of the survival curve against 1 (still
    without the event) or 0, averaged over the time from the first cut to the last by the
    trapezoidal rule on the cuts; with one cut it is the Brier score there. A row censored before
    a time does not count there; the censoring curve of the scored rows gives its weight to the
    others (Graf et al. 1999). It ends before the first cut at which, by this curve, fewer than
    ten scored rows could have been seen, or fewer than a tenth of them if they are less than 100.

    With ``objective="cox"``, the baseline is that of the scored rows."""

    name = "ibs"

    def __init__(self, times: np.ndarray) -> None:
        self.times = times

    def reached(self, y_true: np.ndarray) -> np.ndarray:
        """Which cuts count. It must not depend on who has the event. A cut that counts only
        if a row is seen alive there rewards curves that are too high, and where few rows are
        left, all of which may have their event, one that nobody could reach counts too."""
        if entries(y_true) is not None:
            raise UndefinedMetricError(f"{self.name!r} needs rows that were observed from time 0")
        reach = len(y_true) * read_steps(censoring_curve(*y_true.T), self.times, 1.0, before=True)
        return reach >= min(10.0, 0.1 * len(y_true))

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        kept = self.reached(y_true)
        time, event = y_true.T
        # At a common time events come first: a row censored there has lived until then.
        alive = np.where(event > 0, time, np.nextafter(time, np.inf))[:, None] > self.times
        censoring = censoring_curve(time, event)
        if not kept.any():
            raise UndefinedMetricError(
                "too few of the scored rows could be seen at the first of the times"
            )
        if self.times[kept][-1] <= 0:
            raise UndefinedMetricError("no time that the scored rows reach is after time 0")
        if y_pred.ndim == 1:
            if not (event * (time <= self.times[kept][-1])).any():
                raise UndefinedMetricError(
                    "the baseline of the scored rows needs an event before the last of the times "
                    "that one of them could reach"
                )
            base = cox_baseline(time, event, y_pred, None, self.times)
            y_pred = cox_hazard(y_pred[:, None], base)
        times = self.times[kept]
        survival = np.exp(-y_pred[:, kept])
        own = np.maximum(read_steps(censoring, time, 1.0, before=True), _TINY)
        observed = read_steps(censoring, times, 1.0, before=True)
        gone = (time[:, None] <= times) & (event[:, None] > 0)
        # An event 2 is one of another cause: this one will never happen.
        error = gone * np.where(event[:, None] > 1, 1.0 - survival, survival) ** 2 / own[:, None]
        error += alive[:, kept] * (1.0 - survival) ** 2 / observed
        brier = error.mean(axis=0)
        if len(times) == 1:
            return float(brier[0])
        return float(np.sum(np.diff(times) * (brier[1:] + brier[:-1]) / 2) / (times[-1] - times[0]))
