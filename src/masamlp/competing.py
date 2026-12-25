"""Rows that can end in one of several ways, of which only the first is seen."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from masamlp.core.survival import IntegratedBrier
from masamlp.data.preprocessing import as_matrix
from masamlp.survival import MasaSurvival, as_survival_target
from masamlp.utils.validation import as_sample_weight

_VALUES_AT_ONCE = 5_000_000  # of rows x causes x event times, as float64


class CompetingRisks(BaseEstimator):
    """The probability of each of several events, of which the first one ends a row.

    ``fit`` trains a clone of ``estimator`` for each cause, with the rows that ended by another
    one as censored. That is all that such a row tells about this cause. But the curve of one
    such model alone is no forecast: it is that of a world without the other causes.
    :meth:`predict_cumulative_incidence` puts all of them together. Its probabilities and
    that of no event at all add up to 1, for every row and time.

    Args:
        estimator: A ``MasaSurvival``. It is not changed.
        causes: The numbers that stand for the causes in ``y``, such as ``[1, 2]``. Censored
            rows have the event 0.

    Attributes:
        estimators_: The fitted ``MasaSurvival`` of each cause, in the order of ``causes``.
        times_: The ends of the time intervals of all of them.
    """

    def __init__(self, estimator: MasaSurvival, causes: Sequence[int]) -> None:
        self.estimator = estimator
        self.causes = causes

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        eval_set: list[tuple[Any, Any]] | None = None,
        *,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        **fit_params: Any,
    ) -> CompetingRisks:
        """``y`` is as for ``MasaSurvival``, with an event of 0 or one of ``causes``: a tuple
        ``(time, event)`` or ``(start, time, event)``, or an array or DataFrame with these
        columns. Every cause chooses its own epoch on the ``eval_set``, and has its own folder
        in ``checkpoint_dir``. The other arguments go to every ``fit``."""
        if not isinstance(self.estimator, MasaSurvival):
            raise TypeError(
                f"CompetingRisks needs a MasaSurvival, got {type(self.estimator).__name__}"
            )
        causes = self._causes()
        y = as_survival_target(y, causes)
        weight = as_sample_weight(sample_weight, len(y))
        used = np.ones(len(y), dtype=bool) if weight is None else weight > 0
        for cause in causes:
            if not (y[used, 1] == cause).any():
                raise ValueError(f"no training row has the event {cause}")
        if not (y[:, 1] == 0).any():
            warnings.warn(
                "no row is censored, which is the event 0. If another number stands for it, "
                "change that to 0, and leave it out of causes",
                stacklevel=2,
            )
        sets = [(X_other, as_survival_target(other, causes)) for X_other, other in eval_set or []]
        estimators = []
        for cause in causes:
            if checkpoint_dir is not None:
                fit_params["checkpoint_dir"] = Path(checkpoint_dir) / f"cause{cause}"
            estimators.append(clone(self.estimator).fit(
                X, _only(y, cause), weight,
                eval_set=[(X_other, _only(other, cause)) for X_other, other in sets] or None,
                **fit_params,
            ))  # fmt: skip
        self.estimators_ = estimators
        self._ties, self._shares = _shares_of_ties(y[used], weight if weight is None
                                                   else weight[used], causes)  # fmt: skip
        return self

    def _causes(self) -> list[int]:
        causes = self.causes
        listed = isinstance(causes, Sequence | np.ndarray) and not isinstance(causes, str)
        if (
            not listed or not len(causes)
            or not all(isinstance(c, Real) and np.isfinite(c) and c != 0 for c in causes)
            or len(set(causes)) < len(causes)
        ):  # fmt: skip
            raise ValueError(
                "causes must list the numbers that stand for the causes in y, such as [1, 2], "
                f"and not 0, which means censored; got {causes!r}"
            )
        return list(causes)

    @property
    def times_(self) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        return np.unique(np.concatenate([est.times_ for est in self.estimators_]))

    def predict_cumulative_incidence(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """The probability that the row has had its event by each of ``times``, and by this
        cause: ``(n, len(causes), len(times))``, at ``times_`` if ``None``. ``times`` may also
        be ``(n, t)``, with times of its own for each row.

        ``alive_at``, a number or one for each row: how long the row is known to be without any
        event already."""
        return self._probabilities(X, times, alive_at)[0]

    def predict_survival_function(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """The probability of no event of any cause up to each of ``times``,
        ``(n, len(times))``."""
        return self._probabilities(X, times, alive_at)[1]

    def evaluate(self, X: Any, y: Any, times: Any = None) -> np.ndarray:
        """The integrated Brier score of each cause, ``(len(causes),)``, smaller is better: the
        squared error of the :meth:`predict_cumulative_incidence` against 1 (has had its event,
        by this cause) or 0, averaged over the time as by the ``"ibs"`` of ``MasaSurvival``."""
        causes = self._causes()
        times = self.times_ if times is None else np.asarray(times, dtype=np.float64)
        y = as_survival_target(y, causes)
        each, brier = self.predict_cumulative_incidence(X, times), IntegratedBrier(times)
        out = []
        for k, cause in enumerate(causes):
            own = y.copy()
            own[:, 1] = np.where(y[:, 1] == cause, 1, 2 * (y[:, 1] != 0))
            with np.errstate(divide="ignore"):
                out.append(brier(own, -np.log1p(-each[:, k])))
        return np.array(out)

    def _probabilities(self, X: Any, times: Any, alive_at: Any) -> tuple[np.ndarray, np.ndarray]:
        check_is_fitted(self, "estimators_")
        X = X if isinstance(X, pd.DataFrame) else as_matrix(X)
        one, *others = self.estimators_
        one._warn_of_times(X, alive_at, times, others)
        alive_at = one._check_alive_at(alive_at, len(X))
        times = self.times_ if times is None else one._read_times(times, len(X))
        steps = np.unique(np.concatenate([est._curve.times for est in self.estimators_]))
        share = np.ones((len(self.estimators_), len(steps)))
        share[:, np.searchsorted(steps, self._ties)] = self._shares
        place = np.searchsorted(steps, times, side="right")
        place = np.broadcast_to(place, (len(X), place.shape[-1]))
        each = np.empty((len(X), len(self.estimators_), place.shape[1]))
        left = np.empty(place.shape)
        size = max(_VALUES_AT_ONCE // share.size, 1)
        for i in range(0, len(X), size):
            part = slice(i, i + size)
            rows = X.iloc[part] if isinstance(X, pd.DataFrame) else X[part]
            hazard = np.stack([
                est._cumulative_hazard(rows, steps, alive_at[part]) for est in self.estimators_
            ], axis=1)  # fmt: skip
            hazard = np.diff(hazard, axis=2, prepend=0.0) * share
            total = hazard.sum(axis=1, keepdims=True)
            until = np.cumsum(total, axis=2)
            # The probability of an event at this step, shared by the hazards of the causes.
            event = -np.exp(total - until) * np.expm1(-total)
            event = event * hazard / np.where(total > 0, total, 1.0)
            event = np.insert(np.cumsum(event, axis=2), 0, 0.0, axis=2)
            each[part] = np.take_along_axis(event, place[part][:, None], axis=2)
            alive = np.insert(np.exp(-until[:, 0]), 0, 1.0, axis=1)
            left[part] = np.take_along_axis(alive, place[part], axis=1)
        return each, left


def _only(y: np.ndarray, cause: float) -> np.ndarray:
    """The rows that ended by another cause as censored, in the order that ``fit`` reads."""
    time, event, *start = y.T
    return np.column_stack([*start, time, event == cause])


def _shares_of_ties(
    y: np.ndarray, weight: np.ndarray | None, causes: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The times at which rows had events of several causes, and by how much the step of each
    cause has to grow there, ``(causes, times)``: alone, it counts the rows that ended by
    the others at the same time as if they had outlived it."""
    time, event, *start = y.T
    weight = np.ones(len(y)) if weight is None else weight.astype(np.float64)
    times, place = np.unique(time, return_inverse=True)
    died = np.stack([np.bincount(place, weight * (event == c), len(times)) for c in causes])
    at_risk = np.cumsum(np.bincount(place, weight, len(times))[::-1])[::-1]
    if start:
        entered = np.where(start[0] > 0, start[0], -np.inf)
        order = np.argsort(entered)
        later = np.r_[np.cumsum(weight[order][::-1])[::-1], 0.0]
        at_risk = at_risk - later[np.searchsorted(entered[order], times)]
    tied = (died > 0).sum(axis=0) > 1
    died, at_risk = died[:, tied], at_risk[tied]
    everyone = died.sum(axis=0)
    left = at_risk - everyone
    left = np.where(left < 1e-9 * weight.mean(), 0.5 * weight.mean(), left)  # as in the curves
    alone = np.log1p(died / (at_risk - died))
    share = np.where(died > 0, np.log1p(everyone / left) * died / everyone, 1.0)
    return times[tied], np.divide(share, alone, out=np.ones_like(share), where=died > 0)
