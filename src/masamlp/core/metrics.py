"""Evaluation metrics.

Same contract as repleafgbm's metrics module (same author): metrics are
NumPy callables on prediction-scale outputs — probabilities for
classification, original-scale values for regression — so sklearn metrics
can be wrapped directly with :func:`make_metric`.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import numpy as np

from masamlp.utils.notices import warn

NOT_FINITE = "Evaluation predictions must be finite; try a lower learning_rate"


class NonFiniteError(ValueError):
    """Training diverged: the loss or the predictions are no longer finite."""

    epoch: int | None = None  # where, if one member ended there


class UndefinedMetricError(ValueError):
    """The labels do not define this metric, such as the AUC of a single class."""


def _mean(values: np.ndarray, weight: np.ndarray | None) -> np.floating:
    """Over all cells: a row of weight 2 counts as two rows."""
    if weight is not None:
        values = np.average(values, axis=0, weights=weight)
    return np.mean(values)


class BaseMetric(ABC):
    """Abstract evaluation metric computed on transformed predictions."""

    name: str = "base"
    #: True if smaller values are better.
    minimize: bool = True

    @abstractmethod
    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float: ...


class RMSE(BaseMetric):
    """Root mean squared error. Several targets are pooled: one mean over all rows and
    targets, not the average of an RMSE per target."""

    name = "rmse"

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        return float(np.sqrt(_mean((y_true - y_pred) ** 2, sample_weight)))


class MAE(BaseMetric):
    name = "mae"

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        return float(_mean(np.abs(y_true - y_pred), sample_weight))


class Pinball(BaseMetric):
    """The loss of ``objective="quantile"`` on the original target scale, and its default
    metric: the RMSE is best for a prediction of the mean, not of the ``alpha`` quantile."""

    name = "pinball"

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        error = y_true - y_pred
        loss = np.maximum(self.alpha * error, (self.alpha - 1.0) * error)
        return float(_mean(loss, sample_weight))


class LogLoss(BaseMetric):
    """Log loss. ``y_pred`` holds the probability of class 1 per row, or one
    column per class (then the same value as ``multi_logloss``)."""

    name = "logloss"

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        if y_pred.ndim == 2:
            if y_pred.shape[1] < 2:
                raise ValueError("logloss expects one score or one probability per class")
            # Two columns hold more than one: float32 p1 can round to 1.0 while p0
            # still is a small, nonzero probability of the true class.
            return MultiLogLoss()(y_true, y_pred, sample_weight)
        # One column does not say how far below 1 a rounded p1 was, so p stays away from 0
        # and 1 by the eps of its dtype, as in scikit-learn. In float64: in float32 the
        # upper limit can round to 1.
        p = np.asarray(y_pred)
        eps = np.finfo(p.dtype if p.dtype.kind == "f" else np.float64).eps
        p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
        return float(-_mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p), sample_weight))


class MultiLogLoss(BaseMetric):
    """Softmax cross-entropy: y_pred is an (n_rows, n_classes) probability
    matrix, y_true holds integer class indices. With one probability per row,
    that of class 1, the same value as ``logloss``."""

    name = "multi_logloss"

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        if y_pred.ndim == 1:
            return LogLoss()(y_true, y_pred, sample_weight)
        rows = np.arange(y_true.shape[0])
        p = y_pred[rows, y_true.astype(np.int64)].astype(np.float64)
        return float(-_mean(np.log(np.clip(p, 1e-12, 1.0)), sample_weight))


class Accuracy(BaseMetric):
    """Accuracy. Binary: y_pred are probabilities; class 1 above 0.5, as in ``predict``.
    Multiclass: y_pred is an (n_rows, n_classes) probability matrix and
    y_true holds integer class indices (argmax prediction)."""

    name = "accuracy"
    minimize = False

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        if y_pred.ndim == 2:
            correct = np.argmax(y_pred, axis=1) == y_true
        else:
            correct = (y_pred > 0.5) == (y_true == 1)
        return float(_mean(correct, sample_weight))


class BalancedAccuracy(BaseMetric):
    """Balanced accuracy: the unweighted mean of per-class recall.

    Binary: ``y_pred`` are probabilities; class 1 above 0.5, as in ``predict``. Multiclass:
    ``y_pred`` is an (n_rows, n_classes) probability matrix and ``y_true``
    holds integer class indices (argmax prediction). Matches
    ``sklearn.metrics.balanced_accuracy_score`` (without the chance
    adjustment); classes absent from ``y_true`` are ignored."""

    name = "balanced_accuracy"
    minimize = False

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        if y_pred.ndim == 2:
            pred = np.argmax(y_pred, axis=1)
            true = y_true.astype(np.int64)
        else:
            pred = (y_pred > 0.5).astype(np.int64)
            true = (y_true == 1).astype(np.int64)
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=float)
            _, codes = np.unique(true, return_inverse=True)
            total = np.bincount(codes, weights=w)
            correct = np.bincount(codes, weights=w * (true == pred))
            return float(np.mean(correct[total > 0] / total[total > 0]))
        recalls = []
        for c in np.unique(true):
            mask = true == c
            recalls.append(np.mean(pred[mask] == c))
        return float(np.mean(recalls))


class AUC(BaseMetric):
    """ROC AUC via the Mann-Whitney U statistic; ties count one half. With three
    or more classes, the unweighted mean of each class against the rest, over the
    classes in ``y_true`` (scikit-learn's ``multi_class="ovr"``). An error if ``y_true``
    holds a single class; in ``evals_result_``, NaN.

    Sorting each class and merging is several times faster than ranking all
    rows. Without weights, ``2U`` is an integer, giving the exact rank-sum value."""

    name = "auc"
    minimize = False

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=float)
            if np.any(sample_weight == 0):
                keep = sample_weight > 0
                y_true, y_pred = y_true[keep], y_pred[keep]
                sample_weight = sample_weight[keep]
        if not np.isfinite(y_pred).all():
            raise ValueError("AUC predictions must be finite")
        if y_pred.ndim == 2:
            if y_pred.shape[1] > 2:
                classes = np.unique(y_true).astype(np.int64)
                if sample_weight is None:
                    return float(np.mean([self(y_true == c, y_pred[:, c]) for c in classes]))
                return float(np.mean([
                    self(y_true == c, y_pred[:, c], sample_weight=sample_weight) for c in classes
                ]))
            y_pred = y_pred[:, -1]
        pos = y_true == 1
        n_pos = int(pos.sum())
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise UndefinedMetricError("AUC is undefined when y_true contains a single class")
        if sample_weight is not None:
            # Prefix sums replace counts of negatives below and tied with each positive.
            order = np.argsort(y_pred[~pos])
            neg = y_pred[~pos][order]
            mass = np.r_[0., np.cumsum(sample_weight[~pos][order])]
            left = mass[np.searchsorted(neg, y_pred[pos], side="left")]
            right = mass[np.searchsorted(neg, y_pred[pos], side="right")]
            return float(np.average((left + right) / (2 * mass[-1]), weights=sample_weight[pos]))
        scores_pos, scores_neg = np.sort(y_pred[pos]), np.sort(y_pred[~pos])
        # Negatives strictly below each positive, plus those at or below it.
        below = np.searchsorted(scores_neg, scores_pos, side="left").sum()
        at_or_below = np.searchsorted(scores_neg, scores_pos, side="right").sum()
        return float((int(below) + int(at_or_below)) / 2.0 / (n_pos * n_neg))


class _CallableMetric(BaseMetric):
    """Adapter wrapping a plain ``(y_true, y_pred) -> float`` callable."""

    def __init__(
        self,
        fn: Callable[[np.ndarray, np.ndarray], float],
        name: str,
        minimize: bool,
    ) -> None:
        self._fn = fn
        self.name = name
        self.minimize = minimize

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        if sample_weight is None:
            return float(self._fn(y_true, y_pred))
        return float(self._fn(y_true, y_pred, sample_weight=sample_weight))


def accepts_weight(metric: Callable) -> bool:
    fn = metric._fn if isinstance(metric, _CallableMetric) else metric
    try:
        inspect.signature(fn).bind(None, None, sample_weight=None)
    except (TypeError, ValueError):
        return False
    return True


def check_weighted_metric(metric: BaseMetric) -> None:
    if not accepts_weight(metric):
        raise ValueError(
            f"eval_metric {metric.name!r} needs an optional sample_weight=None argument for "
            "weighted validation. Add it to the metric or pass (X, y) pairs"
        ) from None


def evaluate_metric(
    metric: BaseMetric, y_true: np.ndarray, y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Reject invalid predictions before they are scored. The score itself may be
    undefined on a monitoring set; early stopping checks the one it uses."""
    if not np.isfinite(y_pred).all():
        raise NonFiniteError(NOT_FINITE)
    try:
        if sample_weight is None:
            return metric(y_true, y_pred)
        return metric(y_true, y_pred, sample_weight=sample_weight)
    except UndefinedMetricError:
        return float("nan")


def history_names(metrics: Sequence[BaseMetric]) -> list[str]:
    """The key of each metric in ``evals_result_``: its name, numbered from the second
    metric of that name on, because each history belongs to one metric."""
    given = {metric.name for metric in metrics}
    names: list[str] = []
    for metric in metrics:
        name, number = metric.name, 1
        while name in names or (number > 1 and name in given):
            number += 1
            name = f"{metric.name}_{number}"
        names.append(name)
    return names


def make_metric(
    fn: Callable[[np.ndarray, np.ndarray], float],
    name: str | None = None,
    minimize: bool | None = None,
) -> BaseMetric:
    """Wrap a callable as an eval metric usable for monitoring/early stopping.

    Args:
        fn: ``(y_true, y_pred) -> float``. ``y_pred`` is on the prediction
            scale (probabilities for classification, original-scale values
            for regression). For weighted validation, accept an optional
            ``sample_weight=None`` argument.
        name: Key used in ``evals_result_``; defaults to ``fn.__name__``.
        minimize: False for greater-is-better metrics — this drives the early
            stopping direction.
    """
    if minimize is None and (getattr(fn, "__module__", None) or "").startswith("sklearn.metrics"):
        # Its names say it: of a "_score" more is better, of an "_error" or a "_loss" less.
        ending = fn.__name__.rpartition("_")[2]
        minimize = {"score": False, "error": True, "loss": True, "deviance": True}.get(ending)
    if minimize is None:
        warn(
            "this eval metric has no declared direction, so lower is taken as better; "
            "wrap it as make_metric(fn, minimize=True) or minimize=False",
        )
        minimize = True
    elif not isinstance(minimize, bool | np.bool_):
        raise ValueError(f"minimize must be True or False, got {minimize!r}")
    if not callable(fn):
        raise TypeError(f"make_metric expects a callable, got {type(fn).__name__}")
    return _CallableMetric(fn, name or getattr(fn, "__name__", "custom_metric"), minimize)


_METRIC_REGISTRY: dict[str, type[BaseMetric]] = {
    RMSE.name: RMSE,
    MAE.name: MAE,
    LogLoss.name: LogLoss,
    MultiLogLoss.name: MultiLogLoss,
    Accuracy.name: Accuracy,
    BalancedAccuracy.name: BalancedAccuracy,
    AUC.name: AUC,
}


def get_metric(name: str) -> BaseMetric:
    if name not in _METRIC_REGISTRY:
        raise ValueError(f"Unknown metric {name!r}. Available: {sorted(_METRIC_REGISTRY)}")
    return _METRIC_REGISTRY[name]()
