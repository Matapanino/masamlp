"""Rows that can end in one of several ways, of which only the first is seen."""

from __future__ import annotations

import copy
import json
import os
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from masamlp.core.callbacks import EpochInfo
from masamlp.core.metrics import (
    BaseMetric,
    NonFiniteError,
    UndefinedMetricError,
    evaluate_metric,
)
from masamlp.core.serialization import (
    _MANIFEST,
    _json_default,
    _json_safe_params,
    reading,
    replacing,
)
from masamlp.core.survival import (
    ConcordanceIndex,
    IntegratedBrier,
    PopulationCurve,
    SurvivalNLL,
    entries,
    event_auc,
)
from masamlp.survival import (
    FEW_EVENTS,
    GAPS,
    LAST_EVENTS,
    MasaSurvival,
    as_survival_target,
    brier_score,
    check_rising,
    few_cases,
    time_of_auc,
    warn_of_gaps,
    warn_of_last_events,
)
from masamlp.utils.notices import once, unrepeated, warn
from masamlp.utils.validation import (
    as_sample_weight,
    as_table,
    check_index_order,
    check_pairs,
    check_rows,
    check_survival_answers,
    count_rows,
    warn_target_scale,
)

_VALUES_AT_ONCE = 5_000_000  # of rows x causes (or members) x event times, as float64


class CompetingRisks(BaseEstimator):
    """The probability of each of several events, of which the first one ends a row.

    ``fit`` trains a clone of ``estimator`` for each cause, with the rows that ended by another
    one as censored (cause-specific hazards). That is all that such a row tells about this
    cause. But the curve of one such model alone is no forecast: it takes no notice of the rows
    that the other causes take away. :meth:`predict_cumulative_incidence` puts all of them
    together. Its probabilities and that of no event at all add up to 1, for every row and time.

    Args:
        estimator: A ``MasaSurvival``. It is not changed.
        causes: The numbers that stand for the causes in ``y``, such as ``[1, 2]``: every way
            in which a row can end, also those that you do not want to predict. The event 0 is
            for censored rows alone. For a row that ended in another way it makes the
            probabilities of all causes too high.

    Attributes:
        causes_: The ``causes`` of the fit.
        estimators_: The fitted ``MasaSurvival`` of each cause, in the order of ``causes_``.
        times_: The ``times_`` of all of them, up to their ``watched_until_``.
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
        init_model: CompetingRisks | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        callbacks: Sequence[Callable] | dict[int, Sequence[Callable]] | None = None,
        **fit_params: Any,
    ) -> CompetingRisks:
        """``y`` is as for ``MasaSurvival``, with an event of 0 or one of ``causes``: a tuple
        ``(time, event)`` or ``(start, time, event)``, or an array or DataFrame with these
        columns.

        If the ``estimator`` chooses its epoch (``restore_best`` or ``early_stopping_rounds``) or
        mixes several (``snapshots``), every cause chooses its own on the ``eval_set``.
        ``validation_fraction`` holds out one set of rows for all causes, with the share of each.
        ``init_model`` is a fitted ``CompetingRisks`` with the same causes. Every cause has its own
        folder in ``checkpoint_dir``. The causes are trained one after the other. ``callbacks`` is
        a list, which gets the epochs of all of them, or a dict with a list for each cause. The
        other arguments go to every ``fit``."""
        estimator = self.estimator
        if not isinstance(estimator, MasaSurvival):
            raise TypeError(f"CompetingRisks needs a MasaSurvival, got {type(estimator).__name__}")
        causes = self._causes()
        self._check_init_model(init_model, causes)
        if isinstance(callbacks, dict) and (other := [c for c in callbacks if c not in causes]):
            raise ValueError(f"callbacks has the causes {other}, which are not in {causes}")
        check_rows(X)
        check_index_order(X, y, sample_weight, survival=True)
        X = as_table(X, same_values=init_model is None or
                     init_model.estimators_[0].preprocessor_.same_values_)
        y, weight = _read(y, sample_weight, causes)
        check_survival_answers(X, y, weight)
        if not (y[:, 1] == 0).any():
            warn(
                "no row is censored, which is the event 0. If another number stands for it, "
                "change that to 0, and leave it out of causes",
            )
        given = bool(eval_set)
        fraction = estimator.validation_fraction
        chooses = estimator._selects_epoch()
        if chooses and not eval_set and isinstance(fraction, Real) and 0 < fraction < 1:
            if checkpoint_dir is not None and estimator.random_state is None:
                raise ValueError(
                    "checkpoint_dir with validation_fraction needs a random_state: without "
                    "one, every fit holds out other rows"
                )
            X, y, weight, eval_set = estimator._hold_out(X, y, weight)
            estimator = clone(estimator).set_params(validation_fraction=None)
        check_pairs(eval_set, survival=True)
        sets = []
        for i, (X_other, other) in enumerate(eval_set or []):
            check_index_order(X_other, other, valid=i, survival=True)
            sets.append((X_other, as_survival_target(other, causes)))
        targets = [other for _, other in sets]
        self._check_eval_sets(estimator, y, weight, targets, causes, init_model)
        if given:
            warn_target_scale(y, targets[0], weight, survival=True)
        shared, estimators, said = not isinstance(callbacks, dict), [], set()
        with once(said, ""):
            _warn_of_rows(y, weight, causes)
        # The epochs of all members, the most of the causes before: of all of these causes, and
        # of those that no callback stopped.
        most = freely = 0
        for k, cause in enumerate(causes):
            ran: dict[int, int] = {}  # the epochs of each member
            stopped: list[int] = []  # those that a callback did not let finish
            own = callbacks if shared else callbacks.get(cause, [])
            if own is not None:
                def note(info: EpochInfo, ran: dict[int, int] = ran) -> None:
                    ran.update(dict.fromkeys(info.members, info.epoch + 1))

                own = [note, *(_noting_stops(callback, stopped) for callback in own)]
            eval_set = [(X_other, _only(other, cause)) for X_other, other in sets] or None
            folders = _of_cause(k, cause, init_model, checkpoint_dir)
            with _one_of_several(cause, folders["checkpoint_dir"], said):
                estimators.append(clone(estimator).fit(
                    X, _only(y, cause), weight, eval_set=eval_set, callbacks=own,
                    **folders, **fit_params,
                ))  # fmt: skip
            epochs, planned = _epochs(estimators[-1], ran)
            # Callbacks that all share may count the time from the first cause on.
            if stopped and (2 * epochs < most or shared and epochs < freely):
                each = ", ".join(f"{c}: [...]" for c in causes)
                warn(
                    f"a callback stopped the training for the cause {cause} after {epochs} of "
                    f"{planned} epochs. The causes are trained one after the "
                    f"other, and one before it got {most}. If time is up, give each cause a "
                    f"callback that starts its clock when it is first called: callbacks={{{each}}}",
                )
            most = max(most, epochs)
            freely = freely if stopped else max(freely, epochs)
        return self._keep(causes, estimators, y, weight)

    def refit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        init_model: CompetingRisks | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        **refit_params: Any,
    ) -> CompetingRisks:
        """Train a copy on ``X``, stopping every cause at its best epoch or repeating its mixture
        of epochs: the usual last step, on all rows, after the epochs were chosen on validation
        rows. Settings of ``estimator`` that were changed since then count, such as another
        ``random_state``. But the epochs need the ``n_epochs``, ``stop_epoch``, ``lr_scheduler``,
        members and first ``eval_metric`` with which they were chosen, and with another
        ``learning_rate`` or ``batch_size`` others may be the best. The other arguments go to every
        ``refit``."""
        check_is_fitted(self, "estimators_")
        causes = self.causes_
        self._check_init_model(init_model, causes)
        check_index_order(X, y, sample_weight, survival=True)
        y, weight = _read(y, sample_weight, causes)
        X = as_table(X, same_values=init_model is None or
                     init_model.estimators_[0].preprocessor_.same_values_)
        check_survival_answers(X, y, weight)
        settings, estimators, said = self.estimator.get_params(deep=False), [], set()
        fitted, given = _what_chose(self.estimators_[0]), _what_chose(self.estimator)
        if "eval_metric" in self.estimators_[0]._missing_params():  # it could not be saved
            given["eval_metric"] = fitted["eval_metric"]
        for name, was in fitted.items():
            if given[name] != was:
                raise ValueError(
                    f"the best epochs were chosen with {name}={was!r}, not {given[name]!r}: "
                    "fit again, or set it back for the refit"
                )
        with once(said, ""):
            _warn_of_rows(y, weight, causes)
        for k, (cause, est) in enumerate(zip(causes, self.estimators_, strict=True)):
            before = est.batch_size, est.n_intervals
            est = copy.copy(est).set_params(**settings)
            # A refit keeps what the fit made of "auto" and None, unless these were changed.
            if est.batch_size != before[0]:
                est.batch_size_ = est.batch_size
            if est.n_intervals != before[1]:
                est._n_intervals = est.n_intervals
            folders = _of_cause(k, cause, init_model, checkpoint_dir)
            with _one_of_several(cause, folders["checkpoint_dir"], said):
                est = est.refit(X, _only(y, cause), weight, **folders, **refit_params)
            # So that the next refit can tell what was changed. The fit has noted what it used.
            noted = "batch_size", "n_intervals", "stop_epoch", "member_params"
            estimators.append(est.set_params(**{name: settings[name] for name in noted}))
        return CompetingRisks(clone(self.estimator), causes)._keep(causes, estimators, y, weight)

    def _keep(
        self, causes: list, estimators: list[MasaSurvival], y: np.ndarray, weight: np.ndarray | None
    ) -> CompetingRisks:
        self.causes_, self.estimators_ = causes, estimators
        self._ties, self._least = _least_left(y, weight, causes)
        return self

    def _check_init_model(self, init_model: Any, causes: list[int]) -> None:
        if init_model is None:
            return
        if not isinstance(init_model, CompetingRisks):
            raise TypeError(
                f"init_model must be a fitted CompetingRisks, got {init_model!r:.80}"
            )
        if not hasattr(init_model, "estimators_"):
            raise ValueError("init_model must be fitted")
        if (theirs := init_model.causes_) != causes:
            raise ValueError(f"init_model has causes={theirs}, not {causes}")

    def _check_eval_sets(
        self,
        estimator: MasaSurvival,
        y: np.ndarray,
        weight: np.ndarray | None,
        sets: list[np.ndarray],
        causes: list[int],
        init_model: CompetingRisks | None,
    ) -> None:
        """What a ``fit`` finds out about its own cause before it trains, for all of them before
        the first is trained."""
        chooses = estimator._selects_epoch()
        for k, cause in enumerate(causes):
            probe, start = clone(estimator), init_model and init_model.estimators_[k]
            own = as_survival_target(_only(y, cause))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the fit gives them
                objective, _ = probe._setup_target(own, weight, start)
            metrics = probe._resolve_metrics(objective)
            for i, other in enumerate(sets):
                own = as_survival_target(_only(other, cause))
                for metric in metrics:
                    selects = chooses and i == 0 and metric is metrics[0]
                    self._check_metric(probe, metric, own, f"valid_{i}", cause, selects)
        if chooses and sets and probe.eval_metric is not None and metrics[0].name == "ibs":
            warn(
                "eval_metric 'ibs' chooses the epoch of each cause as if the rows that ended by "
                "other causes were censored by chance, whatever their columns say; "
                "'survival_nll' does not need that",
            )

    @staticmethod
    def _check_metric(
        probe: MasaSurvival, metric: BaseMetric, y: np.ndarray, name: str, cause: int, selects: bool
    ) -> None:
        advice = "validate on rows with more events or longer times"
        why = probe._why_undefined(metric, y, 1)
        built_in = isinstance(metric, SurvivalNLL | ConcordanceIndex | IntegratedBrier)
        if not built_in:
            log_risk = np.random.default_rng(0).uniform(-0.7, 0.7, len(y))  # as a model gives
            made_up = log_risk
            if probe.objective != "cox":
                made_up = np.exp(log_risk)[:, None] * np.cumsum(probe._curve.hazard)
            events = "" if y[:, 1].any() else f", which has no event {cause}"
            try:
                value = evaluate_metric(metric, y, made_up)
            except Exception as err:
                raise ValueError(
                    f"eval_metric {metric.name!r} fails on {name} for the cause {cause}{events}, "
                    f"with made-up predictions: {err}; {advice}"
                ) from err
            finite = np.isfinite(value)
            why = None if finite else (f"with made-up predictions{events}", advice)
        if not selects:
            return  # nan does no harm
        if why is not None:
            raise ValueError(
                f"eval_metric {metric.name!r} is undefined on {name} for the cause {cause}, "
                f"{why[0]}, so it cannot select the best epoch; {why[1]}"
            )
        had, until = y[:, 1] > 0, ""
        if isinstance(metric, SurvivalNLL) and probe.objective != "cox":
            # Later ones count as censored.
            had, last = had & (y[:, 0] <= probe._curve.times[-1]), had.sum()
            if had.sum() < last:
                until = f" until {probe._curve.times[-1]}, the last one of the training rows"
        if (count := int(had.sum())) >= FEW_EVENTS:
            return
        found = f"only {count} rows with the event {cause}{until}"
        effect = ", too few to choose an epoch"
        if not count:
            found = f"no event {cause}{until}"
            effect = ", so it favors the epoch that expects the fewest of them" if built_in else ""
        warn(f"{name} has {found}{effect}; {advice}")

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
                "with every way in which a row can end, and not 0, which means censored; "
                f"got {causes!r}"
            )
        return list(causes)

    @property
    def times_(self) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        times, one = [est.times_ for est in self.estimators_], self.estimators_[0]
        times = np.unique(np.concatenate(times))
        # A cause may have all of its events, and so all of its times, after that.
        known = times <= one.watched_until_
        return times[known] if one.times is None and known.any() else times

    def predict_cumulative_incidence(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """The probability that the row has had its event by each of ``times``, and by this
        cause: ``(n, len(causes), len(times))``, at ``times_`` if ``None``. ``times`` may also
        be ``(n, t)``, with times of its own for each row. What happens to a row after its first
        event is not in it: a death after a relapse does not count as a death.

        ``alive_at``, a number or one for each row: how long the row is known to be without any
        event already. After the longest time of the training rows the row gets NaN."""
        self._warn_of_times(X, times, alive_at)
        return self._probabilities(X, times, alive_at)[0]

    def predict_survival_function(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """The probability of no event of any cause up to each of ``times``,
        ``(n, len(times))``."""
        self._warn_of_times(X, times, alive_at)
        return self._probabilities(X, times, alive_at)[1]

    def n_at_risk(self, times: Any = None) -> np.ndarray:
        """How many training rows were under observation just before each of ``times``, at
        ``times_`` if ``None``."""
        return self.estimators_[0].n_at_risk(self.times_ if times is None else times)

    def _warn_of_times(self, X: Any, times: Any, alive_at: Any) -> None:
        check_is_fitted(self, "estimators_")
        times = self.times_ if times is None else times
        # All causes have the same training rows.
        self.estimators_[0]._warn_of_times(count_rows(X), times, alive_at)

    def score(self, X: Any, y: Any) -> float:
        """The mean log-likelihood of when the rows had their event and by which cause, larger
        is better: minus the sum of the ``"survival_nll"`` of all causes. It counts in steps of
        the curves of the training rows, and compares models with the same training rows and
        weights only, as in a ``GridSearchCV``."""
        check_is_fitted(self, "estimators_")
        causes = self.causes_
        y = as_survival_target(y, causes)
        total = 0.0
        said: set[str] = set()
        for cause, est in zip(causes, self.estimators_, strict=True):
            with once(said, f"for the cause {cause}"):
                total -= est.evaluate(X, _only(y, cause))
        return total

    def evaluate(self, X: Any, y: Any, metric: str = "ibs", times: Any = None) -> np.ndarray:
        """How good the :meth:`predict_cumulative_incidence` of each cause is,
        ``(len(causes),)``. A row that ended by another cause will never have this event.
        ``"ibs"``, smaller is better: the integrated Brier score, the squared error against 1
        (has had its event, by this cause) or 0, averaged over the time as by ``MasaSurvival``.
        ``"auc"``, larger is better: how often a row that has its event by this cause until a
        time has a higher predicted probability of it than one that has not. Both need rows that
        were observed from time 0; :meth:`score` does not.

        ``times``: ``"ibs"`` averages from the first to the last of them, and one time alone gives
        the Brier score at it; by default they are ``times_``, which differ between models if the
        ``estimator`` has no ``times``. ``"auc"`` needs one time."""
        check_is_fitted(self, "estimators_")
        if metric not in ("ibs", "auc"):
            raise ValueError(f"Unknown metric {metric!r}. Available: ('ibs', 'auc')")
        causes, seen = self.causes_, self.estimators_[0].last_time_
        if metric == "ibs":
            grid = self.times_ if times is None else check_rising(np.atleast_1d(times))
        y = as_survival_target(y, causes)
        if count_rows(X) != len(y):
            raise ValueError(f"X has {len(X)} rows and y has {len(y)}")
        if metric == "auc":
            grid = time_of_auc(times, y, seen)
        else:
            given = times is not None or any(est.times is not None for est in self.estimators_)
            brier = brier_score(grid, y, seen, "the Brier score", given)
        each, _ = self._probabilities(X, grid, 0.0)
        out, missing = [], []
        for k, cause in enumerate(causes):
            own = y.copy()
            own[:, 1] = np.where(y[:, 1] == cause, 1, 2 * (y[:, 1] != 0))
            if metric == "ibs":
                with np.errstate(divide="ignore"):
                    out.append(brier(own, -np.log1p(-each[:, k])))
                continue
            try:
                out.append(event_auc(own, each[:, k, 0], float(grid[0]), f"event {cause}"))
                if few := few_cases(own, grid[0], f"event {cause}"):
                    warn(few)
            except UndefinedMetricError as err:
                out.append(np.nan)
                missing.append(str(err))
        if len(missing) == len(causes):
            raise UndefinedMetricError(missing[0])
        for text in missing:
            warn(f"{text}: nan for this cause")
        return np.array(out)

    def _probabilities(self, X: Any, times: Any, alive_at: Any) -> tuple[np.ndarray, np.ndarray]:
        """By cause ``(n, causes, t)``, and that of no event ``(n, t)``."""
        one = self.estimators_[0]
        alive_at = one._check_alive_at(alive_at, len(X))
        times = self.times_ if times is None else one._read_times(times, len(X))
        steps = np.unique(np.concatenate([est._curve.times for est in self.estimators_]))
        steps = steps[steps <= times.max(initial=0.0)]
        least, tied = np.zeros(len(steps)), self._ties[self._ties <= times.max(initial=0.0)]
        least[np.searchsorted(steps, tied)] = self._least[: len(tied)]
        place = np.searchsorted(steps, times, side="right")
        place = np.broadcast_to(place, (len(X), place.shape[-1]))
        with unrepeated():
            outputs = [est._outputs(X) for est in self.estimators_]
        each = np.empty((len(X), len(outputs), place.shape[1]))
        left = np.empty(place.shape)
        size = max(len(outputs), *(out.shape[1] for out, _ in outputs)) * max(len(steps), 1)
        size = max(_VALUES_AT_ONCE // size, 1)
        unknown = one._unknown(alive_at)
        for i in range(0, len(X), size):
            part = slice(i, i + size)
            hazard = np.stack([
                est._hazard_since(out[part].astype(np.float64), log_weights, steps, alive_at[part])
                for est, (out, log_weights) in zip(self.estimators_, outputs, strict=True)
            ], axis=1)  # fmt: skip
            hazard[unknown[part]] = 0.0  # nan, for which some versions of NumPy warn below
            # The model of a cause counts who ended by another one at the same time as alive
            # until then. So this is the probability of an event by the cause at this step, for
            # a row that got there. Where the effects are strong, their sum may be more than 1.
            event = -np.expm1(-np.diff(hazard, axis=2, prepend=0.0))
            total = event.sum(axis=1)
            stays = np.maximum(1.0 - total, least)
            event *= np.divide(1.0 - stays, total, np.ones_like(total), where=total > 0)[:, None]
            alive = np.insert(np.cumprod(stays, axis=1), 0, 1.0, axis=1)
            event = np.insert(np.cumsum(event * alive[:, None, :-1], axis=2), 0, 0.0, axis=2)
            event = np.minimum(event, 1.0)  # the rounded parts of 1 can come to more
            each[part] = np.take_along_axis(event, place[part][:, None], axis=2)
            left[part] = np.take_along_axis(alive, place[part], axis=1)
        each[unknown], left[unknown] = np.nan, np.nan
        return each, left

    def save_model(self, path: str | os.PathLike[str]) -> None:
        """Save to a directory, with the ``MasaSurvival`` of each cause in one of its own."""
        from masamlp import __version__

        check_is_fitted(self, "estimators_")
        if type(self.estimator) is not MasaSurvival:
            raise TypeError(
                f"load_model could not make a {type(self.estimator).__name__}: save the models "
                "in estimators_ one by one"
            )
        with replacing(path) as folder:
            for cause, est in zip(self.causes_, self.estimators_, strict=True):
                (folder / _folder(cause)).mkdir()
                est._save_files(folder / _folder(cause))
            # What the models of the causes do not have: a refit gave each its own number of epochs.
            settings = self.estimator.get_params(deep=False)
            settings.pop("categorical_features")
            settings, dropped = _json_safe_params(settings)
            theirs = _json_safe_params(self.estimators_[0].get_params(deep=False))[1]
            if changed := [name for name in dropped if name not in theirs]:  # else they warned
                warn(
                    f"{changed} of the estimator cannot be saved; set them again before another "
                    "fit",
                )
            (folder / _MANIFEST).write_text(json.dumps({
                "library": "masamlp",
                "version": __version__,
                "estimator": type(self).__name__,
                "causes": np.asarray(self.causes_).tolist(),
                "settings": settings,
                "ties": self._ties.tolist(),
                "least": self._least.tolist(),
            }, default=_json_default))  # fmt: skip

    @classmethod
    def load_model(cls, path: str | os.PathLike[str]) -> CompetingRisks:
        def read(stored: dict[str, Any], folder: Path) -> CompetingRisks:
            if (kind := stored.get("estimator")) != cls.__name__:
                raise ValueError(f"{path} holds a {kind}, not a {cls.__name__}")
            estimators = [
                MasaSurvival.load_model(folder / _folder(cause)) for cause in stored["causes"]
            ]
            estimator = clone(estimators[0]).set_params(**stored["settings"])
            model = cls(estimator, stored["causes"])
            model.causes_, model.estimators_ = stored["causes"], estimators
            model._ties, model._least = np.array(stored["ties"]), np.array(stored["least"])
            return model

        return reading(path, read)


def _read(
    y: Any, sample_weight: Any, causes: list[int]
) -> tuple[np.ndarray, np.ndarray | None]:
    y = as_survival_target(y, causes)
    weight = as_sample_weight(sample_weight, len(y))
    used = np.ones(len(y), dtype=bool) if weight is None else weight > 0
    for cause in causes:
        if not (y[used, 1] == cause).any():
            raise ValueError(f"no training row has the event {cause}")
    return y, weight


def _warn_of_rows(y: np.ndarray, weight: np.ndarray | None, causes: list[int]) -> None:
    """What the training rows of all causes together cannot tell."""
    if weight is not None:
        y, weight = y[weight > 0], weight[weight > 0]
    any_event = y[:, 1] != 0  # the number of a cause can be negative
    curve = PopulationCurve.fit(y[:, 0], any_event, None, 1, entry=entries(y))
    warn_of_gaps(curve.gaps, curve.few)
    warn_of_last_events(y, weight)
    counts = {cause: int((y[:, 1] == cause).sum()) for cause in causes}
    if few := [f"{cause} ({n})" for cause, n in counts.items() if n < FEW_EVENTS]:
        warn(
            f"fewer than {FEW_EVENTS} training rows have the event {', '.join(few)}: too few to "
            "learn from the columns who will have it. If you do not need its probability by "
            "itself, give it the number of a cause that is like it",
        )


def _what_chose(est: MasaSurvival) -> dict[str, Any]:
    """The settings that decided which epoch was the best, and that a refit does not repeat."""
    found = {name: getattr(est, name) for name in ("n_epochs", "stop_epoch", "lr_scheduler")}
    found["n_ens"], members, metric = est.n_ens, est.member_params or [], est.eval_metric
    found["the stop_epoch of member_params"] = {
        i: own["stop_epoch"] for i, own in enumerate(members)
        if isinstance(own, dict) and "stop_epoch" in own
    }
    first = metric[0] if isinstance(metric, list | tuple) and len(metric) else metric
    if first is None:
        first = est._default_metric_name()
    elif not isinstance(first, str):  # only the names of functions can be compared
        first = getattr(first, "name", getattr(first, "__name__", type(first).__name__))
    return {**found, "eval_metric": first}


@contextmanager
def _one_of_several(cause: int, folder: Path | None, said: set[str]) -> Iterator[None]:
    """Around the fit of one cause: what was said of all causes together, or while another one
    was trained, is not said again, and an error names the cause."""
    with once(said, f"for the cause {cause}"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", "valid_0 has (no|only) ")
        warnings.filterwarnings("ignore", GAPS)
        warnings.filterwarnings("ignore", LAST_EVENTS)  # other causes count as no event here
        try:
            yield
        except NonFiniteError as err:
            text = f"for the cause {cause}: {err}"
            if folder is not None:
                text += (
                    ". The causes share their settings: another one, such as the learning_rate, "
                    "trains all of them anew and needs a new checkpoint_dir"
                )
            raise NonFiniteError(text) from err


def _folder(cause: float) -> str:
    return f"cause{int(cause) if cause == int(cause) else cause}"


def _of_cause(
    k: int,
    cause: int,
    init_model: CompetingRisks | None,
    checkpoint_dir: str | os.PathLike[str] | None,
) -> dict[str, Any]:
    folder = None if checkpoint_dir is None else Path(checkpoint_dir) / _folder(cause)
    start = None if init_model is None else init_model.estimators_[k]
    return {"init_model": start, "checkpoint_dir": folder}


def _epochs(est: MasaSurvival, ran: dict[int, int]) -> tuple[int, int]:
    """How many epochs all members got, and how many they were to get. ``ran`` has those of
    which a callback knows, which goes on for a member as long as the others do."""
    got = planned = 0
    for member, own in enumerate(est.member_params or [{}] * est.n_ens):
        stop = own.get("stop_epoch", est.stop_epoch)
        plan = est.n_epochs if stop is None else stop
        if (done := ran.get(member)) is None:  # it was all in a checkpoint, with its scores
            for scores in est.member_evals_results_[member].get("valid_0", {}).values():
                done = (len(scores) - 1) * est.eval_every + 1
            done = plan if done is None else done
        got, planned = got + min(done, plan), planned + plan
    return got, planned


def _noting_stops(callback: Callable, stopped: list[int]) -> Callable:
    def call(info: EpochInfo) -> None:
        def stop() -> None:
            stopped.extend(info.members)
            info.stop()

        callback(replace(info, stop=stop))

    return call


def _only(y: np.ndarray, cause: float) -> np.ndarray:
    """The rows that ended by another cause as censored, in the order that ``fit`` reads."""
    time, event, *start = y.T
    return np.column_stack([*start, time, event == cause])


def _least_left(
    y: np.ndarray, weight: np.ndarray | None, causes: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The times at which rows had events of several causes, and the share of the rows there
    that is left at least. The curve of one cause never takes all, because half a row outlives
    its last event. Together the causes could, so the same is true for them here."""
    time, event, *start = y.T
    weight = np.ones(len(y)) if weight is None else weight.astype(np.float64)
    half = 0.5 * weight[weight > 0].mean()
    times, place = np.unique(time, return_inverse=True)
    died = np.stack([np.bincount(place, weight * (event == c), len(times)) for c in causes])
    at_risk = np.cumsum(np.bincount(place, weight, len(times))[::-1])[::-1]
    if start:
        entered = np.where(start[0] > 0, start[0], -np.inf)
        order = np.argsort(entered)
        later = np.r_[np.cumsum(weight[order][::-1])[::-1], 0.0]
        at_risk = at_risk - later[np.searchsorted(entered[order], times)]
    tied = (died > 0).sum(axis=0) > 1
    at_risk, left = at_risk[tied], (at_risk - died.sum(axis=0))[tied]
    left = np.where(left < 2e-9 * half, half, np.minimum(left, half))
    return times[tied], left / (at_risk + half)
