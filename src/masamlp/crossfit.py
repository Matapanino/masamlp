"""Fit one estimator per fold, each with the rows it holds out as ``eval_set``."""

from __future__ import annotations

import os
import re
import uuid
import warnings
from collections.abc import Callable, Iterable
from datetime import date
from functools import partial
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
)
from sklearn.base import clone, is_classifier
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    check_cv,
)
from sklearn.utils.metaestimators import available_if

from masamlp.competing import CompetingRisks
from masamlp.core.checkpoint import AnotherFit
from masamlp.core.metrics import NonFiniteError
from masamlp.mean import _FittedPredictions
from masamlp.realpack import _RealPack
from masamlp.sklearn import (
    BaseMasaModel,
    _as_the_preprocessing_reads,
    _score_weight,
    _stratified_draw,
    _uneven,
)
from masamlp.survival import GAPS, MasaSurvival
from masamlp.treemix import _TreeMix
from masamlp.utils.notices import once, unrepeated, validation_rows, warn
from masamlp.utils.random import as_seed
from masamlp.utils.validation import (
    as_sample_weight,
    as_table,
    check_consistent_length,
    check_index_order,
    check_mask,
    check_rows,
    check_survival_answers,
    check_target_column,
)

Splits = list[tuple[np.ndarray, np.ndarray]]
_NEVER = np.iinfo(np.int64).max  # the day of a target that is not complete yet


class CrossFitted(_FittedPredictions):
    """What :func:`cross_fit` returns: the fitted estimators and their out-of-fold predictions.

    Attributes:
        estimators_: One fitted estimator per fold.
        splits_: One pair of row numbers per fold, ``(train, held_out)``.
        oof_prediction_: For every row of ``X`` the prediction of the estimator that held it
            out, or the mean if several did; NaN if none did. Class probabilities
            ``(n, n_classes)`` for a classifier. For a ``MasaSurvival`` the risk: the probability
            of the event, averaged over its ``times``. Without these all ``estimators_`` get the
            same, which the rows on both sides of every fold reached.
        oof_score_: Their score by the first metric of the estimator, over all rows that were
            held out and have a weight. For a ``MasaSurvival`` the mean of ``fold_scores_``,
            weighted by these rows.
        fold_scores_: The score of every estimator on the rows that it held out, by the same
            metric; NaN where it is undefined, as an AUC of rows of a single class. Those of a
            ``MasaSurvival`` cannot be compared with each other, only with those of another one
            in the same folds.
        classes_: The classes, for a classifier.
    """

    estimators_: list[Any]
    splits_: list[tuple[np.ndarray, np.ndarray]]
    oof_prediction_: np.ndarray
    oof_score_: float
    fold_scores_: np.ndarray

    @property
    def _first(self):
        return self.estimators_[0]

    @available_if(lambda self: hasattr(self, "classes_"))
    def predict_proba(self, X: Any) -> np.ndarray:
        """The mean of the class probabilities of all estimators."""
        with unrepeated():
            return np.mean([est.predict_proba(X) for est in self.estimators_], axis=0)

    def predict(self, X: Any) -> np.ndarray:
        """The mean of the predictions of all estimators, or the class that is most probable
        by the mean of their probabilities."""
        if hasattr(self, "classes_"):
            return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        with unrepeated():
            return np.mean([est.predict(X) for est in self.estimators_], axis=0)

    def out_of_fold(self, predict: Callable[[Any, np.ndarray], Any]) -> np.ndarray:
        """Any other out-of-fold prediction, one for every row of ``X``, as
        ``oof_prediction_``. ``predict(estimator, rows)`` gets each of ``estimators_`` with the
        numbers of the rows that it held out, and returns an array with one entry for each of
        them. For the survival curves of a ``MasaSurvival``::

            fitted.out_of_fold(lambda est, rows: est.predict_survival_function(X[rows], times))

        With a DataFrame ``X``, take ``X.iloc[rows]``."""
        parts = []
        for est, (_, held) in zip(self.estimators_, self.splits_, strict=True):
            with validation_rows():
                parts.append(np.asarray(predict(est, held)))
            if parts[-1].shape[:1] != (len(held),):
                raise ValueError(
                    f"predict was asked about {len(held)} rows and returned an array of the "
                    f"shape {parts[-1].shape}"
                )
        return _mean_of_folds(parts, self.splits_, len(self.oof_prediction_))


def _mean_of_folds(parts: list[np.ndarray], splits: Splits, n_rows: int) -> np.ndarray:
    """The mean over the folds that held a row out, and NaN if none did."""
    total, count = np.zeros((n_rows, *parts[0].shape[1:])), np.zeros(n_rows)
    for part, (_, held) in zip(parts, splits, strict=True):
        total[held] += part
        count[held] += 1
    with np.errstate(invalid="ignore"):
        return total / count.reshape(-1, *[1] * (total.ndim - 1))


def cross_fit(
    estimator: Any,
    X: Any,
    y: Any,
    *,
    sample_weight: Any = None,
    cv: int | Any = 5,
    groups: Any = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
    **fit_params: Any,
) -> CrossFitted:
    """Fit a clone of ``estimator`` per fold and predict the rows that each fold holds out.

    The held-out rows are the ``eval_set`` of the fit, so ``restore_best`` and
    ``early_stopping_rounds`` choose an epoch on other rows in every fold. With a number for
    ``cv``, every row trains all estimators but one. Preprocessing, target scale and, for the
    models that answer from training rows, the rows they keep all belong to the fold.

    The out-of-fold predictions are for blending, calibration, thresholds and scores. With
    ``restore_best`` or ``early_stopping_rounds`` the epoch was chosen on the same rows, and with
    ``snapshots`` the weights of several epochs, which makes them slightly optimistic, more so
    the fewer rows a fold holds out. They are clean without these, or if the estimator has a
    ``validation_fraction``: every fold then sets this share of its training rows aside to choose
    on, which do not train it. These are drawn from all of its days: if rows of neighboring days
    are alike, such as those of one customer, they choose too late an epoch, and with the folds
    of :func:`time_folds` a fixed ``stop_epoch`` is better.

    Two things make the predictions far too good: rows in time order with a number for ``cv``,
    because the folds then learn from later rows (take :func:`time_folds` for these; what a
    ``MasaSurvival`` needs besides is in docs/survival.md), and a column of ``X`` made from the
    targets of all rows, such as a mean per category. Make it for each fold, from its training
    rows alone, and fit the folds one by one, with ``cv=[(train, held_out)]``.

    Args:
        estimator: ``MasaClassifier``, ``MasaRegressor``, ``MasaSurvival`` or a subclass of
            them, such as ``MasaClassifier(**realmlp_td_params(...), restore_best=True)``. It is
            not changed.
        X: All rows, as for ``fit``.
        y: Their targets. A classifier needs hard labels in a vector. They may be missing for
            rows that no fold uses.
        sample_weight: Optional weights for training, epoch selection and the fold and
            out-of-fold scores. Survival uses weights only for training. For other tasks,
            if a metric lacks a ``sample_weight`` keyword, a warning is given and all metrics
            score without weights. Rows of weight 0 are predicted but never scored.
        cv: The number of folds: shuffled, and stratified by class for a classifier or by event
            for a ``MasaSurvival``. For equal ``y`` and ``groups`` all classifiers get the same
            folds, and all regressors do, whatever their settings. Or a splitter of
            scikit-learn, which gets the events of a ``MasaSurvival`` as its ``y``, or one of
            your own, whose ``split`` gets ``y`` and ``groups`` as you gave them. Or an iterable of
            ``(train, held_out)`` row numbers (positions, not labels of an index), such as the
            ``splits_`` of an earlier call: a blend of a classifier with a regressor, or of
            other targets, needs those.
        groups: Optional group of every row. No group may be on both sides of a fold. A number
            of folds keeps them together; for a regression, those folds are not shuffled. A
            ``validation_fraction`` is then one of the groups, where a group counts as the rarest
            class that it has.
        checkpoint_dir: Optional folder, in which every fold gets one of its own. The same
            call continues where it was interrupted. A splitter without a seed then goes on
            with the folds of the first call, and a warning says so; an iterable has to give
            the same folds again. For one run at a time: two in one folder overwrite each
            other's checkpoints, or stop each other.
        **fit_params: Further arguments of ``fit``, the same for all folds. An ``init_model``
            that has seen the rows makes the out-of-fold predictions too good. A callback that
            remembers something has to start afresh at epoch 0. Its ``info.stop()`` ends the
            training of one network, or of those that train together, not of the folds after
            it: past a deadline, each of these would stop after its first epoch. To interrupt
            the whole call, raise an exception in the callback, and continue from the
            ``checkpoint_dir`` with the same call, which trains the epochs since the last
            checkpoint again. Such a call also trains networks further that ``info.stop()``
            had ended, but not those of ``early_stopping_rounds``.

    The members of fold ``i`` get the seeds that follow those of fold ``i - 1``, without those
    that ``member_params`` gives to members of its own.
    """
    if isinstance(estimator, _RealPack):
        raise TypeError(
            "cross_fit does not take a RealPack, whose members would be chosen on the rows "
            "that are predicted; search on one split, then cross_fit the settings it found"
        )
    if isinstance(estimator, CompetingRisks):
        raise TypeError(
            "cross_fit does not take a CompetingRisks. Fit it one fold after the other, each with "
            "an eval_set of the rows that it holds out, as docs/survival.md shows"
        )
    if isinstance(estimator, _TreeMix):
        raise TypeError(
            "cross_fit does not take a TreeMix, which in the end trains on its eval_set too. Set "
            "validation_fraction=0.25 and use cross_val_predict of scikit-learn"
        )
    if not isinstance(estimator, BaseMasaModel):
        raise TypeError(f"cross_fit needs a masamlp estimator, got {type(estimator).__name__}")
    if getattr(estimator, "validation_folds", None) is not None:
        raise ValueError("cross_fit draws its own folds; use validation_folds=None")
    if "eval_set" in fit_params:
        raise TypeError("cross_fit makes the eval_set of every fold itself")
    start = fit_params.get("init_model")
    if start is not None:
        estimator._check_init_model(start)
    check_rows(X)
    check_index_order(
        X, y, sample_weight, groups=groups, survival=isinstance(estimator, MasaSurvival)
    )
    X = as_table(X, same_values=start is None or start.preprocessor_.same_values_)
    given, (y, missing) = (y, groups), _read_target(estimator, y)
    if isinstance(estimator, MasaSurvival):
        check_survival_answers(X, y, sample_weight)
    X = X if isinstance(X, pd.DataFrame) else _as_the_preprocessing_reads(X, start)
    check_consistent_length(len(X), y)
    weight = as_sample_weight(sample_weight, len(y))
    if not isinstance(estimator, MasaSurvival):
        checked = weight
        if len(missing):
            checked = np.ones(len(y)) if weight is None else weight.copy()
            checked[missing] = 0
        check_target_column(X, given[0], checked, classifier=is_classifier(estimator))
    classes = None
    if is_classifier(estimator):
        if y.ndim != 1 or (np.issubdtype(y.dtype, np.floating) and np.any(y != np.floor(y))):
            raise ValueError("cross_fit needs a vector of hard class labels")
        classes = np.unique(y)
    if groups is not None:
        if len(groups) != len(y):
            raise ValueError(f"groups has {len(groups)} entries for {len(y)} rows")
        # Before a list of strings turns a missing one into the string "nan".
        if len(none := np.flatnonzero(pd.isna(np.asarray(groups, dtype=object)))):
            raise ValueError(f"row {none[0]} is without a group; give such rows one of their own")
        groups = np.asarray(groups)
    if isinstance(cv, Iterable):
        cv = check_cv(list(cv))  # a generator gives its folds only once
    labels = estimator._strata(y) if classes is None else np.searchsorted(classes, y)
    stratified = classes is not None or len(np.unique(labels)) > 1
    if isinstance(cv, int | np.integer) or type(cv).__module__.startswith("sklearn."):
        # It does not take labels of every type, and fit does.
        given = labels if stratified else y, groups
    split = partial(_splits, cv, X, *given, stratified)
    splits = split()
    if isinstance(cv, int | np.integer):
        split = None  # a second call gives the same
    folds = None if checkpoint_dir is None else Path(checkpoint_dir) / "folds.npz"
    if folds is not None:
        splits = _first_splits(folds, splits, split, len(y))
    seeds, own = _seeds(estimator, len(splits)), None
    aside = estimator.validation_fraction is not None and estimator._selects_epoch()
    if aside:
        estimator._check_validation_fraction()
        if folds is not None and seeds is None:
            raise ValueError(
                "checkpoint_dir with validation_fraction needs a random_state: without one, every "
                "call sets other rows aside"
            )
    scoring = estimator._held_out_weights(sample_weight)
    while splits is not own:  # again if another process was first to begin, with other folds
        own = splits
        _check_splits(own, weight, groups, len(y), missing)
        fits = own
        if aside:
            fits = [
                _set_aside(estimator, y, labels, weight, groups, train, seeds and seeds[i])
                for i, (train, _) in enumerate(own)
            ]
        _check_fits(fits, estimator, y, weight, classes, start, groups, scoring)
        learned = [(train, held) for (train, _), (_, held) in zip(fits, own, strict=True)]
        there = np.ones(len(y)) if weight is None else weight.copy()
        there[missing] = 0
        times = estimator._common_times(y, there, learned)
        if folds is not None:
            _keep_splits(folds, own, len(y))
            splits = _first_splits(folds, own, split, len(y))
    if groups is None and (
        parts := estimator._apart((y[train], y[held]) for train, held in splits)
    ):
        warn(
            f"{parts}, the folds put some of them on both sides, and the scores are too good: "
            "give the subject of every row as groups",
        )

    take = X.iloc if isinstance(X, pd.DataFrame) else X
    fitted = CrossFitted()
    estimators, preds, scores = [None] * len(splits), [None] * len(splits), np.empty(len(splits))
    folders, order, done, said = None, range(len(splits)), [], set()
    if checkpoint_dir is not None:
        folders = [Path(checkpoint_dir) / f"fold{i}" for i in order]
        # Without the file of folds, a fold that has a checkpoint finds out before anything is
        # trained whether its rows are the same.
        begun = [any(folder.glob("member*.pt")) for folder in folders]
        order = sorted(order, key=lambda i: not begun[i])
    for i in order:
        (train, chosen), (_, held) = fits[i], splits[i]
        est = estimators[i] = clone(estimator)
        if seeds is not None:
            est.set_params(random_state=seeds[i])
        if times is not None:
            est.set_params(times=times.tolist())
        if weight is not None:
            chosen = chosen[weight[chosen] > 0]
        valid = (take[chosen], est._as_given(y[chosen]))
        we = _score_weight(scoring, chosen)
        extra = dict(fit_params)
        if folders is not None:
            extra["checkpoint_dir"] = folders[i]
        try:
            with once(said, f"fold {i}"), warnings.catch_warnings():
                warnings.filterwarnings("ignore", "valid_0 has (no|only) ")  # said above
                warnings.filterwarnings("ignore", GAPS)
                est.fit(
                    take[train], est._as_given(y[train]), None if weight is None else weight[train],
                    eval_set=[valid if we is None else (*valid, we)], **extra,
                )
        except NonFiniteError as err:
            raise NonFiniteError(f"fold {i}: {err}") from err
        except AnotherFit as err:
            advice = "All folds have to be of one call: to"
            if done:  # it had the same rows and settings, as far as these can be compared
                advice = (
                    f"Fold {done[-1]} still fits. So if nothing but the data was changed, delete "
                    f"only {folders[i]}. To"
                )
            raise ValueError(
                f"fold {i}: {err}. {advice} begin anew, delete folds.npz and fold0, fold1 and so "
                f"on in {checkpoint_dir}"
            ) from err
        done.append(i)
        with once(said, f"fold {i}"), validation_rows():
            pred = est.predict(take[held]) if classes is None else est.predict_proba(take[held])
        preds[i] = pred
        scored = slice(None) if weight is None else weight[held] > 0
        rows = held[scored]
        with once(said, f"fold {i}"), validation_rows():
            scores[i] = est._score_rows(
                take[rows], _targets(est, y, rows), pred[scored], _score_weight(scoring, rows)
            )

    fitted.estimators_, fitted.splits_, fitted.fold_scores_ = estimators, splits, scores
    fitted.oof_prediction_ = _mean_of_folds(preds, splits, len(y))
    if classes is not None:
        fitted.classes_ = estimators[0].classes_
    counts = np.ones(len(y), dtype=bool) if weight is None else weight > 0
    if times is None:
        rows = np.unique(np.concatenate([held for _, held in splits]))
        rows = rows[counts[rows]]
        pred = fitted.oof_prediction_[rows].astype(preds[0].dtype)
        fitted.oof_score_ = estimators[0]._score_rows(
            take[rows], y[rows], pred, _score_weight(scoring, rows)
        )
    else:  # each fit has its own curve of the training rows
        sizes = [counts[held].sum() for _, held in splits]
        fitted.oof_score_ = float(np.average(scores, weights=sizes))
    return fitted


def time_folds(
    time: Any,
    *,
    test_days: int,
    known: Any = None,
    as_of: Any = None,
    gap: int = 0,
    n_splits: int = 5,
) -> Splits:
    """Folds for the ``cv`` of :func:`cross_fit` that learn only from what was known before.

    Each fold holds out the rows of ``test_days`` days, one after the other, and learns from all
    rows whose target was complete ``gap`` days before the first of them. The last fold holds
    out the last days, those before it the days before.

    Args:
        time: The day of every row, in any order: dates, whose time of day does not count, or
            whole numbers, which may just as well count weeks. Several rows may have the same.
        test_days: How many days there are from the first one that a model predicts to the last:
            7 if you train every Sunday and predict each day of the week, and also if you train
            every day and predict each of the next 7 days. How far a target looks ahead of its
            row does not belong here but into ``known``.
        known: The day on which the target of a row is complete. For the sales of the next 7
            days, the last of these. For whether something happens within 30 days, the end of
            the 30, also where it happened sooner. Missing where it is not complete yet and
            nobody knows when it will be: do not leave such rows out, or the rest of their day
            would stand for all of it. But one such row ends the folds at its day, so a target
            with an end is better: whether an invoice is paid within 30 days, not when it is.
            By default the day of the row itself.
        as_of: The day of the table: the last one that the targets have seen, also if you train
            later. Needed with ``known``. No fold holds out rows from the first day on that
            still had a row with a later ``known``: the others of such a day are not like all of
            it, because they were complete sooner.
        gap: How many days lie between ``as_of`` and the first day that you predict: 0 if that
            is the next, -1 if it is the day ``as_of`` itself, for a target that looks ahead.
        n_splits: The number of folds. There are fewer, with a warning, if the first ones would
            learn from fewer rows than they hold out.

    Returns:
        A list of ``(train, held_out)`` row numbers, the earliest fold first.
    """
    whole = ("test_days", test_days, 1), ("gap", gap, -1), ("n_splits", n_splits, 1)
    for name, value, least in whole:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
            raise ValueError(f"{name} must be a whole number, at least {least}, got {value!r}")
    time, dates, zone = _as_days(time, "time")
    if known is None:
        known = time
    else:
        if as_of is None:
            raise ValueError(
                "known needs as_of, the last day that the targets have seen: a row that was not "
                "complete by then must not count"
            )
        known, same, _ = _as_days(known, "known", zone, missing=True)
        if same != dates:
            raise ValueError("time and known must both be dates or both be numbers")
        if len(known) != len(time):
            raise ValueError(f"known has {len(known)} values, but time has {len(time)}")
        if (early := known < time).any():
            raise ValueError(f"known of row {early.argmax()} is before its time")
    days = time  # that a fold may hold out

    def name_of(day: int) -> str:
        return str(np.datetime64(int(day), "D") if dates else day)

    if as_of is not None:
        [last], same, _ = _as_days([as_of], "as_of", zone)
        if same != dates:
            raise ValueError("time and as_of must both be dates or both be numbers")
        if (open_ := known > last).any():
            first = time[open_].min()  # the first day that no fold may hold out
            row = np.flatnonzero(open_ & (time == first))[0]
            reason = (
                f"the target of row {row}, of day {name_of(first)}, was not complete on "
                f"{name_of(last)}"
            )
            advice = (
                "If few rows are late, give the target an end, such as whether it happens within "
                "30 days, where known is 30 days after each row. Leave out only rows of a kind "
                "that you will not predict, like those of a shop that closed"
            )
            days = time[time < first]
            if len(days) == 0:
                raise ValueError(f"no fold: {reason}, and no row is of a day before it. {advice}")
            late = open_[time >= first]
            if not late.all() and time[~open_].max() - first >= test_days - 1:
                warn(
                    f"no fold holds out day {name_of(first)} or a later one: {reason}, and neither "
                    f"were those of {late.sum() - 1} others of the {len(late)} rows from that day "
                    f"on. {advice}"
                )

    folds: Splits = []
    end = days.max() + 1  # the day after a window
    while len(folds) < n_splits:
        begin = end - test_days
        held = np.flatnonzero((time >= begin) & (time < end))
        first = time[held].min()
        train = np.flatnonzero((known < first - gap) & (time < begin))
        if len(train) < len(held):  # and those before have still less
            reason = (
                f"before day {name_of(first - gap)} the targets of {len(train)} rows were "
                f"complete, and a fold needs as many as it holds out, {len(held)}"
            )
            if not folds:
                raise ValueError(
                    f"no fold: {reason}. Take smaller test_days, a target that is complete "
                    "sooner, or a table of more days"
                )
            warn(f"{len(folds)} of {n_splits} folds: {reason}")
            break
        folds.append((train, held))
        before = time[time < begin]
        if len(before) == 0:  # rows that were complete before their day: there are none
            break
        # Past windows without rows.
        end = begin - (begin - 1 - before.max()) // test_days * test_days
    return folds[::-1]


def _as_days(
    values: Any, name: str, zone: Any = None, missing: bool = False
) -> tuple[np.ndarray, bool, Any]:
    """Whole numbers that count days, the largest one for a value that is ``missing``. Whether
    the values were dates, and their time zone. The days are those of ``zone``."""
    if not isinstance(values, pd.Series | pd.Index):
        values = pd.Series(values)
    days = pd.Series(values).reset_index(drop=True)
    gone = days.isna().to_numpy()
    if is_object_dtype(days) and all(isinstance(day, date) for day in days[~gone]):
        days = pd.to_datetime(days)
    found = None
    if is_datetime64_any_dtype(days):
        own = days.dt.tz
        if own is not None:
            days = (days if zone is None else days.dt.tz_convert(zone)).dt.tz_localize(None)
        found = days.to_numpy().astype("datetime64[D]").astype(np.int64), True, own
    elif is_numeric_dtype(days) and not is_bool_dtype(days):
        numbers = days.to_numpy(dtype=np.float64, na_value=np.nan)
        there = numbers[~gone]
        if np.isfinite(there).all() and (there == np.floor(there)).all():
            if _are_written_dates(there) or np.abs(there).max(initial=0) > 4e6:
                raise ValueError(
                    f"{name} does not count days: the day after {there.max():.0f} is not "
                    f"{there.max() + 1:.0f}. Turn it into dates with pd.to_datetime, for 20240131 "
                    'pd.to_datetime(day.astype(str), format="%Y%m%d")'
                )
            found = np.where(gone, 0, numbers).astype(np.int64), False, None
    if found is None or (gone.any() and not missing):
        raise ValueError(
            f"{name} must hold dates or whole numbers, and no missing values. pd.to_datetime makes "
            "dates of text"
        )
    found[0][gone] = _NEVER
    return found


def _are_written_dates(numbers: np.ndarray) -> bool:
    """202401 or 2401 (a month or week), 2024031, 240131 or 20241 (a quarter) instead of a count of
    days, which goes wrong from one year or month to the next. Counts have numbers there that
    are none of these."""

    def all_in(part: np.ndarray, first: int, last: int) -> bool:
        return bool(((part >= first) & (part <= last)).all())

    if len(numbers) == 0:
        return False
    short, long, quarter = numbers // 100, numbers // 1000, numbers % 10
    return (
        (np.ptp(short) > 0 and all_in(short, 1900, 2199) and all_in(numbers % 100, 1, 53))
        or (np.ptp(long) > 0 and all_in(long, 1900, 2199) and all_in(numbers % 1000, 1, 366))
        or (np.ptp(short) > 0 and all_in(numbers, 10101, 991231)
            and all_in(short % 100, 1, 12) and all_in(numbers % 100, 1, 31))
        or (np.ptp(short) > 0 and all_in(short, 1, 99) and all_in(numbers % 100, 1, 53))
        or (all_in(numbers // 10, 1900, 2199) and all_in(quarter, 1, 4) and {1, 4} <= {*quarter})
    )


def _seeds(estimator: BaseMasaModel, n_folds: int) -> list[int] | None:
    """One ``random_state`` per fold, so that no two members are the same network."""
    if (seed := as_seed(estimator.random_state)) is None:
        return None
    members = estimator.member_params or [{}] * estimator.n_ens
    taken = {member["random_state"] for member in members if "random_state" in member}
    follow = [j for j, member in enumerate(members) if "random_state" not in member]
    seeds = []
    for _ in range(n_folds):
        while any(seed + j in taken for j in follow):
            seed += 1
        seeds.append(seed)
        seed += estimator.n_ens
    return seeds


def _splits(cv: Any, X: Any, y: Any, groups: Any, stratified: bool) -> Splits:
    numbered = not isinstance(X, pd.DataFrame) or X.index.equals(pd.RangeIndex(len(X)))
    if isinstance(cv, int | np.integer):
        # One seed for all, so that the predictions of several estimators can be blended and
        # their scores compared fold by fold.
        if groups is None:
            kind = StratifiedKFold if stratified else KFold
            cv = kind(cv, shuffle=True, random_state=0)
        elif stratified:  # shuffled, scikit-learn before 1.8 mixes up the groups' classes
            cv = StratifiedGroupKFold(cv)
        else:
            cv = GroupKFold(cv)
    splits = []
    for i, fold in enumerate(cv.split(X, y, groups)):
        if not numbered and any(isinstance(rows, pd.Index) for rows in fold):
            raise ValueError(
                f"fold {i} holds a pandas Index. cv has to give row numbers, and these may be "
                "labels of the index of X, for which `X.index.get_indexer(labels)` finds the row "
                "numbers if no label occurs twice. If they are row numbers, give `rows.to_numpy()`"
            )
        train, held = fold
        splits.append((np.asarray(train), np.asarray(held)))
    return splits


def _first_splits(
    path: Path, splits: Splits, split: Callable[[], Splits] | None, n_rows: int
) -> Splits:
    """The folds that the run in this folder began with. A splitter without a seed goes on with
    them; whatever gives the same folds on every call (``split`` is None if that is known) has
    to give those."""
    if not path.exists():
        return splits  # next to checkpoints, the first fit finds out whether they are the same
    try:
        with np.load(path) as kept:
            first = [(kept[f"a{i}"], kept[f"b{i}"]) for i in range(len(kept.files) // 2)]
            fits = len(first) == len(splits) and int(kept["n_rows"]) == n_rows
    except Exception as err:  # its type depends on what is damaged
        if isinstance(err, MemoryError) or (isinstance(err, OSError) and err.errno is not None):
            raise  # such as a missing permission
        raise ValueError(
            f"{path} is damaged. Delete it; the same call then goes on, unless its cv gives "
            "other folds every time"
        ) from err
    if _same(first, splits):
        return splits
    if fits and split is not None and _random(splits, split):
        warn(
            f"cv gives other folds on every call; cross_fit goes on with those in {path}. A "
            "changed cv, or changed groups, need another folder: here they change nothing",
        )
        return first
    if _has_checkpoints(path.parent):
        raise ValueError(
            f"{path.parent} holds the checkpoints of a call with other folds. Use another folder; "
            "or continue that call with a cv that gives its folds again, such as a list or a "
            f"splitter with a seed. This reads its folds: `f = np.load({str(path)!r}); "
            "cv = [(f[f'a{i}'], f[f'b{i}']) for i in range(len(f.files) // 2)]`"
        )
    # Its run may be in the first epoch, before the first checkpoint.
    raise ValueError(
        f"another call has begun with other folds in this folder. Use another one; or, as nothing "
        f"was finished on the folds in {path}, delete it if no run uses it"
    )


def _keep_splits(path: Path, splits: Splits, n_rows: int) -> None:
    """Write the folds of a run that begins, unless another process was first. Checkpoints
    without a file of folds stay so: the fits compare their rows, and may refuse these."""
    if path.exists() or _has_checkpoints(path.parent):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {f"a{i}": s[0] for i, s in enumerate(splits)}
    rows |= {f"b{i}": s[1] for i, s in enumerate(splits)}
    own = path.with_name(f"folds-{uuid.uuid4().hex}.tmp")
    with open(own, "wb") as file:
        np.savez_compressed(file, n_rows=n_rows, **rows)
        file.flush()
        os.fsync(file.fileno())  # on disk before it gets its name
    try:
        os.link(own, path)  # unlike a replacement, this fails if the file is there
    except FileExistsError:
        pass
    except OSError:  # a file system without links
        if not path.exists():
            os.replace(own, path)
    own.unlink(missing_ok=True)


def _random(splits: Splits, split: Callable[[], Splits]) -> bool:
    """Whether another call gives other folds. If there are few ways to draw them, some calls
    give the same by chance."""
    return any(not _same(splits, split()) for _ in range(20))


def _has_checkpoints(folder: Path) -> bool:
    return any(folder.glob("fold*/*.pt"))


def _same(ones: Splits, others: Splits) -> bool:
    return len(ones) == len(others) and all(
        np.array_equal(one[0], other[0]) and np.array_equal(one[1], other[1])
        for one, other in zip(ones, others, strict=True)
    )


def _check_splits(
    splits: Splits,
    weight: np.ndarray | None,
    groups: np.ndarray | None,
    n_rows: int,
    missing: np.ndarray,
) -> None:
    if not splits:
        raise ValueError("cv gives no folds")
    for i, (train, held) in enumerate(splits):
        for rows in (train, held):
            if len(rows) and (
                rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= n_rows
            ):
                raise ValueError(f"fold {i} needs row numbers from 0 to {n_rows - 1}")
        if len(rows := np.intersect1d(np.concatenate((train, held)), missing)):
            raise ValueError(
                f"row {rows[0]} has no target, but fold {i} uses it. The folds of time_folds do "
                "not, if known is missing there, too; for other folds leave such rows out"
            )
        if len(both := np.intersect1d(train, held)):
            raise ValueError(f"fold {i} has {len(both)} rows on both sides")
        if groups is not None and len(both := np.intersect1d(groups[train], groups[held])):
            raise ValueError(
                f"fold {i} has rows of the same group on both sides, such as {both[0]!r}; "
                "use a splitter that reads groups"
            )
        for rows, what in ((train, "trains on"), (held, "holds out")):
            if not (len(rows) if weight is None else (weight[rows] > 0).any()):
                raise ValueError(
                    f"fold {i} {what} no rows" + (" with a weight" if weight is not None else "")
                )


def _set_aside(
    estimator: BaseMasaModel,
    y: np.ndarray,
    labels: np.ndarray,
    weight: np.ndarray | None,
    groups: np.ndarray | None,
    train: np.ndarray,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The rows that a fold trains on without ``validation_fraction`` of them, and these."""
    if groups is not None:
        there = train if weight is None else train[weight[train] > 0]
        kinds, kind, counts = np.unique(labels[there], return_inverse=True, return_counts=True)
        rare_first = np.argsort(counts[kind], kind="stable")
        names, first = np.unique(groups[there[rare_first]], return_index=True)
        size = len(names) - int(np.ceil(estimator.validation_fraction * len(names)))
        kept = _stratified_draw(names, kinds[kind[rare_first[first]]], size, seed, spare_one=True)
        aside = np.isin(groups[train], np.setdiff1d(names, kept))  # not those without weight
        return train[~aside], train[aside]
    own = clone(estimator).set_params(random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # only the indices are needed here
        rest, aside = own._hold_out_indices(
            _targets(own, y, train), None if weight is None else weight[train]
        )
    return train[rest], train[aside]


def _check_fits(
    fits: Splits,
    estimator: BaseMasaModel,
    y: np.ndarray,
    weight: np.ndarray | None,
    classes: np.ndarray | None,
    start: BaseMasaModel | None,
    groups: np.ndarray | None,
    scoring: np.ndarray | None,
) -> None:
    """Find what would stop a later fold, or spoil its predictions, before the first fit. Each
    has the rows to train on and those to choose the epoch on."""
    metrics = estimator.eval_metric
    if isinstance(metrics, list | tuple) and not metrics:
        raise ValueError("cross_fit needs an eval_metric to score the folds with, got none")
    known, few = np.asarray(getattr(start, "classes_", ())).tolist(), {}
    gaps = []  # what the fits would say of times at which few of their rows were watched
    for i, (train, valid) in enumerate(fits):
        if weight is not None:
            train, valid = train[weight[train] > 0], valid[weight[valid] > 0]
        if not len(train):
            raise ValueError(f"fold {i} trains on no rows: validation_fraction takes all groups")
        absent = [] if classes is None else np.setdiff1d(classes, y[train]).tolist()
        if missing := [label for label in absent if label not in known]:
            raise ValueError(
                f"fold {i} has no training rows of the classes {missing}; use fewer folds, or "
                "leave out classes with so few rows"
            )
        est, extra = clone(estimator), {} if start is None else {"init_model": start}
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")  # the fit warns again
            try:
                objective, target = est._setup_target(
                    _targets(est, y, train), None if weight is None else weight[train], **extra
                )
                objective.prepare_target(target)
            except ValueError as err:
                raise ValueError(f"fold {i}: {err}") from err
            first = est._resolve_metrics(objective)[0]
            seen = est._encode_eval_target(_targets(est, y, valid))
            why = est._why_undefined(first, seen, out_dim=objective.out_dim(target))
        gaps += [f"fold {i}: {w.message}" for w in given if re.match(GAPS, str(w.message))]
        if est._selects_epoch():
            if why is not None:
                raise ValueError(
                    f"eval_metric {first.name!r} is undefined on the rows that fold {i} validates "
                    f"on, {why[0]}, so it cannot select the best epoch; {why[1]}, or use other "
                    "folds"
                )
            less = est._too_few(seen, None if groups is None else groups[valid])
            if less := less or _uneven(None if scoring is None else scoring[valid]):
                few[i] = less
    if gaps:
        others = f" ({len(gaps)} of {len(fits)} folds have such times)" if len(gaps) > 1 else ""
        warn(gaps[0] + others)
    if few:
        fold, less = next(iter(few.items()))
        others = f" ({len(few)} of {len(fits)} folds have too few)" if len(few) > 1 else ""
        more = "Raise validation_fraction"
        if estimator.validation_fraction is None:
            more = "Hold out more rows in each fold"
        warn(f"fold {fold} validates on {less}{others}. {more}, or go on with the mean of the "
             "folds, which depends less on each of these choices than one fit does")


def _read_target(estimator: BaseMasaModel, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """The targets, and which rows have none. No fold may use these, but they have a place."""
    check_mask(y)
    table = y if isinstance(y, pd.Series | pd.DataFrame) else np.asarray(y)
    if isinstance(y, tuple) or getattr(table.dtype if table.ndim == 1 else None, "names", None):
        return estimator._read_target(y), np.empty(0, dtype=np.int64)
    # Before a list of strings turns a missing one into the string "nan".
    listed = np.asarray(y, dtype=object) if isinstance(y, list) else table
    gone = np.asarray(pd.isna(listed)).reshape(len(table), -1).any(axis=1)
    if gone.any() and not gone.all():
        rows = np.where(gone, np.flatnonzero(~gone)[0], np.arange(len(table)))
        y = table.iloc[rows] if hasattr(table, "iloc") else table[rows]
    return estimator._read_target(y), np.flatnonzero(gone)


def _targets(estimator: BaseMasaModel, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Those of ``rows``, as ``fit`` reads them, whatever the others are like."""
    return estimator._read_target(estimator._as_given(y[rows]))
