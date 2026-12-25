"""Fit one estimator per fold, each with the rows it holds out as ``eval_set``."""

from __future__ import annotations

import os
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
from masamlp.data.preprocessing import as_matrix
from masamlp.realpack import _RealPack
from masamlp.sklearn import BaseMasaModel
from masamlp.utils.validation import as_sample_weight, check_consistent_length

Splits = list[tuple[np.ndarray, np.ndarray]]


class CrossFitted:
    """What :func:`cross_fit` returns: the fitted estimators and their out-of-fold predictions.

    Attributes:
        estimators_: One fitted estimator per fold.
        splits_: One pair of row numbers per fold, ``(train, held_out)``.
        oof_prediction_: For every row of ``X`` the prediction of the estimator that held it
            out, or the mean if several did; NaN if none did. Class probabilities
            ``(n, n_classes)`` for a classifier, the risk for a ``MasaSurvival``.
        oof_score_: Their score by the first metric of the estimator, over all rows that were
            held out and have a weight. For a ``MasaSurvival`` the mean of ``fold_scores_``,
            weighted by these rows.
        fold_scores_: The score of every estimator on the rows that it held out, by the same
            metric; NaN where it is undefined, as an AUC of rows of a single class.
        classes_: The classes, for a classifier.
    """

    estimators_: list[Any]
    splits_: list[tuple[np.ndarray, np.ndarray]]
    oof_prediction_: np.ndarray
    oof_score_: float
    fold_scores_: np.ndarray

    @available_if(lambda self: hasattr(self, "classes_"))
    def predict_proba(self, X: Any) -> np.ndarray:
        """The mean of the class probabilities of all estimators."""
        return np.mean([est.predict_proba(X) for est in self.estimators_], axis=0)

    def predict(self, X: Any) -> np.ndarray:
        """The mean of the predictions of all estimators, or the class that is most probable
        by the mean of their probabilities."""
        if hasattr(self, "classes_"):
            return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return np.mean([est.predict(X) for est in self.estimators_], axis=0)

    def out_of_fold(self, predict: Callable[[Any, np.ndarray], Any]) -> np.ndarray:
        """Any other out-of-fold prediction, one for every row of ``X``, as
        ``oof_prediction_``. ``predict(estimator, rows)`` gets each of ``estimators_`` with the
        numbers of the rows that it held out, and returns an array with one entry for each of
        them. For the survival curves of a ``MasaSurvival`` at common times::

            fitted.out_of_fold(lambda est, rows: est.predict_survival_function(X[rows], times))

        With a DataFrame ``X``, take ``X.iloc[rows]``."""
        parts = []
        for est, (_, held) in zip(self.estimators_, self.splits_, strict=True):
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
    ``restore_best`` or ``early_stopping_rounds`` the epoch was chosen on the same rows, which
    makes them slightly optimistic; without them they are clean. Two things make them far too
    good: rows in time order with a number for ``cv``, because the folds then learn from later
    rows (take :func:`time_folds` for these), and a column of ``X`` made from the targets of all
    rows, such as a mean per category. Make it for each fold, from its training rows alone, and
    fit the folds one by one, with ``cv=[(train, held_out)]``.

    Args:
        estimator: ``MasaClassifier``, ``MasaRegressor``, ``MasaSurvival`` or a subclass of
            them, such as ``MasaClassifier(**realmlp_td_params(...), restore_best=True)``. It is
            not changed. Its ``validation_fraction`` is not used.
        X: All rows, as for ``fit``.
        y: Their targets. A classifier needs hard labels in a vector.
        sample_weight: Optional weights for the training. In the choice of the epoch and the
            scores all rows count the same, except those of weight 0, which are predicted but do
            not count.
        cv: The number of folds: shuffled, and stratified by class for a classifier or by event
            for a ``MasaSurvival``. For equal ``y`` and ``groups`` all classifiers get the same
            folds, and all regressors do, whatever their settings. Or a splitter of
            scikit-learn, which gets the events of a ``MasaSurvival`` as its ``y``, or one of
            your own, whose ``split`` gets ``y`` and ``groups`` as you gave them. Or an iterable of
            ``(train, held_out)`` row numbers (positions, not labels of an index), such as the
            ``splits_`` of an earlier call: a blend of a classifier with a regressor, or of
            other targets, needs those.
        groups: Optional group of every row. No group may be on both sides of a fold. A number
            of folds keeps them together; for a regression, those folds are not shuffled.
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
    if not isinstance(estimator, BaseMasaModel):
        raise TypeError(f"cross_fit needs a masamlp estimator, got {type(estimator).__name__}")
    if "eval_set" in fit_params:
        raise TypeError("cross_fit makes the eval_set of every fold itself")
    start = fit_params.get("init_model")
    if start is not None:
        estimator._check_init_model(start)
    given, y = (y, groups), estimator._read_target(y)
    X = X if isinstance(X, pd.DataFrame) else as_matrix(X)
    check_consistent_length(len(X), y)
    weight = as_sample_weight(sample_weight, len(y))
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
    _check_splits(splits, estimator, y, weight, groups, classes, start)
    if folds is not None:
        _keep_splits(folds, splits, len(y))
        splits = _first_splits(folds, splits, split, len(y))  # maybe of another process
    if estimator.validation_fraction is not None:
        warnings.warn(
            "cross_fit does not use validation_fraction: every fold validates on the rows "
            "that it holds out",
            stacklevel=2,
        )
    if groups is None and isinstance(cv, int | np.integer) and (parts := estimator._apart(y)):
        warnings.warn(
            f"{parts}, the folds put some of them on both sides, and the scores are too good: "
            "give the subject of every row as groups",
            stacklevel=2,
        )

    take = X.iloc if isinstance(X, pd.DataFrame) else X
    fitted = CrossFitted()
    estimators, preds, scores = [None] * len(splits), [None] * len(splits), np.empty(len(splits))
    seeds, folders, order = _seeds(estimator, len(splits)), None, range(len(splits))
    done = []
    if checkpoint_dir is not None:
        folders = [Path(checkpoint_dir) / f"fold{i}" for i in order]
        # Without the file of folds, a fold that has a checkpoint finds out before anything is
        # trained whether its rows are the same.
        begun = [any(folder.glob("member*.pt")) for folder in folders]
        order = sorted(order, key=lambda i: not begun[i])
    for i in order:
        train, held = splits[i]
        est = estimators[i] = clone(estimator)
        if seeds is not None:
            est.set_params(random_state=seeds[i])
        chosen = held if weight is None else held[weight[held] > 0]
        extra = dict(fit_params)
        if folders is not None:
            extra["checkpoint_dir"] = folders[i]
        try:
            est.fit(
                take[train], est._as_given(y[train]), None if weight is None else weight[train],
                eval_set=[(take[chosen], est._as_given(y[chosen]))], **extra,
            )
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
        pred = est.predict(take[held]) if classes is None else est.predict_proba(take[held])
        preds[i] = pred
        scored = slice(None) if weight is None else weight[held] > 0
        scores[i] = est._score_rows(take[held[scored]], y[held][scored], pred[scored])

    fitted.estimators_, fitted.splits_, fitted.fold_scores_ = estimators, splits, scores
    fitted.oof_prediction_ = _mean_of_folds(preds, splits, len(y))
    if classes is not None:
        fitted.classes_ = estimators[0].classes_
    counts = np.ones(len(y), dtype=bool) if weight is None else weight > 0
    if estimator._one_scale:
        rows = np.unique(np.concatenate([held for _, held in splits]))
        rows = rows[counts[rows]]
        pred = fitted.oof_prediction_[rows].astype(preds[0].dtype)
        fitted.oof_score_ = estimators[0]._score_rows(take[rows], y[rows], pred)
    else:
        sizes = [counts[held].sum() for _, held in splits]
        fitted.oof_score_ = float(np.average(scores, weights=sizes))
    return fitted


def time_folds(
    time: Any,
    *,
    horizon: int,
    known: Any = None,
    today: Any = None,
    skip: int = 0,
    n_splits: int = 5,
) -> Splits:
    """Folds for the ``cv`` of :func:`cross_fit` that learn only from what was known before.

    Each fold does what you will do today: it holds out ``horizon`` days, one after the other,
    and learns from all rows whose target was complete ``skip`` days before the first of them.
    The last fold holds out the last days, those before it the days before.

    Args:
        time: The day of every row, in any order: dates, whose time of day does not count, or
            whole numbers, which may just as well count weeks. Several rows may have the same.
        horizon: How many days you predict at once, counted by ``time``.
        known: The day on which the target of a row is complete. For the sales of the next 7
            days, the last of these. For whether something happens within 30 days, the end of
            the 30, also where it happened sooner. By default the day of the row itself.
        today: The last day that the targets have seen, which is not the date of the calendar
            if the table was made before. Needed with ``known``. Rows with a later ``known``
            are in no fold, as their targets can still change.
        skip: How many days lie between today and the first day that you predict, 0 if that is
            tomorrow.
        n_splits: The number of folds. There are fewer, with a warning, if the first ones would
            have nothing to learn from.

    Returns:
        A list of ``(train, held_out)`` row numbers, the earliest fold first.
    """
    whole = ("horizon", horizon, 1), ("skip", skip, 0), ("n_splits", n_splits, 1)
    for name, value, least in whole:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
            raise ValueError(f"{name} must be a whole number, at least {least}, got {value!r}")
    time, dates = _as_days(time, "time")
    if known is None:
        known = time
    else:
        if today is None:
            raise ValueError(
                "known needs today, the last day that the targets have seen: a row that was not "
                "complete by then must not count"
            )
        known, same = _as_days(known, "known")
        if same != dates:
            raise ValueError("time and known must both be dates or both be numbers")
        if len(known) != len(time):
            raise ValueError(f"known has {len(known)} values, but time has {len(time)}")
        if (early := known < time).any():
            raise ValueError(f"known of row {early.argmax()} is before its time")
    done = np.ones(len(time), dtype=bool)
    if today is not None:
        [last], same = _as_days([today], "today")
        if same != dates:
            raise ValueError("time and today must both be dates or both be numbers")
        done = known <= last
    if not done.any():
        raise ValueError(f"no row is complete until {today!r}")

    folds: Splits = []
    end = time[done].max() + 1  # the day after a window
    while len(folds) < n_splits:
        begin = end - horizon
        train = np.flatnonzero(known < begin - skip)
        if len(train) == 0:  # and those before have still less
            day = np.datetime64(int(begin - skip), "D") if dates else begin - skip
            reason = f"before day {day} no row was complete, so there are no rows to train on"
            if not folds:
                raise ValueError(f"no fold: {reason}. Take a smaller horizon, or more rows")
            warnings.warn(f"{len(folds)} of {n_splits} folds: {reason}", stacklevel=2)
            break
        folds.append((train, np.flatnonzero(done & (time >= begin) & (time < end))))
        before = time[done & (time < begin)]
        if len(before) == 0:  # rows that were complete before their day: there are none
            break
        end = begin - (begin - 1 - before.max()) // horizon * horizon  # past windows without rows
    return folds[::-1]


def _as_days(values: Any, name: str) -> tuple[np.ndarray, bool]:
    """Whole numbers that count days, and whether the values were dates."""
    if not isinstance(values, pd.Series | pd.Index):
        values = pd.Series(values)
    days = pd.Series(values).reset_index(drop=True)
    if is_object_dtype(days) and all(isinstance(day, date) for day in days):
        days = pd.to_datetime(days)
    if is_datetime64_any_dtype(days) and not days.isna().any():
        if days.dt.tz is not None:
            days = days.dt.tz_localize(None)
        return days.to_numpy().astype("datetime64[D]").astype(np.int64), True
    if is_numeric_dtype(days) and not is_bool_dtype(days):
        numbers = days.to_numpy(dtype=np.float64, na_value=np.nan)
        if (numbers == np.floor(numbers)).all() and np.isfinite(numbers).all():
            return numbers.astype(np.int64), False
    raise ValueError(f"{name} must hold dates or whole numbers, and no missing values")


def _seeds(estimator: BaseMasaModel, n_folds: int) -> list[int] | None:
    """One ``random_state`` per fold, so that no two members are the same network."""
    if (seed := estimator.random_state) is None:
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
        elif stratified:
            cv = StratifiedGroupKFold(cv, shuffle=True, random_state=0)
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
        warnings.warn(
            f"cv gives other folds on every call; cross_fit goes on with those in {path}. A "
            "changed cv, or changed groups, need another folder: here they change nothing",
            stacklevel=3,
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
    estimator: BaseMasaModel,
    y: np.ndarray,
    weight: np.ndarray | None,
    groups: np.ndarray | None,
    classes: np.ndarray | None,
    start: BaseMasaModel | None,
) -> None:
    """Find what would stop a later fold, or spoil its predictions, before the first fit."""
    if not splits:
        raise ValueError("cv gives no folds")
    metrics = estimator.eval_metric
    if isinstance(metrics, list | tuple) and not metrics:
        raise ValueError("cross_fit needs an eval_metric to score the folds with, got none")
    known = np.asarray(getattr(start, "classes_", ())).tolist()
    for i, (train, held) in enumerate(splits):
        for rows in (train, held):
            if len(rows) and (
                rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= len(y)
            ):
                raise ValueError(f"fold {i} needs row numbers from 0 to {len(y) - 1}")
        if len(both := np.intersect1d(train, held)):
            raise ValueError(f"fold {i} has {len(both)} rows on both sides")
        if groups is not None and len(both := np.intersect1d(groups[train], groups[held])):
            raise ValueError(
                f"fold {i} has rows of the same group on both sides, such as {both[0]!r}; "
                "use a splitter that reads groups"
            )
        if weight is not None:
            train, held = train[weight[train] > 0], held[weight[held] > 0]
        for rows, what in ((train, "trains on"), (held, "holds out")):
            if not len(rows):
                raise ValueError(
                    f"fold {i} {what} no rows" + (" with a weight" if weight is not None else "")
                )
        absent = [] if classes is None else np.setdiff1d(classes, y[train]).tolist()
        if missing := [label for label in absent if label not in known]:
            raise ValueError(
                f"fold {i} has no training rows of the classes {missing}; use fewer folds, or "
                "leave out classes with so few rows"
            )
        est, extra = clone(estimator), {} if start is None else {"init_model": start}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the fit warns again
            try:
                objective, target = est._setup_target(
                    y[train], None if weight is None else weight[train], **extra
                )
                objective.prepare_target(target)
            except ValueError as err:
                raise ValueError(f"fold {i}: {err}") from err
            first = est._resolve_metrics(objective)[0]
            seen = est._encode_eval_target(y[held])
            why = est._why_undefined(first, seen, out_dim=objective.out_dim(target))
        if why is not None and est._selects_epoch():
            raise ValueError(
                f"eval_metric {first.name!r} is undefined on the rows that fold {i} holds out, "
                f"{why[0]}, so it cannot select the best epoch; {why[1]}, or use other folds"
            )
