"""Fit one estimator per fold, each with the rows it holds out as ``eval_set``."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    check_cv,
)
from sklearn.utils.metaestimators import available_if

from masamlp.core.metrics import evaluate_metric
from masamlp.data.preprocessing import as_matrix
from masamlp.realpack import _RealPack
from masamlp.sklearn import BaseMasaModel
from masamlp.utils.validation import as_sample_weight, as_target, check_consistent_length


class CrossFitted:
    """What :func:`cross_fit` returns: the fitted estimators and their out-of-fold predictions.

    Attributes:
        estimators_: One fitted estimator per fold.
        splits_: One pair of row numbers per fold, ``(train, held_out)``.
        oof_prediction_: For every row of ``X`` the prediction of the estimator that held it
            out, or the mean if several did; NaN if none did. Class probabilities
            ``(n, n_classes)`` for a classifier.
        oof_score_: Their score by the first metric of the estimator, over all rows that were
            held out and have a weight.
        classes_: The classes, for a classifier.
    """

    estimators_: list[Any]
    splits_: list[tuple[np.ndarray, np.ndarray]]
    oof_prediction_: np.ndarray
    oof_score_: float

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


def cross_fit(
    estimator: Any,
    X: Any,
    y: Any,
    sample_weight: Any = None,
    *,
    cv: int | Any = 5,
    groups: Any = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
    **fit_params: Any,
) -> CrossFitted:
    """Fit a clone of ``estimator`` per fold and predict the rows that each fold holds out.

    The held-out rows are the ``eval_set`` of the fit, so ``restore_best`` and
    ``early_stopping_rounds`` choose an epoch on other rows in every fold, and every row
    trains most of the estimators. Preprocessing, target scale and, for the models that
    answer from training rows, the rows they keep all belong to the fold.

    The out-of-fold predictions are for blending, calibration, thresholds and scores. The
    epoch was chosen on the same rows, which makes them slightly optimistic.

    Args:
        estimator: A masamlp estimator, such as ``MasaClassifier(**realmlp_td_params(...))``.
            It is not changed.
        X: All rows, as for ``fit``.
        y: Their targets. A classifier needs hard labels in a vector.
        sample_weight: Optional weights. A row without weight is predicted, but has no say in
            the choice of the epoch or the score.
        cv: The number of folds, shuffled with the ``random_state`` of the estimator and
            stratified by class for a classifier; or a splitter of scikit-learn, or an
            iterable of ``(train, held_out)`` row numbers.
        groups: Optional group of every row. Rows of a group stay together, if ``cv`` is a
            number or a splitter that reads groups.
        checkpoint_dir: Optional folder, in which every fold gets one of its own. The same
            call continues where it was interrupted.
        **fit_params: Further arguments of ``fit``, the same for all folds. An ``init_model``
            that has seen the rows makes the out-of-fold predictions too good.

    The members of fold ``i`` get the seeds that follow those of fold ``i - 1``.
    """
    if not isinstance(estimator, BaseMasaModel | _RealPack):
        raise TypeError(f"cross_fit needs a masamlp estimator, got {type(estimator).__name__}")
    if "eval_set" in fit_params:
        raise TypeError("cross_fit makes the eval_set of every fold itself")
    y = as_target(y)
    X = X if isinstance(X, pd.DataFrame) else as_matrix(X)
    check_consistent_length(len(X), y)
    weight = as_sample_weight(sample_weight, len(y))
    classes = None
    if is_classifier(estimator):
        if y.ndim != 1 or (np.issubdtype(y.dtype, np.floating) and np.any(y != np.floor(y))):
            raise ValueError("cross_fit needs a vector of hard class labels")
        classes = np.unique(y)
    splits = _splits(cv, estimator.random_state, y, groups, classes is not None)
    for i, (train, _) in enumerate(splits):
        rows = train if weight is None else train[weight[train] > 0]
        if classes is not None and len(missing := np.setdiff1d(classes, y[rows])):
            raise ValueError(
                f"fold {i} has no training rows of the classes {missing.tolist()}; use fewer "
                "folds, or leave out classes with so few rows"
            )

    take = X.iloc if isinstance(X, pd.DataFrame) else X
    members = estimator.n_members if isinstance(estimator, _RealPack) else estimator.n_ens
    fitted = CrossFitted()
    fitted.estimators_, fitted.splits_ = [], splits
    total, count = None, np.zeros(len(y))
    for i, (train, held) in enumerate(splits):
        est = clone(estimator)
        if est.random_state is not None:
            est.set_params(random_state=est.random_state + i * members)
        chosen = held if weight is None else held[weight[held] > 0]
        extra = dict(fit_params)
        if checkpoint_dir is not None:
            extra["checkpoint_dir"] = Path(checkpoint_dir) / f"fold{i}"
        est.fit(
            take[train], y[train], None if weight is None else weight[train],
            eval_set=[(take[chosen], y[chosen])], **extra,
        )
        pred = est.predict(take[held]) if classes is None else est.predict_proba(take[held])
        if total is None:
            total = np.zeros((len(y), *pred.shape[1:]))
        total[held] += pred
        count[held] += 1
        fitted.estimators_.append(est)

    each = count.reshape(-1, *[1] * (total.ndim - 1))
    with np.errstate(invalid="ignore"):
        fitted.oof_prediction_ = total / each  # 0 / 0: held out by no fold
    if classes is not None:
        fitted.classes_ = fitted.estimators_[0].classes_
    fitted.oof_score_ = _score(
        fitted, y, count > 0 if weight is None else (count > 0) & (weight > 0)
    )
    return fitted


def _splits(
    cv: Any, seed: int | None, y: np.ndarray, groups: Any, stratify: bool
) -> list[tuple[np.ndarray, np.ndarray]]:
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError(f"groups has {len(groups)} entries for {len(y)} rows")
    if isinstance(cv, int | np.integer):
        if groups is None:
            kind = StratifiedKFold if stratify else KFold
            cv = kind(cv, shuffle=True, random_state=seed)
        elif stratify:
            cv = StratifiedGroupKFold(cv, shuffle=True, random_state=seed)
        else:
            cv = GroupKFold(cv)
    elif isinstance(cv, Iterable):
        cv = check_cv(cv)
    pairs = cv.split(np.zeros((len(y), 1)), y, groups)
    return [(np.asarray(train), np.asarray(held)) for train, held in pairs]


def _score(fitted: CrossFitted, y: np.ndarray, rows: np.ndarray) -> float:
    """The first metric of the estimator, given what it gets during the fit."""
    est = fitted.estimators_[0]
    est = getattr(est, "estimator_", est)  # the ensemble inside a RealPack
    pred = fitted.oof_prediction_[rows]
    if hasattr(fitted, "classes_") and est.out_dim_ == 1:
        pred = pred[:, 1]
    metric = est._resolve_metrics(est.objective_)[0]
    return evaluate_metric(metric, est._encode_eval_target(y[rows]), pred)
