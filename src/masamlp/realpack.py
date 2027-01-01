"""RealPack: train many configurations together, keep the best, refit them.

A thin layer over the estimators. ``fit`` trains ``n_members`` configurations
as one ensemble (``member_params``), selects ``top_k`` of them on a validation
split, and ``refit`` returns an ordinary estimator that trains only the
selected ones on all rows, each for its own selected number of epochs.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.model_selection import ParameterSampler
from sklearn.utils.validation import check_is_fitted

from masamlp.classifier import MasaClassifier
from masamlp.core.callbacks import EpochInfo
from masamlp.core.metrics import evaluate_metric
from masamlp.presets import realmlp_td_params
from masamlp.regressor import MasaRegressor
from masamlp.sklearn import MEMBER_PARAM_KEYS, BaseMasaModel
from masamlp.utils.notices import validation_rows, warn
from masamlp.utils.validation import as_target, eval_target


def realpack_search_space(task: str = "regression") -> dict[str, Any]:
    """Starting distribution around the RealMLP-TD recipe; not a tuned one."""
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'")
    space: dict[str, Any] = {
        "learning_rate": loguniform(0.01, 0.1) if task == "classification"
        else loguniform(0.03, 0.3),
        "weight_decay": [0.0, 0.01, 0.02, 0.05],
        "dropout": [0.05, 0.15, 0.3],
        "sigma": loguniform(0.05, 0.5),
        # Every distinct shape trains in its own group, so keep these few.
        "hidden_sizes": [[256, 256, 256], [512, 512]],
    }
    if task == "classification":
        space["label_smoothing"] = [0.0, 0.05, 0.1]
    return space


class _RealPack(BaseEstimator):
    _task: str

    def __init__(
        self,
        estimator: BaseMasaModel | None = None,
        *,
        n_members: int = 8,
        top_k: int = 4,
        selection: str = "top-k",
        search_space: dict[str, Any] | None = None,
        member_params: list[dict[str, Any]] | None = None,
        random_state: int = 42,
    ) -> None:
        self.estimator = estimator
        self.n_members = n_members
        self.top_k = top_k
        self.selection = selection
        self.search_space = search_space
        self.member_params = member_params
        self.random_state = random_state

    def _template(self) -> BaseMasaModel:
        if self.estimator is not None:
            kind = MasaClassifier if self._task == "classification" else MasaRegressor
            if not isinstance(self.estimator, kind):
                raise TypeError(
                    f"{type(self).__name__} has no kind for {type(self.estimator).__name__}"
                )
            return clone(self.estimator)
        params = {**realmlp_td_params(self._task), "n_epochs": 32, "ens_mode": "vectorized"}
        return (MasaClassifier if self._task == "classification" else MasaRegressor)(**params)

    def _sample(self, template: BaseMasaModel) -> list[dict[str, Any]]:
        """``n_members`` configurations, drawn before anything is trained."""
        if self.member_params is not None:
            if self.search_space is not None:
                raise ValueError("pass member_params or search_space, not both")
            if len(self.member_params) != self.n_members:
                raise ValueError("member_params needs one dict per member (n_members)")
            return copy.deepcopy(self.member_params)
        space = self.search_space
        if space is None:
            if template.model != "realmlp":
                raise ValueError(
                    f"model={template.model!r} has no default search space; "
                    "pass search_space or member_params"
                )
            space = realpack_search_space(self._task)
        if "model_params" in space:
            raise ValueError("name architecture settings directly in search_space")
        draws = list(ParameterSampler(space, self.n_members, random_state=self.random_state))
        if len(draws) < self.n_members:
            raise ValueError(
                f"search_space holds only {len(draws)} combinations for n_members={self.n_members}"
            )
        return [
            {
                **{k: v for k, v in draw.items() if k in MEMBER_PARAM_KEYS},
                "model_params": {k: v for k, v in draw.items() if k not in MEMBER_PARAM_KEYS},
            }
            for draw in draws
        ]

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        eval_set: Any,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        checkpoint_ignore: Sequence[str] = (),
        callbacks: Sequence[Callable[[EpochInfo], Any]] | None = None,
    ) -> _RealPack:
        """Train every configuration and select on ``eval_set``.

        ``eval_set`` is ``(X_valid, y_valid)``, optionally with a third entry
        of row weights, or a list of such tuples, of
        which the first selects. It chooses each member's epoch and the
        members, so its score is optimistic: judge the result on other rows.
        """
        for name in ("n_members", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.top_k > self.n_members:
            raise ValueError("top_k must not exceed n_members")
        if self.selection not in ("top-k", "greedy"):
            raise ValueError(f"selection must be 'top-k' or 'greedy', got {self.selection!r}")
        pairs = [eval_set] if isinstance(eval_set, tuple) else list(eval_set or [])
        if not pairs:
            raise ValueError("eval_set needs at least one (X_valid, y_valid) pair")

        candidates = self._template()
        if candidates.validation_folds is not None:
            raise ValueError("RealPack needs a shared eval_set; use validation_folds=None")
        if candidates.n_epochs < 1:
            raise ValueError("RealPack selects a best epoch, so the estimator needs n_epochs >= 1")
        if candidates.epoch_selection != "member":
            raise ValueError("RealPack ranks members one by one; use epoch_selection='member'")
        members = self._sample(candidates)
        candidates.set_params(
            n_ens=self.n_members,
            member_params=members,
            random_state=self.random_state,
            restore_best=True,  # without patience, members run the whole schedule
        )
        candidates._tolerate_divergence = True
        candidates.fit(
            X, y, sample_weight, eval_set=pairs, checkpoint_dir=checkpoint_dir,
            checkpoint_ignore=checkpoint_ignore, callbacks=callbacks,
        )

        results = candidates._member_results
        rows = candidates.__dict__.pop("_eval_rows")
        del candidates._tolerate_divergence  # a later fit of the estimator is no search
        metric = candidates._resolve_metrics(candidates.objective_)[0]
        sign = 1.0 if metric.minimize else -1.0
        usable = [j for j, r in enumerate(results) if not r.diverged]
        if len(usable) < self.top_k:
            warn(
                f"only {len(usable)} of {self.n_members} members trained without diverging, "
                f"fewer than top_k={self.top_k}: these are taken. Lower learning rates diverge less"
            )
        if self.selection == "top-k":
            chosen = sorted(usable, key=lambda j: (sign * results[j].best_score, j))[: self.top_k]
        else:
            with validation_rows():
                chosen = self._greedy(candidates, pairs[0], metric, sign, usable, rows)

        self.candidates_ = candidates
        self.selected_indices_ = chosen
        self.selection_records_ = [
            {
                "member": j,
                "params": copy.deepcopy(members[j]),
                "random_state": members[j].get(
                    "random_state", None if self.random_state is None else self.random_state + j
                ),
                "epochs": None if r.best_iteration is None else r.best_iteration + 1,
                "metric": metric.name,
                "score": r.best_score,
                "rank": chosen.index(j) + 1 if j in chosen else None,
                "diverged": r.diverged,
            }
            for j, r in enumerate(results)
        ]
        self.estimator_ = _keep_members(candidates, chosen)
        self.n_features_in_ = candidates.n_features_in_
        self.feature_names_in_ = candidates.feature_names_in_
        if hasattr(candidates, "classes_"):
            self.classes_ = candidates.classes_
        return self

    def _greedy(
        self,
        est: BaseMasaModel,
        pair: tuple,
        metric: Any,
        sign: float,
        usable: list[int],
        rows: Any = None,
    ) -> list[int]:
        """Repeatedly add the member that most improves the averaged prediction. ``rows``
        as in ``EvalSet``: a row of the training table does not read its own label."""
        y, weight = eval_target(pair, as_target(pair[1]), 0)
        y_true = est._encode_eval_target(y)
        preds, weights = est._member_averages(pair[0], rows)  # as in predict
        inverse = est._inverse_target() or (lambda p: p)
        chosen: list[int] = []
        for _ in range(min(self.top_k, len(usable))):
            total = sum(weights[j] * preds[j] for j in chosen)
            count = sum(weights[j] for j in chosen)
            chosen.append(
                min(
                    (j for j in usable if j not in chosen),
                    key=lambda j: sign
                    * evaluate_metric(
                        metric, y_true,
                        inverse((total + weights[j] * preds[j]) / (count + weights[j])), weight,
                    ),
                )
            )
        return chosen

    def refit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        checkpoint_ignore: Sequence[str] = (),
    ) -> BaseMasaModel:
        """Train the selected members on ``X``, without validation data.

        Returns a new, ordinary estimator. Every member keeps its seed and its
        settings and stops at its selected epoch of the same schedule. With
        ``snapshots``, it repeats its mixture with the same weights and stops
        at the last epoch in it.
        """
        check_is_fitted(self, "estimator_")
        return self.estimator_.refit(
            X, y, sample_weight, checkpoint_dir=checkpoint_dir, checkpoint_ignore=checkpoint_ignore
        )

    def predict(self, X: Any) -> np.ndarray:
        """Prediction of the selected members' average."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)


def _keep_members(est: BaseMasaModel, chosen: list[int]) -> BaseMasaModel:
    """A fitted estimator holding only some of ``est``'s members (shared weights)."""
    result = copy.copy(est)
    for name in (
        "models_",
        "resolved_member_model_params_",
        "member_evals_results_",
        "best_iterations_",
        "best_scores_",
        "diverged_at_",
        "_member_results",
    ):
        setattr(result, name, [getattr(est, name)[j] for j in chosen])
    if est.snapshot_weights_ is not None:
        result.snapshot_weights_ = [est.snapshot_weights_[j] for j in chosen]
        result._snapshot_models = [est._snapshot_models[j] for j in chosen]
    result.model_ = result.models_[0]
    result.resolved_model_params_ = result.resolved_member_model_params_[0]
    result.evals_result_ = result.member_evals_results_[0]
    result.best_iteration_ = result.best_iterations_[0]
    result.best_score_ = result.best_scores_[0]
    result.ens_groups_ = [
        [chosen.index(j) for j in group if j in chosen]
        for group in est.ens_groups_
        if any(j in chosen for j in group)
    ]
    result.n_ens = len(chosen)
    # A member's default seed depends on its position, so write it down.
    seed = est.random_state
    result.member_params = [
        {**({} if seed is None else {"random_state": seed + j}), **est.member_params[j]}
        for j in chosen
    ]
    return result


class RealPackClassifier(ClassifierMixin, _RealPack):
    """Random search over an ensemble's configurations in one training run.

    Args:
        estimator: ``MasaClassifier`` template. Its settings apply to every
            member unless a configuration overrides them. ``None`` uses the
            RealMLP-TD recipe with 32 epochs, trained vectorized.
        n_members: Configurations to train.
        top_k: Members kept for prediction and :meth:`refit`.
        selection: ``"top-k"`` ranks members by the score of their best epoch;
            ``"greedy"`` adds the member that helps the averaged prediction
            most, ``top_k`` times, without repeats. With ``snapshots``, that
            prediction averages the members' mixtures of epochs.
        search_space: Setting name to a list of choices or a scipy
            distribution. Names in ``MEMBER_PARAM_KEYS`` are training settings,
            all others go to ``model_params``. ``None`` uses
            :func:`realpack_search_space` (RealMLP only).
        member_params: The configurations themselves, instead of a search space.
        random_state: Seeds the sampling and the members.
    """

    _task = "classification"

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict_proba_members(self, X: Any) -> np.ndarray:
        """Selected members only; ``candidates_`` holds all of them."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba_members(X)


class RealPackRegressor(RegressorMixin, _RealPack):
    """The regression counterpart of :class:`RealPackClassifier`."""

    _task = "regression"
