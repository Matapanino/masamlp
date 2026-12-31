"""MasaRegressor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.base import RegressorMixin

from masamlp.core.metrics import BaseMetric, Pinball
from masamlp.core.objectives import BaseObjective, Quantile, get_objective
from masamlp.data.dataset import TabularData
from masamlp.sklearn import BaseMasaModel, resolve_custom_objective
from masamlp.utils.validation import regression_target


class MasaRegressor(RegressorMixin, BaseMasaModel):
    """Tabular deep learning regressor (single- or multi-output).

    Targets are standardized by default (``target_standardize=True``) — the
    scale NNs train well on — and predictions are mapped back, so metrics and
    ``predict`` always live on the original scale. Standardization is skipped
    for objectives whose raw output is not on the target scale (e.g.
    Poisson's log rate).

    With ``snapshots``, each member mixes predictions from several epochs.
    :meth:`refit` trains on all given rows with the same epochs and weights.
    """

    def __init__(
        self,
        *,
        model: str = "resnet",
        model_params: dict[str, Any] | None = None,
        objective: Any = None,
        eval_metric: Any = None,
        early_stopping_rounds: int | str | None = None,
        restore_best: bool = False,
        snapshots: str | Sequence[int] | None = None,
        validation_fraction: float | None = None,
        validation_folds: int | None = None,
        epoch_selection: str = "member",
        eval_every: int = 1,
        n_epochs: int = 256,
        stop_epoch: int | None = None,
        batch_size: int | str | None = "auto",
        eval_batch_size: int = 8192,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer: str = "adamw",
        optimizer_fused: bool = False,
        lr_scheduler: str = "none",
        grad_clip: float | None = None,
        num_embedding: str | None = None,
        num_embedding_cols: list[str] | None = None,
        linear_skip_cols: list[str] | None = None,
        estimate_cols: list[str] | None = None,
        reliability_cols: list[str] | None = None,
        linear_skip_lr_factor: float = 1.0,
        numeric_scaler: str | tuple[str, ...] = "quantile",
        numeric_missing: str = "impute",
        categorical_features: Any = "auto",
        cat_encoding: str = "embedding",
        onehot_max_categories: int = 9,
        cat_missing: str = "unknown",
        cat_min_count: int | None = None,
        optimizer_betas: tuple[float, float] | None = None,
        n_ens: int = 1,
        ens_mode: str = "loop",
        ens_chunk_size: int | None = None,
        member_params: list[dict[str, Any]] | None = None,
        weight_decay_schedule: str = "none",
        weight_decay_mode: str = "auto",
        param_factors: dict[str, dict[str, float]] | None = None,
        label_smoothing_schedule: str = "none",
        drop_last: bool = False,
        share_training_batches: bool = True,
        batch_transform: Callable[[TabularData], TabularData] | None = None,
        ema_decay: float | None = None,
        ema_debias: bool = False,
        candidate_budget: int | None = None,
        objective_params: dict[str, Any] | None = None,
        target_standardize: bool = True,
        clip_predictions: bool = False,
        device: str = "auto",
        amp: str | bool = "auto",
        amp_predict: str | bool = False,
        xla_fuse_steps: int = 1,
        compile: bool = False,
        n_threads: int | None = None,
        verbose: int = 0,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(
            model=model,
            model_params=model_params,
            objective=objective,
            eval_metric=eval_metric,
            early_stopping_rounds=early_stopping_rounds,
            restore_best=restore_best,
            snapshots=snapshots,
            validation_fraction=validation_fraction,
            epoch_selection=epoch_selection,
            eval_every=eval_every,
            n_epochs=n_epochs,
            stop_epoch=stop_epoch,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer=optimizer,
            optimizer_fused=optimizer_fused,
            lr_scheduler=lr_scheduler,
            grad_clip=grad_clip,
            num_embedding=num_embedding,
            num_embedding_cols=num_embedding_cols,
            linear_skip_cols=linear_skip_cols,
            estimate_cols=estimate_cols,
            reliability_cols=reliability_cols,
            linear_skip_lr_factor=linear_skip_lr_factor,
            numeric_scaler=numeric_scaler,
            numeric_missing=numeric_missing,
            categorical_features=categorical_features,
            cat_encoding=cat_encoding,
            onehot_max_categories=onehot_max_categories,
            cat_missing=cat_missing,
            cat_min_count=cat_min_count,
            optimizer_betas=optimizer_betas,
            n_ens=n_ens,
            ens_mode=ens_mode,
            ens_chunk_size=ens_chunk_size,
            member_params=member_params,
            weight_decay_schedule=weight_decay_schedule,
            weight_decay_mode=weight_decay_mode,
            param_factors=param_factors,
            label_smoothing_schedule=label_smoothing_schedule,
            drop_last=drop_last,
            share_training_batches=share_training_batches,
            batch_transform=batch_transform,
            ema_decay=ema_decay,
            ema_debias=ema_debias,
            candidate_budget=candidate_budget,
            device=device,
            amp=amp,
            amp_predict=amp_predict,
            xla_fuse_steps=xla_fuse_steps,
            compile=compile,
            n_threads=n_threads,
            verbose=verbose,
            random_state=random_state,
        )
        self.validation_folds = validation_folds
        self.objective_params = objective_params
        self.target_standardize = target_standardize
        self.clip_predictions = clip_predictions

    def _read_target(self, y: Any) -> np.ndarray:
        return regression_target(y)

    def _setup_target(
        self,
        y: np.ndarray,
        weight: np.ndarray | None = None,
        init_model: BaseMasaModel | None = None,
    ) -> tuple[BaseObjective, np.ndarray]:
        spec = "squared_error" if self.objective is None else self.objective
        if isinstance(spec, str):
            objective = get_objective(spec, **(self.objective_params or {}))
        elif self.objective_params:
            raise ValueError("objective_params needs a built-in objective given by its name")
        else:
            objective = resolve_custom_objective(
                spec, transform="identity", out_dim=None, target_dtype="float32"
            )

        y_enc = np.asarray(y, dtype=np.float64)
        seen = y_enc if weight is None else y_enc[weight > 0]  # labels that may be read
        # RealMLP-style output clipping: predictions never leave the observed
        # target range (original scale).
        if self.clip_predictions:
            self.target_min_ = np.atleast_1d(seen.min(axis=0)).astype(np.float64)
            self.target_max_ = np.atleast_1d(seen.max(axis=0)).astype(np.float64)
        else:
            self.target_min_ = None
            self.target_max_ = None
        # Raw outputs must live on the target scale for standardization to be
        # invertible; skip it for log-link objectives like Poisson.
        standardize = self.target_standardize and objective.transform_name == "identity"
        if init_model is not None and (init_model.target_mean_ is not None) != standardize:
            raise ValueError(
                "init_model was trained on another target scale: target_standardize and the "
                "objective's output transform must match"
            )
        if standardize:
            if init_model is None:
                self.target_mean_ = np.atleast_1d(seen.mean(axis=0)).astype(np.float64)
                std = np.atleast_1d(seen.std(axis=0)).astype(np.float64)
                self.target_std_ = np.where(std > 0, std, 1.0)
            else:
                self.target_mean_ = init_model.target_mean_
                self.target_std_ = init_model.target_std_
            mean = self.target_mean_ if y_enc.ndim == 2 else self.target_mean_[0]
            scale = self.target_std_ if y_enc.ndim == 2 else self.target_std_[0]
            y_enc = (y_enc - mean) / scale
            if weight is not None:
                y_enc[weight == 0] = 0.0  # a placeholder must not overflow in the loss
        else:
            self.target_mean_ = None
            self.target_std_ = None
            if weight is not None:  # a placeholder may not even be a valid target
                y_enc = y_enc.copy()
                y_enc[weight == 0] = seen[0]
        return objective, y_enc

    def _encode_eval_target(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64)

    def _default_metric_name(self) -> str:
        return "rmse"

    def _default_metric(self, objective: BaseObjective) -> BaseMetric:
        own = type(self)._default_metric_name is not MasaRegressor._default_metric_name
        if isinstance(objective, Quantile) and not own:  # a subclass knows better
            return Pinball(objective.alpha)
        return super()._default_metric(objective)

    def _model_param_defaults(self, model: str | None = None) -> dict[str, Any]:
        model = model or self.model
        if model == "realmlp":
            # RealMLP-TD-S uses Mish for regression.
            return {"num_scaling": True, "activation": "mish"}
        return super()._model_param_defaults(model)

    def _inverse_target(self) -> Callable[[np.ndarray], np.ndarray] | None:
        mean, std = self.target_mean_, self.target_std_
        tmin, tmax = self.target_min_, self.target_max_
        if mean is None and tmin is None:
            return None
        scalar = (mean if mean is not None else tmin).shape[0] == 1

        def inverse(p: np.ndarray) -> np.ndarray:
            if mean is not None:
                p = p * (std[0] if scalar else std) + (mean[0] if scalar else mean)
            if tmin is not None:
                p = np.clip(p, tmin[0] if scalar else tmin, tmax[0] if scalar else tmax)
            return p

        return inverse

    def predict(self, X: Any) -> np.ndarray:
        """Predict on the original target scale; ``(n,)`` for single-output,
        ``(n, k)`` for multi-output. ``tabr``, ``modernnca`` and ``gnn`` retrieve
        training rows: for one of those, the prediction reads its own target."""
        pred = self._predict_transformed(X)
        inverse = self._inverse_target()
        return inverse(pred) if inverse is not None else pred

    def predict_members(self, X: Any) -> np.ndarray:
        """Per-member predictions on the original target scale:
        ``(n, n_ens * k)`` for single-output targets, ``(n, n_ens * k,
        n_targets)`` for multi-output, where ``k`` is the model's inner
        (weight-shared) ensemble size — 1 unless the architecture has one
        (``tabm``). Members are ordered outer-major: the ``k`` inner members
        of ``models_[0]`` first. The mean over the member axis equals
        :meth:`predict`; with ``clip_predictions=True`` each member is
        clipped individually, so the equality holds where clipping does not
        bind."""
        members = self._predict_members_transformed(X)
        inverse = self._inverse_target()
        if inverse is not None:
            members = inverse(members)
        return members[:, :, 0] if members.shape[2] == 1 else members
