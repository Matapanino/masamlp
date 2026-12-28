"""MasaClassifier."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.base import ClassifierMixin

from masamlp.core.objectives import (
    BaseObjective,
    BinaryLogistic,
    MulticlassSoftmax,
    get_objective,
)
from masamlp.data.dataset import TabularData
from masamlp.sklearn import BaseMasaModel, resolve_custom_objective


class MasaClassifier(ClassifierMixin, BaseMasaModel):
    """Tabular deep learning classifier (binary and multiclass).

    A 1-D floating target containing fractional values is a soft binary
    target and must lie in ``[0, 1]``. The built-in binary objective applies
    BCE-with-logits to those probabilities without label encoding. A floating
    ``(n, n_classes)`` matrix holds one probability per class, in the order of
    ``classes_`` = 0, 1, ...; a one-hot matrix equals hard labels. Validation
    targets remain hard labels for metrics and early stopping.

    ``class_weight`` ("balanced" or a ``{label: weight}`` dict) multiplies
    into ``sample_weight``, so both flow through the same weighted-loss
    reduction. Custom objectives receive raw logits (one column for binary,
    ``n_classes`` for multiclass) plus integer hard labels or float32 soft
    targets, respectively.

    With ``snapshots``, each member mixes probabilities from several epochs.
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
        class_weight: str | dict[Any, float] | None = None,
        label_smoothing: float = 0.0,
        binary_two_logits: bool = False,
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
        self.class_weight = class_weight
        self.label_smoothing = label_smoothing
        self.binary_two_logits = binary_two_logits

    def _setup_target(
        self,
        y: np.ndarray,
        weight: np.ndarray | None = None,
        init_model: BaseMasaModel | None = None,
    ) -> tuple[BaseObjective, np.ndarray]:
        # Before self.classes_ changes: a model may continue from itself.
        fitted = None if init_model is None else init_model.classes_
        is_float = np.issubdtype(y.dtype, np.floating)
        matrix = y.ndim == 2
        if matrix:
            if not is_float:
                raise ValueError(f"hard class labels must be a 1-D vector, got shape {y.shape}")
            if weight is not None:
                y = np.where(weight[:, None] > 0, y, y[weight > 0][0])  # those are not read
            if np.any(y < 0.0) or not np.allclose(y.sum(axis=1), 1.0, rtol=0.0, atol=1e-3):
                raise ValueError(
                    "a target matrix must hold class probabilities, one column per class: "
                    "non-negative numbers whose rows sum to 1"
                )
        is_soft = is_float and not np.all(y == np.floor(y))
        self._uses_soft_targets_ = bool(is_soft)
        if is_soft:
            n_classes = y.shape[1] if matrix else 2
            if n_classes == 2:
                y = y[:, 1] if matrix else y
                if weight is not None:
                    y = np.where(weight > 0, y, 0.5)  # those labels are not read
                if np.any((y < 0.0) | (y > 1.0)):
                    raise ValueError("soft binary targets must contain values in [0, 1]")
            if self.class_weight is not None:
                raise ValueError(
                    "class_weight is not supported with soft targets; use "
                    "sample_weight for per-row weighting"
                )
            self.classes_ = np.arange(n_classes, dtype=np.int64)
            if fitted is not None and fitted.tolist() != self.classes_.tolist():
                raise ValueError(
                    f"soft targets need an init_model trained on the classes 0 to {n_classes - 1}"
                )
            y_enc = y.astype(np.float32, copy=False)
        else:
            if matrix:  # one-hot; a class without rows keeps its column
                self.classes_, y_enc = np.arange(y.shape[1]), y.argmax(axis=1)
            else:
                self.classes_, y_enc = np.unique(y, return_inverse=True)
            if fitted is not None:
                unknown = np.setdiff1d(self.classes_, fitted)
                if len(unknown):
                    raise ValueError(
                        f"init_model was not trained on the classes {unknown.tolist()}"
                    )
                y_enc = np.searchsorted(fitted, self.classes_)[y_enc]
                self.classes_ = fitted
            n_classes = len(self.classes_)
            if n_classes < 2:
                if is_float and y[0] in (0.0, 1.0):
                    raise ValueError(
                        "constant floating targets equal to 0.0 or 1.0 are "
                        "interpreted as hard labels; hard labels must contain at "
                        "least two classes"
                    )
                raise ValueError("y must contain at least two classes")

        spec = self.objective
        if self.binary_two_logits and (n_classes != 2 or is_soft or spec is not None):
            raise ValueError("binary_two_logits requires hard binary labels and objective=None")
        if spec is None:
            if n_classes == 2 and not self.binary_two_logits:
                objective: BaseObjective = BinaryLogistic(self.label_smoothing)
            else:
                objective = MulticlassSoftmax(n_classes, self.label_smoothing)
        elif isinstance(spec, str):
            if spec in ("binary_logistic", "multiclass_softmax"):
                objective = get_objective(spec, label_smoothing=self.label_smoothing)
            else:
                objective = get_objective(spec)
        else:
            objective = resolve_custom_objective(
                spec,
                transform="sigmoid" if n_classes == 2 else "softmax",
                out_dim=1 if n_classes == 2 else n_classes,
                target_dtype="float32" if n_classes == 2 or is_soft else "int64",
            )
        if isinstance(objective, MulticlassSoftmax) and objective.n_classes is None:
            objective = copy.copy(objective)  # the caller may use it for other classes
            objective.n_classes = n_classes
        if is_soft and n_classes == 2 and isinstance(objective, MulticlassSoftmax):
            raise ValueError("soft binary targets need the binary_logistic objective")
        n_out = objective.out_dim(y_enc)
        if n_out != n_classes and (n_out, n_classes) != (1, 2):
            raise ValueError(
                f"objective {objective.name!r} has {n_out} output(s) per row, which does not "
                f"fit {n_classes} classes. For other outputs, such as those of an ordinal loss, "
                "MasaRegressor takes any number of them, with the classes as numbers in y and "
                "target_standardize=False"
            )
        return objective, y_enc if is_soft else y_enc.astype(np.int64)

    def _encode_eval_target(self, y: np.ndarray) -> np.ndarray:
        if getattr(self, "_uses_soft_targets_", False):
            if y.ndim != 1 or not np.all(np.isin(y, self.classes_)):
                raise ValueError(
                    "eval_set labels must be hard labels when training with soft targets: "
                    f"numbers from 0 to {len(self.classes_) - 1}"
                )
            return y.astype(np.int64)
        if y.ndim != 1:
            raise ValueError(
                f"eval_set labels must be hard labels in a vector, got an array of shape {y.shape}"
            )
        idx = np.searchsorted(self.classes_, y)
        idx = np.clip(idx, 0, len(self.classes_) - 1)
        if not np.array_equal(self.classes_[idx], np.asarray(y)):
            raise ValueError("eval_set contains labels not present in the training data")
        return idx.astype(np.int64)

    def _adjust_weight(self, weight: np.ndarray | None, y_enc: np.ndarray) -> np.ndarray | None:
        if self.class_weight is None:
            return weight
        n_classes = len(self.classes_)
        if self.class_weight == "balanced":
            seen = y_enc if weight is None else y_enc[weight > 0]
            counts = np.bincount(seen, minlength=n_classes).astype(np.float64)
            per_class = len(seen) / (n_classes * np.maximum(counts, 1.0))
        elif isinstance(self.class_weight, dict):
            per_class = np.ones(n_classes, dtype=np.float64)
            for label, w in self.class_weight.items():
                matches = np.nonzero(self.classes_ == label)[0]
                if matches.size == 0:
                    raise ValueError(f"class_weight key {label!r} is not a training label")
                per_class[matches[0]] = float(w)
        else:
            raise ValueError("class_weight must be None, 'balanced', or a dict")
        cw = per_class[y_enc].astype(np.float32)
        return cw if weight is None else weight * cw

    def _default_metric_name(self) -> str:
        return "logloss" if len(self.classes_) == 2 else "multi_logloss"

    def _model_param_defaults(self, model: str | None = None) -> dict[str, Any]:
        model = model or self.model
        if model in ("realmlp", "realm"):
            # RealMLP-TD-S uses SELU for classification.
            return {"num_scaling": True, "activation": "selu"}
        if model in ("tabr", "modernnca", "gnn"):
            # Retrieval models aggregate labels and need the class count.
            return {"n_label_classes": len(self.classes_)}
        return super()._model_param_defaults(model)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities, shape ``(n, n_classes)`` (binary included).
        ``tabr``, ``modernnca`` and ``gnn`` retrieve training rows: for one of
        those, the prediction reads its own label."""
        pred = self._predict_transformed(X)
        if pred.ndim == 1:
            return np.stack([1.0 - pred, pred], axis=1)
        return pred

    def predict_proba_members(self, X: Any) -> np.ndarray:
        """Per-member class probabilities, ``(n, n_ens * k, n_classes)``
        (binary included), where ``k`` is the model's inner (weight-shared)
        ensemble size — 1 unless the architecture has one (``tabm``).
        Members are ordered outer-major: the ``k`` inner members of
        ``models_[0]`` first. The mean over the member axis equals
        :meth:`predict_proba`."""
        members = self._predict_members_transformed(X)
        if members.shape[2] == 1:  # binary sigmoid: one positive-class column
            p = members[:, :, 0]
            return np.stack([1.0 - p, p], axis=-1)
        return members

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
