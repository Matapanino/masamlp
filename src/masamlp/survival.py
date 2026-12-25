"""MasaSurvival: right-censored survival times."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from masamlp.core.metrics import BaseMetric
from masamlp.core.objectives import BaseObjective, CoxPartialLikelihood, ExpectedEvents
from masamlp.core.survival import (
    ConcordanceIndex,
    IntegratedBrier,
    PopulationCurve,
    SurvivalNLL,
    breslow,
    censoring_curve,
    concordance_index,
    cox_hazard,
    hazard_from_probabilities,
)
from masamlp.data.dataset import TabularData
from masamlp.models import _MODEL_REGISTRY
from masamlp.sklearn import BaseMasaModel

OBJECTIVES = ("hazard", "proportional_hazards", "cox")
METRICS = ("survival_nll", "c_index", "ibs")
_CURVES = "survival.npz"


class MasaSurvival(BaseMasaModel):
    """Tabular deep learning for times until an event, some of them right-censored.

    ``y`` is a pair ``(time, event)``, an array or DataFrame with these two columns, or a
    structured array with a boolean and a numeric field, as scikit-survival uses. The event
    is 1 if it happened at that time and 0 if the row was only observed until then.
    scikit-learn's cross-validation cannot split a pair; it needs one of the other forms.

    ``objective``:

    - ``"hazard"``: the time axis is cut into intervals, and the network says by what factor
      the hazard of a row differs from that of all training rows in each of them.
    - ``"proportional_hazards"``: one factor per row, the same for all intervals.
    - ``"cox"``: also one factor per row, trained by the Cox partial likelihood within each
      batch. After the training, every member gets its own Breslow baseline.

    ``n_intervals`` is the number of intervals; ``None`` takes a tenth of the number of
    events, but between 5 and 30. They end at event times ``times_``, at equal steps of the
    Kaplan-Meier curve; ends that fall on the same time are one. The predicted cumulative
    hazard is a straight line inside an interval. After the last event of the training rows
    it stays flat, because nothing is known there.

    ``eval_metric`` is ``"survival_nll"`` (default), ``"c_index"``, ``"ibs"`` or a function
    ``(y_true, y_pred)``. ``y_true`` has the columns time and event, and ``y_pred`` holds the
    cumulative hazard at ``times_``, or with ``"cox"`` the log hazard ratio of each row.

    Several members (``n_ens``, or the inner ones of ``tabm``) average their survival
    curves. See ``docs/survival.md``.
    """

    def __init__(
        self,
        *,
        model: str = "resnet",
        model_params: dict[str, Any] | None = None,
        objective: str = "hazard",
        n_intervals: int | None = None,
        eval_metric: Any = None,
        early_stopping_rounds: int | None = None,
        restore_best: bool = False,
        validation_fraction: float | None = None,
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
        numeric_scaler: str = "quantile",
        numeric_missing: str = "impute",
        categorical_features: Any = "auto",
        cat_encoding: str = "embedding",
        onehot_max_categories: int = 9,
        cat_missing: str = "unknown",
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
        self.n_intervals = n_intervals

    @property
    def times_(self) -> np.ndarray:
        """The ends of the time intervals."""
        return self._curve.times

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def _read_target(self, y: Any) -> np.ndarray:
        return as_survival_target(y)

    def _setup_target(
        self,
        y: np.ndarray,
        weight: np.ndarray | None = None,
        init_model: BaseMasaModel | None = None,
    ) -> tuple[BaseObjective, np.ndarray]:
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        n_intervals = self.n_intervals
        if n_intervals is not None and (not isinstance(n_intervals, int) or n_intervals < 1):
            raise ValueError(f"n_intervals must be None or a positive int, got {n_intervals!r}")
        builder = _MODEL_REGISTRY.get(self.model)
        if any(hasattr(builder, name) for name in ("set_candidates", "computes_loss", "solved")):
            raise ValueError(
                f"model={self.model!r} does not work with MasaSurvival: it reads the targets of "
                "training rows or has a loss of its own"
            )
        for name in ("objective", "n_intervals"):
            if init_model is not None and getattr(init_model, name) != getattr(self, name):
                raise ValueError(f"init_model was fitted with other values of [{name!r}]")

        time, event = y.T
        seen = np.ones(len(y), dtype=bool) if weight is None else weight > 0
        rows = time[seen], event[seen], None if weight is None else weight[seen]
        events = int(rows[1].sum())
        if events == 0:
            raise ValueError("there is no event among the training rows, only censored times")
        if init_model is None or self.objective == "cox":
            n_intervals = n_intervals or max(5, min(30, events // 10))
            self._curve = PopulationCurve.fit(*rows, n_intervals)
        else:  # its outputs are factors on this curve
            self._curve = init_model._curve
        self._censoring = censoring_curve(*rows)
        if self.objective == "cox":
            rank = np.unique(time, return_inverse=True)[1]
            scale = np.ones(len(y)) if weight is None else weight / weight.mean()
            return CoxPartialLikelihood(), np.stack([rank, event * seen, scale], axis=1)
        proportional = self.objective == "proportional_hazards"
        objective = ExpectedEvents(self._curve.hazard, proportional)
        return objective, np.hstack(self._curve.expected(time, event))

    def _after_fit(self, X: Any, y: np.ndarray, weight: np.ndarray | None) -> None:
        self._log_base = None
        if self.objective == "cox":
            seen = np.ones(len(y), dtype=bool) if weight is None else weight > 0
            (time, event), scores = y[seen].T, self._predict_members_transformed(X)[seen, :, 0]
            weight = None if weight is None else weight[seen]
            self._log_base = np.stack(
                [breslow(time, event, score, weight, self.times_) for score in scores.T]
            )

    def _strata(self, y: np.ndarray) -> np.ndarray:
        return y[:, 1]

    def _encode_eval_target(self, y: np.ndarray) -> np.ndarray:
        return y

    def _default_metric_name(self) -> str:
        return "survival_nll"

    def _get_metric(self, name: str) -> BaseMetric:
        if name not in METRICS:
            raise ValueError(f"Unknown survival metric {name!r}. Available: {METRICS}")
        if name == "c_index":
            return ConcordanceIndex()
        if name == "ibs":
            return IntegratedBrier(self.times_, self._censoring)
        return SurvivalNLL(self._curve)

    def _inverse_target(self) -> Callable[[np.ndarray], np.ndarray] | None:
        return None if self.objective == "cox" else hazard_from_probabilities

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _member_hazards(self, X: Any) -> np.ndarray:
        """The cumulative hazard of every member at 0 and at ``times_``, ``(n, m, K + 1)``."""
        output = self._predict_members_transformed(X).astype(np.float64)
        if self._log_base is None:
            hazard = np.cumsum(output * self._curve.hazard, axis=2)
        else:
            hazard = cox_hazard(output, self._log_base)
        return np.concatenate([np.zeros_like(hazard[:, :, :1]), hazard], axis=2)

    def predict_cumulative_hazard(self, X: Any, times: Any = None) -> np.ndarray:
        """``-log`` of :meth:`predict_survival_function`, ``(n, len(times))``."""
        hazard = self._member_hazards(X)
        ends = np.r_[0.0, self.times_]
        times = self.times_ if times is None else np.asarray(times, dtype=np.float64).reshape(-1)
        if np.isnan(times).any():
            raise ValueError("times must not contain NaN")
        times = np.clip(times, 0.0, ends[-1])
        k = np.maximum(np.searchsorted(ends, times) - 1, 0)
        part = (times - ends[k]) / (ends[k + 1] - ends[k])
        log_survival = -np.inf
        for member in range(hazard.shape[1]):
            low, high = hazard[:, member, k], hazard[:, member, k + 1]
            log_survival = np.logaddexp(log_survival, -((1.0 - part) * low + part * high))
        return np.maximum(np.log(hazard.shape[1]) - log_survival, 0.0)

    def predict_survival_function(self, X: Any, times: Any = None) -> np.ndarray:
        """The probability of no event up to each of ``times``, ``(n, len(times))``; at
        ``times_`` if ``None``. After the last of ``times_`` it no longer falls."""
        return np.exp(-self.predict_cumulative_hazard(X, times))

    def predict_quantile(self, X: Any, q: float = 0.5) -> np.ndarray:
        """The time by which the event has happened with probability ``q``, ``(n,)``: the
        median by default. ``inf`` where the curve does not come that far by the last of
        ``times_``."""
        if not isinstance(q, Real) or not 0.0 < q < 1.0:
            raise ValueError(f"q must be a number between 0 and 1, got {q!r}")
        hazard = self._member_hazards(X)

        def reached(value: np.ndarray) -> np.ndarray:  # members on axis 1
            return np.exp(-value).mean(axis=1) <= 1.0 - q

        at_end = reached(hazard[:, :, 1:])
        k = at_end.argmax(axis=1)
        low, high = (hazard[np.arange(len(k)), :, end] for end in (k, k + 1))
        left, right = np.zeros(len(k)), np.ones(len(k))
        for _ in range(52):  # halves the part of the interval that holds the quantile
            middle = (left + right) / 2
            past = reached(low + middle[:, None] * (high - low))
            left, right = np.where(past, left, middle), np.where(past, middle, right)
        ends = np.r_[0.0, self.times_]
        time = ends[k] + right * (ends[k + 1] - ends[k])
        return np.where(at_end.any(axis=1), time, np.inf)

    def predict(self, X: Any) -> np.ndarray:
        """Risk, ``(n,)``: the cumulative hazard averaged over ``times_``, the more events
        expected of a row, and the earlier, the larger. If hazards are proportional it orders
        the rows as their hazard ratio does. It is no probability; compare it between rows."""
        return self.predict_cumulative_hazard(X).mean(axis=1)

    def score(self, X: Any, y: Any) -> float:
        """Harrell's concordance index of :meth:`predict`."""
        time, event = as_survival_target(y).T
        return concordance_index(time, event, self.predict(X))

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def save_model(self, path: str) -> None:
        super().save_model(path)
        arrays = {"times": self.times_, "step_times": self._curve.steps[0],
                  "step_values": self._curve.steps[1]}
        if self._log_base is not None:
            arrays["log_base"] = self._log_base
        np.savez(Path(path) / _CURVES, **arrays)

    @classmethod
    def load_model(cls, path: str) -> MasaSurvival:
        model = super().load_model(path)
        with np.load(Path(path) / _CURVES) as stored:
            steps = stored["step_times"], stored["step_values"]
            model._curve = PopulationCurve(stored["times"], steps)
            model._log_base = stored["log_base"] if "log_base" in stored else None
        return model


def as_survival_target(y: Any) -> np.ndarray:
    """Any accepted form of right-censored times as a float64 ``(n, 2)`` array of the time
    and the event (0 or 1)."""
    if isinstance(y, tuple) and len(y) == 2:
        time, event = y
    elif isinstance(y, pd.DataFrame) and y.shape[1] == 2:
        time, event = y.iloc[:, 0], y.iloc[:, 1]
    else:
        y = np.asarray(y)
        if y.dtype.names is not None:
            flags = [name for name in y.dtype.names if y.dtype[name].kind == "b"]
            if len(y.dtype.names) != 2 or len(flags) != 1:
                raise ValueError(
                    "a structured y needs one boolean field (the event) and one numeric field "
                    f"(the time), got {y.dtype}"
                )
            event = y[flags[0]]
            time = y[next(name for name in y.dtype.names if name != flags[0])]
        elif y.ndim == 2 and y.shape[1] == 2:
            time, event = y.T
        else:
            raise ValueError(
                "y must be a pair (time, event), an array or DataFrame with these two columns, "
                f"or a structured array, got shape {y.shape}"
            )
    try:
        time = np.asarray(time, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"times must be numbers: {err}") from err
    if not (np.isfinite(time) & (time > 0)).all():
        raise ValueError("times must be positive and finite")
    try:
        event = np.asarray(event, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"events must be 0 (censored) or 1: {err}") from err
    if not np.isin(event, (0.0, 1.0)).all():
        raise ValueError("events must be 0 (censored) or 1")
    if len(time) != len(event):
        raise ValueError(f"y has {len(time)} times and {len(event)} events")
    return np.column_stack([time, event])
