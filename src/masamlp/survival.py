"""MasaSurvival: right-censored survival times."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from masamlp.core.metrics import BaseMetric, UndefinedMetricError
from masamlp.core.objectives import (
    _MAX_LOG,
    BaseObjective,
    CoxPartialLikelihood,
    GroupedHazard,
)
from masamlp.core.survival import (
    _TINY,
    ConcordanceIndex,
    IntegratedBrier,
    PopulationCurve,
    SurvivalNLL,
    common_level,
    concordance_index,
    cox_baseline,
    cox_hazard,
    entries,
    event_auc,
    hazard_from_probabilities,
    mean_log_odds,
    read_steps,
)
from masamlp.core.trainer import predict_transformed
from masamlp.data.dataset import TabularData
from masamlp.models import _MODEL_REGISTRY
from masamlp.sklearn import BaseMasaModel

OBJECTIVES = ("hazard", "cox")
METRICS = ("survival_nll", "c_index", "ibs")
_CURVES = "survival.npz"
_VALUES_AT_ONCE = 5_000_000  # of rows x members x event times, as float64
_ROWS_OF_A_LEVEL = 30_000


class MasaSurvival(BaseMasaModel):
    """Tabular deep learning for times until an event, some of them right-censored.

    ``y`` is a tuple ``(time, event)``, an array or DataFrame with these two columns, or a
    structured array with a boolean and a numeric field, as scikit-survival uses. The event
    is 1 if it happened at that time and 0 if the row was only observed until then.
    scikit-learn's cross-validation cannot split a tuple; it needs one of the other forms.
    If rows were not watched from time 0 on, give the start of their observation before the
    time: ``(start, time, event)``. All times count from the same 0.

    ``objective``:

    - ``"hazard"``: the time axis is cut into intervals, and the network says by what factor
      the hazard of a row differs from that of all training rows in each of them.
    - ``"cox"``: one factor per row for all times, trained by the Cox partial likelihood
      within each batch. After the training, every member gets a baseline of its own.

    ``n_intervals`` is the number of intervals; ``None`` takes a tenth of the number of
    events, but at least 2 (``"cox"``: 5) and at most 30. They end at event times ``times_``
    and hold the same share of the events; ends that fall on the same time are one. The
    predicted cumulative hazard rises in steps at the event times of the training rows and
    stays flat after the last of them. Beyond ``last_time_``, the longest time of a training
    row, nothing is known. With ``"hazard"``, a fit from ``init_model`` takes the network and
    the intervals from that model, and the curve that the factors multiply from the new rows.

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
        return self._curve.cuts

    @property
    def last_time_(self) -> float:
        """The longest time of the training rows: they say nothing about later ones."""
        return self._curve.seen

    @property
    def unwatched_(self) -> np.ndarray:
        """The stretches of time ``(k, 2)``, from and to, in which fewer than ten training rows
        were under observation although later more were (fewer than half as many as later on, if
        that is less than ten). None if all were watched from time 0. Most of what happened then
        is not in the curves. So a prediction across such a time warns, if the curve of all rows
        falls by more than 1% in it, or would by the events per time next to it or in the whole
        table."""
        return self._curve.unwatched[:-1]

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
        if n_intervals is not None and (
            isinstance(n_intervals, bool)
            or not isinstance(n_intervals, Integral)
            or n_intervals < 1
        ):
            raise ValueError(f"n_intervals must be None or a positive int, got {n_intervals!r}")
        builder = _MODEL_REGISTRY.get(self.model)
        if any(hasattr(builder, name) for name in ("set_candidates", "computes_loss")):
            raise ValueError(
                f"model={self.model!r} does not work with MasaSurvival: it reads the targets of "
                "training rows or has a loss of its own"
            )
        members = [m.get("model_params") for m in self.member_params or [] if isinstance(m, dict)]
        for name in ("brier_coefficient", "mixture_alpha"):
            if any((params or {}).get(name) for params in (self.model_params, *members)):
                raise ValueError(f"{name} is for classes, not for MasaSurvival")
        if init_model is not None:
            if init_model.objective != self.objective:
                raise ValueError("init_model was fitted with other values of ['objective']")
            learned = self.objective != "cox"  # one output per interval
            if learned and n_intervals not in (None, init_model._n_intervals):
                raise ValueError("init_model was fitted with other values of ['n_intervals']")

        (time, event), entry = y.T[:2], entries(y)
        if entry is not None and self.objective == "cox":
            raise ValueError('rows with a start after 0 need objective="hazard"')
        seen = np.ones(len(y), dtype=bool) if weight is None else weight > 0
        rows = time[seen], event[seen], None if weight is None else weight[seen]
        late = None if entry is None else entry[seen]
        events = int(rows[1].sum())
        if events == 0:
            raise ValueError("there is no event among the training rows, only censored times")
        if init_model is None or self.objective == "cox":
            # One factor for all times would pull the hazard ratios of rows towards 1, because
            # rows at high risk leave first. "cox" has no factors to learn, only a grid.
            fewest = 5 if self.objective == "cox" else 2
            self._n_intervals = n_intervals or max(fewest, min(30, events // 10))
            self._curve = PopulationCurve.fit(*rows, self._n_intervals, entry=late)
        else:  # its outputs are factors in these intervals
            self._n_intervals = init_model._n_intervals
            self._curve = PopulationCurve.fit(*rows, self._n_intervals, init_model.times_, late)
        if init_model is not None:
            self._warn_of_later_times(rows[0], init_model)
        if self.objective == "cox":
            rank = np.unique(time, return_inverse=True)[1]
            scale = np.ones(len(y)) if weight is None else weight / weight.mean()
            return CoxPartialLikelihood(), np.stack([rank, event * seen, scale], axis=1)
        located = self._curve.locate(time, event, entry)
        if init_model is not None:
            self._warn_of_other_times(located[seen])
        return GroupedHazard(self._curve.hazard), located

    def _warn_of_other_times(self, located: np.ndarray) -> None:
        """Where the intervals of ``init_model`` do not suit the times of these rows."""
        n_intervals = len(self.times_)
        events = np.bincount(located[located[:, 2] > 0, 0].astype(np.int64), minlength=n_intervals)
        several = np.diff(self._curve.ends, prepend=0) > 1  # one factor suits a single time
        share = (events * several).max() / events.sum()
        if n_intervals > 1 and share > (0.9 if n_intervals == 2 else 0.5):
            warnings.warn(
                f"{share:.0%} of the events are in one of the {n_intervals} time intervals of "
                "init_model, where one factor stands for all times; the times need the same unit",
                stacklevel=5,
            )

    def _warn_of_later_times(self, time: np.ndarray, init_model: MasaSurvival) -> None:
        """Where many events come after the curve of these rows ends, by that of ``init_model``
        with as many events until then as these rows have."""
        time, mine, known = np.sort(time), self._curve, init_model._curve
        # One event of the last few rows says little about the time before it.
        many = len(time) - np.searchsorted(time, mine.times) >= 10
        end = len(many) - int(many[::-1].argmax()) if many.any() else len(many)
        last, had = float(mine.times[end - 1]), mine.total[end - 1]
        # Until then enough of these rows were watched to say that nothing happens.
        watched = max(last, time[-min(max(10, len(time) // 50), len(time))])
        by, until = read_steps((known.times, known.total), np.array([last, watched]), 0.0)
        rest = (known.total[-1] - until) * (had / by if by > 0 else 1.0)
        left = np.exp(-had)
        later = left * -np.expm1(-rest) / (1 - left * np.exp(-rest))
        if later > 0.15:  # by chance it is often a tenth where few rows are watched to the end
            warnings.warn(
                f"the curves say little after {last!r}: the training rows had no event later, or "
                "fewer than ten of them were left. init_model knew the hazard until "
                f"{float(known.times[-1])!r}, and by it {later:.0%} of all events until then come "
                "later, unless the times have another unit",
                stacklevel=5,
            )

    def _adapt_start(self, model: torch.nn.Module, train: TabularData) -> None:
        """The factors that ``model`` learned say how rows differ from the curve of the rows
        that it learned from. The curve of these rows already holds what they have in common,
        so take that out of the factors in each interval."""
        bias = getattr(getattr(model, "output_layer", None), "bias", None)
        size = len(self.times_)
        if self.objective == "cox":
            return
        if bias is None or bias.shape[-1:] != (size,):
            warnings.warn(
                f"model={self.model!r} has no output_layer with one bias per time interval: what "
                "the training rows have in common, such as a higher risk than those of init_model, "
                "counts twice at the start",
                stacklevel=4,
            )
            return
        rows = np.random.default_rng(0).permutation(len(train))
        if train.weight is not None:
            rows = rows[train.weight.numpy()[rows] > 0]
        # The first rows of this order that were watched in an interval are enough for it.
        last, _, _, *first = train.y.numpy()[rows].T
        reach = last[:, None] >= np.arange(size)
        if first:  # the interval of the start, and the size of its steps before that
            reach &= first[0][:, None] <= np.arange(size)
        reach &= np.cumsum(reach, axis=0) <= _ROWS_OF_A_LEVEL
        rows, reach = rows[reach.any(axis=1)], reach[reach.any(axis=1)]
        some = train.slice(torch.from_numpy(rows))
        raw = predict_transformed(model, some, lambda out: out, self.eval_batch_size)
        raw = np.clip(raw, -_MAX_LOG, _MAX_LOG).reshape(len(rows), -1, size).astype(np.float64)
        located = some.y.numpy().astype(np.float64)
        at_risk = np.where(reach, self._curve.at_risk(located), 0.0)
        step = np.where(reach & (located[:, :1] == np.arange(size)), located[:, 2:3], 0.0)
        weight = None if some.weight is None else some.weight.numpy().astype(np.float64)
        level = common_level(raw, at_risk - step, step, weight)
        if not (known := at_risk.any(axis=0)).all():  # intervals without an event of these rows
            level[:, ~known] = level[:, known].mean(axis=1, keepdims=True)
        shift = level if bias.ndim > 1 else level.mean(axis=0)
        with torch.no_grad():
            bias.sub_(torch.from_numpy(shift).to(bias))

    def _after_fit(self, X: Any, y: np.ndarray, weight: np.ndarray | None) -> None:
        self._log_base = None
        if self.objective == "cox":
            seen = np.ones(len(y), dtype=bool) if weight is None else weight > 0
            (time, event), scores = y[seen].T, self._predict_members_transformed(X)[seen, :, 0]
            weight = None if weight is None else weight[seen]
            times = self._curve.times
            base = [cox_baseline(time, event, score, weight, times) for score in scores.T]
            self._log_base = np.insert(np.stack(base), 0, -np.inf, axis=1)

    def _hold_out(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        X, y, weight, ((X_held, held),) = super()._hold_out(*args, **kwargs)
        if held.shape[1] == 3:  # fit reads the eval_set like one from outside: start first
            held = held[:, [2, 0, 1]]
        time, event, *start = args[1].T
        if start:
            starts, count = np.unique(start[0][start[0] > 0], return_counts=True)
            ends = np.sort(time[event == 0])
            same = np.searchsorted(ends, starts, "right") - np.searchsorted(ends, starts)
            share = np.minimum(same, count).sum() / max(count.sum(), 1)
            if share >= 0.2:
                warnings.warn(
                    f"{share:.0%} of the rows that enter late start where another one ends "
                    "without the event. If these are stretches of the same subjects, "
                    "validation_fraction puts some of them on both sides, and the validation is "
                    "too good: give an eval_set with all rows of its subjects",
                    stacklevel=5,
                )
        return X, y, weight, [(X_held, held)]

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
            return IntegratedBrier(self.times_)
        return SurvivalNLL(self._curve)

    def _why_undefined(
        self, metric: BaseMetric, y: np.ndarray, out_dim: int
    ) -> tuple[str, str] | None:
        if not isinstance(metric, (SurvivalNLL, ConcordanceIndex, IntegratedBrier)):
            return None
        even = np.zeros(len(y))
        if self.objective != "cox":
            even = np.tile(np.cumsum(self._curve.hazard), (len(y), 1))
        try:
            metric(y, even)
        except UndefinedMetricError as err:
            return f"because {err}", "validate on rows with more events or longer times"
        return None

    def _refit_params(self) -> dict[str, Any]:
        params = super()._refit_params()
        if self.objective == "cox" or not getattr(self, "used_init_model_", False):
            # else init_model brings them
            params["n_intervals"] = self._n_intervals
        return params

    def _inverse_target(self) -> Callable[[np.ndarray], np.ndarray] | None:
        return None if self.objective == "cox" else hazard_from_probabilities

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _hazard(self, output: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """The cumulative hazard of every member after that many of the event times, from
        ``output`` ``(n, m, outputs)``. ``(n, m, t)``, for steps ``(t,)`` or ``(n, t)``."""
        if self._log_base is not None:
            return cox_hazard(output, np.moveaxis(self._log_base[:, steps], 0, -2))
        gained = self._curve.within(np.r_[0.0, self._curve.total][steps])
        return output @ np.swapaxes(gained, -1, -2)

    def _steps(self, times: np.ndarray) -> np.ndarray:
        """How many of the event times come up to each of ``times``."""
        return np.searchsorted(self._curve.times, times, side="right")

    def _read_alive_at(self, alive_at: Any, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The times, and the cumulative hazard of each row up to its own, both ``(n,)``."""
        alive_at = self._check_alive_at(alive_at, len(output))
        # At 0 the row is alive before the events there.
        steps = np.where(alive_at > 0, self._steps(alive_at), 0)
        return alive_at, self._mean_hazard(output, steps[:, None])[:, 0]

    def _check_alive_at(self, alive_at: Any, n_rows: int) -> np.ndarray:
        alive_at = np.asarray(alive_at, dtype=np.float64)
        if alive_at.shape not in ((), (n_rows,)):
            raise ValueError(f"alive_at must be a number or {n_rows} of them, one for each row")
        if (wrong := ~((alive_at >= 0) & (alive_at <= self._curve.seen))).any():
            raise ValueError(
                f"alive_at must be between 0 and {self._curve.seen!r}, the longest time of the "
                f"training rows. It is not for {wrong.sum()} of the {wrong.size} rows: leave these "
                "out, or fit again with rows that were observed for longer"
            )
        return np.broadcast_to(alive_at, n_rows)

    def _mean_hazard(self, output: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """That of the mean of the members' survival curves, ``(n, t)``."""
        hazard = self._hazard(output, steps)
        return np.log(hazard.shape[1]) - np.logaddexp.reduce(-hazard, axis=1)

    def predict_cumulative_hazard(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """``-log`` of :meth:`predict_survival_function`, ``(n, len(times))``."""
        self._warn_of_times(X, alive_at, times)
        return self._cumulative_hazard(X, times, alive_at)

    def _read_times(self, times: Any, n_rows: int) -> np.ndarray:
        """``(t,)`` or, with times of its own for each row, ``(n, t)``."""
        if times is None:
            return self.times_
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        if times.ndim > 1 and times.shape != (n_rows, times.shape[1]):
            raise ValueError(
                "times must be a list for all rows, or a table with one line for each of the "
                f"{n_rows} rows, got the shape {times.shape}"
            )
        if np.isnan(times).any():
            raise ValueError("times must not contain NaN")
        return times

    def _warn_of_times(
        self, X: Any, alive_at: Any, times: Any = None, found: np.ndarray | None = None,
        others: Sequence[MasaSurvival] | None = None,
    ) -> None:  # fmt: skip
        """Where all of ``times`` are over at ``alive_at`` or some come after all training rows,
        or a curve has to pass a stretch of time that says too little, before the last of the
        ``times`` or the one that was ``found`` ``(n,)``. The end of the curve is such a stretch
        only for a row that is known to be alive later than at 0, because seen from there hardly
        any row comes so far. It is for the events of the model and ``others`` together, which are
        of the same rows."""
        self._check_fitted()
        level = 3 if others is None else 4
        start, end = self._check_alive_at(alive_at, len(X)), np.full(len(X), np.inf)
        if times is not None:
            end = np.broadcast_to(self._read_times(times, len(X)).max(axis=-1, initial=0), len(X))
        if (over := (start > 0) & (end <= start)).any():
            later = "alive_at[:, None] + 30" if np.ndim(alive_at) else "alive_at + 30"
            warnings.warn(
                f"{over.sum()} of the {len(over)} rows are known to be without the event at all "
                "the times that you ask about, because times count from 0, not from alive_at. "
                f"For the next 30 days of each row, predict_survival_function takes {later} as "
                "the times",
                stacklevel=level,
            )
        if times is not None and (over := end > self.last_time_).any():
            warnings.warn(
                f"the training rows say nothing about times after {self.last_time_!r}, the longest "
                "of theirs: the curves are flat there, as if nothing happened any more. You ask "
                f"about such a time for {over.sum()} of the {len(over)} rows",
                stacklevel=level,
            )
        end = end if found is None else found
        missed = sum(model._curve.missed(start, end) for model in (self, *(others or ())))
        missed[:, -1] *= (start > 0) & (end <= self.last_time_)
        if (some := missed.sum(axis=1) > 0.01).any():
            crossed = self._curve.unwatched[missed[some].any(axis=0)].tolist()
            stretches = " and ".join(f"from {a!r} to {b!r}" for a, b in crossed)
            warnings.warn(
                f"fewer than ten training rows were under observation {stretches}: the curves "
                "know of that time only what happened to these, and nothing if there was nobody, "
                "so all their later values, not only those of that time, may be far off (too high "
                f"if there was nobody), for {some.sum()} of the {len(some)} rows. For rows known "
                "to be without the event at a later time, give it as alive_at",
                stacklevel=level,
            )

    def _cumulative_hazard(self, X: Any, times: Any = None, alive_at: Any = 0.0) -> np.ndarray:
        output = self._predict_members_transformed(X).astype(np.float64)
        return self._hazard_since(output, self._read_times(times, len(output)), alive_at)

    def _hazard_since(self, output: np.ndarray, times: np.ndarray, alive_at: Any) -> np.ndarray:
        start, past = self._read_alive_at(alive_at, output)
        hazard = self._mean_hazard(output, self._steps(times)) - past[:, None]
        return np.where(times <= np.where(start > 0, start, -1.0)[:, None], 0.0, hazard.clip(0.0))

    def predict_survival_function(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """The probability of no event up to each of ``times``, ``(n, len(times))``; at
        ``times_`` if ``None``. ``times`` may also be ``(n, t)``, with times of its own for each
        row. After the last of ``times_`` the probability no longer falls.

        ``alive_at``, a number or one for each row: how long the row is known to be without the
        event already. The probability is 1 up to then. All times count from 0: that of 30 more
        days is at ``times=alive_at[:, None] + 30``."""
        self._warn_of_times(X, alive_at, times)
        return np.exp(-self._cumulative_hazard(X, times, alive_at))

    def predict_quantile(self, X: Any, q: float = 0.5, *, alive_at: Any = 0.0) -> np.ndarray:
        """The time by which the event has happened with probability ``q``, ``(n,)``: the
        median by default. It is one of the event times of the training rows, or ``inf`` where
        the curve does not come that far by the last of them. ``alive_at`` as in
        :meth:`predict_survival_function`; the time counts from 0 all the same."""
        if not isinstance(q, Real) or not 0.0 < q < 1.0:
            raise ValueError(f"q must be a number between 0 and 1, got {q!r}")
        self._check_fitted()
        output = self._predict_members_transformed(X).astype(np.float64)
        enough = self._read_alive_at(alive_at, output)[1] - np.log1p(-q)

        def reached(steps: np.ndarray) -> np.ndarray:
            return self._mean_hazard(output, steps[:, None])[:, 0] >= enough

        times = self._curve.times
        before, by = np.zeros(len(output), dtype=np.int64), np.full(len(output), len(times))
        found = reached(by)
        for _ in range(len(times).bit_length()):  # halves the steps that may be the first
            middle = (before + by) // 2
            past = reached(middle)
            before, by = np.where(past, before, middle), np.where(past, middle, by)
        quantile = np.where(found, times[by - 1], np.inf)
        self._warn_of_times(X, alive_at, found=quantile)
        return quantile

    def predict_mean_time(
        self, X: Any, until: float | None = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """The mean time without the event up to ``until``, ``(n,)``, by default up to the
        longest time of the training rows, which differs between models: a row whose event
        comes later counts as ``until`` (the restricted mean survival time). It is the area
        under the survival curve. The mean without such an end is not known where rows are
        censored. ``alive_at`` as in :meth:`predict_survival_function`; the time counts from 0
        all the same."""
        self._check_fitted()
        asked, known = until, self._curve.seen
        if until is None:
            until = known
        elif isinstance(until, bool) or not isinstance(until, Real) or not 0 < until <= known:
            raise ValueError(
                f"until must be a number above 0 and at most {known!r}, how long the curves are "
                f"known, got {until!r}"
            )
        self._warn_of_times(X, alive_at, asked)
        output = self._predict_members_transformed(X).astype(np.float64)
        start, past = self._read_alive_at(alive_at, output)
        start = np.minimum(start, until)
        times = self._curve.times
        ends = np.r_[0.0, times[times < until], until]  # of what follows 0, 1, ... event times
        area = np.zeros(len(output))
        size = max(_VALUES_AT_ONCE // max(output.shape[0] * output.shape[1], 1), 1)
        for first in range(0, len(ends) - 1, size):
            steps = np.arange(first, min(first + size, len(ends) - 1))
            # The share of S(start) that is left. Before the start, where it may be anything, the
            # width is 0.
            log_share = past[:, None, None] - self._hazard(output, steps)
            survival = np.exp(np.minimum(log_share, 50.0)).mean(axis=1)
            width = ends[steps + 1] - np.clip(start[:, None], ends[steps], ends[steps + 1])
            area += (survival * width).sum(axis=1)
        return start + area

    def predict(self, X: Any) -> np.ndarray:
        """Risk, ``(n,)``: the probability that the event has happened by then, averaged over
        ``times_``. The sooner a row is likely to have its event, the larger. If hazards are
        proportional it orders the rows as their hazard ratio does. It rounds to 1 for rows
        that are all but sure to have had their event; :meth:`score` still orders those."""
        return -np.expm1(-self._cumulative_hazard(X)).mean(axis=1)

    def score(self, X: Any, y: Any) -> float:
        """Harrell's concordance index of :meth:`predict`."""
        return self._c_index(X, as_survival_target(y))

    def _c_index(self, X: Any, y: np.ndarray) -> float:
        risk = mean_log_odds(self._cumulative_hazard(X))
        return concordance_index(y[:, 0], y[:, 1], risk, entries(y))

    def evaluate(
        self, X: Any, y: Any, metric: str = "survival_nll", times: Any = None
    ) -> float:
        """One of the metrics of ``eval_metric`` by the curves that the model predicts, also
        with ``"cox"``. ``"survival_nll"`` and ``"ibs"``: smaller is better. ``"c_index"`` is
        :meth:`score`. ``"ipa"``: the share of the ``"ibs"`` of the Kaplan-Meier curve of all
        training rows that is gone, 1 for a perfect prediction and below 0 for one that is
        worse than this curve. ``"auc"``: how often a row that has its event until a time has a
        higher predicted probability of it than one that has not; larger is better.

        ``times``: where ``"ibs"`` and ``"ipa"`` compare the curves, by default at ``times_``,
        which differ between models, and the one time of ``"auc"``. ``"survival_nll"`` counts in
        steps of the curve of the training rows, and compares models with the same training rows
        and weights only."""
        self._check_fitted()
        if metric not in (*METRICS, "ipa", "auc"):
            raise ValueError(
                f"Unknown survival metric {metric!r}. Available: {(*METRICS, 'ipa', 'auc')}"
            )
        if times is not None and metric != "auc":
            if metric not in ("ibs", "ipa"):
                raise ValueError('times is for "ibs", "ipa" and "auc" only')
            times = check_rising(times)
        y = as_survival_target(y)
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows and y has {len(y)}")
        if metric == "c_index":
            return self._c_index(X, y)
        if metric == "auc":
            times = time_of_auc(times, y, self._curve.seen)
            return event_auc(y, self._cumulative_hazard(X, times)[:, 0], float(times[0]))
        if metric in ("ibs", "ipa"):
            seen, grid = self._curve.seen, self.times_ if times is None else times
            if metric == "ipa" and grid[-1] > seen:
                message = f"the Kaplan-Meier curve of the training rows ends at {seen!r}"
                if grid[0] > seen:
                    raise UndefinedMetricError(f"'ipa' is undefined at these times: {message}")
                warnings.warn(
                    f"ipa goes without the times {grid[grid > seen].tolist()}, because {message}",
                    stacklevel=2,
                )
                grid = grid[grid <= seen]
            brier = brier_score(grid, y, seen, metric, given=times is not None)
            error = brier(y, self._cumulative_hazard(X, brier.times))
            if metric == "ibs":
                return error
            everybody = read_steps((self._curve.times, self._curve.total), brier.times, 0.0)
            reference = brier(y, np.tile(everybody, (len(y), 1)))
            if reference == 0:
                raise UndefinedMetricError(
                    "'ipa' is undefined: the curve of all training rows has no error at these times"
                )
            return 1.0 - error / reference
        (time, event), entry = y.T[:2], entries(y)
        output = self._predict_members_transformed(X).astype(np.float64)
        first = np.searchsorted(self._curve.times, time)
        died = (event > 0) & (first < len(self._curve.times))  # after the last, nothing is known
        before = np.where(died, first, np.searchsorted(self._curve.times, time, side="right"))
        hazard = self._hazard(output, np.column_stack([before, before + died]))
        log_before = -hazard[:, :, 0]
        # As in the loss, over the step of the curve of all training rows.
        step = np.diff(self._curve.total, prepend=0.0, append=np.inf)[first]
        share = -np.expm1(hazard[:, :, 0] - hazard[:, :, 1]) / step[:, None]
        log_share = np.log(np.maximum(share, _TINY))
        log_likelihood = log_before + np.where(died[:, None], log_share, 0.0)
        loss = np.log(output.shape[1]) - np.logaddexp.reduce(log_likelihood, axis=1)
        if entry is not None:
            loss -= self._mean_hazard(output, self._steps(entry)[:, None])[:, 0]
        return float(loss.mean())

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def save_model(self, path: str) -> None:
        super().save_model(path)
        arrays = {**vars(self._curve), "n_intervals": self._n_intervals}
        if self._log_base is not None:
            arrays["log_base"] = self._log_base
        np.savez(Path(path) / _CURVES, **arrays)

    @classmethod
    def load_model(cls, path: str) -> MasaSurvival:
        model = super().load_model(path)
        with np.load(Path(path) / _CURVES) as stored:
            names = ("times", "total", "cuts", "ends", "seen", "unwatched", "rate")
            model._curve = PopulationCurve(
                *(stored[name] if stored[name].ndim else float(stored[name]) for name in names)
            )
            model._log_base = stored["log_base"] if "log_base" in stored else None
            model._n_intervals = int(stored["n_intervals"])
        return model


def check_rising(times: Any) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64)
    if (
        times.ndim != 1 or not len(times) or not np.isfinite(times).all()
        or times[0] < 0 or (np.diff(times) <= 0).any()
    ):  # fmt: skip
        raise ValueError("times must rise, be finite and not negative")
    return times


def time_of_auc(times: Any, y: np.ndarray, seen: float) -> np.ndarray:
    """The one time ``(1,)`` of ``"auc"``, which the rows ``y`` have to reach."""
    try:
        times = check_rising(np.atleast_1d(np.asarray(times, dtype=np.float64)))
    except (TypeError, ValueError):
        times = np.empty(0)
    if len(times) != 1:
        raise ValueError("'auc' needs one time: evaluate(X, y, \"auc\", times=...)")
    if entries(y) is not None:
        raise UndefinedMetricError("'auc' needs rows that were observed from time 0")
    if not IntegratedBrier(times).reached(y).all():
        raise UndefinedMetricError(
            f"'auc' is undefined: too few of the {len(y)} rows could have been observed until "
            f"{times[0]!r}"
        )
    _warn_after(times, seen)
    return times


def _warn_after(times: np.ndarray, seen: float) -> None:
    if (unknown := times[times > seen]).size:
        warnings.warn(
            f"the times {unknown.tolist()} are after {seen!r}, the longest "
            "time at which the training rows say anything: the curves are flat there",
            stacklevel=4,
        )


def brier_score(
    times: np.ndarray, y: np.ndarray, seen: float, name: str, given: bool
) -> IntegratedBrier:
    """That at ``times``, which warns of those that the rows ``y`` do not reach, if the user has
    ``given`` them, and of those after ``seen``, the longest time of the training rows."""
    brier = IntegratedBrier(times)
    reached = brier.reached(y)
    if given and not reached.all():
        warnings.warn(
            f"{name} goes without the times {times[~reached].tolist()}, because too "
            f"few of the {len(y)} rows could have been observed that long",
            stacklevel=3,
        )
    _warn_after(times[reached], seen)
    return brier


def as_survival_target(y: Any, causes: Sequence[float] = (1,)) -> np.ndarray:
    """Any accepted form of right-censored times as a float64 ``(n, 2)`` array of the time
    and the event (0 or one of ``causes``). If a row came under observation after time 0, a
    third column holds when each did: last, so that nothing takes it for the time."""
    if isinstance(y, tuple) and len(y) in (2, 3):
        *start, time, event = y
    elif isinstance(y, pd.DataFrame) and y.shape[1] in (2, 3):
        *start, time, event = (y.iloc[:, i] for i in range(y.shape[1]))
    else:
        y = np.asarray(y)
        if y.dtype.names is not None:
            flags = [name for name in y.dtype.names if y.dtype[name].kind == "b"]
            if len(y.dtype.names) not in (2, 3) or len(flags) != 1:
                raise ValueError(
                    "a structured y needs one boolean field (the event) and one numeric field "
                    f"(the time), or two (the start and the time), got {y.dtype}"
                )
            *start, time = (y[name] for name in y.dtype.names if name != flags[0])
            event = y[flags[0]]
        elif y.ndim == 2 and y.shape[1] in (2, 3):
            *start, time, event = y.T
        else:
            raise ValueError(
                "y must be a tuple (time, event) or (start, time, event), an array or DataFrame "
                f"with these columns, or a structured array, got shape {y.shape}"
            )
    order = "the start comes first, then the time" if start else "the time comes first"
    try:
        time = np.asarray(time, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"times must be numbers: {err}") from err
    if not (np.isfinite(time) & (time >= 0)).all():
        raise ValueError(f"times must be finite and not negative, and {order} in y")
    known = "1" if tuple(causes) == (1,) else f"one of causes={list(causes)}"
    try:
        event = np.asarray(event, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"events must be 0 (censored) or {known}: {err}") from err
    if len(others := np.setdiff1d(event, (0.0, *causes))):
        raise ValueError(
            f"events must be 0 (censored) or {known}, and {order} in y; got {others[0]:g}"
        )
    if len(time) != len(event):
        raise ValueError(f"y has {len(time)} times and {len(event)} events")
    y = np.column_stack([time, event])
    if not start:
        return y
    try:
        start = np.asarray(start[0], dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"starts must be numbers: {err}") from err
    if len(start) != len(y):
        raise ValueError(f"y has {len(start)} starts and {len(y)} times")
    wrong = ~((start >= 0) & ((start < time) | (time == 0) & (start == 0)))
    if wrong.any():
        raise ValueError(
            "in y the start comes first, then the time, then the event. A start must not be "
            "negative, and must be before the time (both count from the same 0), which is not so "
            f"in {wrong.sum()} of the {len(y)} rows"
        )
    return np.column_stack([y, start]) if start.any() else y
