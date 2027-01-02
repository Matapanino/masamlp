"""MasaSurvival: right- or interval-censored survival times."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.special import betaln

from masamlp.core.device import module_device, resolve_predict_amp
from masamlp.core.metrics import BaseMetric, UndefinedMetricError, evaluate_metric
from masamlp.core.objectives import (
    _MAX_LOG,
    BaseObjective,
    CoxPartialLikelihood,
    GroupedHazard,
    IntervalHazard,
    transform_members,
)
from masamlp.core.survival import (
    _TINY,
    ConcordanceIndex,
    IntegratedBrier,
    PopulationCurve,
    SurvivalNLL,
    common_level,
    cox_baseline,
    cox_hazard,
    entries,
    event_auc,
    hazard_from_probabilities,
    mean_log_odds,
    read_steps,
)
from masamlp.core.trainer import EvalSet, predict_transformed
from masamlp.data.dataset import TabularData
from masamlp.models import _MODEL_REGISTRY
from masamlp.sklearn import BaseMasaModel, _as_the_preprocessing_reads
from masamlp.utils.notices import warn
from masamlp.utils.validation import (
    as_table,
    check_index_order,
    check_mask,
    check_missing_labels,
    check_rows,
    check_times,
    count_rows,
)

OBJECTIVES = ("hazard", "cox")
METRICS = ("survival_nll", "c_index", "ibs")
_CURVES = "survival.npz"
#: An epoch that so few validation events chose, or fewer, is chosen by chance.
FEW_EVENTS = 10
_VALUES_AT_ONCE = 5_000_000  # of rows x members x event times, as float64
_TIMES_TO_RANK = 200
_ROWS_OF_A_LEVEL = 30_000
#: The c_index on its own training rows from which on a network may know them by heart.
_BY_HEART = 0.95


def interval_times(lower: Any, upper: Any) -> np.ndarray:
    """The ``y`` of :class:`MasaSurvival` for events that are only known to lie between two times.

    ``lower`` is the last time at which a row had not had its event, and ``upper`` the first at
    which it had: two visits, say, or 0 and the first visit. Infinity or a missing value in
    ``upper`` stands for an event that was not seen, and two equal times for one that is known
    exactly. Times count from 0. Returns a structured array with these two fields, one entry
    per row, which can be indexed and split like any other. It has no index, so ``fit`` cannot
    warn if the rows of ``X`` are in another order.

    Between two visits the predicted curves fall evenly, as far as no other rows, with other
    visits or exact times, say when the events were. So trust them most at the visits.

    The event must not be the reason for the visit. A row that is seen soon after its event because
    of it, such as a patient who comes with the complaint, needs the time of that visit as both
    ends. No event may count after the last visit that was planned for its row, however it became
    known: the rows without one end there. A ``sample_weight`` says how much a row counts, not for
    how many rows it stands: if one line stands for 200 persons, repeat it."""
    check_index_order(lower, upper, names=("lower", "upper"))
    columns = []
    for name, values in (("lower", lower), ("upper", upper)):
        if isinstance(values, np.ma.MaskedArray):
            values = np.ma.filled(values.astype(np.float64), np.nan)
        elif np.asarray(values).dtype == object:
            values = np.where(pd.isna(values), np.nan, values)
        x = _numbers(values, name)
        if x.ndim != 1 and not (x.ndim == 2 and x.shape[1] == 1):
            raise ValueError(f"{name} must be one column")
        if (x < 0).any():
            raise ValueError(f"{name} times must not be negative")
        columns.append(x.reshape(-1))
    lower, upper = columns
    if len(lower) != len(upper):
        raise ValueError("lower and upper must have the same length")
    if not len(lower):
        raise ValueError("expected at least one row")
    if not np.isfinite(lower).all():
        raise ValueError("lower must be finite: give 0 where nothing is known before upper")
    if (lower > upper).any():
        raise ValueError("lower must not be later than upper")
    y = np.empty(len(lower), dtype=[("lower", "f8"), ("upper", "f8")])
    y["lower"], y["upper"] = lower, np.where(np.isnan(upper), np.inf, upper)
    return y


class MasaSurvival(BaseMasaModel):
    """Tabular deep learning for right- or interval-censored times.

    ``y`` is a tuple ``(time, event)``, an array or DataFrame with these two columns, or a
    structured array with a boolean and a numeric field, as scikit-survival uses. The event
    is 1 if it happened at that time and 0 if the row was only observed until then.
    scikit-learn's cross-validation cannot split a tuple; it needs one of the other forms.
    If rows were not watched from time 0 on, give the start of their observation before the
    time: ``(start, time, event)``. All times count from the same 0.

    If an event is only known to lie between two visits, give :func:`interval_times`, with
    ``objective="hazard"``. The curves then also fall between visits, the time intervals end at
    visits, and a row counts as under observation until the visit that found its event. The
    metrics are ``"survival_nll"`` and ``"c_index"``, over the pairs in which one event was
    surely first.
    A metric of your own gets the middle of the interval (or the last visit), the event, and
    both ends, as four columns.

    ``objective``:

    - ``"hazard"``: the time axis is cut into intervals, and the network says by what factor
      the hazard of a row differs from that of all training rows in each of them.
    - ``"cox"``: one factor per row for all times, trained by the Cox partial likelihood
      within each batch. After the training, every member gets a baseline of its own.

    ``n_intervals`` is the number of intervals; ``None`` takes a tenth of the number of
    events, but at least 2 and at most 6 (``"cox"``: 5 and 30). They end at event times and hold
    the same share of the events; ends that fall on the same time are one. The
    predicted cumulative hazard rises in steps at the event times of the training rows and
    stays flat after the last of them. :meth:`n_at_risk` counts the training rows on which a
    time rests; beyond ``last_time_``, the longest of theirs, there are none. With
    ``"hazard"``, a fit from ``init_model`` takes the network and the intervals from that model,
    and the curve that the factors multiply from the new rows.

    ``times`` are the times that count where none are asked for: :meth:`predict` gives the
    probability of the event by then, averaged over them, so with ``times=[365]`` that of the
    first year. ``None`` takes the ends of the intervals up to ``watched_until_``, which depend
    on the training rows. ``times`` does not change the fit, and may be set after it.

    ``eval_metric`` is ``"survival_nll"`` (default), ``"c_index"``, ``"ibs"`` or a function
    ``(y_true, y_pred)``. ``y_true`` has the columns time and event, and ``y_pred`` holds the
    cumulative hazard at the end of each interval, or with ``"cox"`` the log hazard ratio of
    each row. ``"ibs"`` compares at the ends of the intervals, too, after ``watched_until_`` as
    well.

    Several members (``n_ens``, or the inner ones of ``tabm``) average their survival
    curves. With ``objective="hazard"``, ``snapshots`` (``"cycle"`` or a list of epochs) mixes
    those of several epochs of each member, with weights chosen on the validation rows. See
    ``docs/survival.md``.
    """

    def __init__(
        self,
        *,
        model: str = "resnet",
        model_params: dict[str, Any] | None = None,
        objective: str = "hazard",
        n_intervals: int | None = None,
        times: Any = None,
        eval_metric: Any = None,
        early_stopping_rounds: int | None = None,
        restore_best: bool = False,
        snapshots: str | Sequence[int] | None = None,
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
        self.n_intervals = n_intervals
        self.times = times

    @property
    def times_(self) -> np.ndarray:
        """``times``, or without it the ends of the time intervals up to :attr:`watched_until_`.
        That time stands for those after it. All ends if there was no event until then, because
        the curves are still 1 there."""
        if self.times is not None:
            return check_rising(self.times)
        cuts, until = self._curve.cuts, self._curve.enough_until
        return np.unique(np.minimum(cuts, until)) if 0 < until >= self._curve.times[0] else cuts

    @property
    def last_time_(self) -> float:
        """The longest time of the training rows: they say nothing about later ones."""
        return self._curve.seen

    @property
    def watched_until_(self) -> float:
        """The last time that ten training rows reached (half of them, if there are less than
        20), or 0 if there never were so many under observation at once."""
        return self._curve.enough_until

    def n_at_risk(self, times: Any = None) -> np.ndarray:
        """How many training rows were under observation just before each of ``times``, at
        ``times_`` if ``None``: those that had come by then and neither had their event nor were
        censored. This is what a prediction for that time, and for all later ones, rests on."""
        self._check_fitted()
        times = self.times_ if times is None else _numbers(times, "times")
        return self._curve.n_at_risk(times)

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def _read_target(self, y: Any) -> np.ndarray:
        target = as_survival_target(y)
        if target.shape[1] == 4 and self.objective == "cox":
            raise ValueError('interval_times needs objective="hazard"')
        return target

    def _setup_target(
        self,
        y: np.ndarray,
        weight: np.ndarray | None = None,
        init_model: BaseMasaModel | None = None,
    ) -> tuple[BaseObjective, np.ndarray]:
        self._log_base = None
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        if self.objective == "cox" and self.snapshots is not None:
            raise ValueError(
                'snapshots needs objective="hazard": with "cox" every epoch would need a baseline '
                "curve of its own"
            )
        n_intervals = self.n_intervals
        if self.times is not None:
            check_rising(self.times)
        if n_intervals is not None and (
            isinstance(n_intervals, bool)
            or not isinstance(n_intervals, Integral)
            or n_intervals < 1
        ):
            raise ValueError(f"n_intervals must be None or a positive int, got {n_intervals!r}")
        builder = _MODEL_REGISTRY.get(self.model)
        if any(hasattr(builder, name) for name in ("set_candidates", "computes_loss", "solve")):
            raise ValueError(
                f"model={self.model!r} does not work with MasaSurvival: it reads the targets of "
                "training rows, has a loss of its own or is solved for the squared error"
            )
        members = [m.get("model_params") for m in self.member_params or [] if isinstance(m, dict)]
        for name in ("brier_coefficient", "mixture_alpha"):
            if any((params or {}).get(name) for params in (self.model_params, *members)):
                raise ValueError(f"{name} is for classes, not for MasaSurvival")
        self._intervals = y.shape[1] == 4
        if self._intervals:
            self._check_interval_metrics()
        if init_model is not None:
            if self._intervals or getattr(init_model, "_intervals", False):
                raise ValueError("init_model cannot be used with interval_times")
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
        warn_of_last_events(y[seen], rows[2])
        if init_model is None or self.objective == "cox":
            # One factor for all times would pull the hazard ratios of rows towards 1, because
            # rows at high risk leave first. "cox" has no factors to learn, only a grid.
            fewest, most = (5, 30) if self.objective == "cox" else (2, 6)
            self._n_intervals = n_intervals or max(fewest, min(most, events // 10))
            if self._intervals:
                self._curve = PopulationCurve.from_intervals(y[seen], rows[2], self._n_intervals)
                # All rows enter at zero, so follow-up can only decrease: no gaps.
                return IntervalHazard(self._curve.hazard), self._curve.pack(y)
            self._curve = PopulationCurve.fit(*rows, self._n_intervals, entry=late)
        else:  # its outputs are factors in these intervals
            self._n_intervals, cuts = init_model._n_intervals, init_model._curve.cuts
            self._curve = PopulationCurve.fit(*rows, self._n_intervals, cuts, late)
        if self.objective == "cox":
            rank = np.unique(time, return_inverse=True)[1]
            scale = np.ones(len(y)) if weight is None else weight / weight.mean()
            return CoxPartialLikelihood(), np.stack([rank, event * seen, scale], axis=1)
        warn_of_gaps(self._curve.gaps, self._curve.few)
        located = self._curve.locate(time, event, entry)
        if init_model is not None:
            self._warn_of_other_times(located[seen])
        return GroupedHazard(self._curve.hazard), located

    def _warn_of_other_times(self, located: np.ndarray) -> None:
        """Where the intervals of ``init_model`` do not suit the times of these rows."""
        n_intervals = len(self._curve.cuts)
        events = np.bincount(located[located[:, 2] > 0, 0].astype(np.int64), minlength=n_intervals)
        several = np.diff(self._curve.ends, prepend=0) > 1  # one factor suits a single time
        share = (events * several).max() / events.sum()
        if n_intervals > 1 and share > (0.9 if n_intervals == 2 else 0.5):
            warn(
                f"{share:.0%} of the events are in one of the {n_intervals} time intervals of "
                "init_model, where one factor stands for all times; the times need the same unit",
            )

    def _adapt_start(self, model: torch.nn.Module, train: TabularData) -> None:
        """The factors that ``model`` learned say how rows differ from the curve of the rows
        that it learned from. The curve of these rows already holds what they have in common,
        so take that out of the factors in each interval."""
        bias = getattr(getattr(model, "output_layer", None), "bias", None)
        size = len(self._curve.cuts)
        if self.objective == "cox":
            return
        if bias is None or bias.shape[-1:] != (size,):
            warn(
                f"model={self.model!r} has no output_layer with one bias per time interval: what "
                "the training rows have in common, such as a higher risk than those of init_model, "
                "counts twice at the start",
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

    def _learn_from_training_rows(
        self, X: Any, y: np.ndarray, weight: np.ndarray | None, *, unwatched: bool
    ) -> None:
        seen = np.ones(len(y), dtype=bool) if weight is None else weight > 0
        if self.objective == "cox":
            (time, event), scores = y[seen].T, self._predict_members_transformed(X)[seen, :, 0]
            weight = None if weight is None else weight[seen]
            times = self._curve.times
            base = [cox_baseline(time, event, score, weight, times) for score in scores.T]
            self._log_base = np.insert(np.stack(base), 0, -np.inf, axis=1)
        if not unwatched or hasattr(self.model_, "set_candidates"):  # which finds the row itself
            return
        died, others = np.flatnonzero(seen & (y[:, 1] > 0)), np.flatnonzero(seen & (y[:, 1] == 0))
        if len(died) < FEW_EVENTS:
            return
        rows = np.r_[tuple(part[:: len(part) // 1000 or 1] for part in (died, others))]
        X = as_table(X, same_values=self.preprocessor_.same_values_)
        take = X.iloc if isinstance(X, pd.DataFrame) else _as_the_preprocessing_reads(X, None)
        output, log_weights = self._outputs(take[rows])
        # These rank the rows like all the times, which in a large table take gigabytes and longer
        # than the training.
        times = self._curve.times
        few = np.linspace(0, len(times) - 1, min(_TIMES_TO_RANK, len(times))).astype(int)
        size = max(_VALUES_AT_ONCE // (output.shape[1] * len(few)), 1)
        risk = np.concatenate([
            mean_log_odds(self._hazard_since(part, log_weights, times[few], 0.0))
            for part in np.split(output.astype(np.float64), range(size, len(rows), size))
        ])
        try:
            score = ConcordanceIndex()(y[rows], risk)
        except UndefinedMetricError:
            return
        if score > _BY_HEART:
            warn(
                f"on the training rows the c_index is above {_BY_HEART}. Either the times are easy "
                "to tell, or the network knows its rows by heart, and its curves can be worse for "
                "new rows than one curve for all: fit saw no other rows to tell which. Set "
                "validation_fraction=0.2, restore_best=True, and then refit(X, y)",
                topic="memorized training rows",
            )

    def _hold_out(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        X, y, weight, ((X_held, held),) = super()._hold_out(*args, **kwargs)
        if parts := self._apart([(y, held)]):
            warn(
                f"{parts}, validation_fraction has put some of them on both sides, and the "
                "validation is too good: give an eval_set with all rows of its subjects",
            )
        return X, y, weight, [(X_held, self._as_given(held))]

    def _as_given(self, y: np.ndarray) -> np.ndarray:
        if y.shape[1] == 4:
            return interval_times(*y[:, 2:].T)
        return y[:, [2, 0, 1]] if y.shape[1] == 3 else y  # the start comes first outside

    def _apart(self, sides: Iterable[tuple[np.ndarray, np.ndarray]]) -> str | None:
        """In a table of stretches, rows enter late where others end without the event, or a day
        later. Rows of other subjects do so by chance, and just as often two or three days later.
        If the held out rows are without some of these others, subjects are on both sides."""
        late = held_late = ended = 0
        follow, chance = np.zeros((2, 2)), 0.0  # of all rows and of those held out, by the gap
        for train, held in sides:
            if train.shape[1] != 3 or not (held[:, 2:] > 0).any():
                continue
            rows = np.concatenate([train, held])
            steps = np.diff(np.unique(rows[:, [0, 2]]))
            day = steps[steps > 1e-9 * rows[:, 0].max()].min(initial=np.inf)  # or another unit
            late, held_late = late + (rows[:, 2] > 0).sum(), held_late + (held[:, 2] > 0).sum()
            ended += (rows[:, 1] == 0).sum()
            follow += [[_follow(y, day, gap) for gap in (0, 1)] for y in (rows, held)]
            chance += np.mean([_follow(rows, day, gap) for gap in (-3, -2, 3, 4)])
        if late == 0:
            return None
        found, inside = follow[:, follow[0].argmax()]
        if found - chance < max(0.2 * late, 5 * np.sqrt(chance + 1)) and not (
            found >= 0.95 * late and late >= ended / 3  # the same few times for all subjects
        ):
            return None
        if found / late - inside / held_late < max(0.01, 3 / held_late):
            return None
        return (
            f"{found / late:.0%} of the rows that enter late begin where another row ends without "
            "the event. If these are stretches of the same subjects"
        )

    def _too_few(self, y: np.ndarray, groups: np.ndarray | None = None) -> str | None:
        had, once = y[:, 1] > 0, ""
        events = int(had.sum())
        if groups is not None and events:  # such as a failed machine with a row for each day
            own = pd.Series(had).groupby(groups, sort=False).agg(["sum", "size"]).to_numpy()
            counted = np.minimum(own[:, 0], 1 + own[:, 1] - own[:, 0]).sum()
            if counted < events:
                once = ", where those of a group count once and for each of its rows without one"
            events = int(counted)
        if events >= FEW_EVENTS:
            return None
        found = {0: "no event", 1: "only 1 event"}.get(events, f"only {events} events")
        return (
            f"{found}{once}: too few to be sure of the best epoch"
        )

    def _common_times(
        self, y: np.ndarray, weight: np.ndarray | None, splits: Iterable[tuple[np.ndarray, ...]]
    ) -> np.ndarray:
        if self.times is not None:
            return check_rising(self.times)
        if y.shape[1] == 4:  # the visits, where the curves are known best
            y = np.column_stack([np.where(y[:, 1] > 0, y[:, 3], y[:, 2]), y[:, 1]])
        counts = np.ones(len(y), dtype=bool) if weight is None else weight > 0
        events = np.sort(y[counts & (y[:, 1] > 0), 0])
        known = np.ones(len(events), dtype=bool)  # by the rows on both sides of every fold
        for train, held in splits:
            rows, scored = y[train[counts[train]]], y[held[counts[held]]]
            curve = PopulationCurve.fit(rows[:, 0], rows[:, 1], None, 1, entry=entries(rows))
            known &= events <= curve.enough_until
            if entries(scored) is None:
                known &= IntegratedBrier(events).reached(scored[:, :2])
        events = events[known] if known.any() else events
        size = max(5, min(30, len(events) // 10))
        last = np.ceil(np.arange(1, size + 1) * len(events) / size).astype(np.int64) - 1
        return np.unique(events[last])

    def _score_rows(
        self, X: Any, y: np.ndarray, pred: np.ndarray, weight: np.ndarray | None = None
    ) -> float:
        """The first metric, by the predicted curves: with ``"cox"`` they need the baseline,
        which the metrics during the fit do without."""
        metric = self._resolve_metrics(self.objective_)[0]
        if type(metric) in (SurvivalNLL, ConcordanceIndex, IntegratedBrier):
            try:
                return self.evaluate(X, self._as_given(y), metric.name)
            except UndefinedMetricError:
                return float("nan")
        if self.objective == "cox":
            output = self._predict_members_transformed(X)[:, :, 0].mean(axis=1)
        else:
            output = self._cumulative_hazard(X, self._curve.cuts)
        return evaluate_metric(metric, y, output)

    def _strata(self, y: np.ndarray) -> np.ndarray:
        return y[:, 1]

    def _encode_eval_target(self, y: np.ndarray) -> np.ndarray:
        if y.shape[1] == 4:
            self._check_interval_metrics()
        return y

    def _check_interval_metrics(self) -> None:
        spec = self.eval_metric
        for item in spec if isinstance(spec, list | tuple) else [spec]:
            if isinstance(item, IntegratedBrier) or isinstance(item, str) and item in (
                "ibs", "ipa", "auc"
            ):
                raise ValueError(
                    "ibs, ipa and auc compare with the times of the events. With interval_times "
                    "the eval_metric can be 'survival_nll' or 'c_index'. For rows with (time, "
                    'event), evaluate(X, y, "ibs") works after the fit'
                )

    def _default_metric_name(self) -> str:
        return "survival_nll"

    def _get_metric(self, name: str) -> BaseMetric:
        if name not in METRICS:
            raise ValueError(f"Unknown survival metric {name!r}. Available: {METRICS}")
        if name == "c_index":
            return ConcordanceIndex()
        if name == "ibs":
            return IntegratedBrier(self._curve.cuts)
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

    def _predict_valid(
        self, model: torch.nn.Module, valid: EvalSet, objective: BaseObjective
    ) -> np.ndarray:
        # The probabilities of the intervals, which the metrics read. ``predict`` has factors.
        return predict_transformed(
            model, valid.data, objective.transform, self.eval_batch_size,
            autocast_dtype=resolve_predict_amp(self.amp_predict, module_device(model)),
            rows=valid.rows,
        )

    def _snapshot_scoring(self, valid, objective, metric, inverse, count):
        if type(metric) is not SurvivalNLL or self.objective != "hazard":
            return super()._snapshot_scoring(valid, objective, metric, inverse, count)

        # Let choose_weights average unit vectors, one per epoch. Keep the likelihoods
        # themselves in logs: even a single epoch can have hazards far above 708.
        logs = []
        y = valid.y_metric
        entry = entries(y)
        steps = self._steps(entry)[:, None] if entry is not None else None

        def predict(model: torch.nn.Module) -> np.ndarray:
            raw = predict_transformed(
                model, valid.data, lambda x: transform_members(x, objective.transform_name),
                self.eval_batch_size,
                autocast_dtype=resolve_predict_amp(self.amp_predict, module_device(model)),
                rows=valid.rows,
            )
            output = raw.reshape(len(y), -1, len(self._curve.cuts)).astype(np.float64)
            likelihood = self._log_likelihood(y, output, warn_late=False)
            terms = [np.logaddexp.reduce(likelihood, axis=1) - np.log(output.shape[1])]
            if steps is not None:
                terms.append(-self._mean_hazard(output, steps, None)[:, 0])
            weights = np.zeros(count)
            weights[len(logs)] = 1.0
            logs.append(np.stack(terms))
            return weights

        def score(weights: np.ndarray) -> float:
            mixed = np.logaddexp.reduce(
                [logs[i] + np.log(weights[i]) for i in np.flatnonzero(weights)]
            )
            loss = -mixed[0] if entry is None else mixed[1] - mixed[0]
            return float(loss.mean())

        return predict, score

    def _inverse_target(self) -> Callable[[np.ndarray], np.ndarray] | None:
        return None if self.objective == "cox" else hazard_from_probabilities

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _outputs(self, X: Any) -> tuple[np.ndarray, np.ndarray | None]:
        """Factors of every epoch and inner member, and their weights on the log scale.
        Without snapshots keep the original arithmetic for equal weights."""
        if getattr(self, "snapshot_weights_", None) is None:
            return self._predict_members_transformed(X), None
        check_rows(X)
        mixtures = self._mixtures()
        nets = [pair for member in mixtures for pair in member]
        data = TabularData(*map(torch.from_numpy, self.preprocessor_.transform(X)))
        preds = self._network_predictions(
            [net for net, _ in nets], data,
            lambda raw: transform_members(raw, self.transform_name_), None,
        )
        blocks = [pred.reshape(len(X), -1, self.out_dim_) for pred in preds]
        weights = [
            np.full(block.shape[1], w / (len(mixtures) * block.shape[1]))
            for block, (_, w) in zip(blocks, nets, strict=True)
        ]
        return np.concatenate(blocks, axis=1), np.log(np.concatenate(weights))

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

    def _read_alive_at(
        self, alive_at: Any, output: np.ndarray, log_weights: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The times, and the cumulative hazard of each row up to its own, both ``(n,)``."""
        alive_at = self._check_alive_at(alive_at, len(output))
        # At 0 the row is alive before the events there.
        steps = np.where(alive_at > 0, self._steps(alive_at), 0)
        return alive_at, self._mean_hazard(output, steps[:, None], log_weights)[:, 0]

    def _check_alive_at(self, alive_at: Any, n_rows: int) -> np.ndarray:
        alive_at = _numbers(alive_at, "alive_at")
        if alive_at.shape not in ((), (n_rows,)):
            raise ValueError(f"alive_at must be a number or {n_rows} of them, one for each row")
        alive_at = np.broadcast_to(alive_at, n_rows)
        if (wrong := ~(alive_at >= 0)).any():
            raise ValueError(f"alive_at must be 0 or more. It is not for {wrong.sum()} rows")
        return alive_at

    def _unknown(self, alive_at: np.ndarray) -> np.ndarray:
        """Which rows have outlived all training rows: nothing is known of them."""
        return alive_at > self._curve.seen

    def _mean_hazard(
        self, output: np.ndarray, steps: np.ndarray, log_weights: np.ndarray | None
    ) -> np.ndarray:
        """That of the mean of the members' survival curves, ``(n, t)``."""
        hazard = self._hazard(output, steps)
        if log_weights is not None:
            return -np.logaddexp.reduce(log_weights[:, None] - hazard, axis=1)
        return np.log(hazard.shape[1]) - np.logaddexp.reduce(-hazard, axis=1)

    def predict_cumulative_hazard(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """``-log`` of :meth:`predict_survival_function`, ``(n, len(times))``."""
        self._warn_of_times(count_rows(X), times, alive_at)
        return self._cumulative_hazard(X, times, alive_at)

    def _read_times(self, times: Any, n_rows: int) -> np.ndarray:
        """``(t,)`` or, with times of its own for each row, ``(n, t)``."""
        if times is None:
            return self.times_
        times = np.atleast_1d(_numbers(times, "times"))
        if times.ndim > 1 and times.shape != (n_rows, times.shape[1]):
            raise ValueError(
                "times must be a list for all rows, or a table with one line for each of the "
                f"{n_rows} rows, got the shape {times.shape}"
            )
        if np.isnan(times).any():
            raise ValueError("times must not contain NaN")
        return times

    def _warn_of_times(self, n_rows: int, times: Any, alive_at: Any = 0.0) -> None:
        """Where all ``times`` are over at ``alive_at``, or some come after the last one that
        enough training rows reached."""
        self._check_fitted()
        asked = self._read_times(times, n_rows)
        if (times is not None and np.shape(alive_at) == asked.shape == (n_rows,)
                and (np.diff(asked) < 0).any()):  # a list for all rows mostly rises
            warn(
                f"every row gets all {n_rows} times, so the answer has the shape {(n_rows,) * 2}. "
                "For one time per row give np.asarray(times)[:, None]",
            )
        end = asked.max(axis=-1, initial=0)
        self._warn_of_the_past(n_rows, end, alive_at)
        self._warn_of_few(n_rows, end, alive_at)

    def _warn_of_the_past(self, n_rows: int, end: Any, alive_at: Any) -> None:
        start = self._check_alive_at(alive_at, n_rows)
        if not (over := (start > 0) & (end <= start) & ~self._unknown(start)).any():
            return
        later = "alive_at[:, None] + 30" if np.ndim(alive_at) else "alive_at + 30"
        warn(
            f"{over.sum()} of the {len(over)} rows are known to be without the event at all the "
            "times that you ask about, because times count from 0, not from alive_at. For the "
            f"next 30 days of each row, predict_survival_function takes {later} as the times",
        )

    def _warn_of_few(self, n_rows: int, end: Any, alive_at: Any) -> None:
        """``end`` is the last time that is asked about, or one for each row."""
        curve, start = self._curve, self._check_alive_at(alive_at, n_rows)
        if (unknown := self._unknown(start)).any():
            warn(
                f"{unknown.sum()} of the {n_rows} rows have an alive_at after {curve.seen:.6g}, "
                "the longest time of the training rows. Their predictions are NaN, because "
                "nothing is known of such times: fit again with rows that were observed for longer"
            )
        if not (late := ~unknown & (end > np.maximum(start, curve.enough_until))).any():
            return
        high = np.where(late, end, 0.0).max()
        warn(
            f"fewer than {curve.few} training rows were under observation after "
            f"{curve.enough_until:.6g} (nobody after {curve.seen:.6g}). What the curves say of "
            f"later times, here up to {high:.6g} for {late.sum()} of the {n_rows} rows, rests on "
            "these few and is unsure, also where a curve is flat. n_at_risk(times) counts them; "
            "training rows that were watched for longer would help",
        )

    def _cumulative_hazard(self, X: Any, times: Any = None, alive_at: Any = 0.0) -> np.ndarray:
        output, log_weights = self._outputs(X)
        grid = self._read_times(times, len(output))
        return self._hazard_since(output.astype(np.float64), log_weights, grid, alive_at)

    def _hazard_since(
        self, output: np.ndarray, log_weights: np.ndarray | None, times: np.ndarray, alive_at: Any
    ) -> np.ndarray:
        start, past = self._read_alive_at(alive_at, output, log_weights)
        hazard = self._mean_hazard(output, self._steps(times), log_weights) - past[:, None]
        over = times <= np.where(start > 0, start, -1.0)[:, None]
        hazard = np.where(over, 0.0, hazard.clip(0.0))
        return np.where(self._unknown(start)[:, None], np.nan, hazard)

    def predict_survival_function(
        self, X: Any, times: Any = None, *, alive_at: Any = 0.0
    ) -> np.ndarray:
        """The probability of no event up to each of ``times``, ``(n, len(times))``; at
        ``times_`` if ``None``. ``times`` may also be ``(n, t)``, with times of its own for each
        row. After the last event of the training rows the probability no longer falls.

        ``alive_at``, a number or one for each row: how long the row is known to be without the
        event already. The probability is 1 up to then. All times count from 0: that of 30 more
        days is at ``times=alive_at[:, None] + 30``. A row that has outlived all training rows,
        with an ``alive_at`` after ``last_time_``, gets NaN and a warning."""
        self._warn_of_times(count_rows(X), times, alive_at)
        return np.exp(-self._cumulative_hazard(X, times, alive_at))

    def predict_quantile(self, X: Any, q: float = 0.5, *, alive_at: Any = 0.0) -> np.ndarray:
        """The time by which the event has happened with probability ``q``, ``(n,)``: the
        median by default. It is one of the event times of the training rows (after
        :func:`interval_times` also a time between two visits), or ``inf`` where the curve does
        not come that far by the last of them. ``alive_at`` as in
        :meth:`predict_survival_function`; the time counts from 0 all the same."""
        if not isinstance(q, Real) or not 0.0 < q < 1.0:
            raise ValueError(f"q must be a number between 0 and 1, got {q!r}")
        self._check_fitted()
        output, log_weights = self._outputs(X)
        output = output.astype(np.float64)
        enough = self._read_alive_at(alive_at, output, log_weights)[1] - np.log1p(-q)

        def reached(steps: np.ndarray) -> np.ndarray:
            return self._mean_hazard(output, steps[:, None], log_weights)[:, 0] >= enough

        times = self._curve.times
        before, by = np.zeros(len(output), dtype=np.int64), np.full(len(output), len(times))
        found = reached(by)
        for _ in range(len(times).bit_length()):  # halves the steps that may be the first
            middle = (before + by) // 2
            past = reached(middle)
            before, by = np.where(past, before, middle), np.where(past, middle, by)
        self._warn_of_few(len(X), np.where(found, times[by - 1], 0.0), alive_at)
        unknown = self._unknown(self._check_alive_at(alive_at, len(output)))
        return np.where(unknown, np.nan, np.where(found, times[by - 1], np.inf))

    def predict_mean_time(self, X: Any, until: float, *, alive_at: Any = 0.0) -> np.ndarray:
        """The mean time without the event up to ``until``, ``(n,)``: a row whose event comes
        later counts as ``until`` (the restricted mean survival time). It is the area under the
        survival curve. The mean without such an end is not known where rows are censored.

        ``alive_at`` as in :meth:`predict_survival_function`; the time counts from 0 all the
        same, and the mean is at most ``until``. So the longer a row is without the event, the
        shorter the time that seems to be left. To compare rows, take
        :meth:`predict_survival_function` for the same time after each ``alive_at``."""
        self._check_fitted()
        known = self._curve.seen
        if isinstance(until, bool) or not isinstance(until, Real) or not 0 < until <= known:
            raise ValueError(
                f"until must be a number above 0 and at most {known!r}, how long the curves are "
                f"known, got {until!r}"
            )
        output, log_weights = self._outputs(X)
        output = output.astype(np.float64)
        start, past = self._read_alive_at(alive_at, output, log_weights)
        start, times = np.minimum(start, until), self._curve.times
        ends = np.r_[0.0, times[times < until], until]  # of what follows 0, 1, ... event times
        area = np.zeros(len(output))
        size = max(_VALUES_AT_ONCE // max(output.shape[0] * output.shape[1], 1), 1)
        for first in range(0, len(ends) - 1, size):
            steps = np.arange(first, min(first + size, len(ends) - 1))
            # The share of S(start) that is left. Before the start, where it may be anything, the
            # width is 0.
            if log_weights is None:
                log_share = past[:, None, None] - self._hazard(output, steps)
                survival = np.exp(np.minimum(log_share, 50.0)).mean(axis=1)
            else:
                log_share = past[:, None] - self._mean_hazard(output, steps, log_weights)
                survival = np.exp(np.minimum(log_share, 0.0))
            width = ends[steps + 1] - np.clip(start[:, None], ends[steps], ends[steps + 1])
            area += (survival * width).sum(axis=1)
        self._warn_of_times(count_rows(X), until, alive_at)
        unknown = self._unknown(self._check_alive_at(alive_at, len(output)))
        return np.where(unknown, np.nan, start + area)

    def predict(self, X: Any) -> np.ndarray:
        """Risk, ``(n,)``: the probability that the event has happened by then, averaged over
        ``times_``. The sooner a row is likely to have its event, the larger. If hazards are
        proportional it orders the rows as their hazard ratio does. It rounds to 1 for rows
        that are all but sure to have had their event; :meth:`score` still orders those."""
        self._warn_of_times(count_rows(X), None)
        return -np.expm1(-self._cumulative_hazard(X)).mean(axis=1)

    def score(self, X: Any, y: Any) -> float:
        """Harrell's concordance index of :meth:`predict`."""
        return self._c_index(X, self._read_target(y))

    def _c_index(self, X: Any, y: np.ndarray) -> float:
        self._warn_of_times(count_rows(X), None)
        risk = mean_log_odds(self._cumulative_hazard(X))
        return ConcordanceIndex()(y, risk)

    def evaluate(
        self, X: Any, y: Any, metric: str = "survival_nll", times: Any = None
    ) -> float:
        """One of the metrics of ``eval_metric`` by the curves that the model predicts, also
        with ``"cox"``. ``"survival_nll"`` and ``"ibs"``: smaller is better. ``"c_index"`` is
        :meth:`score`. ``"ipa"``: the share of the ``"ibs"`` of the Kaplan-Meier curve of all
        training rows that is gone, 1 for a perfect prediction and below 0 for one that is
        worse than this curve. ``"auc"``: how often a row that has its event until a time has a
        higher predicted probability of it than one that has not; larger is better.

        ``times``: ``"ibs"`` and ``"ipa"`` compare the curves there, and average from the first
        to the last of them; one time alone gives the Brier score at it. By default they are
        ``times_``, which differ between models. ``"auc"`` needs one time. A warning names those
        that too few of the scored rows could reach (ten, or a tenth of them if they are less
        than 100) or that are after the longest time of the training rows. ``"survival_nll"``
        counts in steps of the curve of the training rows, and compares models with the same
        training rows and weights only. An event after the last one of them counts as censored,
        with a warning if these are three or more and more than a tenth.

        ``"ibs"`` differs from ``integrated_brier_score`` of scikit-survival: the censoring
        distribution is that of the scored rows, not of the training rows, which may have been
        observed for longer; and a row that is censored at ``t`` is known to be alive there."""
        self._check_fitted()
        if metric not in (*METRICS, "ipa", "auc"):
            raise ValueError(
                f"Unknown survival metric {metric!r}. Available: {(*METRICS, 'ipa', 'auc')}"
            )
        if times is not None and metric != "auc":
            if metric not in ("ibs", "ipa"):
                raise ValueError('times is for "ibs", "ipa" and "auc" only')
            times = check_rising(np.atleast_1d(times))
        y = self._read_target(y)
        if y.shape[1] == 4 and metric in ("ibs", "ipa", "auc"):
            raise ValueError(f"{metric} needs rows with (time, event)")
        if count_rows(X) != len(y):
            raise ValueError(f"X has {len(X)} rows and y has {len(y)}")
        if metric == "c_index":
            return self._c_index(X, y)
        if metric == "auc":
            times = time_of_auc(times, y, self._curve.seen)
            auc = event_auc(y, self._cumulative_hazard(X, times)[:, 0], float(times[0]))
            if few := few_cases(y, times[0]):
                warn(few)
            return auc
        if metric in ("ibs", "ipa"):
            seen, grid = self._curve.seen, self.times_ if times is None else times
            if metric == "ipa" and grid[-1] > seen:
                message = f"the Kaplan-Meier curve of the training rows ends at {seen!r}"
                if grid[0] > seen:
                    raise UndefinedMetricError(f"'ipa' is undefined at these times: {message}")
                warn(
                    f"ipa goes without the times {grid[grid > seen].tolist()}, because {message}",
                )
                grid = grid[grid <= seen]
            given = times is not None or self.times is not None
            brier = brier_score(grid, y, seen, metric, given)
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
        entry = entries(y)
        output, log_weights = self._outputs(X)
        output = output.astype(np.float64)
        log_likelihood = self._log_likelihood(y, output, warn_late=True)
        if log_weights is None:
            loss = np.log(output.shape[1]) - np.logaddexp.reduce(log_likelihood, axis=1)
        else:
            loss = -np.logaddexp.reduce(log_likelihood + log_weights, axis=1)
        if entry is not None:
            loss -= self._mean_hazard(output, self._steps(entry)[:, None], log_weights)[:, 0]
        return float(loss.mean())

    def _log_likelihood(
        self, y: np.ndarray, output: np.ndarray, *, warn_late: bool
    ) -> np.ndarray:
        """Log likelihood per row and inner member, before conditioning on entry."""
        time, event = y.T[:2]
        within = y.shape[1] == 4
        first = self._curve.bounds(y)[0] if within else np.searchsorted(self._curve.times, time)
        died = (event > 0) & (first < len(self._curve.times))  # after the last, nothing is known
        if warn_late and (late := int((event > 0).sum() - died.sum())) > max(2, 0.1 * event.sum()):
            warn(
                f"{late} of the {int(event.sum())} events came after {self._curve.times[-1]:.6g}, "
                "the last one of the training rows, and count as censored: these rows cost nothing",
                each=True,
            )
        if within:
            return self._curve.interval_log_likelihood(y, output)
        before = np.where(died, first, np.searchsorted(self._curve.times, time, side="right"))
        steps = np.column_stack([before, before + died])
        hazard = self._hazard(output, steps)
        log_before = -hazard[:, :, 0]
        if self._log_base is None:
            # The difference of two sums would lose a small hazard that follows a large one.
            gained = np.diff(self._curve.within(np.r_[0.0, self._curve.total][steps]), axis=1)
            own = (output @ np.swapaxes(gained, 1, 2))[:, :, 0]
        else:
            own = hazard[:, :, 1] - hazard[:, :, 0]
        # As in the loss, over the step of the curve of all training rows.
        step = np.diff(self._curve.total, prepend=0.0, append=np.inf)[first]
        share = -np.expm1(-own) / step[:, None]
        log_share = np.log(np.maximum(share, _TINY))
        return log_before + np.where(died[:, None], log_share, 0.0)

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def _save_files(self, folder: Path) -> None:
        super()._save_files(folder)
        arrays = {**vars(self._curve), "n_intervals": self._n_intervals}
        if self._log_base is not None:
            arrays["log_base"] = self._log_base
        if getattr(self, "_intervals", False):
            arrays["intervals"] = True
        np.savez(folder / _CURVES, **arrays)

    def _load_files(self, folder: Path) -> None:
        with np.load(folder / _CURVES) as stored:
            self._intervals = "intervals" in stored
            names = ("times", "total", "cuts", "ends", "watched")
            self._curve = PopulationCurve(*map(stored.get, names), int(stored["few"]))
            self._log_base = stored["log_base"] if "log_base" in stored else None
            self._n_intervals = int(stored["n_intervals"])


GAPS = "fewer than .* training rows were under observation from"
LAST_EVENTS = "all .* rows that were watched beyond .* end with an event"


def warn_of_gaps(gaps: np.ndarray, few: int) -> None:
    """Where so few training rows were watched that all that is said of later times is unsure."""
    if not len(gaps):
        return
    where = [f"from {a:.6g} to {b:.6g}" for a, b in gaps[:3]]
    more = f" and {len(gaps) - 3} more" if len(gaps) > 3 else ""
    warn(
        f"fewer than {few} training rows were under observation {', '.join(where)}{more}: the "
        "curves know only what happened to these few, and are flat where that was nothing or "
        "nobody was there, as if nothing could happen. This error stays in them at all later "
        "times. Only predictions that begin after such a time, by their alive_at, or that ask "
        "about times before it are free of it. n_at_risk(times) counts the rows",
    )


def warn_of_last_events(y: np.ndarray, weight: np.ndarray | None = None) -> None:
    """Where rows with an event were followed for longer than the others. The last of ``y`` all
    have one then, which takes the curves to nearly 0.

    The others can also have ended early, such as the few that were lost where the rest was
    watched until its event. So it counts how many of the 50 rows before had none: with their
    share of events unknown, and every one as likely, chance must hardly ever give so many in a
    row. More rows than that reach back to early losses, which say nothing of the end. A group
    that was meant to be watched until its event looks the same, so the text leaves it open."""
    end, event = y[:, 0], y[:, 1] != 0
    if y.shape[1] == 4:
        end = np.where(event, y[:, 3], y[:, 2])
    if event.all():
        return
    last = end[~event].max()
    late = int((end > last).sum())
    first = np.sort(end[end <= last])[-50:][0]
    before = event[(first <= end) & (end <= last)]  # with all that ended at the same time
    had, had_not = before.sum() + 1, (~before).sum() + 1
    if betaln(had + late, had_not) - betaln(had, had_not) >= np.log(1e-6):
        return
    curve = PopulationCurve.fit(end, event, weight, 1, entry=entries(y))
    alive = np.exp(-curve.total[curve.times <= last][-1:].sum())
    if alive <= 0.05:
        return
    warn(
        f"all {late} training rows that were watched beyond {last:.6g} end with an event, but "
        f"{(~before).sum()} of the {len(before)} that ended from {first:.6g} to {last:.6g} "
        "do not. That is right "
        "if they would have been watched as long without it, such as a group that was followed "
        "until its event. But if they were watched longer because of it, as by a register or by a "
        f"visit after the end of the study, the curves fall from {alive:.2g} to nearly 0 there, "
        "for all rows: then end every row by a rule that does not look at its event, see "
        "docs/survival.md",
        topic="last events",
    )


def _follow(y: np.ndarray, day: float, gap: int) -> int:
    """How many rows enter that many days after another one ended without the event. Only one
    may follow each."""
    starts, ends = (np.rint(x / day) for x in (y[y[:, 2] > 0, 2], y[y[:, 1] == 0, 0]))
    starts, count = np.unique(starts - gap, return_counts=True)
    ends = np.sort(ends)
    same = np.searchsorted(ends, starts, "right") - np.searchsorted(ends, starts)
    return int(np.minimum(same, count).sum())


def check_rising(times: Any) -> np.ndarray:
    times = _numbers(times, "times")
    if (
        times.ndim != 1 or not len(times) or not np.isfinite(times).all()
        or times[0] < 0 or (np.diff(times) <= 0).any()
    ):  # fmt: skip
        raise ValueError("times must rise, be finite and not negative")
    return times


def few_cases(y: np.ndarray, at: float, event_name: str = "event") -> str | None:
    """Of an AUC at ``at``."""
    if (count := int(((y[:, 1] == 1) & (y[:, 0] <= at)).sum())) >= FEW_EVENTS:
        return None
    rows = "1 row that has" if count == 1 else f"{count} rows that have"
    return f"'auc' rests on only {rows} the {event_name} until {at}: a guess can come near 0 or 1"


def time_of_auc(times: Any, y: np.ndarray, seen: float) -> np.ndarray:
    """The one time ``(1,)`` of ``"auc"``, which the rows ``y`` have to reach."""
    try:
        times = check_rising(np.atleast_1d(times))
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
        warn(
            f"the times {unknown.tolist()} are after {seen!r}, the longest "
            "time at which the training rows say anything: the curves are flat there",
        )


def brier_score(
    times: np.ndarray, y: np.ndarray, seen: float, name: str, given: bool
) -> IntegratedBrier:
    """That at ``times``, which warns of those that the rows ``y`` do not reach, if the user has
    ``given`` them, and of those after ``seen``, the longest time of the training rows."""
    brier = IntegratedBrier(times)
    reached = brier.reached(y)
    if given and not reached.all():
        warn(
            f"{name} goes without the times {times[~reached].tolist()}, because too "
            f"few of the {len(y)} rows could have been observed that long",
        )
    _warn_after(times[reached], seen)
    return brier


def _numbers(values: Any, what: str) -> np.ndarray:
    check_times(values, what, ". Count from time 0 of the row")
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{what} must be numbers: {err}") from err


def as_survival_target(y: Any, causes: Sequence[float] | None = None) -> np.ndarray:
    """Right-censored times as a float64 ``(n, 2)`` array of the time
    and the event (0 or one of ``causes``). If a row came under observation after time 0, a
    third column holds when each did. For interval censoring the first two columns
    describe follow-up; columns three and four are the original bounds."""
    if isinstance(y, tuple) and len(y) in (2, 3):
        if any(
            isinstance(x, np.ndarray) and x.dtype.names == ("lower", "upper") for x in y
        ):
            raise ValueError("interval_times cannot be combined with a start of observation")
        *start, time, event = y
    elif isinstance(y, pd.DataFrame) and y.shape[1] in (2, 3):
        *start, time, event = (y.iloc[:, i] for i in range(y.shape[1]))
    else:
        check_mask(y)
        y = np.asarray(y)
        if y.dtype.names is not None:
            flags = [name for name in y.dtype.names if y.dtype[name].kind == "b"]
            if not flags and {"lower", "upper", "start"}.issubset(y.dtype.names):
                raise ValueError("interval_times cannot be combined with a start of observation")
            if not flags and set(y.dtype.names) == {"lower", "upper"}:
                if causes is not None:
                    raise ValueError("CompetingRisks needs (time, event), not interval_times")
                times = interval_times(y["lower"], y["upper"])
                lower, upper = times["lower"], times["upper"]
                seen = np.isfinite(upper)
                middle = lower + (np.where(seen, upper, lower) - lower) / 2
                return np.column_stack([middle, seen, lower, upper])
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
    for column in (*start, time, event):
        check_mask(column)
        check_missing_labels(np.asarray(column))
    order = "the start comes first, then the time" if start else "the time comes first"
    time = _numbers(time, "times").reshape(-1)
    if not len(time):
        raise ValueError("y has 0 rows, expected at least one row")
    if not (np.isfinite(time) & (time >= 0)).all():
        raise ValueError(f"times must be finite and not negative, and {order} in y")
    causes = (1,) if causes is None else causes
    known = "1" if tuple(causes) == (1,) else f"one of causes={list(causes)}"
    try:
        event = np.asarray(event, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"events must be 0 (censored) or {known}: {err}") from err
    if len(others := np.setdiff1d(event, (0.0, *causes))):
        raise ValueError(
            f"events must be 0 (censored) or {known}, and {order} in y; got {others[0]:g}. If "
            "that is another way in which a row can end, do not make it 0: name all of them in "
            "the causes of CompetingRisks. If it is the later of two times between which the event "
            "lies, give y=interval_times(earlier, later)"
        )
    if len(time) != len(event):
        raise ValueError(f"y has {len(time)} times and {len(event)} events")
    y = np.column_stack([time, event])
    if not start:
        return y
    start = _numbers(start[0], "starts").reshape(-1)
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
