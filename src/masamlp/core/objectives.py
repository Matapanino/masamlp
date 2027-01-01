"""Training objectives.

An objective is a **per-sample** torch loss: :meth:`BaseObjective.per_sample_loss`
returns a ``(n,)`` tensor and the Trainer performs the weighted reduction
``(loss * w).sum() / w.sum()``. Keeping the reduction out of the objective is
what makes ``sample_weight`` (and ``class_weight``) work uniformly for every
objective, including user-supplied ones wrapped with :func:`make_objective`.

Raw model outputs are ``(n, out_dim)``. Weight-shared inner ensembles (TabM)
emit per-member outputs ``(n, k, out_dim)`` instead. Objectives never see that
member dim (``weighted_loss`` in core/trainer.py): the built-in ones get the
rows of all members at once, a custom one gets the batch of one member per
call. ``transform`` maps raw outputs to the prediction scale, averaging the
members of a 3D input; its behaviour is identified by ``transform_name`` so
a saved model can predict without reconstructing the objective object.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# exp() overflows float32 just past 88; clamping raw log-scale outputs keeps
# Poisson training recoverable instead of producing inf losses.
_MAX_LOG = 30.0


def transform_members(raw: Tensor, transform_name: str) -> Tensor:
    """The prediction-scale transform without the ensemble average: applied
    elementwise (softmax over the last dim), so per-member ``(n, k, out)``
    inputs keep their member dim. The hook ``predict_members`` /
    ``predict_proba_members`` build on."""
    if raw.dtype in (torch.float16, torch.bfloat16):
        raw = raw.float()  # in bf16, the sigmoid of 6.25 is already 1.0
    if transform_name == "identity":
        return raw
    if transform_name == "sigmoid":
        return torch.sigmoid(raw)
    if transform_name == "softmax":
        return torch.softmax(raw, dim=-1)
    if transform_name == "exp":
        return torch.exp(raw.clamp(max=_MAX_LOG))
    raise ValueError(f"Unknown transform {transform_name!r}")


def prediction_dtype(pred: Tensor, raw: Tensor) -> Tensor:
    """``pred`` in float32, or in float64 where the transform of ``raw`` asked for that."""
    return pred if pred.dtype == torch.float64 != raw.dtype else pred.float()


def apply_transform(raw: Tensor, transform_name: str) -> Tensor:
    """Raw outputs -> prediction scale, ``(n, out_dim)``. Per-member
    ``(n, k, out_dim)`` inputs are transformed member-wise and averaged over
    the member dim — probability averaging for classification, matching the
    ``n_ens`` convention (and the TabM paper)."""
    transformed = transform_members(raw, transform_name)
    if transformed.ndim == 3:
        return transformed.mean(dim=1)
    return transformed


def _weighted_mean(y: np.ndarray, weight: np.ndarray | None) -> np.ndarray:
    if weight is None:
        return np.mean(y, axis=0)
    w = weight / weight.sum()
    return (y * w[:, None] if y.ndim == 2 else y * w).sum(axis=0)


def _weighted_quantile(y: np.ndarray, weight: np.ndarray | None, alpha: float) -> float:
    if weight is None:
        return float(np.quantile(y, alpha))
    order = np.argsort(y)
    cw = np.cumsum(weight[order])
    idx = int(np.searchsorted(cw, alpha * cw[-1]))
    return float(y[order][min(idx, len(y) - 1)])


class BaseObjective(ABC):
    """Abstract training objective (see module docstring for the contract)."""

    name: str = "base"
    transform_name: str = "identity"

    def out_dim(self, y: np.ndarray) -> int:
        """Number of raw model outputs for this target."""
        return 1 if y.ndim == 1 else y.shape[1]

    def prepare_target(self, y: np.ndarray) -> Tensor:
        """Target as the tensor ``per_sample_loss`` expects. Regression
        default: float32 ``(n, out_dim)``."""
        arr = np.asarray(y, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        return torch.from_numpy(arr)

    @abstractmethod
    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        """Per-row loss, shape ``(n,)``. Must not reduce over rows."""

    def transform(self, raw_pred: Tensor) -> Tensor:
        return apply_transform(raw_pred, self.transform_name)

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        """Head-bias initialization: the weighted constant optimum, shape
        ``(out_dim,)``. Starting at the optimum removes the first epochs of
        merely learning the target's location (repleafgbm's init_score)."""
        return np.zeros(self.out_dim(y), dtype=np.float32)

    def torch_modules(self) -> list[nn.Module]:
        """Sub-modules with trainable parameters to add to the optimizer."""
        return []


class SquaredError(BaseObjective):
    name = "squared_error"

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        return ((raw_pred - y_true) ** 2).mean(dim=1)

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        return np.atleast_1d(_weighted_mean(y, weight)).astype(np.float32)


class MAEObjective(BaseObjective):
    name = "mae"

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        return (raw_pred - y_true).abs().mean(dim=1)

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        y2 = y[:, None] if y.ndim == 1 else y
        med = [_weighted_quantile(y2[:, j], weight, 0.5) for j in range(y2.shape[1])]
        return np.asarray(med, dtype=np.float32)


class Huber(BaseObjective):
    """Huber loss. With the regressor's default target standardization,
    ``delta=1.0`` sits at roughly one standard deviation."""

    name = "huber"

    def __init__(self, delta: float = 1.0) -> None:
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.delta = delta

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        err = (raw_pred - y_true).abs()
        quad = 0.5 * err**2
        lin = self.delta * (err - 0.5 * self.delta)
        return torch.where(err <= self.delta, quad, lin).mean(dim=1)

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        return np.atleast_1d(_weighted_mean(y, weight)).astype(np.float32)


class Quantile(BaseObjective):
    """Pinball loss for the ``alpha`` quantile."""

    name = "quantile"

    def __init__(self, alpha: float = 0.5) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        err = y_true - raw_pred
        return torch.maximum(self.alpha * err, (self.alpha - 1.0) * err).mean(dim=1)

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        y2 = y[:, None] if y.ndim == 1 else y
        q = [_weighted_quantile(y2[:, j], weight, self.alpha) for j in range(y2.shape[1])]
        return np.asarray(q, dtype=np.float32)


class PoissonRegression(BaseObjective):
    """Poisson negative log-likelihood (up to the y! constant); raw output is
    the log rate, predictions are ``exp(raw)``."""

    name = "poisson"
    transform_name = "exp"

    def prepare_target(self, y: np.ndarray) -> Tensor:
        if np.any(np.asarray(y) < 0):
            raise ValueError("poisson objective requires non-negative targets")
        return super().prepare_target(y)

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        # Above the limit, where predictions no longer grow, the loss goes on in a
        # straight line: its gradient pushes the output back down, whatever the target.
        above = F.relu(raw_pred - _MAX_LOG)
        raw = torch.where(above > 0, _MAX_LOG, raw_pred)
        return (torch.exp(raw) * (1.0 + above) - y_true * raw).mean(dim=1)

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        mean = np.atleast_1d(_weighted_mean(y, weight))
        return np.log(np.maximum(mean, 1e-12)).astype(np.float32)


class BinaryLogistic(BaseObjective):
    """Sigmoid cross-entropy on 0/1 labels; raw output is one logit."""

    name = "binary_logistic"
    transform_name = "sigmoid"

    def __init__(self, label_smoothing: float = 0.0) -> None:
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.label_smoothing = label_smoothing

    def out_dim(self, y: np.ndarray) -> int:
        return 1

    def prepare_target(self, y: np.ndarray) -> Tensor:
        return torch.from_numpy(np.asarray(y, dtype=np.float32))

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        s = self.label_smoothing
        target = y_true * (1.0 - s) + 0.5 * s
        return F.binary_cross_entropy_with_logits(raw_pred[:, 0], target, reduction="none")

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        s = self.label_smoothing
        p = float(np.atleast_1d(_weighted_mean(y.astype(np.float64), weight))[0])
        p = np.clip(p * (1.0 - s) + 0.5 * s, 1e-6, 1.0 - 1e-6)
        return np.asarray([np.log(p / (1.0 - p))], dtype=np.float32)


class MulticlassSoftmax(BaseObjective):
    """Softmax cross-entropy on integer labels ``0..K-1``, including two-logit binary mode,
    or on an ``(n, K)`` matrix of class probabilities."""

    name = "multiclass_softmax"
    transform_name = "softmax"

    def __init__(self, n_classes: int | None = None, label_smoothing: float = 0.0) -> None:
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.n_classes = n_classes
        self.label_smoothing = label_smoothing

    def out_dim(self, y: np.ndarray) -> int:
        return self.n_classes if self.n_classes is not None else int(np.max(y)) + 1

    def prepare_target(self, y: np.ndarray) -> Tensor:
        soft = np.ndim(y) == 2
        return torch.from_numpy(np.asarray(y, dtype=np.float32 if soft else np.int64))

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        return F.cross_entropy(
            raw_pred, y_true, reduction="none", label_smoothing=self.label_smoothing
        )

    def init_bias(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        if np.ndim(y) == 2:
            shares = np.asarray(y, dtype=np.float64)
        else:
            shares = np.eye(self.out_dim(y), dtype=np.float64)[np.asarray(y, dtype=np.int64)]
        priors = np.clip(_weighted_mean(shares, weight), 1e-12, None)
        return np.log(priors).astype(np.float32)


def _log_share(x: Tensor) -> Tensor:
    """``log((1 - exp(-x)) / x)`` for ``x >= 0``, with exact gradients near 0."""
    small = x < 0.1
    large = torch.where(small, 1.0, x)
    return torch.where(small, x * (x / 24 - 0.5), torch.log(-torch.expm1(-large) / large))


class GroupedHazard(BaseObjective):
    """Right-censored times, whose cumulative hazard rises in steps at the event times of the
    training rows. The raw output ``r_ik`` is the log of the factor on the steps in the time
    interval ``k``. A row that outlives steps of the common size ``e_ik`` in interval ``k``,
    and has its event at one of size ``h_i`` in interval ``j``, adds

        ``loss_i = sum_k e_ik * exp(r_ik) - log((1 - exp(-h_i * exp(r_ij))) / h_i)``

    and a censored row only the sum. That is the negative log-likelihood, up to a constant.
    ``base_hazard`` is the ``e`` of a row that lives through the interval. ``y`` holds the
    interval in which the row was last seen, its ``e`` there, and ``h_i``, 0 if censored: it
    outlived all intervals before, and saw none of those after. For rows that came under
    observation late, two more columns hold the interval in which they did, and the size of the
    steps in it before that: neither these nor the intervals before it count in ``e``."""

    name = "hazard"
    transform_name = "exp"

    def __init__(self, base_hazard: np.ndarray) -> None:
        self.base_hazard = np.asarray(base_hazard, dtype=np.float32)

    def out_dim(self, y: np.ndarray) -> int:
        return len(self.base_hazard)

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        last, lived, size, *entered = y_true.split(1, dim=1)
        base = torch.from_numpy(self.base_hazard).to(raw_pred.device)
        interval = torch.arange(len(base), device=raw_pred.device)
        exposure = torch.where(interval < last, base, (interval == last) * lived)
        if entered:
            first, missed = entered
            exposure = exposure - torch.where(interval < first, base, (interval == first) * missed)
        step = (interval == last) * size
        # In a straight line above the limit, as in PoissonRegression.
        above = F.relu(raw_pred - _MAX_LOG)
        raw = torch.where(above > 0, _MAX_LOG, raw_pred)
        factor = torch.exp(raw)
        died = (step > 0) * (raw + _log_share(step * factor))
        return (exposure * factor * (1.0 + above) - died).sum(dim=1)

    def transform(self, raw_pred: Tensor) -> Tensor:
        """For the metrics: the probability of the event in each interval and, in a last
        column, after them all. Members average their survival curves, and unlike the factors
        these probabilities have the same mean as the curves. In float64: a row that enters late
        may have outlived a hazard at which a float32 probability is 0."""
        if raw_pred.device.type == "mps":  # has no float64
            raw_pred = raw_pred.cpu()
        base = torch.from_numpy(self.base_hazard).to(raw_pred.device)
        hazard = transform_members(raw_pred, self.transform_name).double() * base
        total = hazard.cumsum(dim=-1)
        before = torch.cat([torch.zeros_like(total[..., :1]), total[..., :-1]], dim=-1)
        inside = torch.exp(-before) * -torch.expm1(-hazard)
        probability = torch.cat([inside, torch.exp(-total[..., -1:])], dim=-1)
        return probability.mean(dim=1) if probability.ndim == 3 else probability


class IntervalHazard(GroupedHazard):
    """One event can span several factors. Divide its probability by the
    population hazard in that span, as for a single step in GroupedHazard."""

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        first, lived, head, last, tail = y_true.split(1, dim=1)
        base = torch.from_numpy(self.base_hazard).to(raw_pred.device)
        k = torch.arange(len(base), device=raw_pred.device)
        exposure = torch.where(k < first, base, (k == first) * lived)
        inside = torch.where(k < last, base, (k == last) * tail)
        inside = torch.where(k <= first, (k == first) * head, inside)
        above = F.relu(raw_pred - _MAX_LOG)
        raw = torch.where(above > 0, _MAX_LOG, raw_pred)
        factor = raw.exp()
        cost = (exposure * factor * (1 + above)).sum(1)
        # A censored row needs a finite logsumexp too, for its gradient.
        event = inside.sum(1) > 0
        mass = torch.where(event[:, None], inside, 1.0)
        share = mass / mass.sum(1, keepdim=True)
        mean = torch.logsumexp(raw + share.log(), 1)
        jump = (inside * factor).sum(1)
        return cost - torch.where(event, mean + _log_share(jump), 0.0)


class CoxPartialLikelihood(BaseObjective):
    """Cox partial likelihood within the batch, ties after Breslow. ``y`` holds the time, as a
    rank that float32 can tell from the others, the event (0 or 1) and the row's weight,
    which counts in the sums over the rows at risk. The raw output is the log hazard ratio."""

    name = "cox"

    def out_dim(self, y: np.ndarray) -> int:
        return 1

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        time, event, weight = y_true.unbind(dim=1)
        score = raw_pred[:, 0]
        order = torch.argsort(time, descending=True)
        time = time[order]
        last = torch.searchsorted(-time, -time, right=True) - 1  # of the rows with this time
        # Sums of positive numbers from the largest time on: none loses its digits to a later
        # one. The limit is e^80 below the largest score, near the smallest float32.
        top = score.detach().max()
        at_risk = weight[order] * torch.exp((score[order] - top).clamp(min=-80.0))
        at_risk = at_risk.cumsum(dim=0)[last].clamp(min=torch.finfo(torch.float32).tiny)
        loss = event[order] * (torch.log(at_risk) + top - score[order])
        return torch.zeros_like(loss).scatter(0, order, loss)


class _CallableObjective(BaseObjective):
    """Adapter wrapping a user ``(y_true, raw_pred) -> per-sample Tensor``."""

    def __init__(
        self,
        fn: Callable[[Tensor, Tensor], Tensor],
        name: str,
        transform_name: str,
        out_dim: int | None,
        target_dtype: str,
    ) -> None:
        self._fn = fn
        self.name = name
        self.transform_name = transform_name
        self._out_dim = out_dim
        self._target_dtype = target_dtype

    def out_dim(self, y: np.ndarray) -> int:
        if self._out_dim is not None:
            return self._out_dim
        return super().out_dim(y)

    def prepare_target(self, y: np.ndarray) -> Tensor:
        if self._target_dtype == "int64":
            arr = np.asarray(y)
            if np.issubdtype(arr.dtype, np.floating) and np.any(arr != np.floor(arr)):
                raise ValueError(
                    "a custom objective with target_dtype='int64' cannot accept fractional targets"
                )
            return torch.from_numpy(np.asarray(arr, dtype=np.int64))
        return super().prepare_target(y)

    def per_sample_loss(self, y_true: Tensor, raw_pred: Tensor) -> Tensor:
        loss = self._fn(y_true, raw_pred)
        if loss.ndim != 1:
            raise ValueError(
                f"custom objective {self.name!r} must return a per-sample (n,) tensor, "
                f"got shape {tuple(loss.shape)}; do not reduce — the trainer applies "
                "the weighted reduction"
            )
        return loss

    def torch_modules(self) -> list[nn.Module]:
        return [self._fn] if isinstance(self._fn, nn.Module) else []


def make_objective(
    fn: Callable[[Tensor, Tensor], Tensor],
    name: str | None = None,
    transform: str = "identity",
    out_dim: int | None = None,
    target_dtype: str = "float32",
) -> BaseObjective:
    """Wrap a callable (or ``nn.Module``) as a training objective.

    Args:
        fn: ``(y_true, raw_pred) -> Tensor`` of shape ``(n,)`` — the
            **unreduced** per-sample loss. ``raw_pred`` is ``(n, out_dim)``,
            the batch of one ensemble member, so a loss may compare its rows;
            ``y_true`` is float32 ``(n, out_dim)`` (or int64 ``(n,)`` with
            ``target_dtype="int64"``). If ``fn`` is an ``nn.Module``, its
            parameters are trained jointly with the model.
        name: Identifier used in logs and serialization metadata.
        transform: How raw outputs map to predictions:
            ``"identity" | "sigmoid" | "softmax" | "exp"``.
        out_dim: Number of raw outputs; defaults to the target's width
            (softmax losses on integer labels must pass ``n_classes`` here).
        target_dtype: ``"float32"`` (default) or ``"int64"`` for class labels.
    """
    if not callable(fn):
        raise TypeError(f"make_objective expects a callable, got {type(fn).__name__}")
    if target_dtype not in ("float32", "int64"):
        raise ValueError("target_dtype must be 'float32' or 'int64'")
    apply_transform(torch.zeros(1, 1), transform)  # validate the name eagerly
    return _CallableObjective(
        fn,
        name or getattr(fn, "__name__", type(fn).__name__),
        transform,
        out_dim,
        target_dtype,
    )


_OBJECTIVE_REGISTRY: dict[str, type[BaseObjective]] = {
    SquaredError.name: SquaredError,
    "l2": SquaredError,
    "mse": SquaredError,
    MAEObjective.name: MAEObjective,
    "l1": MAEObjective,
    Huber.name: Huber,
    Quantile.name: Quantile,
    PoissonRegression.name: PoissonRegression,
    BinaryLogistic.name: BinaryLogistic,
    MulticlassSoftmax.name: MulticlassSoftmax,
}

# These score every row on its own, so the rows of several ensemble members can share
# a call. A custom objective, or a subclass of these, may compare the rows of a batch.
ROWWISE_OBJECTIVES = frozenset([*_OBJECTIVE_REGISTRY.values(), GroupedHazard, IntervalHazard])


def get_objective(name: str, **kwargs: object) -> BaseObjective:
    if name not in _OBJECTIVE_REGISTRY:
        raise ValueError(f"Unknown objective {name!r}. Available: {sorted(_OBJECTIVE_REGISTRY)}")
    cls = _OBJECTIVE_REGISTRY[name]
    accepted = list(inspect.signature(cls).parameters)
    unknown = [key for key in kwargs if key not in accepted]
    if unknown:
        raise ValueError(f"objective {name!r} has no parameters {unknown}; it accepts {accepted}")
    return cls(**kwargs)  # type: ignore[arg-type]
