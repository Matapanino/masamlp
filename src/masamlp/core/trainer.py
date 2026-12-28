"""The shared training engine.

Models are pure ``nn.Module``s; everything operational lives here: device
resolution, AMP, optional ``torch.compile``, batching (device-resident
tensors with index slicing — no DataLoader; small data trains full-batch),
gradient clipping, schedulers, per-epoch evaluation, and early stopping with
best-epoch weight restoration.

The loss reduction contract: objectives return per-sample losses and the
trainer computes ``(loss * w).sum() / w.sum()`` (:func:`weighted_loss`).
Models may emit per-member outputs ``(n, k, out)`` — a weight-shared inner
ensemble (TabM); the members flatten into rows for a built-in objective and go
to a custom one in turn, so objectives never see a member dim — see
core/objectives.py.
"""

from __future__ import annotations

import copy
import math
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

from masamlp.core.callbacks import EpochHook
from masamlp.core.checkpoint import FitCheckpoint, restore_rng, rng_state
from masamlp.core.device import (
    maybe_compile,
    module_device,
    resolve_amp,
    resolve_device,
    resolve_predict_amp,
    set_threads,
    xla_seed,
    xla_sync_fn,
)
from masamlp.core.metrics import BaseMetric, NonFiniteError, evaluate_metric, history_names
from masamlp.core.objectives import (
    ROWWISE_OBJECTIVES,
    BaseObjective,
    BinaryLogistic,
    prediction_dtype,
)
from masamlp.core.schedules import (
    coslog4,
    cycle_ends,
    resolve_epoch_count,
    resolve_schedule,
    resolve_snapshots,
)
from masamlp.core.schedules import flat_cos as flat_cos  # compatibility import
from masamlp.core.snapshots import is_built_in, on_cpu
from masamlp.core.training_terms import TrainingTerms
from masamlp.data.dataset import TabularData
from masamlp.utils.notices import warn
from masamlp.utils.random import seed_everything

# Keep the old import path available to downstream code.
_coslog4 = coslog4


@dataclass
class TrainerConfig:
    n_epochs: int = 256
    batch_size: int | str | None = "auto"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adamw"
    betas: tuple[float, float] | None = None
    lr_scheduler: str = "none"
    # "flat_cos" scales weight decay per step (RealMLP-TD); param groups may
    # carry a "wd_factor" (e.g. 0.0 for biases).
    weight_decay_schedule: str = "none"
    # "auto" (default) keeps each named optimizer's own convention — adamw
    # decouples (`p *= 1 - lr*wd`), adam couples (`wd*p` into the gradient),
    # sgd couples. "decoupled" / "coupled" force one regardless of the name.
    # (pytabkit's RealMLP-TD is DECOUPLED, and additionally scales the decay
    # by lr, which `adamw` already does.)
    weight_decay_mode: str = "auto"
    # Name pattern -> extra "lr_factor" / "wd_factor" for the matching parameters.
    param_factors: dict[str, dict[str, float]] | None = None
    # "coslog4" / "flat_cos" scale the objective's label smoothing per step
    # (pytabkit's `ls_eps_sched`); "none" keeps it constant.
    label_smoothing_schedule: str = "none"
    # Drop the final short batch of every epoch (pytabkit's `drop_last=True`),
    # so every optimizer step sees exactly `batch_size` rows.
    drop_last: bool = False
    # True broadcasts one row batch to all members. False follows the TabM
    # paper's headline protocol with an independent row permutation per member.
    share_training_batches: bool = True
    # Changes every training batch before the forward pass (augmentation).
    batch_transform: Callable[[TabularData], TabularData] | None = None
    grad_clip: float | None = None
    # Exponential moving average of the model parameters (Polyak averaging).
    # When set (typically ~0.99-0.999), eval / early stopping / the final
    # weights use the EMA copy instead of the last optimizer step.
    ema_decay: float | None = None
    # Leave the initial weights out of that average.
    ema_debias: bool = False
    device: str | torch.device = "auto"
    amp: str | bool = "auto"
    # bf16 autocast for evaluation and prediction (training AMP never covers
    # them). Opt-in: False keeps the fp32 predict contract; True/"on" forces
    # bf16 where the device supports it.
    amp_predict: str | bool = False
    # XLA only: optimizer steps per graph barrier. 1 = one graph per step
    # (the 0.4.0 behavior); K > 1 fuses K steps into one XLA program, which
    # amortizes the per-step dispatch floor that dominates small-model fits
    # on TPU at tabular batch sizes. No effect on other devices.
    xla_fuse_steps: int = 1
    compile: bool = False
    # Epochs, or "cycle": the first cycle of lr_scheduler that brought no better epoch.
    early_stopping_rounds: int | str | None = None
    # Score the eval sets at epochs 0, k, 2k, ... and at the last one.
    eval_every: int = 1
    random_state: int | None = None
    # "global" seeds python/NumPy/torch process-wide (the default, and the
    # only mode that may run on the main thread). "device" seeds only this
    # fit's CUDA generator — required inside ensemble-sharding worker
    # threads, where touching process-global RNG state would race.
    seed_scope: str = "global"
    verbose: int = 0
    n_threads: int | None = None
    eval_batch_size: int = 8192
    # batch_size="auto": full-batch at or below the threshold, else minibatch.
    full_batch_threshold: int = 4096
    default_batch_size: int = 1024
    optimizer_fused: bool = False
    # Optional executed-epoch count; n_epochs remains the schedule horizon.
    stop_epoch: int | None = None
    # Epochs whose predictions are mixed with the best one's: "cycle" (of lr_scheduler), or
    # numbers of finished epochs. Only with early_stopping_rounds, which finds the best one.
    snapshots: str | Sequence[int] | None = None


@dataclass
class EvalSet:
    """A named eval split. ``y_metric`` holds the original-scale targets the
    metrics see (regression targets may be standardized inside ``data.y``)."""

    name: str
    data: TabularData
    y_metric: np.ndarray
    # For a retrieval model: the corpus row that each row is (-1: none), if it is known.
    rows: Tensor | None = None

    def to(self, device: torch.device) -> EvalSet:
        rows = None if self.rows is None else self.rows.to(device)
        return EvalSet(self.name, self.data.to(device), self.y_metric, rows)


@dataclass
class TrainResult:
    evals_result: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    best_iteration: int | None = None
    best_score: float | None = None
    # An ensemble that tolerates divergence can outlive a member that blew up.
    diverged: bool = False
    # The epoch at which the training diverged. The member keeps its best one before.
    diverged_at: int | None = None
    # Whether every epoch was one step on all rows.
    full_batch: bool = False
    # With ``snapshots``, until the estimator has mixed them: weights by finished epochs.
    kept: dict[int, dict[str, Tensor]] | None = None


# Rows per evaluation chunk of the built-in models on a CPU, where activations that leave
# the cache cost more than the calls saved. ``eval_batch_size`` can only lower it.
CPU_EVAL_ROWS = 1024

NON_FINITE = (
    "Training loss became non-finite at epoch {}; try a lower learning_rate or grad_clip. "
    "If training used float16, try amp=False"
)
NEVER_FINITE = "eval_metric {!r} was never finite on valid_0, so no epoch can be selected"
NEVER_TRAINED = (
    "every optimizer step was skipped because its gradients overflowed in float16; try more "
    "epochs, a higher early_stopping_rounds, a lower learning_rate or amp=False"
)


class StoppedFit(Exception):
    """The caller asked :meth:`Trainer.fit` to end, with its progress saved."""


class EarlyStopper:
    """Stops after ``patience`` epochs without a better one or, with ``cycles`` (numbers of
    finished epochs), at the first of them since whose predecessor there was none."""

    def __init__(self, patience: int | str, minimize: bool, cycles: Sequence[int] = ()) -> None:
        self.patience = patience
        self.minimize = minimize
        self.cycles = cycles
        self.best_value = np.inf if minimize else -np.inf
        self.best_epoch = -1
        self._bad_epochs = 0

    def update(self, value: float, epoch: int) -> bool:
        if self.best_epoch >= 0 and self.should_stop:
            return False
        # An undefined score (a correlation with constant predictions, say) is
        # an epoch without improvement.
        improved = np.isfinite(value) and (
            value < self.best_value if self.minimize else value > self.best_value
        )
        if improved:
            self.best_value = value
            self.best_epoch = epoch
            self._bad_epochs = 0
        else:
            self._bad_epochs = epoch - self.best_epoch
        return improved

    @property
    def should_stop(self) -> bool:
        if not self.cycles:
            return self._bad_epochs >= self.patience
        finished = self.best_epoch + self._bad_epochs + 1
        if finished not in self.cycles[1:]:
            return False
        return self.best_epoch < self.cycles[self.cycles.index(finished) - 1]

    def state(self) -> list:
        return [float(self.best_value), self.best_epoch, self._bad_epochs]

    def load_state(self, state: list) -> None:
        self.best_value, self.best_epoch, self._bad_epochs = state


def _validate_mixture_risk(
    alpha: float, objective: BaseObjective, member_batches: bool,
) -> None:
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("mixture_alpha must be finite and in [0, 1]")
    if alpha:
        if member_batches:
            raise ValueError("mixture_alpha > 0 requires share_training_batches=True")
        # A subclass may override the loss: do not silently mix a custom risk
        # with BCE, even if it uses the same prediction transform.
        if type(objective) is not BinaryLogistic:
            raise ValueError("mixture_alpha > 0 requires the built-in BinaryLogistic objective")


def weighted_loss(
    objective: BaseObjective,
    y: Tensor,
    raw: Tensor,
    weight: Tensor | None,
    member_batches: bool = False,
    *,
    terms: TrainingTerms | None = None,
    mixture_alpha: float = 0.0,
) -> Tensor:
    """Trainer-owned weighted data risk plus optional model training terms.

    WP2, 2026-09-05: independent ``(n, k, out)`` member batches now use
    ``mean_j(sum_i(w_ij * loss_ij) / sum_i(w_ij))``, correcting the former
    pooled-denominator implementation. A zero-total member contributes zero
    to that fixed-k mean (all-zero weights give zero data risk). Shared
    batches retain their original flattened reduction. Built-in objectives
    receive the rows of all members at once; a custom one, which may couple
    the rows of a batch (ranking losses), is called once per member.

    Auxiliary losses follow the same reduction; model regularizers use their
    own fixed normalizers and are added once. The Trainer skips an entirely
    zero-weight batch, including regularizers and optimizer/EMA updates.

    TabM full can opt into ``(1-alpha)*mean_m BCE(q,p_m) +
    alpha*BCE(q,mean_m p_m)`` via its ``mixture_alpha`` scalar. Only the
    trainer sees the member dimension: the objective still receives flattened
    rows. Compute log-mean probabilities by logsumexp(logsigmoid(+/-logits))
    minus log(k), never log(mean(sigmoid(logits))). Both BCE branches use the
    objective's current label smoothing. Broadcast the mixture loss over k
    members before the existing reduction, applying row weights once with the
    same normalization. Auxiliary terms (including per-member Brier on the
    unsmoothed target) are added unchanged. Alpha=0 and k=1 take the original
    arithmetic path exactly. Positive alpha requires shared rows and the
    built-in binary objective; the TrainingTerms contract is unchanged.
    """
    _validate_mixture_risk(mixture_alpha, objective, member_batches)
    mixture = None
    if mixture_alpha:
        if raw.ndim != 3 or raw.shape[-1] != 1:
            raise ValueError("mixture_alpha > 0 requires binary logits shaped (n, k, 1)")
        if raw.shape[1] > 1:
            logits = raw.squeeze(-1)
            # Preserve float64 for numerical checks; promote low precision
            # before sensitive operations (not just the reduced scalar).
            if logits.dtype in (torch.float16, torch.bfloat16):
                logits = logits.float()
            log_k = math.log(raw.shape[1])
            log_p = torch.logsumexp(F.logsigmoid(logits), dim=1) - log_k
            log_not_p = torch.logsumexp(F.logsigmoid(-logits), dim=1) - log_k
            s = objective.label_smoothing
            target = y * (1.0 - s) + 0.5 * s
            mixture = -(target * log_p + (1.0 - target) * log_not_p)
    row_shape = raw.shape[:-1]
    independent = raw.ndim == 3 and member_batches
    if raw.ndim == 3:
        n, k, out_dim = raw.shape
        if type(objective) not in ROWWISE_OBJECTIVES:
            targets = y.unbind(1) if member_batches else [y] * k
            losses = [
                objective.per_sample_loss(target, member)
                for target, member in zip(targets, raw.unbind(1), strict=True)
            ]
            loss_i = torch.stack(losses, dim=1).reshape(n * k)
        else:
            y = y.reshape(n * k, *y.shape[2:]) if member_batches else y.repeat_interleave(k, dim=0)
            loss_i = objective.per_sample_loss(y, raw.reshape(n * k, out_dim))
        if weight is not None:
            weight = weight.reshape(n * k) if member_batches else weight.repeat_interleave(k, dim=0)
    else:
        loss_i = objective.per_sample_loss(y, raw)
    if mixture is not None:
        loss_i = (1.0 - mixture_alpha) * loss_i + mixture_alpha * mixture.repeat_interleave(k)
    if terms is not None:
        for term in terms.auxiliary:
            if term.values.shape != row_shape:
                raise ValueError(
                    f"RowTerm shape must be {tuple(row_shape)}, got {tuple(term.values.shape)}"
                )
            if term.coefficient != 0:
                loss_i = loss_i + term.coefficient * term.values.float().reshape(-1)
    if weight is None:
        loss = loss_i.mean()
    elif independent:
        w = weight.reshape(n, k)
        totals = w.sum(dim=0)
        # Tensor-only guard: safe gradients and static XLA graphs even when
        # different members have zero total weight on successive steps.
        denominator = torch.where(totals > 0, totals, torch.ones_like(totals))
        loss = ((loss_i.reshape(n, k) * w).sum(dim=0) / denominator).mean()
    else:
        loss = _weighted_mean(loss_i, weight)
    if terms is not None:
        for term in terms.regularizers:
            if term.coefficient != 0:
                loss = loss + term.coefficient * term.value.float() / term.normalizer
    return loss


def _weighted_mean(loss_i: Tensor, weight: Tensor | None) -> Tensor:
    if weight is None:
        return loss_i.mean()
    total = weight.sum()
    return (loss_i * weight).sum() / torch.where(total > 0, total, torch.ones_like(total))


def _prediction_inputs(data: TabularData, start: int, stop: int) -> tuple[Tensor, Tensor]:
    """Isolated contiguous features; evaluation never needs labels or weights."""
    if data.x_num.device.type == "xla":
        batch = data.slice(torch.arange(start, stop, device=data.x_num.device))
        return batch.x_num, batch.x_cat
    # Preserve custom models' in-place input behavior and handle strided data.
    return (
        data.x_num[start:stop].clone(memory_format=torch.contiguous_format),
        data.x_cat[start:stop].clone(memory_format=torch.contiguous_format),
    )


def _warn_overflows(updates: int, overflows: int) -> bool:
    steps = updates + overflows
    # Allow for the initial scale adjustment and for scale growth every 2,000 good steps.
    if overflows < 32 + steps / 1000:
        return False
    warn(
        f"Training overflowed repeatedly in float16. {overflows} of {steps} steps were skipped "
        "and left the weights unchanged. Try amp=False"
    )
    return True


def scaled_step(
    scaler: torch.amp.GradScaler, optimizer: torch.optim.Optimizer, loss: Tensor
) -> bool | Tensor:
    """An optimizer step, and whether it changed the weights. In fp16 the scaler skips a
    step whose gradients overflowed and lowers its scale. The answer then is a tensor:
    reading it would make the host wait for the device."""
    if not scaler.is_enabled():
        optimizer.step()
        return True
    before = scaler.scale(loss.new_ones(()))
    scaler.step(optimizer)
    scaler.update()
    return scaler.scale(loss.new_ones(())) >= before


def forward_in_chunks(
    forward: Callable[[int, int], Tensor], n_rows: int, batch_size: int, model: nn.Module
) -> Iterator[Tensor]:
    """``forward(start, stop)`` over all rows, with half the rows per call
    whenever the GPU runs out of memory. ``model`` remembers the size that fitted for
    the next call with the same ``batch_size``."""
    if batch_size < 1:
        raise ValueError(f"eval_batch_size must be at least 1, got {batch_size!r}")
    requested = batch_size
    if getattr(model, "_rows_that_fit", (None,))[0] == requested:
        batch_size = model._rows_that_fit[1]
    start = 0
    while start < n_rows:
        stop = min(start + batch_size, n_rows)
        out = None
        try:
            out = forward(start, stop)
        except torch.cuda.OutOfMemoryError:
            if stop - start == 1:
                raise
        if out is None:  # outside ``except``: the traceback keeps tensors alive
            # A short last batch, after full ones that fitted, says nothing about them.
            if start == 0 or stop - start == batch_size:
                model._rows_that_fit = (requested, (stop - start + 1) // 2)
            batch_size = (stop - start + 1) // 2
            torch.cuda.empty_cache()
            warn(
                f"evaluation ran out of GPU memory; continuing with {batch_size} rows at a "
                "time. A smaller eval_batch_size avoids the retries",
            )
            continue
        yield out
        start = stop


def eval_rows(model: nn.Module, batch_size: int, device: torch.device) -> int:
    """Rows per evaluation chunk. A registered model, or one with a registered part,
    may look at the other rows of its chunk, so it gets exactly what was asked for."""
    if device.type == "cpu" and is_built_in(model):
        return min(batch_size, CPU_EVAL_ROWS)
    return batch_size


def _binary_levels(data: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    # Reject continuous columns cheaply, then verify the survivors over ALL rows,
    # in bounded blocks. A third value (including an imputed zero) disqualifies.
    sample = data[:32, source]
    possible = ((sample == sample.min(0)) | (sample == sample.max(0))).all(0)
    if not possible.any():
        return None
    binary = np.flatnonzero(possible)
    candidates = source[binary]
    first = second = data[0, candidates]
    for start in range(0, len(data), 8192):
        block = data[start:start + 8192, candidates]
        different = block != first
        # Lock in the first distinct value, even if it occurs in a later block.
        new = block[different.argmax(0), np.arange(len(candidates))]
        second = np.where(first == second, new, second)
        possible[binary] &= (~different | (block == second)).all(0)
    possible[binary] &= (first != second) & np.isfinite(first) & np.isfinite(second)
    if not possible.any():
        return None
    levels = np.stack([first, second])[:, possible[binary]]
    return possible, levels


def _plr_kwargs(model: nn.Module, x: Tensor, device: torch.device) -> dict:
    """Inspect host rows once, never a device batch. No assumption survives a new table."""
    from masamlp.models.base import PLREmbedding
    from masamlp.models.realmlp import BinaryColumns, NTPLinear, RealMLPNet

    if (
        type(model) is not RealMLPNet
        or model.towers is not None
        or not len(model.trunk)
        or type(model.trunk[0]) is not NTPLinear
        or not isinstance(model.embedding.num_embedding, PLREmbedding)
        or x.device.type != "cpu"
        or x.requires_grad
        or x.ndim != 2
        or len(x) < 2
        or x.dtype not in (torch.float32, torch.float64)
    ):
        return {}
    data = x.numpy()
    emb = model.embedding
    idx = emb.num_embedding_idx
    source = np.arange(data.shape[1]) if idx is None else np.asarray(idx)
    found = _binary_levels(data, source)
    if found is None:
        return {}
    possible, levels = found
    binary, other = np.flatnonzero(possible), np.flatnonzero(~possible)
    width = emb.num_embedding.bias.shape[-1] + int(emb.num_embedding.densenet)
    rows = np.zeros(emb.d_out, dtype=bool)
    rows[:len(possible) * width] = np.repeat(possible, width)
    order = np.concatenate([np.flatnonzero(rows), np.flatnonzero(~rows)])
    arrays = (source[binary], levels, binary, other, order)
    return {"binary": BinaryColumns(*(torch.as_tensor(a, device=device) for a in arrays))}


def predict_transformed(
    model: nn.Module,
    data: TabularData,
    transform: Callable[[Tensor], Tensor],
    batch_size: int = 8192,
    autocast_dtype: torch.dtype | None = None,
    rows: Tensor | None = None,
) -> np.ndarray:
    """Batched inference -> prediction-scale NumPy array; ``(n,)`` when the
    output has a single column. ``data`` can stay on the host: its chunks move to
    the model's device one by one. Chunk outputs stay on the device and move to
    the host once at the end. On XLA a graph barrier runs every
    ``xla_eval_sync_chunks`` chunks (a model policy attribute, default 1):
    without any barrier every chunk's forward fuses into one program whose
    intermediates all coexist — ModernNCA's streamed eval at 345k rows
    demanded 50.6 GiB of 16 GiB HBM (measured), which is why its policy stays
    at 1 — while models whose eval graphs are HBM-light (TabR) fuse several
    chunks to win back cross-chunk optimization. The transfer stays batched
    either way. ``autocast_dtype`` wraps the forward in autocast (bf16
    prediction, opt-in via ``amp_predict``); outputs are fp32, unless ``transform`` makes
    fp64 of others.
    ``rows``: see :class:`EvalSet`."""
    model.eval()
    outs: list[Tensor] = []
    device = module_device(model)
    barrier = xla_sync_fn() if device.type == "xla" else None
    sync_chunks = max(1, int(getattr(model, "xla_eval_sync_chunks", 1)))
    batch_size = eval_rows(model, batch_size, device)
    # inference_mode tensors break XLA's lazy tracing ("Cannot set
    # version_counter for inference tensor"); no_grad is the XLA-safe
    # equivalent and passes the retrieval models' eval-cache gate too.
    no_autograd = torch.no_grad() if device.type == "xla" else torch.inference_mode()

    network = getattr(model, "_orig_mod", model)  # inside torch.compile
    kwargs = _plr_kwargs(network, data.x_num, device) if autocast_dtype is None else {}

    def forward(start: int, stop: int) -> Tensor:
        x_num, x_cat = (x.to(device) for x in _prediction_inputs(data, start, stop))
        if rows is not None:
            network.query_rows = rows[start:stop].to(device)
        try:
            with torch.autocast(
                device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None
            ):
                raw = model(x_num, x_cat, **kwargs)
                return prediction_dtype(transform(raw), raw)
        finally:
            if rows is not None:
                network.query_rows = None

    with no_autograd:
        for chunk, out in enumerate(
            forward_in_chunks(forward, len(data), batch_size, model), start=1
        ):
            outs.append(out)
            if barrier is not None and chunk % sync_chunks == 0:
                barrier()
    pred = torch.cat(outs).cpu().numpy()
    return pred[:, 0] if pred.ndim == 2 and pred.shape[1] == 1 else pred


def _apply_param_factors(
    model: nn.Module, groups: list[dict], factors: dict[str, dict[str, float]]
) -> list[dict]:
    """Split ``groups`` so that every parameter also gets the factors of the first
    pattern in ``factors`` that matches its name."""
    for pattern, extra in factors.items():
        if not isinstance(extra, dict) or not set(extra) <= {"lr_factor", "wd_factor"}:
            raise ValueError(
                f"param_factors[{pattern!r}] must be a dict with 'lr_factor' and/or "
                f"'wd_factor', got {extra!r}"
            )
        if any(value < 0 for value in extra.values()):
            raise ValueError(f"param_factors[{pattern!r}] must not be negative, got {extra!r}")
    named = list(model.named_parameters(remove_duplicate=False))
    chosen: dict[int, str] = {}
    for pattern in factors:
        matched = [p for name, p in named if fnmatchcase(name, pattern)]
        if not matched:
            raise ValueError(
                f"param_factors pattern {pattern!r} matches no parameter; the model has "
                f"{[name for name, _ in named]}"
            )
        for p in matched:
            chosen.setdefault(id(p), pattern)
    split = []
    for group in groups:
        parts: dict[str | None, list[Tensor]] = {}
        for p in group["params"]:
            parts.setdefault(chosen.get(id(p)), []).append(p)
        for pattern, params in parts.items():
            extra = {} if pattern is None else factors[pattern]
            own = {key: group.get(key, 1.0) * value for key, value in extra.items()}
            split.append({**group, **own, "params": params})
    return split


def _build_param_groups(
    model: nn.Module,
    extra_modules: list[nn.Module],
    lr: float,
    weight_decay: float = 0.0,
    param_factors: dict[str, dict[str, float]] | None = None,
) -> list[dict]:
    """Optimizer param groups. Models may expose ``param_groups()`` returning
    ``[{"params": [...], "lr_factor": f}, ...]`` (RealMLP trains its scaling
    layer at 6x and biases at 0.1x); schedulers preserve the factors. A group
    with a ``"max_lr"`` learns at that rate at most, before ``param_factors``."""
    if hasattr(model, "param_groups"):
        groups = [dict(g) for g in model.param_groups()]
        for group in groups:
            limit = group.pop("max_lr", None)
            if limit is not None and lr * group.get("lr_factor", 1.0) > limit:
                group["lr_factor"] = limit / lr
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad]}]
    if param_factors:
        groups = _apply_param_factors(model, groups, param_factors)
    for module in extra_modules:
        params = [p for p in module.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params})
    for group in groups:
        group.setdefault("lr_factor", 1.0)
        group.setdefault("wd_factor", 1.0)
        if getattr(model, "pytabkit_decay", False):
            # AdamW already supplies lr*lf: adding wf^2*lf gives lr*wd*lf^2*wf^2.
            group["wd_factor"] = group["wd_factor"] ** 2 * group["lr_factor"]
            group["pytabkit_decay"] = True
        group["lr"] = lr * group["lr_factor"]
        group["weight_decay"] = weight_decay * group["wd_factor"]
    return [g for g in groups if g["params"]]


def _make_optimizer(
    name: str,
    groups: list[dict],
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] | None,
    weight_decay_mode: str = "decoupled",
    *,
    fused: bool = False,
) -> torch.optim.Optimizer:
    if weight_decay_mode not in ("auto", "decoupled", "coupled"):
        raise ValueError(
            f"Unknown weight_decay_mode {weight_decay_mode!r}. "
            "Expected 'auto', 'decoupled' or 'coupled'"
        )
    if any(g.get("pytabkit_decay", False) for g in groups) and not (
        name in ("adam", "adamw") and
        (weight_decay_mode == "decoupled" or (weight_decay_mode == "auto" and name == "adamw"))
    ):
        raise ValueError("pytabkit_decay requires decoupled Adam/AdamW")
    # AdamW decouples, Adam couples: the mode picks the torch class that
    # already implements it, so the per-group `weight_decay` the scheduler
    # writes keeps meaning the same thing in both. "auto" keeps each named
    # optimizer's own convention, which is what pre-0.9.0 did.
    if name in ("adamw", "adam"):
        mode = (
            ("decoupled" if name == "adamw" else "coupled")
            if (weight_decay_mode == "auto")
            else weight_decay_mode
        )
        cls = torch.optim.AdamW if mode == "decoupled" else torch.optim.Adam
        # One kernel for all parameters. The CPU always takes it: the same arithmetic
        # without a round through Python per parameter. CUDA takes it on request, where
        # GradScaler passes it found_inf, preserving skipped-step semantics without
        # a Python scalar read per step. XLA and MPS keep the default dispatch.
        kwargs = {}
        devices = {p.device.type for g in groups for p in g["params"]}
        if devices == {"cpu"} or (fused and devices == {"cuda"}):
            kwargs["fused"] = True
        return cls(groups, lr=lr, weight_decay=weight_decay,
                   betas=betas or (0.9, 0.999), **kwargs)
    if name in ("schedulefree_adamw", "muon"):
        if weight_decay_mode == "coupled":
            raise ValueError(f"{name} does not support coupled weight decay")
        if name == "schedulefree_adamw":
            try:
                from schedulefree import AdamWScheduleFree
            except ImportError as exc:
                raise ImportError("Install masamlp[optimizers] for schedulefree_adamw") from exc
            return AdamWScheduleFree(groups, lr=lr, weight_decay=weight_decay,
                                     betas=betas or (0.9, 0.999))
        from masamlp.core.optimizers import MuonAdamW
        return MuonAdamW(groups, lr, weight_decay, betas or (0.9, 0.999))
    if name == "sgd":
        if betas is not None:
            raise ValueError("betas is only supported for adam/adamw")
        if weight_decay_mode == "decoupled":
            raise ValueError("SGD does not support decoupled weight decay; use 'coupled' or 'auto'")
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(
        f"Unknown optimizer {name!r}. Expected adamw, adam, sgd, schedulefree_adamw, or muon"
    )


def ema_decay_at(config: TrainerConfig, step: int) -> float:
    """Decay of the ``step``-th EMA update (1, 2, ...); a skipped step makes none.

    With ``ema_debias`` the average after ``t`` steps is the exponentially weighted
    mean of the ``t`` trained weights: the first update discards the initial ones."""
    decay = config.ema_decay
    if config.ema_debias:
        decay *= (1.0 - decay ** (step - 1)) / (1.0 - decay**step)
    return decay


def _update_ema(model: nn.Module, ema_params: dict[str, Tensor], decay: float) -> None:
    """In-place EMA update of the shadow parameters after an optimizer step."""
    _ema_step(dict(model.named_parameters()), ema_params, decay)


def _ema_step(live: dict[str, Tensor], ema_params: dict[str, Tensor], decay: float) -> None:
    with torch.no_grad():
        shadow = [ema_params[name] for name in live]
        # Grouped kernels: two launches per step instead of two per parameter.
        torch._foreach_mul_(shadow, decay)
        torch._foreach_add_(shadow, list(live.values()), alpha=1.0 - decay)


def _may_have_zero_weight_batch(weight: Tensor | None) -> bool:
    """Whether a minibatch could carry no weight at all. Checked once per fit:
    asking every batch forces a device sync per optimizer step (and an extra
    graph break on XLA), which strictly positive weights never need."""
    return weight is not None and not bool(torch.all(weight > 0))


def _swap_in_params(model: nn.Module, new_params: dict[str, Tensor]) -> dict[str, Tensor]:
    """Copy ``new_params`` into the model, returning the replaced values so the
    caller can restore them (used to evaluate on EMA weights without disturbing
    the live training parameters). Buffers (BN running stats, retrieval
    candidate corpus) are left untouched."""
    saved: dict[str, Tensor] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            saved[name] = param.detach().clone()
            param.copy_(new_params[name])
    if hasattr(model, "invalidate_eval_cache"):
        # Retrieval models cache eval-time corpus encodings; an in-place
        # parameter swap changes them without any mode transition.
        model.invalidate_eval_cache()
    return saved


def _resolve_batch_size(config: TrainerConfig, n_rows: int) -> int:
    bs = config.batch_size
    if bs is None:
        return n_rows
    if bs == "auto":
        return n_rows if n_rows <= config.full_batch_threshold else config.default_batch_size
    if isinstance(bs, int) and bs > 0:
        return min(bs, n_rows)
    raise ValueError(f"Invalid batch_size {bs!r}. Expected 'auto', None, or a positive int")


def batch_generator(seed: int | None) -> torch.Generator:
    """Draws the row permutations, on the CPU so that runs are reproducible across
    devices. Without a seed, the process-wide generator gives another one every time."""
    if seed is None:
        seed = int(torch.randint(2**63 - 1, ()))
    return torch.Generator().manual_seed(seed)


def transform_batch(
    transform: Callable[[TabularData], TabularData], batch: TabularData, *, whole: bool
) -> TabularData:
    """Apply the user's ``batch_transform``. ``whole`` marks a full-batch step, whose
    tensors are the training set itself and must survive in-place edits."""
    if whole:
        batch = batch.slice(torch.arange(len(batch), device=batch.x_num.device))
    with torch.no_grad():
        batch = transform(batch)
    if not isinstance(batch, TabularData):
        raise TypeError(
            "batch_transform must return the batch it was given or a changed copy "
            f"(dataclasses.replace), got {type(batch).__name__}"
        )
    return batch


def _make_epoch_batches(
    *,
    n_rows: int,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    drop_last: bool,
    n_members: int,
    share_training_batches: bool,
    join_last: bool = False,
) -> list[Tensor | None]:
    """Build one epoch's shared or member-indexed static row batches. ``join_last``
    adds the final short batch to the one before it."""
    full_batch = batch_size >= n_rows
    if share_training_batches and full_batch:
        return [None]
    if share_training_batches:
        order = torch.randperm(n_rows, generator=generator)
    else:
        order = torch.stack(
            [torch.randperm(n_rows, generator=generator) for _ in range(n_members)],
            dim=1,
        )
    if device.type != "xla":
        order = order.to(device)
    chunks = list(order.split(batch_size, dim=0))
    if len(chunks[-1]) < batch_size:
        if drop_last:
            chunks = chunks[:-1]
        elif join_last:
            chunks[-2:] = [order[(len(chunks) - 2) * batch_size :]]
    if device.type == "xla":
        # Separate transfers avoid tuple-typed split-view IR on XLA.
        return [chunk.to(device) for chunk in chunks]
    return chunks


class Trainer:
    def fit(
        self,
        model: nn.Module,
        objective: BaseObjective,
        train: TabularData,
        eval_sets: list[EvalSet],
        metrics: list[BaseMetric],
        config: TrainerConfig,
        inverse_target: Callable[[np.ndarray], np.ndarray] | None = None,
        checkpoint: FitCheckpoint | None = None,
        on_epoch: EpochHook | None = None,
        stop: threading.Event | None = None,
        keep_best: bool = True,
    ) -> TrainResult:
        from masamlp.core.optimizers import (
            load_optimizer_state,
            muon_param_groups,
            optimizer_eval,
            optimizer_train,
            validate_optimizer_recipe,
        )

        validate_optimizer_recipe(config.optimizer, config.lr_scheduler, config.ema_decay)
        executed_epochs = resolve_epoch_count(config.n_epochs, config.stop_epoch)
        mixture_alpha = getattr(model, "mixture_alpha", 0.0)
        _validate_mixture_risk(mixture_alpha, objective, not config.share_training_batches)
        device = resolve_device(config.device)
        if config.seed_scope == "global":
            seed_everything(config.random_state)
        elif config.seed_scope == "device":
            if config.random_state is not None and device.type == "cuda":
                torch.cuda.init()
                index = device.index if device.index is not None else torch.cuda.current_device()
                torch.cuda.default_generators[index].manual_seed(config.random_state)
        else:
            raise ValueError(
                f"Unknown seed_scope {config.seed_scope!r}. Expected 'global' or 'device'"
            )
        if device.type == "xla" and config.random_state is not None:
            # torch.manual_seed does not reach the XLA device generator
            # (dropout, rand_like); seed it under both seed scopes.
            xla_seed(config.random_state)
        # A solved model computes on the CPU for a device without float64.
        if device.type == "cpu" or (getattr(model, "solved", False) and device.type != "cuda"):
            set_threads(config.n_threads)

        kept = {} if config.snapshots is not None else None
        model.to(device)
        extra_modules = objective.torch_modules()
        for module in extra_modules:
            module.to(device)
        check_zero_weight = _may_have_zero_weight_batch(train.weight)
        host_num = train.x_num
        train = train.to(device)
        eval_sets = [es.to(device) for es in eval_sets]
        if getattr(model, "solved", False):
            return _fit_solved(
                model, objective, train, eval_sets, metrics, config, inverse_target, checkpoint,
                on_epoch,
            )

        run_model = maybe_compile(model, config.compile, device)
        groups = _build_param_groups(
            model,
            extra_modules,
            config.learning_rate,
            config.weight_decay,
            config.param_factors,
        )
        if config.optimizer == "muon":
            groups = muon_param_groups(model, groups)
        params = [p for g in groups for p in g["params"]]
        optimizer = _make_optimizer(
            config.optimizer,
            groups,
            config.learning_rate,
            config.weight_decay,
            config.betas,
            config.weight_decay_mode,
            fused=config.optimizer_fused,
        )
        scheduler = None
        per_step_schedule = None
        if config.lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.n_epochs)
        else:
            per_step_schedule = resolve_schedule(config.lr_scheduler, parameter="lr_scheduler")
        wd_schedule = resolve_schedule(
            config.weight_decay_schedule, parameter="weight_decay_schedule"
        )
        model_has_schedule = hasattr(model, "set_schedule_t")
        # pytabkit's `ls_eps_sched`: the smoothing epsilon is scaled per step
        # and enters the LABELS, so the objective's attribute is what moves.
        ls_schedule = resolve_schedule(
            config.label_smoothing_schedule, parameter="label_smoothing_schedule"
        )
        ls_base = getattr(objective, "label_smoothing", None)
        if ls_schedule is not None and ls_base is None:
            raise ValueError(
                "label_smoothing_schedule needs an objective with a "
                "`label_smoothing` attribute (binary_logistic / multiclass_softmax)"
            )
        if ls_schedule is not None:
            objective = copy.copy(objective)  # other members may share the original

        amp_enabled, amp_dtype = resolve_amp(config.amp, device, model)
        # Augmentation can introduce new values. Autocast would round the extra
        # matrix product in the folded first layer at reduced precision.
        kwargs = {}
        if config.batch_transform is None and not amp_enabled:
            kwargs = _plr_kwargs(model, host_num, device)
        predict_dtype = resolve_predict_amp(config.amp_predict, device)
        # GradScaler only exists for cuda/cpu; fp16 (pre-bf16 GPUs) needs it.
        # XLA is always bf16 or fp32, so the scaler stays a disabled
        # passthrough there.
        scaler = torch.amp.GradScaler(
            "cuda" if device.type == "cuda" else "cpu",
            enabled=amp_enabled and amp_dtype == torch.float16,
        )
        # A forward pass that overflows leaves nan in these statistics. The scaler skips
        # the weights of that step only.
        norm_stats = [
            buffer
            for module in model.modules()
            if scaler.is_enabled() and isinstance(module, _BatchNorm)
            for buffer in module.buffers()
        ]
        # Lazy XLA queues ops until a barrier; one barrier per optimizer step
        # is the safe granularity (without any the whole epoch fuses into one
        # unboundedly large graph). xla_fuse_steps > 1 barriers every K steps
        # instead, fusing K steps into one XLA program to amortize the
        # per-step dispatch floor; epochs always end on a barrier so graph
        # signatures stay stable across epochs.
        fuse_steps = config.xla_fuse_steps
        if not isinstance(fuse_steps, int) or isinstance(fuse_steps, bool) or fuse_steps < 1:
            raise ValueError(
                f"xla_fuse_steps must be a positive int, got {config.xla_fuse_steps!r}"
            )
        step_barrier = xla_sync_fn() if device.type == "xla" else None

        n = len(train)
        batch_size = _resolve_batch_size(config, n)
        full_batch = batch_size >= n
        supports_member_batches = getattr(model, "supports_member_batches", False)
        if not config.share_training_batches and not supports_member_batches:
            raise ValueError(
                "share_training_batches=False needs a model with an inner ensemble "
                "that supports member-indexed inputs"
            )
        n_batch_members = int(getattr(model, "k", 1))
        gen = batch_generator(config.random_state)

        metric_names = history_names(metrics)
        result = TrainResult(
            evals_result={es.name: {name: [] for name in metric_names} for es in eval_sets},
            kept=kept,
        )
        tracking = config.early_stopping_rounds is not None and bool(eval_sets)
        cycles = []
        if isinstance(config.early_stopping_rounds, str):
            cycles = cycle_ends(config.lr_scheduler, config.n_epochs)
        stopper = (
            EarlyStopper(config.early_stopping_rounds, metrics[0].minimize, cycles)
            if tracking else None
        )
        best_state: dict[str, Tensor] | None = None
        keep_after = resolve_snapshots(config.snapshots, config.lr_scheduler, config.n_epochs)
        keep_last = isinstance(config.snapshots, str)
        always_due = {*cycles, *keep_after}

        def current_state() -> dict[str, Tensor]:
            # Static buffers (retrieval corpora, possibly hundreds of MB) never change
            # during fit — keep them out of every snapshot.
            return {k: v for k, v in model.state_dict().items() if k not in static_keys}

        def diverge(epoch: int, text: str) -> None:
            """The training ends: at its best epoch before, or without a model."""
            if best_state is None or not keep_best:
                error = NonFiniteError(text)
                error.epoch = epoch
                raise error
            result.diverged_at = epoch

        def evaluate(epoch: int) -> bool:
            """False if the training diverged."""
            nonlocal best_state, should_stop
            for es in eval_sets:
                pred = predict_transformed(
                    run_model,
                    es.data,
                    objective.transform,
                    config.eval_batch_size,
                    autocast_dtype=predict_dtype,
                    rows=es.rows,
                )
                if inverse_target is not None:
                    pred = inverse_target(pred)
                try:
                    for name, metric in zip(metric_names, metrics, strict=True):
                        result.evals_result[es.name][name].append(
                            evaluate_metric(metric, es.y_metric, pred)
                        )
                except NonFiniteError as err:
                    diverge(epoch, str(err))
                    return False
            if stopper is not None:
                monitor = result.evals_result[eval_sets[0].name][metrics[0].name][-1]
                if stopper.update(monitor, epoch):
                    # It stays on the device: a host copy would sync once per parameter.
                    best_state = {k: v.detach().clone() for k, v in current_state().items()}
                should_stop = stopper.should_stop
            return True

        ema_decay = config.ema_decay
        ema_params: dict[str, Tensor] | None = None
        if ema_decay is not None:
            if not 0.0 < ema_decay < 1.0:
                raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay!r}")
            ema_params = {name: p.detach().clone() for name, p in model.named_parameters()}

        training_terms = getattr(model, "training_terms", None)
        # Generative models are fitted by their own per-row loss; the objective
        # then only turns their logits into predictions.
        computes_loss = getattr(model, "computes_loss", False)
        step_succeeded = True

        def train_step(step_model: nn.Module, batch: TabularData) -> Tensor:
            nonlocal step_succeeded
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                if computes_loss:
                    rows = step_model(batch.x_num, batch.x_cat, batch.y).float()
                    loss = _weighted_mean(rows, batch.weight)
                else:
                    raw = step_model(batch.x_num, batch.x_cat, **kwargs)
                    terms = training_terms(batch, raw) if training_terms is not None else None
                    if terms is not None and not isinstance(terms, TrainingTerms):
                        raise TypeError("model.training_terms must return TrainingTerms or None")
                    loss = weighted_loss(
                        objective,
                        batch.y,
                        raw.float(),
                        batch.weight,
                        member_batches=not config.share_training_batches,
                        terms=terms,
                        mixture_alpha=mixture_alpha,
                    )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if config.grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
            loss = loss.detach()
            step_succeeded = scaled_step(scaler, optimizer, loss)
            return loss

        # drop_last (pytabkit's default) makes every step a full batch; with
        # fewer rows than one batch there is nothing to drop.
        drop_last = bool(config.drop_last) and not full_batch and n >= batch_size
        # Batch normalization cannot train on one row.
        join_last = False
        if any(isinstance(module, _BatchNorm) for module in model.modules()):
            if batch_size == 1:
                raise ValueError(
                    "batch normalization needs at least two rows in every training batch, got "
                    f"{n} training row(s) and batch_size={config.batch_size!r}"
                )
            join_last = n % batch_size == 1 and not drop_last
        steps_per_epoch = 1 if full_batch else int(
            n // batch_size if drop_last or join_last else np.ceil(n / batch_size)
        )
        result.full_batch = steps_per_epoch == 1 and not drop_last
        total_steps = max(1, config.n_epochs * steps_per_epoch)
        global_step = updates = overflows = 0
        warned_overflows = False
        told_t = None  # the last value that the model's ``set_schedule_t`` got
        # Retrieval models (TabR) need to know which candidate rows are in the
        # current training batch to exclude themselves from their context.
        wants_batch_indices = getattr(model, "wants_batch_indices", False)
        full_idx = torch.arange(n, device=device) if wants_batch_indices else None
        if wants_batch_indices:
            model.trusted_batch_indices = True  # batches are slices of a permutation
        if computes_loss:
            model.fitting = True

        first_epoch = 0
        should_stop = False
        static_keys = getattr(model, "static_state_keys", ())
        saved = checkpoint.load() if checkpoint is not None else None
        if saved is not None:
            first_epoch, should_stop = saved["epochs"], saved["should_stop"]
            global_step = saved["global_step"]
            updates, overflows = saved["updates"], saved["overflows"]
            model.load_state_dict(saved["model"], strict=not static_keys)
            if (told_t := saved["told_t"]) is not None:
                model.set_schedule_t(told_t)  # may read a weight, or write into the state
                model.load_state_dict(saved["model"], strict=not static_keys)
            for module, state in zip(extra_modules, saved["extra_modules"], strict=True):
                module.load_state_dict(state)
            if ema_params is not None:
                for name, p in ema_params.items():
                    p.copy_(saved["ema"][name])
            load_optimizer_state(optimizer, saved["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(saved["scheduler"])
            if saved["scaler"]:
                scaler.load_state_dict(saved["scaler"])
            if stopper is not None:
                stopper.load_state(saved["stopper"])
            best_state = saved["best_state"]
            if kept is not None:
                kept.update(saved["snapshots"])
            result.evals_result = saved["evals_result"]
            restore_rng(saved["rng"], device, gen, config.seed_scope == "global")
            if config.verbose > 0:
                print(f"resumed after {first_epoch} epochs from {checkpoint.path}")
            epoch = first_epoch - 1

        first_step = True
        for epoch in range(first_epoch, first_epoch if should_stop else executed_epochs):
            run_model.train()
            optimizer_train(optimizer)
            if hasattr(optimizer, "train") and hasattr(model, "invalidate_eval_cache"):
                model.invalidate_eval_cache()  # a schedule-free optimizer swaps the weights
            epoch_loss = torch.zeros((), device=device)
            used_rows = 0
            tried = False
            unflushed_steps = 0
            batches = _make_epoch_batches(
                n_rows=n,
                batch_size=batch_size,
                device=device,
                generator=gen,
                drop_last=drop_last,
                n_members=n_batch_members,
                share_training_batches=config.share_training_batches,
                join_last=join_last,
            )
            for idx in batches:
                batch = train if idx is None else train.slice(idx)
                t = global_step / total_steps
                global_step += 1
                # A zero weight removes a row's training contribution. If an
                # entire shuffled minibatch has zero weight, there is no
                # objective to optimize and the normalized reduction would
                # divide by zero, so skip that optimizer step altogether.
                # The schedules move on: their horizon counts every batch.
                if check_zero_weight and not torch.any(batch.weight > 0):
                    continue
                n_batch = len(batch)
                if config.batch_transform is not None:
                    batch = transform_batch(config.batch_transform, batch, whole=idx is None)
                    if wants_batch_indices and len(batch) != n_batch:
                        raise ValueError(
                            "batch_transform cannot change the number of rows for a model that "
                            "retrieves training rows"
                        )
                if per_step_schedule is not None:
                    factor = per_step_schedule(t)
                    for group in optimizer.param_groups:
                        group["lr"] = config.learning_rate * group["lr_factor"] * factor
                if wd_schedule is not None:
                    wd_now = config.weight_decay * wd_schedule(t)
                    for group in optimizer.param_groups:
                        group["weight_decay"] = wd_now * group["wd_factor"]
                if model_has_schedule:
                    # RealMLP-TD schedules its dropout probability over training.
                    model.set_schedule_t(t)
                    told_t = t
                if ls_schedule is not None:
                    objective.label_smoothing = ls_base * ls_schedule(t)
                if wants_batch_indices:
                    model.current_batch_indices = idx if idx is not None else full_idx
                stats_before = [stat.clone() for stat in norm_stats]
                if first_step and run_model is not model:
                    # torch.compile backends fail lazily, on the first real
                    # step — recover by dropping to eager (same parameters).
                    try:
                        loss = train_step(run_model, batch)
                    except Exception as exc:
                        warn(
                            f"torch.compile failed at first step ({type(exc).__name__}); "
                            "running eager",
                        )
                        optimizer.zero_grad(set_to_none=True)
                        run_model = model
                        loss = train_step(run_model, batch)
                else:
                    loss = train_step(run_model, batch)
                first_step = False
                tried = True
                if step_succeeded is not True:
                    # The scaler lowers its scale until gradients fit, and until then no
                    # step changes a weight: an infinite loss there is no divergence.
                    counted = step_succeeded | torch.isfinite(loss)
                    loss = torch.where(counted, loss, 0.0)
                    n_batch = n_batch * counted
                    overflows += ~step_succeeded
                    if ema_params is not None or norm_stats:
                        step_succeeded = bool(step_succeeded)  # a host sync
                    if norm_stats and not counted:
                        torch._foreach_copy_(norm_stats, stats_before)
                updates += step_succeeded
                if ema_params is not None and step_succeeded:
                    _update_ema(model, ema_params, ema_decay_at(config, updates))
                epoch_loss += loss * (n_batch / n)
                used_rows += n_batch
                unflushed_steps += 1
                if step_barrier is not None and unflushed_steps >= fuse_steps:
                    step_barrier()
                    unflushed_steps = 0
            if step_barrier is not None and unflushed_steps:
                step_barrier()
            # One host sync per epoch keeps the GPU pipeline full.
            used_rows, updates, overflows = int(used_rows), int(updates), int(overflows)
            warned_overflows = warned_overflows or _warn_overflows(updates, overflows)
            epoch_loss_val = float(epoch_loss) * (n / used_rows) if used_rows else np.nan
            if tried and not np.isfinite(epoch_loss_val):
                diverge(epoch, NON_FINITE.format(epoch))
                break
            if scheduler is not None:
                scheduler.step()

            optimizer_eval(optimizer)

            # Evaluate (and pick the best checkpoint) on the EMA parameters
            # when enabled, then restore the live weights for the next epoch.
            last = epoch == executed_epochs - 1
            due = bool(eval_sets) and (
                epoch % config.eval_every == 0 or last or epoch + 1 in always_due
            )
            saved_params = None
            if ema_params is not None and (due or on_epoch is not None):
                saved_params = _swap_in_params(model, ema_params)
            if due:
                if not evaluate(epoch):
                    break
                if epoch + 1 in keep_after or (keep_last and (last or should_stop)):
                    kept[epoch + 1] = on_cpu(current_state())

            if config.verbose > 0 and (epoch % config.verbose == 0 or last):
                parts = [f"[{epoch}] train_loss: {epoch_loss_val:.5f}"]
                for es in eval_sets if due else []:
                    for name in metric_names:
                        parts.append(
                            f"{es.name}-{name}: {result.evals_result[es.name][name][-1]:.5f}"
                        )
                print("  ".join(parts))

            halted = on_epoch is not None and on_epoch(
                epoch, [epoch_loss_val], [result.evals_result], lambda _: model.state_dict()
            )
            if saved_params is not None:
                _swap_in_params(model, saved_params)
            stopped = stop is not None and stop.is_set()
            if checkpoint is not None and (
                should_stop or halted or stopped or last or checkpoint.due()
            ):
                checkpoint.save(
                    {
                        "epochs": epoch + 1,
                        "should_stop": should_stop,
                        "global_step": global_step,
                        "told_t": told_t,
                        "updates": updates,
                        "overflows": overflows,
                        "model": {
                            k: v for k, v in model.state_dict().items() if k not in static_keys
                        },
                        "extra_modules": [module.state_dict() for module in extra_modules],
                        "ema": ema_params,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "scaler": scaler.state_dict(),
                        "stopper": stopper.state() if stopper is not None else None,
                        "best_state": best_state,
                        "evals_result": result.evals_result,
                        "rng": rng_state(device, gen),
                        **({} if kept is None else {"snapshots": kept}),
                    }
                )
            if stopped:
                raise StoppedFit
            if halted and eval_sets and (not due or keep_last):
                # The callback made it the last epoch. The file above does not hold this
                # score: a fit that goes on from there would have had none here.
                if ema_params is not None:
                    saved_params = _swap_in_params(model, ema_params)
                if not due and not evaluate(epoch):
                    break
                if keep_last:
                    kept[epoch + 1] = on_cpu(current_state())
                if ema_params is not None:
                    _swap_in_params(model, saved_params)
            if should_stop or halted:
                break

        if wants_batch_indices:
            model.current_batch_indices = None
            model.trusted_batch_indices = False
        if computes_loss:
            model.fitting = False
        if overflows and not updates:
            raise NonFiniteError(NEVER_TRAINED)
        if stopper is not None and stopper.best_epoch < 0 and executed_epochs:
            raise NonFiniteError(NEVER_FINITE.format(metrics[0].name))
        if stopper is not None and best_state is not None:
            # strict=False tolerates exactly the static buffers the snapshot
            # deliberately omits — anything else missing is a real bug.
            incompatible = model.load_state_dict(best_state, strict=False)
            stray = [k for k in incompatible.missing_keys if k not in static_keys]
            if stray or incompatible.unexpected_keys:
                raise RuntimeError(
                    "best-epoch restore mismatch: "
                    f"missing={stray} unexpected={list(incompatible.unexpected_keys)}"
                )
            model.to(device)
            result.best_iteration = stopper.best_epoch
            result.best_score = float(stopper.best_value)
        elif ema_params is not None:
            # No early stopping: the final weights are the EMA parameters.
            _swap_in_params(model, ema_params)
        if config.stop_epoch is not None and result.best_iteration is None:
            # Explicit fixed-length refits use the last executed epoch. Keep
            # the pre-existing None convention when no stop count was given.
            result.best_iteration = epoch
        return result


# Evenly spaced training rows that estimate the training loss of a solved model: its
# prediction may compare every row with thousands of others.
SOLVED_LOSS_ROWS = 10_000


def _fit_solved(
    model: nn.Module,
    objective: BaseObjective,
    train: TabularData,
    eval_sets: list[EvalSet],
    metrics: list[BaseMetric],
    config: TrainerConfig,
    inverse_target: Callable[[np.ndarray], np.ndarray] | None,
    checkpoint: FitCheckpoint | None,
    on_epoch: EpochHook | None,
) -> TrainResult:
    """A model with ``solved = True`` computes its fit in one call; the rest of the
    contract is that of a training with a single epoch."""
    result = TrainResult(evals_result={es.name: {} for es in eval_sets})
    saved = checkpoint.load() if checkpoint is not None else None
    if saved is None:
        model.verbose = config.verbose > 0
        model.solve(train, batch_generator(config.random_state))
        if checkpoint is not None:
            checkpoint.save({"epochs": 1, "model": model.state_dict()})
    else:
        model.load_state_dict(saved["model"])
    predict_dtype = resolve_predict_amp(config.amp_predict, train.x_num.device)

    def predict(data: TabularData, transform: Callable[[Tensor], Tensor]) -> np.ndarray:
        return predict_transformed(
            model, data, transform, config.eval_batch_size, autocast_dtype=predict_dtype
        )

    for es in eval_sets:
        pred = predict(es.data, objective.transform)
        if inverse_target is not None:
            pred = inverse_target(pred)
        for name, metric in zip(history_names(metrics), metrics, strict=True):
            result.evals_result[es.name][name] = [evaluate_metric(metric, es.y_metric, pred)]
    if config.early_stopping_rounds is not None and eval_sets:
        score = result.evals_result[eval_sets[0].name][metrics[0].name][0]
        if not np.isfinite(score):
            raise NonFiniteError(NEVER_FINITE.format(metrics[0].name))
        result.best_iteration, result.best_score = 0, float(score)
    elif config.stop_epoch is not None:
        result.best_iteration = 0
    # A fit that continues a checkpoint has no epoch left to report.
    if saved is None and (on_epoch is not None or config.verbose > 0):
        weight = torch.ones(len(train)) if train.weight is None else train.weight.cpu()
        rows = weight.nonzero()[:, 0]
        count = min(len(rows), SOLVED_LOSS_ROWS)
        part = train.slice(rows[torch.arange(count) * len(rows) // count].to(train.y.device))
        raw = torch.from_numpy(predict(part, lambda out: out)).to(part.y.device)
        raw = raw.reshape(len(part), -1)
        loss = float(weighted_loss(objective, part.y, raw, part.weight))
        if config.verbose > 0:
            parts = [f"[0] train_loss: {loss:.5f}"]
            parts += [f"{es}-{name}: {values[0]:.5f}"
                      for es, scores in result.evals_result.items()
                      for name, values in scores.items()]
            print("  ".join(parts))
        if on_epoch is not None:
            on_epoch(0, [loss], [result.evals_result], lambda _: model.state_dict())
    return result


def fit_member(
    model: nn.Module,
    *args: object,
    tolerate_divergence: bool = False,
    checkpoint: FitCheckpoint | None = None,
    on_epoch: EpochHook | None = None,
    stop: threading.Event | None = None,
) -> TrainResult:
    """:meth:`Trainer.fit` for one ensemble member. A tolerated divergence
    puts the initial weights back instead of raising. Training changes no static buffer
    (the rows of a retrieval model), so the backup does without them."""
    hooks = dict(checkpoint=checkpoint, on_epoch=on_epoch, stop=stop)
    if not tolerate_divergence:
        return Trainer().fit(model, *args, **hooks)
    static = getattr(model, "static_state_keys", ())
    initial = copy.deepcopy({k: v for k, v in model.state_dict().items() if k not in static})
    try:
        return Trainer().fit(model, *args, **hooks, keep_best=False)
    except NonFiniteError as err:
        model.load_state_dict(initial, strict=not static)
        return TrainResult(diverged=True, diverged_at=err.epoch)
