"""Vectorized ensemble training via ``torch.func`` — pytabkit's speed trick.

All members' parameters are stacked into single tensors and every training
step runs one vmapped forward/backward for the whole ensemble, sharing the
batch pipeline. Semantics vs ``ens_mode="loop"``: members still differ by
initialization (seeded per member) and dropout masks (``randomness=
"different"``), and share batches unless given separate folds; per-member best-epoch
tracking and restoration are preserved. Total loss is the sum of member
losses, so each member's gradients match independent training.

Members may differ in learning rate, decay, smoothing, stop epoch and scheduled
dropout rate; gradient clipping and EMA apply to each member separately. Members
whose networks compute different graphs belong in different calls.

Not supported here (use the loop): models with BatchNorm running statistics,
retrieval models (candidate buffers / batch-index protocol), models that compute
their own loss, custom ``nn.Module`` objectives and ``torch.compile``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.func import functional_call, stack_module_state
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.modules.batchnorm import _BatchNorm

from masamlp.core.callbacks import EpochHook
from masamlp.core.checkpoint import FitCheckpoint, restore_rng, rng_state
from masamlp.core.device import resolve_amp, resolve_device, set_threads
from masamlp.core.metrics import (
    NOT_FINITE,
    BaseMetric,
    NonFiniteError,
    evaluate_metric,
    history_names,
)
from masamlp.core.objectives import ROWWISE_OBJECTIVES, BaseObjective, prediction_dtype
from masamlp.core.optimizers import (
    StackedAdamW,
    load_optimizer_state,
    muon_param_groups,
    optimizer_eval,
    optimizer_train,
    validate_optimizer_recipe,
)
from masamlp.core.schedules import (
    cycle_ends,
    resolve_epoch_count,
    resolve_schedule,
    resolve_snapshots,
)
from masamlp.core.snapshots import on_cpu
from masamlp.core.trainer import (
    NEVER_FINITE,
    NEVER_TRAINED,
    NON_FINITE,
    EarlyStopper,
    EvalSet,
    TrainerConfig,
    TrainResult,
    _build_param_groups,
    _ema_step,
    _make_epoch_batches,
    _make_optimizer,
    _may_have_zero_weight_batch,
    _prediction_inputs,
    _resolve_batch_size,
    _warn_overflows,
    batch_generator,
    ema_decay_at,
    eval_rows,
    forward_in_chunks,
    scaled_step,
    transform_batch,
    weighted_loss,
)
from masamlp.data.dataset import TabularData
from masamlp.utils.notices import warn
from masamlp.utils.random import seed_everything


def check_vectorizable(model: nn.Module, model_name: str | None = None) -> None:
    where = f" {model_name!r}" if model_name else ""
    if getattr(model, "mixture_alpha", 0.0):
        raise ValueError("mixture_alpha > 0 cannot train vectorized; use ens_mode='loop'")
    if hasattr(model, "training_terms"):
        raise ValueError("training_terms cannot train vectorized; use ens_mode='loop'")
    if getattr(model, "solved", False):
        raise ValueError(f"model{where} is solved, not trained in steps; use ens_mode='loop'")
    if getattr(model, "computes_loss", False):
        raise ValueError(f"model{where} cannot train vectorized; use ens_mode='loop'")
    if getattr(model, "wants_batch_indices", False) or hasattr(model, "set_candidates"):
        raise ValueError(f"retrieval models{where} cannot train vectorized; use ens_mode='loop'")
    if not getattr(model, "supports_vectorized", True):
        # An architecture that already vectorizes an inner ensemble opts out:
        # stacking whole models on top of it is the wrong axis (k * n_ens
        # member-forwards in one vmap).
        raise ValueError(
            f"model{where} opts out of ens_mode='vectorized' (it vectorizes its own "
            "inner ensemble); use ens_mode='loop'"
        )
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            raise ValueError(
                f"model{where} has BatchNorm running statistics and cannot train "
                "vectorized; use ens_mode='loop' (BatchNorm-free models such as "
                "grn/realmlp/ft_transformer/gandalf/lnn support ens_mode='vectorized')"
            )


def _name_factors(
    model: nn.Module, param_factors: dict[str, dict[str, float]] | None = None
) -> dict[str, tuple[float, float]]:
    """(lr_factor, wd_factor) per parameter name, from the member-0 grouping."""
    by_id: dict[int, tuple[float, float]] = {}
    for group in _build_param_groups(model, [], 1.0, param_factors=param_factors):
        for p in group["params"]:
            by_id[id(p)] = (group["lr_factor"], group["wd_factor"])
    return {name: by_id.get(id(p), (1.0, 1.0)) for name, p in model.named_parameters()}


def member_losses(
    objective: BaseObjective | list[BaseObjective],
    y: torch.Tensor,
    raw: torch.Tensor,
    weight: torch.Tensor | None,
    member_batches: bool = False,
    separate: bool = False,
) -> torch.Tensor:
    """Each member's weighted loss, shape ``(k,)``, from ``(k, n, ..., out)``.

    With ``separate``, y and weight have the outer member axis of raw.
    Members with the same built-in rowwise objective go through one call.
    Custom objectives may couple rows (ranking losses) and inner
    ensembles have their own reduction; both keep one
    :func:`weighted_loss` call per member.
    """
    raw = raw.float()
    if raw.ndim != 3 or type(objective) not in ROWWISE_OBJECTIVES:
        objectives = _per_member(objective, len(raw), "objective")
        return torch.stack([
            weighted_loss(obj, y[j] if separate else y, r,
                          weight[j] if separate and weight is not None else weight,
                          member_batches=member_batches)
            for j, (obj, r) in enumerate(zip(objectives, raw, strict=True))
        ])
    k, n, out_dim = raw.shape
    y_rows = (y if separate else y.expand(k, *y.shape)).flatten(0, 1)
    loss = objective.per_sample_loss(y_rows, raw.reshape(k * n, out_dim)).reshape(k, n)
    if weight is None:
        return loss.mean(dim=1)
    total = weight.sum(dim=1) if separate else weight.sum()
    return (loss * weight).sum(dim=1) / torch.where(total > 0, total, torch.ones_like(total))


def _per_member(value: Any, k: int, name: str) -> list:
    if not isinstance(value, list):
        return [value] * k
    if len(value) != k:
        raise ValueError(f"{name} must hold one entry per member ({k}), got {len(value)}")
    return value


def _member_optimizer(
    models: list[nn.Module],
    params: dict[str, Tensor],
    configs: list[TrainerConfig],
) -> tuple[torch.optim.Optimizer, list[dict[str, Tensor]]]:
    """Optimizer for the stacked parameters, plus per-member parameter slices.

    Members with equal settings share the ordinary torch optimizer on the
    stacked tensors. Adam/AdamW members that differ share one
    :class:`StackedAdamW`. The other optimizers act on matrices or norms of a
    single member, or only accept scalar settings, so they get per-member
    slices of the stacked storage (whose gradients the caller must assign).
    """
    config = configs[0]
    factors = [_name_factors(model, config.param_factors) for model in models]
    same = all(
        f == factors[0]
        and c.learning_rate == config.learning_rate
        and c.weight_decay == config.weight_decay
        for f, c in zip(factors, configs, strict=True)
    )
    if not same:
        # Below, torch checks the settings of the first member at most.
        for model, c in zip(models, configs, strict=True):
            group = {"params": [torch.zeros(1)],
                     "pytabkit_decay": getattr(model, "pytabkit_decay", False)}
            _make_optimizer(c.optimizer, [group], c.learning_rate, c.weight_decay, c.betas,
                            c.weight_decay_mode)
    if config.optimizer in ("adam", "adamw") and not same:
        if config.optimizer_fused:
            warn(
                "optimizer_fused has no effect on vectorized members with different learning "
                "rates or weight decays; they share an optimizer without a fused kernel",
            )
        coupled = config.weight_decay_mode == "coupled" or (
            config.weight_decay_mode == "auto" and config.optimizer == "adam"
        )

        def column(name: str, values: list[float]) -> Tensor:
            p = params[name]
            return torch.tensor(values, device=p.device, dtype=p.dtype).view(
                -1, *[1] * (p.ndim - 1)
            )

        return StackedAdamW(
            list(params.values()),
            [column(n, [c.learning_rate * f[n][0] for f, c in zip(factors, configs, strict=True)])
             for n in params],
            [column(n, [c.weight_decay * f[n][1] for f, c in zip(factors, configs, strict=True)])
             for n in params],
            betas=config.betas,
            decoupled=not coupled,
        ), []

    slices: list[dict[str, Tensor]] = []
    groups: list[dict] = []
    if same and config.optimizer != "muon":
        by_factor: dict[tuple[float, float], list[Tensor]] = {}
        for name, p in params.items():
            by_factor.setdefault(factors[0][name], []).append(p)
        for (lf, wf), ps in by_factor.items():
            groups.append({"params": ps, "lr_factor": lf, "wd_factor": wf})
            if getattr(models[0], "pytabkit_decay", False):
                groups[-1]["pytabkit_decay"] = True
        for group in groups:
            group["base_lr"], group["base_wd"] = config.learning_rate, config.weight_decay
    else:
        for j, (model, member_config) in enumerate(zip(models, configs, strict=True)):
            member = {name: p.detach()[j].requires_grad_(True) for name, p in params.items()}
            slices.append(member)
            names = {id(p): name for name, p in model.named_parameters()}
            member_groups = _build_param_groups(
                model, [], member_config.learning_rate, param_factors=config.param_factors
            )
            if config.optimizer == "muon":
                member_groups = muon_param_groups(model, member_groups)
            for group in member_groups:
                group["params"] = [member[names[id(p)]] for p in group["params"]]
                group["base_lr"] = member_config.learning_rate
                group["base_wd"] = member_config.weight_decay
            groups += member_groups
    for group in groups:
        group["lr"] = group["base_lr"] * group["lr_factor"]
        group["weight_decay"] = group["base_wd"] * group["wd_factor"]
    optimizer = _make_optimizer(
        config.optimizer,
        groups,
        config.learning_rate,
        config.weight_decay,
        config.betas,
        config.weight_decay_mode,
        fused=config.optimizer_fused,
    )
    return optimizer, slices


def _clip_member_grads(params: list[Tensor], max_norm: float) -> None:
    """``clip_grad_norm_`` for every member separately."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    squares = [g.reshape(len(g), -1).square().sum(dim=1) for g in grads]
    norm = torch.stack(squares).sum(dim=0).sqrt()
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(scale.view(-1, *[1] * (g.ndim - 1)))


def _buffer_names(model: nn.Module) -> dict[str, str]:
    """Every name of a buffer, with the first name of the same tensor."""
    first: dict[int, str] = {}
    named = model.named_buffers(remove_duplicate=False)
    return {name: first.setdefault(id(buffer), name) for name, buffer in named}


def _check_same_buffers(before: dict[str, str], after: dict[str, str]) -> None:
    changed = sorted(
        before.keys() ^ after.keys()
        | {n for n, first in before.items() if after.get(n) != after.get(first)}
    )
    if changed:
        raise ValueError(
            "set_schedule_t of this model filled or emptied a buffer, or separated a shared one: "
            f"{changed}. Members that train together would not see the new value; register each "
            'buffer with a tensor of its own, or use ens_mode="loop"'
        )


def attention_inside_vmap(device: torch.device) -> AbstractContextManager:
    """Attention that several members can train with. On a GPU, the backward pass of PyTorch's
    memory-efficient kernel fails inside vmap ("LSE is not correctly aligned"), and PyTorch takes
    that kernel wherever flash attention is not possible, such as on a T4 or in float32."""
    if device.type != "cuda":
        return nullcontext()
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])


def _fold_batches(
    rows: list[Tensor], n: int, size: int, device: torch.device, gen: torch.Generator,
    drop_last: bool, inner: int | None,
) -> list[Tensor]:
    """Draw only training rows. A side one row longer omits a random row this epoch."""
    def draw(side: Tensor) -> Tensor:
        if size >= n and len(side) == n and inner is None:
            return side
        return side[torch.randperm(len(side), generator=gen)[:n]]

    order = torch.stack([
        draw(side) if inner is None else torch.stack([draw(side) for _ in range(inner)], 1)
        for side in rows
    ])
    if drop_last:
        order = order[:, :n // size * size]
    return list(order.to(device).split(size, dim=1))


def _transform_folds(transform: Callable, batch: TabularData) -> TabularData:
    # A transform such as mixup must never combine rows of different members.
    parts = [transform_batch(transform, batch.slice(i), whole=False) for i in range(len(batch))]
    if len({(len(part), part.weight is None) for part in parts}) > 1:
        raise ValueError("batch_transform must return the same row count and weight layout "
                         "for all vectorized members; use ens_mode='loop'")

    def stack(name):
        return torch.stack([getattr(part, name) for part in parts])

    return TabularData(stack("x_num"), stack("x_cat"), stack("y"),
                       None if parts[0].weight is None else stack("weight"))


def fit_vectorized(
    models: list[nn.Module],
    objective: BaseObjective | list[BaseObjective],
    train: TabularData,
    eval_sets: list[EvalSet],
    metrics: list[BaseMetric],
    config: TrainerConfig | list[TrainerConfig],
    inverse_target: Callable[[np.ndarray], np.ndarray] | None = None,
    tolerate_divergence: bool = False,
    checkpoint: FitCheckpoint | None = None,
    on_epoch: EpochHook | None = None,
    shared_epoch: bool = False,
    batch_seed: int | None = None,
    train_rows: list[Tensor] | None = None,
) -> list[TrainResult]:
    """Train ``k`` models of one architecture together.

    ``objective`` and ``config`` may be lists with one entry per member. The
    objectives may then differ in their label smoothing, the configs in
    ``learning_rate``, ``weight_decay`` and ``stop_epoch``, and the models in
    their scheduled dropout rate and optimizer factors. Every member sees the
    same minibatches unless given ``train_rows`` and one eval set per member.
    Gradients, optimizer moments and clipping stay separate.

    With ``tolerate_divergence`` a member whose loss becomes non-finite drops
    out (``diverged`` in its result) and falls back to its best epoch, or
    to its initial weights, while the others keep training.

    ``shared_epoch`` scores the average of the members' predictions and gives
    all of them its best epoch, instead of each member its own.

    ``batch_seed`` replaces ``random_state`` for the batch order, so that several
    calls can share their batches without sharing their dropout masks.
    """
    k = len(models)
    configs = _per_member(config, k, "config")
    objectives = _per_member(objective, k, "objective")
    config, objective = configs[0], objectives[0]
    for other in configs[1:]:
        free = ("learning_rate", "weight_decay", "stop_epoch")
        if replace(other, **{name: getattr(config, name) for name in free}) != config:
            raise ValueError(f"members trained together can only differ in {free}")
    validate_optimizer_recipe(config.optimizer, config.lr_scheduler, config.ema_decay)
    stop_epochs = [resolve_epoch_count(c.n_epochs, c.stop_epoch) for c in configs]
    executed_epochs = max(stop_epochs)
    check_vectorizable(models[0])
    if objective.torch_modules():
        raise ValueError("nn.Module objectives are not supported with ens_mode='vectorized'")
    if config.compile:
        warn("torch.compile is ignored for vectorized ensembles")
    device = resolve_device(config.device)
    if device.type == "xla":
        # torch.func vmap over XLA lazy tensors is unvalidated; failing loud
        # beats silently falling back to the loop mode the user didn't ask for.
        raise ValueError(
            "ens_mode='vectorized' is not supported on XLA devices; use the default loop mode"
        )
    if device.type == "cpu":
        set_threads(config.n_threads)
    # "auto" means float32 here: vectorized ensembles have always trained that
    # way, so mixed precision is an explicit choice.
    amp_enabled, amp_dtype = resolve_amp(
        False if config.amp == "auto" else config.amp, device, models[0]
    )
    scaler = torch.amp.GradScaler(
        "cuda" if device.type == "cuda" else "cpu",
        enabled=amp_enabled and amp_dtype == torch.float16,
    )
    if scaler.is_enabled() and tolerate_divergence:
        # The members share one loss scale, so one member's NaN gradients
        # would stop every update.
        raise ValueError(
            "members trained together in fp16 share one loss scale, so a diverging one "
            "would stop them all; use amp=False (or a GPU with bf16) for RealPack"
        )
    if config.amp_predict not in (False, "off"):
        warn(
            "amp_predict is ignored for vectorized ensembles; predicting in float32",
        )
    ema_decay = config.ema_decay
    if ema_decay is not None and not 0.0 < ema_decay < 1.0:
        raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay!r}")

    seed_everything(config.random_state)
    check_zero_weight = train_rows is None and _may_have_zero_weight_batch(train.weight)
    kept_epochs = [{} if config.snapshots is not None else None for _ in models]
    for model in models:
        model.to(device)
    train = train.to(device)
    separate = train_rows is not None
    if separate:
        # A short fold needs one extra input for vmap, never an extra score.
        targets = [es.y_metric for es in eval_sets]
        pad = nn.utils.rnn.pad_sequence
        data = TabularData(pad([es.data.x_num for es in eval_sets]),
                           pad([es.data.x_cat for es in eval_sets]))
        eval_sets = [EvalSet("valid_0", data, targets[0])]
    eval_sets = [es.to(device) for es in eval_sets]

    stacked_params, stacked_buffers = stack_module_state(models)
    # Frozen parameters get no gradient, so every optimizer skips them.
    trainable = {n: p.requires_grad for n, p in models[0].named_parameters()}
    params = {n: p.detach().clone().requires_grad_(trainable[n]) for n, p in stacked_params.items()}
    buffers = {n: b.detach().clone() for n, b in stacked_buffers.items()}
    del stacked_params, stacked_buffers  # as large as all members
    base = copy.deepcopy(models[0])
    # A tensor shared between layers trains under its first name.
    first_names: dict[int, str] = {}
    shared_names = {
        name: first
        for named in (models[0].named_parameters, models[0].named_buffers)
        for name, tensor in named(remove_duplicate=False)
        if (first := first_names.setdefault(id(tensor), name)) != name
    }
    # Looking for shared parameters walks the whole model on every step.
    tied = bool(shared_names)
    if not tied:  # moving to "meta" would separate what is shared
        base = base.to("meta")
    if device.type in ("cuda", "mps"):
        # The attention kernels of PyTorch for GPUs do not all have a backward pass inside vmap.
        for module in base.modules():
            if hasattr(module, "plain_attention"):
                module.plain_attention = True

    def fmodel(p: dict, b: dict, x_num: Tensor, x_cat: Tensor) -> Tensor:
        return functional_call(base, (p, b), (x_num, x_cat), tie_weights=tied)

    # Non-persistent buffers hold no per-member state: they are schedule values
    # (ScheduledDropout's keep probability) and fixed index selectors. Members
    # share member 0's live tensors, so ``set_schedule_t`` on that member moves
    # every member without copying buffers each step.
    persistent_names = set(models[0].state_dict())
    live_buffers = {
        n: b for n, b in models[0].named_buffers() if n not in persistent_names
    }
    # Members with other dropout rates scale member 0's scheduled rate.
    drop_ratios: dict[str, Tensor] = {}
    for name in live_buffers:
        values = [dict(model.named_buffers())[name] for model in models]
        if all(torch.equal(v, values[0]) for v in values[1:]):
            buffers[name] = live_buffers[name]
            continue
        if not name.endswith("_keep") or any(float(v) >= 1.0 for v in values):
            raise ValueError(f"members trained together differ in the fixed buffer {name!r}")
        rates = 1.0 - torch.stack(values)
        drop_ratios[name] = rates / rates[0]
    shared = {name for name in live_buffers if name not in drop_ratios}
    # Where member 0 holds them: a schedule may also put a new tensor there.
    held_at_first = _buffer_names(models[0])
    places = {}
    for name in live_buffers:
        path, _, last = name.rpartition(".")
        places[name] = models[0].get_submodule(path)._buffers, last
    buffer_dims = {name: None if name in shared else 0 for name in buffers}
    axis = 0 if separate else None
    vmodel = torch.vmap(fmodel, in_dims=(0, buffer_dims, axis, axis), randomness="different")

    optimizer, slices = _member_optimizer(models, params, configs)
    scheduler = None
    per_step_schedule = None
    if config.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.n_epochs)
    else:
        per_step_schedule = resolve_schedule(config.lr_scheduler, parameter="lr_scheduler")
    wd_schedule = resolve_schedule(config.weight_decay_schedule, parameter="weight_decay_schedule")
    model_has_schedule = hasattr(base, "set_schedule_t")
    # pytabkit's `ls_eps_sched`: the smoothing epsilon is scaled per step and
    # enters the LABELS, so the objective's attribute is what moves.
    ls_schedule = resolve_schedule(
        config.label_smoothing_schedule, parameter="label_smoothing_schedule"
    )
    ls_bases = [getattr(o, "label_smoothing", None) for o in objectives]
    if ls_schedule is not None and ls_bases[0] is None:
        raise ValueError(
            "label_smoothing_schedule needs an objective with a "
            "`label_smoothing` attribute (binary_logistic / multiclass_softmax)"
        )
    same_objective = all(value == ls_bases[0] for value in ls_bases)
    if ls_schedule is not None:
        objectives = [copy.copy(o) for o in objectives]  # callers keep the originals
        objective = objectives[0]

    n = min(map(len, train_rows)) if separate else len(train)
    batch_size = _resolve_batch_size(config, n)
    full_batch = batch_size >= n
    if not config.share_training_batches and not getattr(base, "supports_member_batches", False):
        raise ValueError(
            "share_training_batches=False needs a model with an inner ensemble "
            "that supports member-indexed inputs"
        )
    inner_k = int(getattr(base, "k", 1))
    gen = batch_generator(config.random_state if batch_seed is None else batch_seed)
    # drop_last (pytabkit's default) makes every step a full batch; with
    # fewer rows than one batch there is nothing to drop.
    drop_last = bool(config.drop_last) and not full_batch and n >= batch_size
    steps_per_epoch = (
        1 if full_batch else int(n // batch_size if drop_last else np.ceil(n / batch_size))
    )
    total_steps = max(1, config.n_epochs * steps_per_epoch)
    global_step = updates = overflows = 0
    warned_overflows = False
    told_t = None  # the last value that member 0's ``set_schedule_t`` got

    metric_names = history_names(metrics)
    results = [
        TrainResult(
            evals_result={es.name: {name: [] for name in metric_names} for es in eval_sets},
            full_batch=steps_per_epoch == 1 and not drop_last,
            kept=kept_epochs[j],
        )
        for j in range(k)
    ]
    tracking = config.early_stopping_rounds is not None and bool(eval_sets)
    cycles = []
    if isinstance(config.early_stopping_rounds, str):
        cycles = cycle_ends(config.lr_scheduler, config.n_epochs)
    stoppers = (
        [EarlyStopper(config.early_stopping_rounds, metrics[0].minimize, cycles) for _ in range(k)]
        if tracking
        else None
    )
    keep_after = resolve_snapshots(config.snapshots, config.lr_scheduler, config.n_epochs)
    keep_last = isinstance(config.snapshots, str)
    always_due = {*cycles, *keep_after}
    stacked = list(params.values())
    ema_params = (
        {name: p.detach().clone() for name, p in params.items()} if ema_decay is not None else None
    )
    # What members are evaluated on and end up with.
    final_params = params if ema_params is None else ema_params
    # Kept weights (best epoch, or a member's own last epoch) stay on the
    # device, stacked like ``params``: a host copy per member and parameter
    # would sync the device k * n_params times.
    keeps_weights = tracking or tolerate_divergence or min(stop_epochs) < executed_epochs
    kept_params = (
        {name: p.detach().clone() for name, p in params.items()} if keeps_weights else {}
    )
    kept: set[int] = set()

    def keep_weights(members: list[int]) -> None:
        if members:
            rows = torch.tensor(members, device=device)
            for name, p in final_params.items():
                kept_params[name][rows] = p.detach()[rows]
            kept.update(members)

    def predict_members(data: TabularData, members: list[int]) -> dict[int, np.ndarray]:
        base.eval()

        def forward(start: int, stop: int) -> Tensor:
            x_num, x_cat = _prediction_inputs(data, start, stop)
            if separate:
                # Contiguous, because a model may call view.
                x_num, x_cat = (x.transpose(0, 1).contiguous() for x in (x_num, x_cat))
            return vmodel(final_params, buffers, x_num, x_cat)

        with torch.inference_mode():
            rows = eval_rows(base, config.eval_batch_size, device)
            chunks = list(forward_in_chunks(forward, len(data), rows, base))
        raw = torch.cat(chunks, dim=1)  # (k, n, out)
        preds = {}
        for j in members:
            own = raw[j, :len(targets[j])] if separate else raw[j]
            pred = prediction_dtype(objective.transform(own), raw).cpu().numpy()
            if pred.ndim == 2 and pred.shape[1] == 1:
                pred = pred[:, 0]
            preds[j] = pred
        return preds

    def member_state(j: int) -> dict[str, Tensor]:
        state = {name: p[j] for name, p in final_params.items()}
        state.update({name: buffers[name][j] for name in buffers if name in persistent_names})
        state.update({name: state[first] for name, first in shared_names.items()
                      if name in persistent_names})
        return state

    def keep_epoch(members: list[int], epoch: int) -> None:
        for j in members:
            kept_epochs[j][epoch + 1] = on_cpu(member_state(j))

    training = list(range(k))  # members still collecting epochs of their own
    lost: set[int] = set()

    def drop_diverged(members: list[int], epoch: int, text: str) -> None:
        if members and not tolerate_divergence:
            # In fp16 the members share one loss scale: one of them stops the updates of all.
            alone = stoppers is not None and not shared_epoch and not scaler.is_enabled()
            if not alone or any(stoppers[j].best_epoch < 0 for j in members):
                if scaler.is_enabled():
                    text += (
                        ". In float16 all vectorized members share one loss scale, so one that "
                        "diverges ends the training of all: ens_mode='loop' or amp=False does not"
                    )
                raise NonFiniteError(text)
        for j in members:
            results[j].diverged_at = epoch
            if tolerate_divergence:
                lost.add(j)
                results[j].diverged = True
            if j in training:
                training.remove(j)

    def evaluate(members: list[int], epoch: int) -> list[int]:
        """The members that have not diverged."""
        shared_score = None
        for es in eval_sets:
            preds = predict_members(es.data, members)
            diverged = [j for j in members if not np.isfinite(preds[j]).all()]
            drop_diverged(diverged, epoch, NOT_FINITE)
            members = [j for j in members if j not in diverged]
            to_target = inverse_target or (lambda pred: pred)
            if shared_epoch and es is eval_sets[0]:  # averaged, then mapped back: as in predict
                mean = to_target(np.mean([preds[j] for j in members], axis=0))
                shared_score = evaluate_metric(metrics[0], es.y_metric, mean, es.weight)
            for j in members:
                pred = to_target(preds[j])
                for name, metric in zip(metric_names, metrics, strict=True):
                    results[j].evals_result[es.name][name].append(
                        evaluate_metric(
                            metric, targets[j] if separate else es.y_metric, pred, es.weight
                        )
                    )
        if stoppers is not None:
            name0, metric0 = eval_sets[0].name, metrics[0].name
            scores = {
                j: shared_score if shared_epoch else results[j].evals_result[name0][metric0][-1]
                for j in members
            }
            keep_weights([j for j in members if stoppers[j].update(scores[j], epoch)])
        return members

    first_epoch = epochs_run = 0
    saved = checkpoint.load() if checkpoint is not None else None
    if saved is not None:
        first_epoch, global_step = saved["epochs"], saved["global_step"]
        epochs_run, updates, overflows = first_epoch, saved["updates"], saved["overflows"]
        with torch.no_grad():
            for live, stored in [
                (params, saved["params"]),
                (ema_params or {}, saved["ema"]),
                (kept_params, saved["kept_params"]),
            ]:
                for name, p in live.items():
                    p.copy_(stored[name])
        kept, lost, training = set(saved["kept"]), set(saved["lost"]), saved["training"]
        if config.snapshots is not None:
            for epochs, states in zip(kept_epochs, saved["snapshots"], strict=True):
                epochs.update(states)
        if (told_t := saved["told_t"]) is not None:
            models[0].set_schedule_t(told_t)
        load_optimizer_state(optimizer, saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        if saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        for stopper, state in zip(stoppers or [], saved["stoppers"], strict=True):
            stopper.load_state(state)
        for j, evals_result in enumerate(saved["evals_results"]):
            results[j].evals_result = evals_result
            results[j].diverged = j in lost
            results[j].diverged_at = saved["diverged_at"][j]
        restore_rng(saved["rng"], device, gen)
        if config.verbose > 0:
            print(f"resumed after {first_epoch} epochs from {checkpoint.path}")

    for epoch in range(first_epoch, executed_epochs if training else first_epoch):
        epochs_run = epoch + 1
        base.train()
        optimizer_train(optimizer)
        epoch_losses = torch.zeros(k, device=device)
        used_rows = 0
        tried = False
        if separate:
            batches = _fold_batches(train_rows, n, batch_size, device, gen, drop_last,
                                    None if config.share_training_batches else inner_k)
        else:
            batches = _make_epoch_batches(
                n_rows=n,
                batch_size=batch_size,
                device=device,
                generator=gen,
                drop_last=drop_last,
                n_members=inner_k,
                share_training_batches=config.share_training_batches,
            )
        for idx in batches:
            batch = train if idx is None else train.slice(idx)
            t = global_step / total_steps
            global_step += 1
            # Match Trainer.fit: an all-zero-weight minibatch has no training
            # objective, so skip its optimizer step instead of dividing by 0.
            if check_zero_weight and not torch.any(batch.weight > 0):
                continue
            n_batch = batch.x_num.shape[1] if separate else len(batch)
            if config.batch_transform is not None:
                if separate:
                    batch = _transform_folds(config.batch_transform, batch)
                else:
                    batch = transform_batch(config.batch_transform, batch, whole=idx is None)
            if per_step_schedule is not None:
                factor = per_step_schedule(t)
                for group in optimizer.param_groups:
                    group["lr"] = group.get("base_lr", 1.0) * group["lr_factor"] * factor
            if wd_schedule is not None:
                wd_factor = wd_schedule(t)
                for group in optimizer.param_groups:
                    group["weight_decay"] = (
                        group.get("base_wd", 1.0) * wd_factor * group["wd_factor"]
                    )
            if model_has_schedule:
                models[0].set_schedule_t(t)
                told_t = t
                for name, (held, last) in places.items():
                    live_buffers[name] = held[last]
                    if name in shared:
                        buffers[name] = held[last]
                for name, ratio in drop_ratios.items():
                    buffers[name] = 1.0 - ratio * (1.0 - live_buffers[name])
            if ls_schedule is not None:
                for obj, ls_base in zip(objectives, ls_bases, strict=True):
                    obj.label_smoothing = ls_base * ls_schedule(t)

            with (
                torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled),
                attention_inside_vmap(device),
            ):
                raw = vmodel(params, buffers, batch.x_num, batch.x_cat)  # (k, n, out)
            losses = member_losses(
                objective if same_objective else objectives, batch.y, raw, batch.weight,
                member_batches=not config.share_training_batches, separate=separate,
            )
            for p in stacked:
                p.grad = None
            # Sum keeps each member's gradients identical to training alone.
            scaler.scale(losses.sum()).backward()
            for j, member in enumerate(slices):
                for name, p in member.items():
                    grad = params[name].grad
                    p.grad = None if grad is None else grad[j]
            if config.grad_clip is not None:
                scaler.unscale_(optimizer)
                _clip_member_grads(stacked, config.grad_clip)
            losses = losses.detach()
            step_succeeded = scaled_step(scaler, optimizer, losses)
            tried = True
            if step_succeeded is not True:
                # As in Trainer.fit: the infinite loss of a skipped step is no divergence.
                counted = step_succeeded | torch.isfinite(losses).all()
                losses = torch.where(counted, losses, 0.0)
                n_batch = n_batch * counted
                overflows += ~step_succeeded
                if ema_params is not None:
                    step_succeeded = bool(step_succeeded)  # a host sync
            updates += step_succeeded
            if ema_params is not None and step_succeeded:
                _ema_step(params, ema_params, ema_decay_at(config, updates))
            epoch_losses += losses * (n_batch / n)
            used_rows += n_batch

        if model_has_schedule:
            _check_same_buffers(held_at_first, _buffer_names(models[0]))
        # One host sync per epoch keeps the GPU pipeline full.
        used_rows, updates, overflows = int(used_rows), int(updates), int(overflows)
        warned_overflows = warned_overflows or _warn_overflows(updates, overflows)
        epoch_values = epoch_losses.cpu().numpy() * (n / used_rows if used_rows else np.nan)
        for j in training:
            results[j].last_loss = float(epoch_values[j])
        if tried:
            diverged = [j for j in training if not np.isfinite(epoch_values[j])]
            drop_diverged(diverged, epoch, NON_FINITE.format(epoch))
        if not training:
            break
        if scheduler is not None:
            scheduler.step()

        optimizer_eval(optimizer)
        all_due = epoch % config.eval_every == 0 or epoch + 1 in always_due
        due = [j for j in training if all_due or epoch == stop_epochs[j] - 1]
        if eval_sets and due:
            due = evaluate(due, epoch)

        final = epoch == executed_epochs - 1
        if config.verbose > 0 and training and (epoch % config.verbose == 0 or final):
            parts = [f"[{epoch}] mean_train_loss: {np.mean(epoch_values[training]):.5f}"]
            if eval_sets and due:
                name0, metric0 = eval_sets[0].name, metrics[0].name
                values = [results[j].evals_result[name0][metric0][-1] for j in due]
                parts.append(f"{name0}-{metric0} (mean over {len(values)}): {np.mean(values):.5f}")
            print("  ".join(parts))

        if stoppers is None and keeps_weights:
            keep_weights([j for j in training if epoch == stop_epochs[j] - 1])
        halted = on_epoch is not None and on_epoch(
            epoch,
            epoch_values,
            [result.evals_result for result in results],
            member_state,
        )
        rest = [j for j in training if j not in due]
        if stoppers is not None:
            training = [j for j in training if not stoppers[j].should_stop]
        training = [j for j in training if epoch + 1 < stop_epochs[j]]
        if config.refit_epochs is not None:
            keep_epoch([j for j in training if epoch + 1 in configs[j].refit_epochs], epoch)
        elif epoch + 1 in keep_after:
            keep_epoch(due, epoch)
        elif keep_last:
            keep_epoch([j for j in due if j not in training], epoch)
        if checkpoint is not None and (not training or halted or checkpoint.due()):
            checkpoint.save(
                {
                    "epochs": epoch + 1,
                    "global_step": global_step,
                    "told_t": told_t,
                    "updates": updates,
                    "overflows": overflows,
                    "params": params,
                    "ema": ema_params or {},
                    "kept_params": kept_params,
                    "kept": sorted(kept),
                    "lost": sorted(lost),
                    "training": training,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "scaler": scaler.state_dict(),
                    "stoppers": [stopper.state() for stopper in stoppers or []],
                    "evals_results": [result.evals_result for result in results],
                    "diverged_at": [result.diverged_at for result in results],
                    "rng": rng_state(device, gen),
                    **({} if config.snapshots is None else {
                        "snapshots": kept_epochs}),
                }
            )
        if halted and eval_sets and rest:
            # The callback made it their last epoch. The file above does not hold these
            # scores: a fit that goes on from there would have had none here.
            evaluate(rest, epoch)
        if halted and keep_last:
            keep_epoch(training, epoch)
        if halted:
            for result in results:
                result.last_loss = np.nan
        if not training or halted:
            break

    if overflows and not updates:
        raise NonFiniteError(NEVER_TRAINED)
    if stoppers is not None and executed_epochs:
        never = [j for j in range(k) if stoppers[j].best_epoch < 0 and j not in lost]
        if never and not tolerate_divergence:
            raise NonFiniteError(NEVER_FINITE.format(metrics[0].name))
        for j in never:
            results[j].diverged = True
        lost.update(never)
    for j, result in enumerate(results):
        if stoppers is not None and stoppers[j].best_epoch >= 0:
            result.best_iteration = stoppers[j].best_epoch
            result.best_score = float(stoppers[j].best_value)
        elif configs[j].stop_epoch is not None and not result.diverged:
            result.best_iteration = min(stop_epochs[j], epochs_run) - 1
    if keeps_weights:
        # A diverged member that was never kept falls back to its initial weights.
        rows = torch.tensor(sorted(kept | lost), device=device, dtype=torch.int64)
        with torch.no_grad():
            for name, p in final_params.items():
                p[rows] = kept_params[name][rows]

    # Unstack back into the individual member modules. Non-persistent buffers
    # are shared rather than stacked and absent from ``state_dict``; member 0
    # already holds the last schedule values and the others recompute theirs. The
    # others also get what the training wrote into member 0's.
    written = dict(models[0].named_buffers(remove_duplicate=False))
    with torch.no_grad():
        for j, model in enumerate(models):
            state = member_state(j)
            if j:
                if told_t is not None:
                    model.set_schedule_t(told_t)
                for name, buffer in model.named_buffers():
                    if name in shared and not torch.equal(buffer, written[name]):
                        buffer.copy_(written[name])
            model.load_state_dict(state)
            model.eval()
    return results
