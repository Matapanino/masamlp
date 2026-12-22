"""Vectorized ensemble training via ``torch.func`` — pytabkit's speed trick.

All members' parameters are stacked into single tensors and every training
step runs one vmapped forward/backward for the whole ensemble, sharing the
batch pipeline. Semantics vs ``ens_mode="loop"``: members still differ by
initialization (seeded per member) and dropout masks (``randomness=
"different"``), but they see the *same* batch order; per-member best-epoch
tracking and restoration are preserved. Total loss is the sum of member
losses, so each member's gradients match independent training.

Not supported here (use the loop): models with BatchNorm running statistics,
retrieval models (candidate buffers / batch-index protocol), custom
``nn.Module`` objectives, ``grad_clip`` (a global clip would couple
members), AMP, and ``torch.compile``.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, stack_module_state
from torch.nn.modules.batchnorm import _BatchNorm

from masamlp.core.device import resolve_amp, resolve_device, set_threads
from masamlp.core.metrics import BaseMetric
from masamlp.core.objectives import _OBJECTIVE_REGISTRY, BaseObjective
from masamlp.core.schedules import resolve_epoch_count, resolve_schedule
from masamlp.core.trainer import (
    EarlyStopper,
    EvalSet,
    TrainerConfig,
    TrainResult,
    _make_epoch_batches,
    _make_optimizer,
    _may_have_zero_weight_batch,
    _resolve_batch_size,
    weighted_loss,
)
from masamlp.data.dataset import TabularData
from masamlp.utils.random import seed_everything


def check_vectorizable(model: nn.Module, model_name: str | None = None) -> None:
    where = f" {model_name!r}" if model_name else ""
    if getattr(model, "mixture_alpha", 0.0):
        raise ValueError("mixture_alpha > 0 cannot train vectorized; use ens_mode='loop'")
    if hasattr(model, "training_terms"):
        raise ValueError("training_terms cannot train vectorized; use ens_mode='loop'")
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


def _name_factors(model: nn.Module) -> dict[str, tuple[float, float]]:
    """(lr_factor, wd_factor) per parameter name, from the member-0 grouping."""
    by_id: dict[int, tuple[float, float]] = {}
    if hasattr(model, "param_groups"):
        for group in model.param_groups():
            for p in group["params"]:
                by_id[id(p)] = (group.get("lr_factor", 1.0), group.get("wd_factor", 1.0))
    return {name: by_id.get(id(p), (1.0, 1.0)) for name, p in model.named_parameters()}


def member_losses(
    objective: BaseObjective,
    y: torch.Tensor,
    raw: torch.Tensor,
    weight: torch.Tensor | None,
    member_batches: bool = False,
) -> torch.Tensor:
    """Each member's weighted loss, shape ``(k,)``, from ``(k, n, ..., out)``.

    Built-in objectives score rows independently, so all members go through
    one call. Custom objectives may couple the rows of a batch (ranking
    losses) and inner ensembles have their own reduction; both keep one
    :func:`weighted_loss` call per member.
    """
    raw = raw.float()
    if raw.ndim != 3 or type(objective) not in _ROWWISE_OBJECTIVES:
        return torch.stack(
            [weighted_loss(objective, y, r, weight, member_batches=member_batches) for r in raw]
        )
    k, n, out_dim = raw.shape
    y_rows = y.expand(k, *y.shape).reshape(k * n, *y.shape[1:])
    loss = objective.per_sample_loss(y_rows, raw.reshape(k * n, out_dim)).reshape(k, n)
    if weight is None:
        return loss.mean(dim=1)
    total = weight.sum()
    return (loss * weight).sum(dim=1) / torch.where(total > 0, total, torch.ones_like(total))


_ROWWISE_OBJECTIVES = frozenset(_OBJECTIVE_REGISTRY.values())


def fit_vectorized(
    models: list[nn.Module],
    objective: BaseObjective,
    train: TabularData,
    eval_sets: list[EvalSet],
    metrics: list[BaseMetric],
    config: TrainerConfig,
    inverse_target: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[TrainResult]:
    executed_epochs = resolve_epoch_count(config.n_epochs, config.stop_epoch)
    check_vectorizable(models[0])
    if objective.torch_modules():
        raise ValueError("nn.Module objectives are not supported with ens_mode='vectorized'")
    if config.grad_clip is not None:
        raise ValueError("grad_clip is not supported with ens_mode='vectorized'")
    if config.compile:
        warnings.warn("torch.compile is ignored for vectorized ensembles", stacklevel=2)
    device = resolve_device(config.device)
    if device.type == "xla":
        # torch.func vmap over XLA lazy tensors is unvalidated; failing loud
        # beats silently falling back to the loop mode the user didn't ask for.
        raise ValueError(
            "ens_mode='vectorized' is not supported on XLA devices; use the default loop mode"
        )
    if device.type == "cpu":
        set_threads(config.n_threads)
    if resolve_amp(config.amp, device, models[0])[0]:
        warnings.warn("AMP is disabled for vectorized ensembles; training in float32", stacklevel=2)
    if config.amp_predict not in (False, "off"):
        warnings.warn(
            "amp_predict is ignored for vectorized ensembles; predicting in float32",
            stacklevel=2,
        )

    seed_everything(config.random_state)
    k = len(models)
    for model in models:
        model.to(device)
    train = train.to(device)
    eval_sets = [es.to(device) for es in eval_sets]

    stacked_params, stacked_buffers = stack_module_state(models)
    params = {n: p.detach().clone().requires_grad_(True) for n, p in stacked_params.items()}
    buffers = {n: b.detach().clone() for n, b in stacked_buffers.items()}
    base = copy.deepcopy(models[0]).to("meta")

    def fmodel(p: dict, b: dict, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        return functional_call(base, (p, b), (x_num, x_cat))

    # Non-persistent buffers hold no per-member state: they are schedule values
    # (ScheduledDropout's keep probability) and fixed index selectors. Members
    # share member 0's live tensors, so ``set_schedule_t`` on that member moves
    # every member without copying buffers each step.
    persistent_names = set(models[0].state_dict())
    for name, live in models[0].named_buffers():
        if name not in persistent_names:
            buffers[name] = live
    buffer_dims = {name: 0 if name in persistent_names else None for name in buffers}
    vmodel = torch.vmap(fmodel, in_dims=(0, buffer_dims, None, None), randomness="different")

    factors = _name_factors(models[0])
    group_map: dict[tuple[float, float], list[torch.Tensor]] = {}
    for name, p in params.items():
        group_map.setdefault(factors.get(name, (1.0, 1.0)), []).append(p)
    groups = [
        {
            "params": ps,
            "lr_factor": lf,
            "wd_factor": wf,
            "lr": config.learning_rate * lf,
            "weight_decay": config.weight_decay * wf,
        }
        for (lf, wf), ps in group_map.items()
    ]
    optimizer = _make_optimizer(
        config.optimizer,
        groups,
        config.learning_rate,
        config.weight_decay,
        config.betas,
        config.weight_decay_mode,
    )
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
    ls_base = getattr(objective, "label_smoothing", None)
    if ls_schedule is not None and ls_base is None:
        raise ValueError(
            "label_smoothing_schedule needs an objective with a "
            "`label_smoothing` attribute (binary_logistic / multiclass_softmax)"
        )

    n = len(train)
    batch_size = _resolve_batch_size(config, n)
    full_batch = batch_size >= n
    if not config.share_training_batches and not getattr(base, "supports_member_batches", False):
        raise ValueError(
            "share_training_batches=False needs a model with an inner ensemble "
            "that supports member-indexed inputs"
        )
    inner_k = int(getattr(base, "k", 1))
    gen = torch.Generator()
    if config.random_state is not None:
        gen.manual_seed(config.random_state)
    # drop_last (pytabkit's default) makes every step a full batch; with
    # fewer rows than one batch there is nothing to drop.
    drop_last = bool(config.drop_last) and not full_batch and n >= batch_size
    steps_per_epoch = (
        1 if full_batch else int(n // batch_size if drop_last else np.ceil(n / batch_size))
    )
    total_steps = max(1, config.n_epochs * steps_per_epoch)
    global_step = 0

    results = [
        TrainResult(evals_result={es.name: {m.name: [] for m in metrics} for es in eval_sets})
        for _ in range(k)
    ]
    tracking = config.early_stopping_rounds is not None and bool(eval_sets)
    stoppers = (
        [EarlyStopper(config.early_stopping_rounds, metrics[0].minimize) for _ in range(k)]
        if tracking
        else None
    )
    # Best-epoch weights stay on the device, stacked like ``params``: a host
    # copy per member and parameter would sync the device k * n_params times.
    best_params = (
        {name: p.detach().clone() for name, p in params.items()} if stoppers is not None else {}
    )

    def predict_members(data: TabularData) -> list[np.ndarray]:
        base.eval()
        chunks: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(data), config.eval_batch_size):
                idx = torch.arange(
                    start, min(start + config.eval_batch_size, len(data)), device=device
                )
                batch = data.slice(idx)
                chunks.append(vmodel(params, buffers, batch.x_num, batch.x_cat))
        raw = torch.cat(chunks, dim=1)  # (k, n, out)
        preds = []
        for j in range(k):
            pred = objective.transform(raw[j]).float().cpu().numpy()
            if pred.ndim == 2 and pred.shape[1] == 1:
                pred = pred[:, 0]
            if inverse_target is not None:
                pred = inverse_target(pred)
            preds.append(pred)
        return preds

    check_zero_weight = _may_have_zero_weight_batch(train.weight)
    for epoch in range(executed_epochs):
        base.train()
        epoch_loss = torch.zeros((), device=device)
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
            # Match Trainer.fit: an all-zero-weight minibatch has no training
            # objective, so skip its optimizer step instead of dividing by 0.
            if check_zero_weight and not torch.any(batch.weight > 0):
                continue
            t = global_step / total_steps
            if per_step_schedule is not None:
                factor = per_step_schedule(t)
                for group in optimizer.param_groups:
                    group["lr"] = config.learning_rate * group["lr_factor"] * factor
            if wd_schedule is not None:
                wd_now = config.weight_decay * wd_schedule(t)
                for group in optimizer.param_groups:
                    group["weight_decay"] = wd_now * group["wd_factor"]
            if model_has_schedule:
                models[0].set_schedule_t(t)
            if ls_schedule is not None:
                objective.label_smoothing = ls_base * ls_schedule(t)
            global_step += 1

            raw = vmodel(params, buffers, batch.x_num, batch.x_cat)  # (k, n, out)
            # Sum keeps each member's gradients identical to training alone.
            loss = member_losses(
                objective,
                batch.y,
                raw,
                batch.weight,
                member_batches=not config.share_training_batches,
            ).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() / k * (len(batch) / n)

        if not np.isfinite(float(epoch_loss)):
            raise ValueError(
                f"Training loss became non-finite at epoch {epoch}; try a lower learning_rate"
            )
        if scheduler is not None:
            scheduler.step()

        for es in eval_sets:
            for j, pred in enumerate(predict_members(es.data)):
                for metric in metrics:
                    results[j].evals_result[es.name][metric.name].append(metric(es.y_metric, pred))

        if config.verbose > 0 and (epoch % config.verbose == 0 or epoch == executed_epochs - 1):
            parts = [f"[{epoch}] mean_train_loss: {float(epoch_loss):.5f}"]
            if eval_sets:
                name0, metric0 = eval_sets[0].name, metrics[0].name
                values = [results[j].evals_result[name0][metric0][-1] for j in range(k)]
                parts.append(f"{name0}-{metric0} (mean over {k}): {np.mean(values):.5f}")
            print("  ".join(parts))

        if stoppers is not None:
            improved = [
                j
                for j, stopper in enumerate(stoppers)
                if stopper.update(
                    results[j].evals_result[eval_sets[0].name][metrics[0].name][-1], epoch
                )
            ]
            if improved:
                rows = torch.tensor(improved, device=device)
                for name, p in params.items():
                    best_params[name][rows] = p.detach()[rows]
            if all(stopper.should_stop for stopper in stoppers):
                break

    if ls_schedule is not None:
        # The schedule mutates the objective in place; hand it back unchanged
        # so a reused objective (refits) is not left at whatever epsilon the
        # last step happened to set.
        objective.label_smoothing = ls_base
    if stoppers is not None:
        # A member that never improved keeps its last weights, as in the loop.
        rows = torch.tensor([j for j, s in enumerate(stoppers) if s.best_epoch >= 0], device=device)
        with torch.no_grad():
            for name in params:
                params[name][rows] = best_params[name][rows]
        for j, stopper in enumerate(stoppers):
            results[j].best_iteration = stopper.best_epoch
            results[j].best_score = float(stopper.best_value)
    elif config.stop_epoch is not None:
        for result in results:
            result.best_iteration = epoch

    # Unstack back into the individual member modules. Non-persistent buffers
    # are shared rather than stacked and absent from ``state_dict``, so they
    # are copied in place instead of going through a strict load.
    with torch.no_grad():
        for j, model in enumerate(models):
            state = {name: params[name][j] for name in params}
            state.update({name: buffers[name][j] for name in buffers if name in persistent_names})
            model.load_state_dict(state)
            named = dict(model.named_buffers())
            for name, value in buffers.items():
                if name not in persistent_names:
                    named[name].copy_(value)
            model.eval()
    return results
