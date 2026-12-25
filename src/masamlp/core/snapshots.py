"""``snapshots``: one network after several epochs of its fit, mixed like an ensemble.

The trainers keep the weights after the chosen epochs. After the training, greedy selection
on what each of them predicts for ``valid_0`` gives the epochs their weights.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor, nn

from masamlp.core.device import module_device

#: Picks of the greedy selection, and so the finest share that an epoch can get.
N_PICKS = 10


def choose_weights(
    preds: dict[int, np.ndarray], score: Callable[[np.ndarray], float], minimize: bool
) -> dict[int, float]:
    """Repeatedly add the epoch that most improves the mean of the picked predictions, the
    same one as often as it does; the picks up to the best mean count. The first of
    ``preds`` wins ties, and one that has no finite score of its own is never picked."""
    best = next(iter(preds))
    sign = 1.0 if minimize else -1.0
    preds = {epoch: pred for epoch, pred in preds.items() if np.isfinite(pred).all()}
    total, picked, scores = 0.0, [], []
    for n in range(1, N_PICKS + 1):
        tried = {epoch: sign * score((total + pred) / n) for epoch, pred in preds.items()}
        tried = {epoch: value for epoch, value in tried.items() if np.isfinite(value)}
        if not tried:
            break
        if n == 1:
            preds = {epoch: preds[epoch] for epoch in tried}
        picked.append(min(tried, key=tried.get))
        scores.append(tried[picked[-1]])
        total = total + preds[picked[-1]]
    picked = picked[: int(np.argmin(scores)) + 1] if picked else [best]
    return {epoch: picked.count(epoch) / len(picked) for epoch in sorted(set(picked))}


def spare_copy(model: nn.Module) -> nn.Module:
    """A network of its own for other weights, so that a prediction changes no other one and
    its eval cache fits its weights. It shares the buffers that no kept state holds, such as
    the rows of a retrieval model. Raises where one of these, or an attribute, is a view of a
    weight: in the copy it would not follow the weight. A view of a frozen one need not, and
    one that the state holds comes with it."""
    own = model.state_dict().keys() - set(getattr(model, "static_state_keys", ()))
    done = {id(buffer): buffer for name, buffer in model.named_buffers() if name not in own}
    trained = {name: w for name, w in model.named_parameters() if w.requires_grad}
    weights = {_memory(weight): name for name, weight in trained.items()}
    themselves = {id(weight) for weight in trained.values()}
    for path, module in model.named_modules():
        for name, value in (*vars(module).items(), *module.named_buffers(recurse=False)):
            place = f"{path}.{name}".lstrip(".")
            if not isinstance(value, Tensor) or id(value) in themselves or place in own:
                continue
            if (weight := weights.get(_memory(value))) is not None:
                raise ValueError(
                    f"snapshots cannot copy the network: {place!r} is a view of the weight "
                    f"{weight!r}, whose other values it would not get. Compute it in forward, "
                    "and do not keep it"
                )
            if not value.is_leaf:  # deepcopy refuses its graph
                done[id(value)] = value.detach().clone()
    return copy.deepcopy(model, done)


def _memory(tensor: Tensor) -> object:
    """Equal for tensors that share their memory."""
    known = tensor.layout is torch.strided and tensor.device.type in ("cpu", "cuda", "mps")
    if known and tensor.numel():
        return tensor.device, tensor.untyped_storage().data_ptr()
    return id(tensor if tensor._base is None else tensor._base)


@dataclass
class KeptEpochs:
    """What a trainer keeps of one member. ``spare``: a copy of the network from before the
    first step, for one that afterwards holds what cannot be copied; one that never can be
    fails before the training. ``schedule_t``: the last value that ``set_schedule_t`` got."""

    spare: nn.Module
    states: dict[int, dict[str, Tensor]] = field(default_factory=dict)  # by finished epochs
    schedule_t: float | None = None

    def keep(self, epoch: int, state: dict[str, Tensor]) -> None:
        """On the CPU, so that kept epochs do not fill the device."""
        self.states[epoch] = {k: v.detach().to("cpu", copy=True) for k, v in state.items()}


def _load(model: nn.Module, state: dict[str, Tensor]) -> None:
    model.load_state_dict(state, strict=not getattr(model, "static_state_keys", ()))


def networks(spare: nn.Module, states: dict[int, dict[str, Tensor]]) -> dict[int, nn.Module]:
    """One copy of ``spare`` for the weights of each epoch."""
    models = {}
    for epoch, state in states.items():
        _load(spare, state)  # first: it empties the eval cache, which need not be copied
        models[epoch] = spare_copy(spare)
    return models


def mix_epochs(
    model: nn.Module,
    best_epoch: int,
    kept: KeptEpochs,
    predict: Callable[[nn.Module], np.ndarray],
    score: Callable[[np.ndarray], float],
    minimize: bool,
) -> tuple[dict[int, float], dict[int, nn.Module]]:
    """The weights of the finished epochs that count, and the networks after those other
    than the best one, which ``model`` is. ``predict`` runs a network on ``valid_0``."""
    preds = {best_epoch: predict(model)}  # first, so that it wins ties
    if hasattr(model, "invalidate_eval_cache"):
        model.invalidate_eval_cache()  # or all members would hold their encoded rows at once
    try:
        clean = spare = spare_copy(model)  # with what it has learned outside its state
    except Exception as err:  # such as a list with a tensor of the last step and its graph
        warnings.warn(
            "snapshots cannot copy the trained network, so its other epochs predict without "
            f"what it holds outside its state_dict(): {err}",
            stacklevel=2,
        )
        clean = kept.spare.to(module_device(model))
        if kept.schedule_t is not None:
            clean.set_schedule_t(kept.schedule_t)
        spare = spare_copy(clean)  # to predict with: that may leave it as the trained one is
    for epoch, state in kept.states.items():
        if epoch != best_epoch:
            _load(spare, state)
            preds[epoch] = predict(spare)
    weights = choose_weights(preds, score, minimize)
    others = {epoch: kept.states[epoch] for epoch in weights if epoch != best_epoch}
    return weights, networks(clean, others)
