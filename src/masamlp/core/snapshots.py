"""``snapshots``: one network after several epochs of its fit, mixed like an ensemble.

The trainers keep the weights after the chosen epochs and what they predicted on
``valid_0``. At the end of the fit, greedy selection there gives the epochs their weights.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
from torch import Tensor, nn

#: Picks of the greedy selection, and so the finest share that an epoch can get.
N_PICKS = 10


def choose_weights(
    preds: dict[int, np.ndarray], score: Callable[[np.ndarray], float], minimize: bool
) -> dict[int, float]:
    """Repeatedly add the epoch that most improves the mean of the picked predictions, the
    same one as often as it does; the picks up to the best mean count. The first of
    ``preds`` wins ties, and one that has no finite score of its own is never picked."""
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
    picked = picked[: int(np.argmin(scores)) + 1]
    return {epoch: picked.count(epoch) / len(picked) for epoch in sorted(set(picked))}


def on_host(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """A copy in the memory of the CPU: the device keeps nothing of an epoch."""
    return {name: value.detach().to("cpu", copy=True) for name, value in state.items()}


def with_weights(model: nn.Module, state: dict[str, Tensor]) -> nn.Module:
    """A copy of ``model`` with the weights ``state``. A network of its own, so that a
    prediction changes no other one and its eval cache fits its weights. What ``state``
    leaves out, such as the rows of a retrieval model, is shared."""
    shared = {id(buffer): buffer for name, buffer in model.named_buffers() if name not in state}
    twin = copy.deepcopy(model, shared)
    twin.load_state_dict(state, strict=False)
    return twin


def mix_epochs(
    model: nn.Module,
    best_epoch: int,
    best_pred: Tensor,
    kept: dict[int, tuple[dict[str, Tensor], Tensor]],
    score: Callable[[np.ndarray], float],
    minimize: bool,
) -> tuple[dict[int, float], dict[int, nn.Module]]:
    """The weights of the finished epochs that count, and the networks after those other
    than the best one, which ``model`` is. ``kept``: weights and predictions by epoch."""
    preds = {best_epoch: best_pred.numpy()}  # first, so that it wins ties
    preds |= {epoch: pred.numpy() for epoch, (_, pred) in kept.items() if epoch != best_epoch}
    weights = choose_weights(preds, score, minimize)
    return weights, {
        epoch: with_weights(model, kept[epoch][0]) for epoch in weights if epoch != best_epoch
    }
