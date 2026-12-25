"""``snapshots``: one network after several epochs of its fit, mixed like an ensemble.

The trainers keep the weights after the chosen epochs. After the training, greedy selection
on what each of them predicts for ``valid_0`` gives the epochs their weights.
"""

from __future__ import annotations

import contextlib
import copy
import warnings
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


def on_cpu(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """A copy, so that kept epochs do not fill the device."""
    return {name: value.detach().to("cpu", copy=True) for name, value in state.items()}


def is_built_in(model: nn.Module) -> bool:
    """Whether no part of ``model`` was registered, so that it is known what it does."""
    return all(type(m).__module__.startswith(("masamlp.", "torch.")) for m in model.modules())


def _is_changed(model: nn.Module) -> bool:
    """Whether code from elsewhere runs in ``model``, whose parts may all be built in."""
    hooks = [
        hook for module in model.modules()
        for hook in (*module._forward_hooks.values(), *module._forward_pre_hooks.values())
    ]
    return any("forward" in vars(module) for module in model.modules()) or not all(
        str(getattr(hook, "__module__", "")).startswith(("masamlp.", "torch.")) for hook in hooks
    )


def copy_network(model: nn.Module) -> nn.Module:
    """A network of its own for other weights, so that a prediction changes no other one and
    its eval cache fits its weights. It has no graph of a tensor that ``model`` keeps. The two
    share the ``static_state_keys``, such as the rows of a retrieval model, and what a built-in
    model with these makes of them: its buffers that are not saved. What a registered model
    has in such a buffer may come from its weights."""
    done: dict[int, Tensor] = {}
    if static := set(getattr(model, "static_state_keys", ())):
        own = model.state_dict().keys() - static
        buffers = dict(model.named_buffers(remove_duplicate=False))
        shared = buffers.keys() - own if is_built_in(model) else static
        others = {id(buffer) for name, buffer in buffers.items() if name not in shared}
        done = {id(b): b for name, b in buffers.items() if name in shared and id(b) not in others}
    look, seen = [vars(module) for module in model.modules()], set()
    while look:
        value = look.pop()
        if isinstance(value, Tensor):
            if not value.is_leaf:  # deepcopy refuses it
                done[id(value)] = value.detach().clone()
        elif isinstance(value, (dict, list, tuple, set)) and id(value) not in seen:
            seen.add(id(value))
            look.extend(value.values() if isinstance(value, dict) else value)
    return copy.deepcopy(model, done)


def _load(model: nn.Module, state: dict[str, Tensor]) -> None:
    model.load_state_dict(state, strict=not getattr(model, "static_state_keys", ()))


def networks(model: nn.Module, states: dict[int, dict[str, Tensor]]) -> dict[int, nn.Module]:
    """One copy of ``model`` for the weights of each epoch."""
    models: dict[int, nn.Module] = {}
    spare = copy_network(model) if states else model
    for epoch, state in states.items():
        _load(spare, state)  # first: it empties the eval cache, which need not be copied
        models[epoch] = copy_network(spare)
    return models


def mix_epochs(
    model: nn.Module,
    best_epoch: int,
    states: dict[int, dict[str, Tensor]],
    predict: Callable[..., np.ndarray],
    score: Callable[[np.ndarray], float],
    minimize: bool,
) -> tuple[dict[int, float], dict[int, nn.Module]]:
    """The weights of the finished epochs that count, and the networks after those other
    than the best one, which ``model`` is. ``predict`` runs a network on ``valid_0``, or with
    ``other_rows=True`` on rows with other values. The training is done, so nothing here may
    lose it: what fails leaves the best epoch alone."""
    states = {epoch: state for epoch, state in states.items() if epoch != best_epoch}
    try:
        preds = {best_epoch: predict(model)}  # first, so that it wins ties
        _forget_cache(model)  # or all members would hold their encoded rows at once
        if states and is_built_in(model) and not _is_changed(model):
            spare = copy_network(model)
        elif states:
            # What a copy goes on reading of these rows is wrong for the others.
            with contextlib.suppress(Exception):  # it may need more rows than these
                predict(model, other_rows=True)
            _forget_cache(model)
            spare = copy_network(model)
            # Most different from the best one, which a wrong copy may still be.
            farthest = max(states, key=lambda epoch: abs(epoch - best_epoch))
            _check_copy(model, spare, states[farthest], predict)
        for epoch, state in states.items():
            _load(spare, state)
            preds[epoch] = predict(spare)
        weights = choose_weights(preds, score, minimize)
        return weights, networks(model, {e: states[e] for e in weights if e != best_epoch})
    except Exception as err:
        warnings.warn(
            f"snapshots cannot mix the epochs of this fit, which keeps its best epoch alone: {err}",
            stacklevel=2,
        )
        return {best_epoch: 1.0}, {}


def _forget_cache(model: nn.Module) -> None:
    if hasattr(model, "invalidate_eval_cache"):
        model.invalidate_eval_cache()


def _check_copy(
    model: nn.Module,
    spare: nn.Module,
    state: dict[str, Tensor],
    predict: Callable[[nn.Module], np.ndarray],
) -> None:
    """A network can hold what a copy does not get right, such as a view of a weight, or a
    hook that writes into the network it was made for. So ``spare`` has to predict what
    ``model`` itself does with the same weights. All other copies are made like it. One row
    in a hundred may differ: of two equally near rows, a retrieval model may take the other."""
    static = getattr(model, "static_state_keys", ())
    own = {k: v.detach().clone() for k, v in model.state_dict().items() if k not in static}
    try:
        _load(model, state)
        want = predict(model)
    finally:
        _load(model, own)
        _forget_cache(model)
    _load(spare, state)
    got, known = predict(spare), want[np.isfinite(want)]
    near = 0.0
    if len(known):  # few very large values must not hide what is wrong with the others
        spread = np.median(np.abs(known - np.median(known)))
        near = max(1e-3 * spread, 1e-5 * np.median(np.abs(known)))
    same = np.isclose(got, want, rtol=1e-5, atol=near, equal_nan=True)
    if np.mean(~same.reshape(len(same), -1).all(axis=1)) > 0.01:
        raise ValueError(
            "a copy of the network predicts something else than the network with the same "
            "weights. It may hold a view of a weight, a hook that refers to the network, or "
            "something of the rows that it saw last. Or it takes one of several training rows "
            "that are equally near"
        )
