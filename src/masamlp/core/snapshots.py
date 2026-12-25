"""``snapshots``: one network after several epochs of its fit, mixed like an ensemble.

The trainers keep the weights after the chosen epochs. After the training, greedy selection
on what each of them predicts for ``valid_0`` gives the epochs their weights.
"""

from __future__ import annotations

import contextlib
import copy
import os
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator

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
    """Whether it is known what ``model`` does: a registered builder made no part of it. The parts
    of such a network may still be built in, but with hooks or functions from elsewhere."""
    return all(
        type(m).__module__.startswith(("masamlp.", "torch."))
        and not getattr(m, "from_registered_builder", False)
        for m in model.modules()
    )


def copy_network(model: nn.Module) -> nn.Module:
    """A built-in network of its own for other weights, so that a prediction changes no other one
    and its eval cache fits its weights. The two share what is not saved with every epoch: the
    ``static_state_keys``, such as the rows of a retrieval model, and what is made of them."""
    done = {}
    if static := set(getattr(model, "static_state_keys", ())):
        own = model.state_dict().keys() - static
        buffers = model.named_buffers(remove_duplicate=False)
        done = {id(buffer): buffer for name, buffer in buffers if name not in own}
    return copy.deepcopy(model, done)


class Home:
    """A registered ``model`` and its ``own`` weights, those of the best epoch or what somebody
    made of them after the fit, for the time that others are in it: those of the ``guest``."""

    def __init__(self, model: nn.Module) -> None:
        self.model, self.own, self.guest = model, _learned(model), None

    def settle(self) -> dict[str, Tensor] | None:
        """The model has its own weights, and ``own`` is what they are now. Returns the guest
        that had to leave: this thread is in the middle of a prediction with it."""
        guest = self.guest
        if guest is None:
            self.own = _learned(self.model)
        else:
            self.put(None)
        return None if guest is self.own else guest

    def put(self, guest: dict[str, Tensor] | None) -> None:
        """Another epoch into the model, or its own weights. An interrupt may stop the copying
        half way; so the weights that should be there are put in before it goes on."""
        self.guest, stopped = guest or self.own, None
        for _ in range(3):
            try:
                _load(self.model, self.guest)
                break
            except BaseException as err:
                stopped = stopped or err
        else:
            raise stopped
        self.guest = guest
        if stopped is not None:
            raise stopped

    def __setstate__(self, state: dict) -> None:  # of a copy, maybe made during a prediction
        self.__dict__.update(state)
        with _SWAPS:
            _load(self.model, self.own)
        self.guest = None


class EpochWeights:
    """What a registered model is after another epoch than its best one. Such a network can
    hold what a copy of it does not get right: a view of a weight, or a hook that reads or writes
    the network that it was made for. So there is no copy. ``loaded`` puts the weights into the
    network itself, just as ``restore_best`` does with those of the best epoch."""

    def __init__(self, home: Home, state: dict[str, Tensor]) -> None:
        self.home, self.state = home, state

    @property
    def model(self) -> nn.Module:
        return self.home.model

    def state_dict(self) -> dict[str, Tensor]:
        return self.state


_SWAPS = threading.RLock()
if hasattr(os, "register_at_fork"):  # a child would wait for a thread that it does not have
    os.register_at_fork(
        before=_SWAPS.acquire, after_in_parent=_SWAPS.release, after_in_child=_SWAPS.release
    )


@contextlib.contextmanager
def exclusive(networks: Iterable[nn.Module | EpochWeights]) -> Iterator[None]:
    """The networks have their own weights, until ``loaded`` gives them others, and no other
    thread can do that."""
    homes = {id(net.home): net.home for net in networks if isinstance(net, EpochWeights)}
    with _SWAPS if homes else contextlib.nullcontext(), contextlib.ExitStack() as after:
        for home in homes.values():
            # Also without a guest: the network may have saved what it predicted.
            after.callback(home.put, home.settle())
        yield


def network_of(network: nn.Module | EpochWeights) -> nn.Module:
    return network.model if isinstance(network, EpochWeights) else network


@contextlib.contextmanager
def loaded(network: nn.Module | EpochWeights) -> Iterator[nn.Module]:
    """The network to predict with, inside of :func:`exclusive`."""
    if not isinstance(network, EpochWeights):
        yield network
        return
    try:
        network.home.put(network.state)
        yield network.model
    finally:
        network.home.put(None)


def _load(model: nn.Module, state: dict[str, Tensor]) -> None:
    model.load_state_dict(state, strict=not getattr(model, "static_state_keys", ()))


def _learned(model: nn.Module) -> dict[str, Tensor]:
    static = getattr(model, "static_state_keys", ())
    return on_cpu({name: v for name, v in model.state_dict().items() if name not in static})


def state_now(model: nn.Module) -> dict[str, Tensor]:
    """The whole state, which no later change of the weights reaches. What the training never
    changes, such as the rows of a retrieval model, is not copied."""
    return {**model.state_dict(), **_learned(model)}


def networks(
    model: nn.Module, states: dict[int, dict[str, Tensor]]
) -> dict[int, nn.Module | EpochWeights]:
    """``model`` with the weights of each epoch."""
    if not is_built_in(model):
        home = Home(model) if states else None
        return {epoch: EpochWeights(home, state) for epoch, state in states.items()}
    models: dict[int, nn.Module | EpochWeights] = {}
    for epoch, state in states.items():
        models[epoch] = copy_network(model)
        _load(models[epoch], state)
    return models


def mix_epochs(
    model: nn.Module,
    best_epoch: int,
    states: dict[int, dict[str, Tensor]],
    predict: Callable[..., np.ndarray],
    score: Callable[[np.ndarray], float],
    minimize: bool,
) -> tuple[dict[int, float], dict[int, nn.Module | EpochWeights]]:
    """The weights of the finished epochs that count, and the networks after those other
    than the best one, which ``model`` is. ``predict`` runs a network on ``valid_0``. The
    training is done, so nothing here may lose it: what fails leaves the best epoch alone."""
    states = {epoch: state for epoch, state in states.items() if epoch != best_epoch}
    own = _learned(model)
    try:
        try:
            preds = {best_epoch: predict(model)}  # first, so that it wins ties
            for epoch, state in states.items():
                _load(model, state)
                preds[epoch] = predict(model)
        finally:
            _load(model, own)  # also empties the cache of encoded rows, one per member
        weights = choose_weights(preds, score, minimize)
        return weights, networks(model, {e: states[e] for e in weights if e != best_epoch})
    except Exception as err:
        warnings.warn(
            f"snapshots cannot mix the epochs of this fit, which keeps its best epoch alone: {err}",
            stacklevel=2,
        )
        return {best_epoch: 1.0}, {}
