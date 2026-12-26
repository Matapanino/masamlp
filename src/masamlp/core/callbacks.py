"""Functions called after every epoch: ``fit(..., callbacks=[fn])``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class EpochInfo:
    """What a callback receives. Dict keys are ensemble member numbers."""

    epoch: int
    # The members this epoch trained: one in loop mode, all members that train
    # together in vectorized mode.
    members: tuple[int, ...]
    # Mean over the rows that trained: without batches that ``drop_last`` or a total
    # weight of zero left out, or whose loss overflowed in fp16. NaN if there were none, and
    # for a vectorized member after it diverged, while the others go on.
    train_loss: dict[int, float]
    # Same layout as ``evals_result_``, up to and including this epoch. With
    # ``eval_every``, most epochs add nothing to it.
    evals_result: dict[int, dict[str, dict[str, list[float]]]]
    # ``state_dict(member)`` copies the weights that an evaluation now reads (the
    # averaged ones with ``ema_decay``) to the CPU. Call it during the callback:
    # later it returns later weights, and ``evals_result`` keeps growing too.
    state_dict: Callable[[int], dict[str, Tensor]]
    # ``stop()`` ends the training after this epoch.
    stop: Callable[[], None]


# epoch, train losses, histories and weight getter, by position in the call.
EpochHook = Callable[[int, Sequence[float], Sequence[dict], Callable[[int], dict]], bool]


def epoch_hook(callbacks: Sequence[Callable] | None, members: Sequence[int]) -> EpochHook | None:
    """Bind ``callbacks`` to the member numbers one training loop handles."""
    if not callbacks:
        return None
    members = tuple(members)

    def hook(epoch, losses, histories, state_dict) -> bool:
        stops: list[int] = []
        info = EpochInfo(
            epoch=epoch,
            members=members,
            train_loss={j: float(v) for j, v in zip(members, losses, strict=True)},
            evals_result=dict(zip(members, histories, strict=True)),
            state_dict=lambda member: {
                name: value.detach().to("cpu", copy=True)
                for name, value in state_dict(members.index(member)).items()
            },
            stop=lambda: stops.append(epoch),
        )
        for callback in callbacks:
            callback(info)
        return bool(stops)

    return hook
