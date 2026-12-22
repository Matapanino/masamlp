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
    train_loss: dict[int, float]
    # Same layout as ``evals_result_``, up to and including this epoch.
    evals_result: dict[int, dict[str, dict[str, list[float]]]]
    # ``state_dict(member)`` copies the weights that were just evaluated (the
    # averaged ones with ``ema_decay``) to the CPU.
    state_dict: Callable[[int], dict[str, Tensor]]


# epoch, train losses, histories and weight getter, by position in the call.
EpochHook = Callable[[int, Sequence[float], Sequence[dict], Callable[[int], dict]], bool]


def epoch_hook(callbacks: Sequence[Callable] | None, members: Sequence[int]) -> EpochHook | None:
    """Bind ``callbacks`` to the member numbers one training loop handles."""
    if not callbacks:
        return None
    members = tuple(members)

    def hook(epoch, losses, histories, state_dict) -> bool:
        info = EpochInfo(
            epoch=epoch,
            members=members,
            train_loss={j: float(v) for j, v in zip(members, losses, strict=True)},
            evals_result=dict(zip(members, histories, strict=True)),
            state_dict=lambda member: {
                name: value.detach().to("cpu", copy=True)
                for name, value in state_dict(members.index(member)).items()
            },
        )
        # Every callback runs, even when an earlier one asks to stop.
        return any([bool(callback(info)) for callback in callbacks])

    return hook
