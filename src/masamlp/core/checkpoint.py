"""Progress files that let an interrupted fit continue where it stopped."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

#: Saving may take this share of the time: when epochs are short compared to a
#: save, some epochs are not saved.
MAX_SAVE_SHARE = 0.05


class FitCheckpoint:
    """One training run's file. ``fingerprint`` identifies its data and settings."""

    def __init__(self, path: Path, fingerprint: str) -> None:
        self.path = path
        self.fingerprint = fingerprint
        self._next_save = 0.0

    def load(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["fingerprint"] != self.fingerprint:
            raise ValueError(
                f"{self.path} belongs to another fit (different data, settings or masamlp "
                "version); use a new checkpoint_dir, or delete the old one"
            )
        return state

    def due(self) -> bool:
        return time.monotonic() >= self._next_save

    def save(self, state: dict[str, Any]) -> None:
        """Write a new file, then swap it in: a crash leaves the old one intact."""
        start = time.monotonic()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".tmp")
        torch.save(_to_cpu({**state, "fingerprint": self.fingerprint}), partial)
        os.replace(partial, self.path)
        now = time.monotonic()
        self._next_save = now + (now - start) / MAX_SAVE_SHARE


def _to_cpu(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_to_cpu(v) for v in value)
    return value.item() if isinstance(value, np.generic) else value


def fingerprint(settings: dict[str, Any], arrays: Iterable[Tensor | np.ndarray | None]) -> str:
    digest = hashlib.blake2b(json.dumps(_describe(settings), sort_keys=True).encode())
    for array in arrays:
        digest.update(b"|")
        if array is not None:
            array = np.ascontiguousarray(
                array.detach().cpu() if isinstance(array, Tensor) else array
            )
            digest.update(f"{array.shape}{array.dtype}".encode())
            digest.update(array.reshape(-1))
    return digest.hexdigest()


def _describe(value: Any) -> Any:
    """JSON-ready description that is the same in every process (no addresses)."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(k): _describe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_describe(v) for v in value]
    if hasattr(value, "tolist"):  # NumPy scalars and arrays, tensors
        return _describe(value.tolist())
    kind = value if hasattr(value, "__qualname__") else type(value)
    plain = {
        k: v
        for k, v in getattr(value, "__dict__", {}).items()
        if v is None or isinstance(v, str | int | float | bool)
    }
    return [f"{kind.__module__}.{kind.__qualname__}", plain]


def rng_state(device: torch.device, batches: torch.Generator) -> dict[str, Any]:
    state: dict[str, Any] = {"batches": batches.get_state(), "cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    elif device.type == "xla":
        import torch_xla.core.xla_model as xm  # noqa: PLC0415

        state["xla"] = int(xm.get_rng_state())
    return state


def restore_rng(
    state: dict[str, Any],
    device: torch.device,
    batches: torch.Generator,
    global_scope: bool = True,
) -> None:
    """A fit moved to another kind of device keeps its batches, not its dropout masks."""
    batches.set_state(state["batches"])
    if global_scope:  # worker threads must leave the process-wide generator alone
        torch.set_rng_state(state["cpu"])
    if device.type not in state:
        return
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["mps"])
    elif device.type == "xla":
        import torch_xla.core.xla_model as xm  # noqa: PLC0415

        xm.set_rng_state(state["xla"])
