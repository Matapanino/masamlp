"""Progress files that let an interrupted fit continue where it stopped."""

from __future__ import annotations

import argparse
import dis
import functools
import hashlib
import json
import os
import pickle
import random
import sys
import time
import types
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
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
        try:
            state = torch.load(self.path, map_location="cpu", weights_only=True)
        except (EOFError, RuntimeError, pickle.UnpicklingError) as err:
            raise ValueError(f"{self.path} is unreadable; delete it to train anew") from err
        if state["fingerprint"] != self.fingerprint:
            raise ValueError(
                f"{self.path} belongs to another fit: the data, the settings, a custom "
                "objective or metric (its code or stored values), or the masamlp version "
                "differs. Use a new checkpoint_dir, or delete the old one"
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
        with open(partial, "rb+") as file:
            os.fsync(file.fileno())  # on disk before it replaces the old one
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


def _describe(value: Any, seen: dict[int, Any] | None = None) -> Any:
    """JSON-ready description that is the same in every process (no addresses).

    The user's own functions and classes are described by their code and by what
    it refers to, so an edited loss does not pass for the old one. Library code is
    described by name, and an unknown library's objects (a logger, a progress
    bar) by type: their contents change without changing the fit.
    """
    seen = {} if seen is None else seen

    def each(items: Iterable[Any]) -> list[Any]:
        return [_describe(item, seen) for item in items]

    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(k): _describe(v, seen) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return each(value)
    if isinstance(value, set | frozenset):
        return sorted(each(value), key=json.dumps)
    if isinstance(value, pd.DataFrame | pd.Series):
        rows = pd.util.hash_pandas_object(value).to_numpy()
        return [each(getattr(value, "columns", [])), _describe(rows, seen)]
    if isinstance(value, Tensor):
        value = value.detach().cpu()
        value = (value.double() if value.is_floating_point() else value).numpy()
    if isinstance(value, np.ndarray) and value.size > 1000 and value.dtype != object:
        return [str(value.dtype), value.shape, hashlib.blake2b(value.tobytes()).hexdigest()]
    if hasattr(value, "tolist"):  # NumPy scalars and arrays, pandas indexes
        return _describe(value.tolist(), seen)

    if id(value) in seen:
        return ["seen", seen[id(value)][0]]
    seen[id(value)] = (len(seen), value)  # keeping the value keeps its id unique
    if isinstance(value, functools.partial):
        return ["partial", *each([value.func, value.args, value.keywords])]
    if isinstance(value, types.MethodType | classmethod | staticmethod):
        return ["method", *each([value.__func__, getattr(value, "__self__", None)])]
    if isinstance(value, property):
        return ["property", *each([value.fget, value.fset])]
    if isinstance(value, types.CodeType):
        return [value.co_code.hex(), value.co_names, each(value.co_consts)]
    if isinstance(value, types.ModuleType):
        return ["module", value.__name__]
    kind = value if hasattr(value, "__name__") else type(value)
    name = f"{getattr(kind, '__module__', '')}.{getattr(kind, '__qualname__', kind.__name__)}"
    if isinstance(value, types.FunctionType):
        cells = [_cell_contents(cell) for cell in value.__closure__ or ()]
        parts = [value.__defaults__, value.__kwdefaults__, vars(value), cells]
        if _is_own(value):
            used = [n for n in _global_names(value.__code__) if n in value.__globals__]
            parts += [value.__code__, {n: value.__globals__[n] for n in used}]
        return [name, *each(parts)]
    if isinstance(value, type):
        if not _is_own(value):
            return name
        members = {
            k: v for k, v in vars(value).items()
            if not k.startswith("__") or isinstance(v, types.FunctionType)
        }
        return [name, *each([value.__bases__, members])]
    if not hasattr(value, "__dict__"):
        text = repr(value)
        return [name, None if " at 0x" in text else text]
    kind = type(value)
    if _is_own(kind) or kind.__module__.startswith("masamlp.") or isinstance(value, _OPEN_TYPES):
        return each([kind, vars(value)])
    return name


#: Library classes whose attributes are settings worth comparing.
_OPEN_TYPES = (torch.nn.Module, BaseEstimator, types.SimpleNamespace, argparse.Namespace)


def _is_own(value: Any) -> bool:
    """Whether a function or class is the user's, not from an installed library."""
    module = getattr(value, "__module__", None) or ""
    if module == "__main__":
        return True
    if module.partition(".")[0] in ("masamlp", "builtins"):
        return False
    file = getattr(sys.modules.get(module), "__file__", None) or ""
    installed = ("site-packages", "dist-packages", os.path.dirname(os.__file__))
    return not any(part in file for part in installed)


def _global_names(code: types.CodeType) -> list[str]:
    names = {i.argval for i in dis.get_instructions(code) if i.opname == "LOAD_GLOBAL"}
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names.update(_global_names(const))
    return sorted(names)


def _cell_contents(cell: Any) -> Any:
    try:
        return cell.cell_contents
    except ValueError:  # a variable that was never assigned
        return None


def rng_state(device: torch.device, batches: torch.Generator) -> dict[str, Any]:
    kind, keys, *rest = np.random.get_state()
    state: dict[str, Any] = {
        "batches": batches.get_state(),
        "cpu": torch.get_rng_state(),
        "numpy": [kind, keys.tolist(), *rest],  # custom objectives may draw from these
        "python": random.getstate(),
    }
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
    if global_scope:  # worker threads must leave the process-wide generators alone
        torch.set_rng_state(state["cpu"])
        kind, keys, *rest = state["numpy"]
        np.random.set_state((kind, np.array(keys, dtype=np.uint32), *rest))
        random.setstate(state["python"])
    if device.type not in state:
        return
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["mps"])
    elif device.type == "xla":
        import torch_xla.core.xla_model as xm  # noqa: PLC0415

        xm.set_rng_state(state["xla"])
