"""Progress files that let an interrupted fit continue where it stopped."""

from __future__ import annotations

import argparse
import copyreg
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
import uuid
from collections.abc import Callable, Iterable, Sequence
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
#: A longer collection (a lookup table, a cache) is compared as one value.
MAX_NAMED = 100


#: Settings that can hold the user's own code and values.
CUSTOM_SETTINGS = ("objective", "eval_metric", "batch_transform")

Fingerprint = dict[tuple[str | int, ...], str]


class AnotherFit(ValueError):
    """The file is that of a fit with other data or settings."""


class FitCheckpoint:
    """One training run's file. ``fingerprint`` identifies its data and settings;
    differences below the names in ``ignore`` do not count."""

    def __init__(self, path: Path, fingerprint: Fingerprint, ignore: Sequence[str] = ()) -> None:
        if isinstance(ignore, str):
            raise ValueError("checkpoint_ignore must be a list of names")
        for name in ignore:
            if name.split(".")[0] not in CUSTOM_SETTINGS:
                raise ValueError(
                    "checkpoint_ignore takes names inside a custom objective, eval_metric or "
                    f"batch_transform, like 'eval_metric._fn.history', got {name!r}"
                )
        self.path = path
        self.fingerprint = fingerprint
        self.ignore = tuple(ignore)
        self._next_save = 0.0

    def load(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        try:
            state = torch.load(self.path, map_location="cpu", weights_only=True)
        except (EOFError, OSError, RuntimeError, pickle.UnpicklingError) as err:
            if isinstance(err, OSError) and err.errno is not None:
                raise  # such as a missing permission: the file may be good
            raise ValueError(f"{self.path} is unreadable; delete it to train anew") from err
        self._check_same_fit(state["fingerprint"])
        return state

    def _check_same_fit(self, saved: Fingerprint) -> None:
        changed: dict[str, str] = {}  # name -> description
        for key in dict.fromkeys([*saved, *self.fingerprint]):
            old, new = saved.get(key), self.fingerprint.get(key)
            name = ".".join(part for part in key if isinstance(part, str))
            if old == new or any(f"{name}.".startswith(f"{n}.") for n in self.ignore):
                continue
            short = old and new and not (old + new).count("#")
            changed.setdefault(name, f"{name} ({old} -> {new})" if short else name)
        # The positions that column names stand for only matter on their own.
        listed = {k: v for k, v in changed.items() if not k.startswith("resolved")} or changed
        if not listed:
            return
        if (version := ("masamlp version",)) in saved and saved[version] != (
            now := self.fingerprint.get(version)
        ):  # what else differs may only be new options
            raise AnotherFit(
                f"{self.path} was written by masamlp {saved[version]}, and this is {now}. If it is "
                "of the same fit, finish that with the old version, or train anew in a new "
                "checkpoint_dir"
            )
        message = f"{self.path} belongs to another fit. Different: {', '.join(listed.values())}. "
        if all(name.split(".")[0] in CUSTOM_SETTINGS for name in listed):
            message += (
                "If none of this changes the training, continue with "
                f"checkpoint_ignore={list(listed)}. Otherwise use"
            )
        else:
            message += "Use"
        raise AnotherFit(f"{message} a new checkpoint_dir, or delete the member*.pt in the old one")

    def due(self) -> bool:
        return time.monotonic() >= self._next_save

    def save(self, state: dict[str, Any]) -> None:
        """Write a new file, then swap it in: a crash leaves the old one intact."""
        start = time.monotonic()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A name of its own: another process may be writing here by mistake.
        partial = self.path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            torch.save(_to_cpu({**state, "fingerprint": self.fingerprint}), partial)
            with open(partial, "rb+") as file:
                os.fsync(file.fileno())  # on disk before it replaces the old one
            os.replace(partial, self.path)
        finally:
            partial.unlink(missing_ok=True)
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


def fingerprint(
    settings: dict[str, Any],
    arrays: Iterable[Tensor | np.ndarray | None],
    trained: Iterable[Tensor] = (),
) -> Fingerprint:
    """What identifies a fit, by the name (path) of each setting and stored value.
    The current values of ``trained`` weights do not count: the file holds them."""
    out: Fingerprint = {}
    known = {id(weight): (("trained",), weight, None) for weight in trained}
    # Settings are described one by one, so what two of them share counts in both.
    described = {name: _describe(value, (name,), dict(known)) for name, value in settings.items()}
    _split_by_name(described, (), out)
    digest = hashlib.blake2b()
    for array in arrays:
        digest.update(b"|")
        if array is not None:
            array = np.ascontiguousarray(
                array.detach().cpu() if isinstance(array, Tensor) else array
            )
            digest.update(f"{array.shape}{array.dtype}".encode())
            digest.update(array.reshape(-1))
    out[("the training data or eval_set",)] = f"#{digest.hexdigest()}"
    return out


def _split_by_name(node: Any, path: tuple[str | int, ...], out: Fingerprint) -> Any:
    """Move everything that a dict in ``node`` names to ``out``; return the rest."""
    if isinstance(node, dict):
        for name, value in node.items():
            key = (*path, name)
            text = json.dumps(_split_by_name(value, key, out), sort_keys=True)
            long = len(text) > 40 or "#" in text
            out[key] = f"#{hashlib.blake2b(text.encode()).hexdigest()}" if long else text
        return sorted(node)
    if isinstance(node, list | tuple):
        return [_split_by_name(value, (*path, i), out) for i, value in enumerate(node)]
    return node


def _describe(
    value: Any, path: tuple[str | int, ...] = (), seen: dict[int, Any] | None = None
) -> Any:
    """JSON-ready description that is the same in every process (no addresses).

    The user's own functions and classes are described by their code and by what
    it refers to, so an edited loss does not pass for the old one. Library code is
    described by name, and an unknown library's objects (a logger, a progress
    bar) by type and by the user's functions they wrap: their other contents
    change without changing the fit. Values are named by dict keys.
    """
    seen = {} if seen is None else seen

    def each(items: Iterable[Any]) -> list[Any]:
        return [_describe(item, (*path, i), seen) for i, item in enumerate(items)]

    if value is None or isinstance(value, str | int | float | bool):
        return value
    for container in (dict, list, tuple, set, frozenset):
        if isinstance(value, container) and _is_own(type(value)):
            named = value._asdict() if hasattr(value, "_asdict") else container(value)
            return each([type(value), named])
    if isinstance(value, dict) and len(value) > MAX_NAMED:
        names = sorted(value, key=str)
        return _digest([[str(name) for name in names], each(value[name] for name in names)])
    if isinstance(value, dict):
        return {str(k): _describe(v, (*path, str(k)), seen) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return _digest(each(value)) if len(value) > MAX_NAMED else each(value)
    if isinstance(value, set | frozenset):
        return each(sorted(value, key=lambda item: _digest(_describe(item))))
    if isinstance(value, pd.DataFrame | pd.Series):
        rows = pd.util.hash_pandas_object(value).to_numpy()
        return each([list(getattr(value, "columns", [])), rows])
    if isinstance(value, Tensor) and id(value) in seen:
        return ["trained", *value.shape]
    if isinstance(value, Tensor):
        value = value.detach().cpu()
        value = (value.double() if value.is_floating_point() else value).numpy()
    if isinstance(value, np.ndarray) and value.size > 1000 and value.dtype != object:
        return [str(value.dtype), value.shape, hashlib.blake2b(value.tobytes()).hexdigest()]
    if hasattr(value, "tolist"):  # NumPy scalars and arrays, pandas indexes
        return _describe(value.tolist(), path, seen)

    # torch.compile's wrapper has a new number in every process.
    if isinstance(value, torch.nn.Module):
        value = getattr(value, "_orig_mod", value)
    elif isinstance(value, types.FunctionType):
        value = getattr(value, "_torchdynamo_orig_callable", value)
    if id(value) in seen:
        first, _, content = seen[id(value)]
        if content is None:  # it refers to itself
            return ["seen", *first]
        # With its content, because the first place may be below an ignored name.
        if not isinstance(content, str):
            content = _digest(content)
            seen[id(value)] = (first, value, content)
        return ["seen", *first, content]
    seen[id(value)] = (path, value, None)  # keeping the value keeps its id unique
    content = _describe_object(value, each)
    seen[id(value)] = (path, value, content)
    return content


def _digest(description: Any) -> str:
    return hashlib.blake2b(json.dumps(description, sort_keys=True).encode()).hexdigest()


def _describe_object(value: Any, each: Callable[[Iterable[Any]], list[Any]]) -> Any:
    """:func:`_describe` for functions, classes and other objects."""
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
        code = value.__code__
        cells = [_cell_contents(cell) for cell in value.__closure__ or ()]
        defaults = value.__defaults__ or ()
        arguments = code.co_varnames[: code.co_argcount][-len(defaults) :] if defaults else ()
        parts = [dict(zip(arguments, defaults, strict=True)), value.__kwdefaults__, vars(value),
                 dict(zip(code.co_freevars, cells, strict=True))]
        if _is_own(value):
            used = [n for n in _global_names(code) if n in value.__globals__]
            parts += [code, {n: value.__globals__[n] for n in used}]
        return [name, *each(parts)]
    if isinstance(value, type):
        if not _is_own(value):
            return name
        members = {
            k: v for k, v in vars(value).items()
            if not k.startswith("__") or isinstance(v, types.FunctionType)
        }
        return [name, *each([value.__bases__, members])]
    kind = type(value)
    if _is_own(kind) or kind.__module__.startswith("masamlp.") or isinstance(value, _OPEN_TYPES):
        slots = [n for n in copyreg._slotnames(kind) if hasattr(value, n)]
        return each([kind, {n: getattr(value, n) for n in slots} | getattr(value, "__dict__", {})])
    if not hasattr(value, "__dict__"):
        text = repr(value)
        return [name, None if " at 0x" in text else text]
    own = {k: v for k, v in vars(value).items() if isinstance(v, types.FunctionType) and _is_own(v)}
    return each([name, own])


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
