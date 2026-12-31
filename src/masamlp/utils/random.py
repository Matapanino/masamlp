"""Seeding utilities."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from operator import index

import numpy as np
import torch


def as_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    try:
        return int(index(seed))  # LightGBM takes no True
    except TypeError:
        raise ValueError(f"random_state must be an integer, got {seed!r}") from None


def seed_everything(seed: int | None) -> None:
    """Seed python, NumPy, and torch (all devices). No-op when seed is None."""
    if (seed := as_seed(seed)) is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds CPU and all CUDA/MPS devices


@contextmanager
def preserve_rng(enabled: bool = True, move_on: bool = False) -> Iterator[None]:
    """Leave every generator that :func:`seed_everything` seeds as it was found, or with
    ``move_on`` at a new state that follows from the one found."""
    if not enabled:
        yield
        return
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    # Asking a CUDA that nobody has used yet would initialize it.
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        else:  # an unused CUDA generator starts from the seed of the CPU's
            torch.cuda.manual_seed_all(torch.initial_seed())
        if mps is not None:
            torch.mps.set_rng_state(mps)
        if move_on:
            random.seed(random.getrandbits(64))
            np.random.seed(np.random.randint(2**32, dtype=np.uint32))
            torch.manual_seed(int(torch.randint(2**62, ())))
