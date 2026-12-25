"""Warnings that name the line of the user's code."""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_said: ContextVar[set[str] | None] = ContextVar("said", default=None)


@contextmanager
def once(said: set[str]) -> Iterator[None]:
    """Around each of several fits that share ``said``: no warning is given a second time."""
    token = _said.set(said)
    try:
        yield
    finally:
        _said.reset(token)


def warn(message: str) -> None:
    """Give a ``UserWarning`` at the line outside this package that led here, however many
    functions of the package are in between."""
    if (said := _said.get()) is not None:
        if message in said:
            return
        said.add(message)
    frame, level = sys._getframe(1), 2
    while frame.f_back and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, stacklevel=level)
