"""Warnings that name the line of the user's code."""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import Context, ContextVar, copy_context
from types import FrameType

validating: ContextVar[bool] = ContextVar("validating", default=False)


@contextmanager
def validation_rows() -> Iterator[None]:
    """Rows held out in fit may deliberately come after all the training rows."""
    token = validating.set(True)
    try:
        yield
    finally:
        validating.reset(token)


_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_said: ContextVar[tuple[set[str], str] | None] = ContextVar("said", default=None)
_line: ContextVar[tuple[str, int] | None] = ContextVar("line", default=None)


@contextmanager
def once(said: set[str], where: str) -> Iterator[None]:
    """Around each of several fits that share ``said``: no warning is given a second time.
    ``where`` names the fit, such as "fold 2"."""
    token = _said.set((said, where))
    try:
        yield
    finally:
        _said.reset(token)


def unrepeated() -> AbstractContextManager[None]:
    """Around steps of one fit that look at the same table: a warning is given once. Inside
    :func:`once` nothing changes."""
    return nullcontext() if _said.get() is not None else once(set(), "")


def in_group() -> bool:
    """Whether an outer call is collecting notices from several steps or fits."""
    return _said.get() is not None


def _outside(frame: FrameType) -> tuple[FrameType, int]:
    """The first caller of ``frame`` outside this package, and how many calls lead there."""
    level = 1
    while frame.f_back and (
        os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE)
        # ClassifierMixin and RegressorMixin delegate score to our predict.
        or (frame.f_code.co_name == "score" and frame.f_globals.get("__name__") == "sklearn.base")
    ):
        frame, level = frame.f_back, level + 1
    return frame, level


def context_for_threads() -> Context:
    """What a new thread runs in, so that its warnings name the line that led here, too."""
    context = copy_context()
    frame, _ = _outside(sys._getframe(1))
    context.run(_line.set, (frame.f_code.co_filename, frame.f_lineno))
    return context


def warn(message: str, *, each: bool = False, topic: str | None = None) -> None:
    """Give a ``UserWarning`` at the line outside this package that led here, however many
    functions of the package are in between. ``each``: it is about one of the fits that
    :func:`once` is around, and names it. ``topic``: what they say once, if the words differ."""
    if (known := _said.get()) is not None:
        said, where = known
        if each and where:
            message = f"{where}: {message}"
        if (topic or message) in said:
            return
        said.add(topic or message)
    if (line := _line.get()) is not None:
        warnings.warn_explicit(message, UserWarning, *line)
        return
    _, level = _outside(sys._getframe(1))
    warnings.warn(message, stacklevel=level + 1)
