"""What a fitted generative classifier (``model="gpt"``) offers beyond
``predict_proba``: new rows, and the likelihood of each column."""

from __future__ import annotations

from contextlib import suppress
from copy import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_object_dtype
from sklearn.utils.validation import check_is_fitted

from masamlp.classifier import MasaClassifier
from masamlp.core.device import module_device
from masamlp.data.preprocessing import _category_precision
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.models.gpt import TabularGPT
from masamlp.utils.validation import as_table


def _members(est: MasaClassifier) -> list[TabularGPT]:
    check_is_fitted(est, "models_")
    if not isinstance(est.model_, TabularGPT) or not hasattr(est, "classes_"):
        raise ValueError(
            "needs a MasaClassifier fitted with model='gpt', got a "
            f"{type(est).__name__} with model={est.model!r}"
        )
    if not all(net.columns_see_label for net in est.models_):
        raise ValueError(
            "the columns are read after the label here, which needs a fit with "
            "p_label_last < 1 and gen_weight > 0"
        )
    return est.models_


def _given_codes(pre: FieldTokenizer, given: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``given`` and its exact numbers, as :meth:`TabularGPT.sample` takes them. A missing
    cell is drawn, but not as missing."""
    names = pre.feature_names_in_
    wrong = [name for name in given.columns if names.count(name) != 1]
    if wrong:
        raise ValueError(f"given has columns that are unknown or repeated in fit: {wrong}")
    frame = given.reindex(columns=names)
    pre = copy(pre)
    pre.blank_share_ = {}  # a blank column is one to draw, not one that was lost
    numbers, codes = pre.transform(frame)
    missing = [
        len(part) + 1 if spec["missing"] and part and name in given else 0
        for name, spec in zip(names, pre.columns_, strict=True)
        for part in spec["parts"]
    ]
    known = np.repeat(frame.notna().to_numpy(), pre.field_slots_, axis=1)
    return np.where(known, codes, -1 - np.array(missing)), numbers


def _number(key: Any) -> Any:
    """The number that ``key`` is the text of, exactly (``pd.to_numeric`` rounds)."""
    for kind in (int, float):
        with suppress(ValueError, TypeError):
            return kind(key)
    return key


def _typed_like(column: pd.Series, drawn: pd.Series) -> pd.Series:
    """Drawn categories, which are text, as numbers, booleans or dates if ``column`` holds
    those: else a category would have one value where it is given and another where drawn."""
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        dtype = dtype.categories.dtype
    if is_object_dtype(dtype):
        dtype = column.dropna().infer_objects().dtype
    if is_bool_dtype(dtype):
        return drawn.map(lambda key: {"True": True, "False": False}.get(key, key))
    if is_numeric_dtype(dtype):
        return drawn.map(_number)
    if dtype.kind in "mM":
        with suppress(ValueError):  # another category, which is no date
            return drawn.astype(dtype)
    return drawn


def sample(
    est: MasaClassifier,
    n: int,
    label: Any = None,
    *,
    given: Any = None,
    temperature: float = 1.0,
    return_labels: bool = False,
    random_state: int | None = None,
    batch_size: int = 1024,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Draw ``n`` rows from the learned ``p(x | y)``.

    ``label`` fixes the class; otherwise each class comes as often as in the training rows,
    counted by ``sample_weight`` but without ``class_weight``.
    ``temperature`` below 1 stays closer to typical rows. An ensemble's members
    each draw an equal share. With several epochs in the mixture of ``snapshots``, chance
    picks the network of each row, by its weight. Generated rows can repeat training rows.

    ``given`` holds some of the columns for ``n`` rows. They stay as they are, and
    the other columns are drawn from ``p(others | given, label)``, without ``label``
    after a label from ``p(label | given)``. A missing cell in ``given`` is drawn as
    well, and never as missing.
    """
    members, pre = _members(est), est.preprocessor_
    if not temperature > 0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    rng = np.random.default_rng(random_state)
    generator = torch.Generator().manual_seed(int(rng.integers(2**63)))
    if given is None:
        n_numbers, n_slots = pre.transform_width()
        codes = np.full((n, n_slots), -1, dtype=np.int64)
        numbers = np.zeros((n, n_numbers), dtype=np.float32)
    else:
        given = pre._as_frame(as_table(given, same_values=pre.same_values_))
        given = given.set_axis([str(c) for c in given.columns], axis=1)
        if len(given) != n:
            raise ValueError(f"given has {len(given)} rows, but n={n}")
        codes, numbers = _given_codes(pre, given)
    if label is not None:
        if np.ndim(label):
            raise ValueError("Pass one label for all rows of a sample.")
        index = np.flatnonzero(est.classes_ == label)
        if len(index) == 0:
            raise ValueError(f"unknown label {label!r}; the classes are {est.classes_.tolist()}")
        y = np.full(n, index[0])
    elif given is None:
        prior = members[0].log_share.cpu().double().exp().numpy()
        prior = prior * members[0].has_weight.cpu().numpy()
        y = rng.choice(len(prior), size=n, p=prior / prior.sum())
    else:
        y = np.zeros(n, dtype=np.int64)  # drawn below
    nets, weights = zip(*(net for mixture in est._mixtures() for net in mixture), strict=True)
    if len(nets) == len(members):
        shares = np.array_split(np.arange(n), len(members))
    else:
        drawn = rng.choice(len(nets), size=n, p=np.divide(weights, len(members)))
        shares = [np.flatnonzero(drawn == i) for i in range(len(nets))]
    for model, share in zip(nets, shares, strict=True):
        model.eval()
        for start in range(0, len(share), batch_size):
            rows = share[start : start + batch_size]
            keep = torch.from_numpy(codes[rows]).to(module_device(model))
            z = torch.from_numpy(numbers[rows]).to(keep.device)
            labels, order = torch.from_numpy(y[rows]).to(keep.device), None
            if label is None and given is not None:
                labels, order = model.sample_labels(keep, generator, z)
                y[rows] = labels.cpu().numpy()
            new = model.sample(labels, generator, temperature, keep, z, order)
            codes[rows] = new.cpu().numpy()
    out = pre.decode(codes, rng)
    if given is not None:
        kinds = {name: col["kind"] for name, col in zip(out, pre.columns_, strict=True)}
        out.index = given.index
        for name, column in given.items():
            known = column.notna().to_numpy()
            if not known.all():
                drawn = out[name][~known]
                if kinds[name] == "category":
                    drawn = _typed_like(column, drawn)
                    # Return short keys in the precision of the given cells.
                    dtype = _category_precision(column.dtype)
                    if pre.same_values_ and dtype is not None:
                        drawn = drawn.astype(dtype)
                filled = column.to_numpy(object, copy=True)
                filled[~known] = drawn.to_numpy(object)
                filled = pd.Series(filled, given.index).infer_objects()
                if isinstance(column.dtype, pd.BooleanDtype) and is_bool_dtype(out[name]):
                    filled = filled.astype("boolean")
                column = filled
            out[name] = column
    return (out, est.classes_[y]) if return_labels else out


def field_log_likelihood(est: MasaClassifier, X: Any, batch_size: int = 2048) -> np.ndarray:
    """``log p(column | class, columns read before it)``, averaged over the
    column orders, the members and the epochs that ``snapshots`` mixes:
    ``(n_rows, n_columns, n_classes)``.

    Summed over columns and added to the log prior, it is the log posterior up
    to a constant (for one network, exactly the model's own, but with
    ``label_position="any"`` that of ``read="first"``, not of the default ``"last"``).
    A column's difference between classes is its evidence, which can be a
    feature for a second-stage model.
    """
    members = _members(est)
    numbers, codes = (torch.from_numpy(a) for a in est.preprocessor_.transform(X))
    slots = est.preprocessor_.field_slots_
    starts = np.cumsum([0, *slots[:-1]])
    total = 0.0
    nets, weights = zip(*(net for mixture in est._mixtures() for net in mixture), strict=True)
    for model, weight in zip(nets, weights, strict=True):
        with torch.inference_mode():
            model.eval()
            device = module_device(model)
            parts = [
                model.class_log_likelihood(
                    codes[i : i + batch_size].to(device), numbers[i : i + batch_size].to(device)
                )
                .cpu()
                .numpy()
                for i in range(0, max(1, len(codes)), batch_size)
            ]
        parts = np.concatenate(parts).astype(np.float64)
        total = total + weight * np.add.reduceat(parts, starts, axis=1)
    return total / len(members)
