"""What a fitted generative classifier (``model="gpt"``) offers beyond
``predict_proba``: new rows, and the likelihood of each column."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.utils.validation import check_is_fitted

from masamlp.classifier import MasaClassifier
from masamlp.core.device import module_device
from masamlp.models.gpt import TabularGPT


def _members(est: MasaClassifier) -> list[TabularGPT]:
    check_is_fitted(est, "models_")
    if not isinstance(est.model_, TabularGPT) or not hasattr(est, "classes_"):
        raise ValueError(f"needs a classifier fitted with model='gpt', got model={est.model!r}")
    return est.models_


def sample(
    est: MasaClassifier,
    n: int,
    label: Any = None,
    *,
    temperature: float = 1.0,
    return_labels: bool = False,
    random_state: int | None = None,
    batch_size: int = 1024,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Draw ``n`` rows from the learned ``p(x | y)``.

    ``label`` fixes the class; otherwise labels follow the fitted class prior.
    ``temperature`` below 1 stays closer to typical rows. An ensemble's members
    each draw an equal share. Generated rows can repeat training rows.
    """
    members = _members(est)
    if not temperature > 0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    rng = np.random.default_rng(random_state)
    generator = torch.Generator().manual_seed(int(rng.integers(2**63)))
    if label is None:
        prior = members[0].log_prior.cpu().double().exp().numpy()
        y = rng.choice(len(prior), size=n, p=prior / prior.sum())
    else:
        index = np.flatnonzero(est.classes_ == label)
        if len(index) == 0:
            raise ValueError(f"unknown label {label!r}; the classes are {est.classes_.tolist()}")
        y = np.full(n, index[0])
    codes = []
    for model, share in zip(members, np.array_split(y, len(members)), strict=True):
        model.eval()
        for start in range(0, len(share), batch_size):
            batch = torch.from_numpy(share[start : start + batch_size]).to(module_device(model))
            codes.append(model.sample(batch, generator, temperature).cpu().numpy())
    empty = np.zeros((0, len(members[0].offsets)), dtype=np.int64)
    rows = est.preprocessor_.decode(np.concatenate(codes) if codes else empty, rng)
    return (rows, est.classes_[y]) if return_labels else rows


def field_log_likelihood(est: MasaClassifier, X: Any, batch_size: int = 2048) -> np.ndarray:
    """``log p(column | class, columns read before it)``, averaged over the
    column orders and the members: ``(n_rows, n_columns, n_classes)``.

    Summed over columns and added to the log prior, it is the log posterior up
    to a constant (for one member, exactly the model's own). A column's
    difference between classes is its evidence, which makes a useful feature
    for a second-stage model.
    """
    members = _members(est)
    numbers, codes = (torch.from_numpy(a) for a in est.preprocessor_.transform(X))
    slots = est.preprocessor_.field_slots_
    starts = np.cumsum([0, *slots[:-1]])
    total = 0.0
    for model in members:
        model.eval()
        device = module_device(model)
        with torch.inference_mode():
            parts = [
                model.class_log_likelihood(
                    codes[i : i + batch_size].to(device), numbers[i : i + batch_size].to(device)
                )
                .cpu()
                .numpy()
                for i in range(0, max(1, len(codes)), batch_size)
            ]
        total = total + np.add.reduceat(np.concatenate(parts).astype(np.float64), starts, axis=1)
    return total / len(members)
