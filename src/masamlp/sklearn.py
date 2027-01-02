"""Shared estimator glue: the whole fit/predict flow lives here.

``MasaRegressor``/``MasaClassifier`` subclass :class:`BaseMasaModel` and only
own target handling (standardization / label encoding + class weights). The
LightGBM-style surface — ``fit(X, y, sample_weight=..., eval_set=...)``,
``evals_result_``, ``best_iteration_`` — matches repleafgbm.

Input routing (0.9.1)
---------------------
Two opt-in options say *how* individual numeric columns reach the network.
Both take column **names**, resolved at ``fit`` time against the numeric
block the model sees (the non-categorical columns in their original order,
but the dates that ``categorical_features="auto"`` finds after the others,
followed by the one-hot block when ``cat_encoding`` makes one); both default
to ``None`` = the pre-0.9.1 behaviour, byte for byte.

``num_embedding_cols``
    Apply ``num_embedding`` (``"pbld"``, ``"plr"``, ...) to these numeric
    columns only. Every other numeric column bypasses the embedding and
    enters the first layer linearly (still under ``num_scaling``). Useful
    when only part of the numeric block is a *measurement*: a periodic
    embedding buys a raw measurement a flexible 1-D response, but a column
    that is already a target-encoded log-odds is a monotone score whose
    linear use is the point.

``linear_skip_cols`` / ``linear_skip_lr_factor``
    Add a linear map from these (scaled) numeric columns straight onto the
    output — ``raw = trunk(x) + x_skip @ W_skip + b_skip`` — trained in its
    own optimizer param group at ``linear_skip_lr_factor`` (default 1.0)
    with **zero weight decay**. ``W_skip``/``b_skip`` start at zero, so the
    model begins exactly where it would without the skip. Available on
    ``realmlp``, ``realm`` and ``tabm`` (one map shared by all members).

Both address columns by name, so a plain ndarray works too (pandas' default
positional names, ``"0"``, ``"1"``, ...). Naming a categorical column, or a
column that is not in ``X``, is an error.

Example — 7 raw numerics get the embedding, the target-encoded logit columns
stay linear, and two of them also feed the skip::

    raw = ["age", "income", "commute_km", ...]
    te = [c for c in X.columns if c.endswith("_te")]
    MasaClassifier(
        **realmlp_td_params("classification"),
        num_embedding_cols=raw,
        linear_skip_cols=["environment_te", "subsidy_te"],
        linear_skip_lr_factor=1.0,
    ).fit(X, y)
"""

from __future__ import annotations

import copy
import inspect
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from numbers import Real
from operator import index
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from masamlp.core.callbacks import EpochInfo, epoch_hook
from masamlp.core.checkpoint import FitCheckpoint, fingerprint
from masamlp.core.device import (
    module_device,
    preserve_threads,
    resolve_device,
    resolve_device_plan,
    resolve_predict_amp,
    single_precision,
)
from masamlp.core.metrics import (
    AUC,
    BaseMetric,
    NonFiniteError,
    accepts_weight,
    check_weighted_metric,
    evaluate_metric,
    get_metric,
    make_metric,
)
from masamlp.core.objectives import (
    BaseObjective,
    BinaryLogistic,
    MulticlassSoftmax,
    SquaredError,
    apply_transform,
    make_objective,
    transform_members,
)
from masamlp.core.schedules import cycle_ends, resolve_epoch_count, resolve_snapshots
from masamlp.core.snapshots import (
    is_built_in,
    mix_epochs,
    networks,
    state_now,
)
from masamlp.core.trainer import (
    EvalSet,
    TrainerConfig,
    TrainResult,
    fit_member,
    predict_transformed,
)
from masamlp.data.dataset import TabularData
from masamlp.data.preprocessing import (
    TabularPreprocessor,
    as_matrix,
    check_cat_min_count,
    check_one_column,
)
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.models import (
    _EMBEDDING_KEYS,
    build_model,
    embedding_kind,
    graph_key,
    inner_network,
    is_solved,
    model_accepts,
    network_params,
    reads_tokens,
    wraps_trunk,
)
from masamlp.models.realmlp import RealMLPNet
from masamlp.models.retrieval import move_corpus
from masamlp.utils.notices import in_group, unrepeated, validation_rows, warn
from masamlp.utils.random import preserve_rng, seed_everything
from masamlp.utils.validation import (
    as_list,
    as_sample_weight,
    as_table,
    as_target,
    check_consistent_length,
    check_index_order,
    check_pairs,
    check_rows,
    check_survival_answers,
    check_target_column,
    eval_target,
    warn_target_scale,
)

#: Settings that change how a fit runs but not what it learns: a checkpoint
#: may be resumed with other values.
NEUTRAL_PARAMS = frozenset(
    ("device", "eval_batch_size", "n_threads", "verbose", "compile", "xla_fuse_steps", "times")
)
#: Settings that a fit from ``init_model`` must share with it: they decide what
#: the network's inputs and outputs mean, which its weights do not record.
INIT_MODEL_PARAMS = (
    "model",
    "num_embedding",
    "numeric_scaler",
    "numeric_missing",
    "categorical_features",
    "cat_encoding",
    "onehot_max_categories",
    "cat_missing",
    "cat_min_count",
    "estimate_cols",
)
#: One-hot inputs above which the expansion is worth a warning.
WIDE_INPUT = 2048
#: Rows fed to a model's data-driven initialization (`needs_data_init`).
#: Only per-unit statistics and a handful of row draws are computed from
#: them, so a cap keeps the pass cheap on large training sets.
DATA_INIT_ROWS = 65536

#: Settings one ensemble member may override through ``member_params``.
MEMBER_PARAM_KEYS = (
    "learning_rate",
    "weight_decay",
    "label_smoothing",
    "stop_epoch",
    "random_state",
    "model_params",
)


class BaseMasaModel(BaseEstimator):
    """Do not instantiate directly; use MasaRegressor or MasaClassifier."""

    _takes_cross_fit = True  # not as a part of TreeMix

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A pickle from an older version lacks the options added since.
        super().__setstate__(state)
        for cls in type(self).__mro__[:-1]:
            if "__init__" in vars(cls):
                for name, p in inspect.signature(cls.__init__).parameters.items():
                    if p.default is not p.empty:
                        vars(self).setdefault(name, p.default)

    def __init__(
        self,
        *,
        model: str = "resnet",
        model_params: dict[str, Any] | None = None,
        objective: Any = None,
        eval_metric: Any = None,
        early_stopping_rounds: int | str | None = None,
        restore_best: bool = False,
        snapshots: str | Sequence[int] | None = None,
        validation_fraction: float | None = None,
        epoch_selection: str = "member",
        eval_every: int = 1,
        n_epochs: int = 256,
        stop_epoch: int | None = None,
        batch_size: int | str | None = "auto",
        eval_batch_size: int = 8192,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer: str = "adamw",
        optimizer_fused: bool = False,
        lr_scheduler: str = "none",
        grad_clip: float | None = None,
        num_embedding: str | None = None,
        num_embedding_cols: list[str] | None = None,
        linear_skip_cols: list[str] | None = None,
        estimate_cols: list[str] | None = None,
        reliability_cols: list[str] | None = None,
        linear_skip_lr_factor: float = 1.0,
        numeric_scaler: str | tuple[str, ...] = "quantile",
        numeric_missing: str = "impute",
        categorical_features: Any = "auto",
        cat_encoding: str = "embedding",
        onehot_max_categories: int = 9,
        cat_missing: str = "unknown",
        cat_min_count: int | None = None,
        optimizer_betas: tuple[float, float] | None = None,
        n_ens: int = 1,
        ens_mode: str = "loop",
        ens_chunk_size: int | None = None,
        member_params: list[dict[str, Any]] | None = None,
        weight_decay_schedule: str = "none",
        weight_decay_mode: str = "auto",
        param_factors: dict[str, dict[str, float]] | None = None,
        label_smoothing_schedule: str = "none",
        drop_last: bool = False,
        share_training_batches: bool = True,
        batch_transform: Callable[[TabularData], TabularData] | None = None,
        ema_decay: float | None = None,
        ema_debias: bool = False,
        candidate_budget: int | None = None,
        device: str = "auto",
        amp: str | bool = "auto",
        amp_predict: str | bool = False,
        xla_fuse_steps: int = 1,
        compile: bool = False,
        n_threads: int | None = None,
        verbose: int = 0,
        random_state: int | None = 42,
    ) -> None:
        self.model = model
        self.model_params = model_params
        self.objective = objective
        self.eval_metric = eval_metric
        self.early_stopping_rounds = early_stopping_rounds
        self.restore_best = restore_best
        self.snapshots = snapshots
        self.validation_fraction = validation_fraction
        self.epoch_selection = epoch_selection
        self.eval_every = eval_every
        self.n_epochs = n_epochs
        self.stop_epoch = stop_epoch
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.optimizer_fused = optimizer_fused
        self.lr_scheduler = lr_scheduler
        self.grad_clip = grad_clip
        self.num_embedding = num_embedding
        self.num_embedding_cols = num_embedding_cols
        self.linear_skip_cols = linear_skip_cols
        self.estimate_cols = estimate_cols
        self.reliability_cols = reliability_cols
        self.linear_skip_lr_factor = linear_skip_lr_factor
        self.numeric_scaler = numeric_scaler
        self.numeric_missing = numeric_missing
        self.categorical_features = categorical_features
        self.cat_encoding = cat_encoding
        self.onehot_max_categories = onehot_max_categories
        self.cat_missing = cat_missing
        self.cat_min_count = cat_min_count
        self.optimizer_betas = optimizer_betas
        self.n_ens = n_ens
        self.ens_mode = ens_mode
        self.ens_chunk_size = ens_chunk_size
        self.member_params = member_params
        self.weight_decay_schedule = weight_decay_schedule
        self.weight_decay_mode = weight_decay_mode
        self.param_factors = param_factors
        self.label_smoothing_schedule = label_smoothing_schedule
        self.drop_last = drop_last
        self.share_training_batches = share_training_batches
        self.batch_transform = batch_transform
        self.ema_decay = ema_decay
        self.ema_debias = ema_debias
        self.candidate_budget = candidate_budget
        self.device = device
        self.amp = amp
        self.amp_predict = amp_predict
        self.xla_fuse_steps = xla_fuse_steps
        self.compile = compile
        self.n_threads = n_threads
        self.verbose = verbose
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # Subclass hooks
    # ------------------------------------------------------------------ #
    def _setup_target(
        self,
        y: np.ndarray,
        weight: np.ndarray | None = None,
        init_model: BaseMasaModel | None = None,
    ) -> tuple[BaseObjective, np.ndarray]:
        """Resolve the objective and encode/standardize the training target
        (sets fitted attrs like ``classes_`` / target statistics). The labels
        of rows with weight zero do not enter the statistics."""
        raise NotImplementedError

    def _read_target(self, y: Any) -> np.ndarray:
        """The target as given to ``fit`` or in an ``eval_set``, as an array with a row
        for each row of ``X``."""
        return as_target(y)

    def _selects_epoch(self) -> bool:
        return (
            self.early_stopping_rounds is not None or self.restore_best
            or self.snapshots is not None
        )

    def _as_given(self, y: np.ndarray) -> np.ndarray:
        """Rows of what ``_read_target`` returned, in a form that ``fit`` takes."""
        return y

    def _encode_eval_target(self, y: np.ndarray) -> np.ndarray:
        """Target as the metrics expect it (original scale / class indices)."""
        raise NotImplementedError

    def _default_metric_name(self) -> str:
        raise NotImplementedError

    def _get_metric(self, name: str) -> BaseMetric:
        return get_metric(name)

    def _default_metric(self, objective: BaseObjective) -> BaseMetric:
        return self._get_metric(self._default_metric_name())

    def _adjust_weight(self, weight: np.ndarray | None, y_enc: np.ndarray) -> np.ndarray | None:
        return weight

    def _inverse_target(self) -> Callable[[np.ndarray], np.ndarray] | None:
        return None

    def _why_undefined(
        self, metric: BaseMetric, y: np.ndarray, out_dim: int
    ) -> tuple[str, str] | None:
        """Why ``metric`` has no value on the targets ``y``, whatever is predicted, and what
        to do about it. ``None`` if it has one."""
        if not isinstance(metric, AUC) or _defines_auc(metric, y, out_dim):
            return None
        return (
            "whose labels hold a single class",
            "put another metric such as 'logloss' first, or validate on rows of every class",
        )

    def _strata(self, y: np.ndarray) -> np.ndarray:
        """Labels whose shares ``validation_fraction`` and ``cross_fit`` keep where there are no
        classes."""
        return np.zeros(len(y))

    def _too_few(self, y: np.ndarray, groups: np.ndarray | None = None) -> str | None:
        """What the validation targets ``y`` have too few of to choose an epoch by. A hundred equal
        rows of one group say as much as one."""
        n, what, once = len(y), "rows", ""
        if is_classifier(self) and y.ndim == 1:
            what = "rows outside its largest class"
            _, y, sizes = np.unique(y, return_inverse=True, return_counts=True)
            n -= sizes.max()
            if groups is not None:
                of, own = pd.factorize(groups)
                table = np.bincount(of * len(sizes) + y, minlength=len(own) * len(sizes))
                table = table.reshape(len(own), len(sizes))
                counts = 1 + table.sum(axis=1) - table.max(axis=1)
                largest = np.minimum(table, counts[:, None]).sum(axis=0).argmax()
                n = np.minimum(table.sum(axis=1) - table[:, largest], counts).sum()
                once = ", where a group counts once and for each row that differs from most of it"
        elif groups is not None:
            own = pd.DataFrame(y).groupby(groups, sort=False)
            n = np.where((own.nunique(dropna=False) == 1).all(axis=1), 1, own.size()).sum()
            once = ", where a group with one target in all of its rows counts once"
        if n >= 10:
            return None
        return (
            f"only {n} {what}{once}: too few to be sure of the best epoch"
        )

    def _apart(self, sides: Iterable[tuple[np.ndarray, np.ndarray]]) -> str | None:
        """What says that parts of one subject are on both sides, for pairs of training and
        validation targets."""
        return None

    def _common_times(
        self, y: np.ndarray, weight: np.ndarray | None, splits: Iterable[tuple[np.ndarray, ...]]
    ) -> np.ndarray | None:
        """The ``times`` for the fits of ``cross_fit``, if each had some of its own otherwise.
        Even so their curves are not on one scale, and every one is scored alone."""
        return None

    def _score_rows(
        self, X: Any, y: np.ndarray, pred: np.ndarray, weight: np.ndarray | None = None
    ) -> float:
        """The first metric, given what it gets during the fit. ``pred``: what ``predict`` or
        ``predict_proba`` says of the rows ``X``."""
        if hasattr(self, "classes_") and self.out_dim_ == 1:
            pred = pred[:, 1]
        metric = self._resolve_metrics(self.objective_)[0]
        return evaluate_metric(metric, self._encode_eval_target(y), pred, weight)

    def _learn_from_training_rows(
        self, X: Any, y: np.ndarray, weight: np.ndarray | None, *, unwatched: bool
    ) -> None:
        """Called at the end of ``fit``, with the rows that trained the networks. ``unwatched``:
        these kept the last epoch, and nothing says how good it is for other rows."""

    def _model_param_defaults(self, model: str | None = None) -> dict[str, Any]:
        """Architecture defaults per model/task, overridable via
        ``model_params`` (e.g. RealMLP's SELU-for-classification). ``None``: of the
        estimator's own ``model``."""
        if (model or self.model) in ("realmlp", "realm"):
            return {"num_scaling": True}
        return {}

    def _with_model_defaults(self, member: dict[str, Any]) -> dict[str, Any]:
        """One member's ``model_params`` over the shared ones, and both over the
        defaults of the model and, where it wraps another one, of its trunk."""
        shared_params = self.model_params or {}
        given = {**shared_params, **member}
        defaults = self._model_param_defaults()
        if not wraps_trunk(self.model):
            return {**defaults, **given}
        trunk = self._model_param_defaults(given.get("trunk", "realmlp"))
        same = given.get("trunk", "realmlp") == shared_params.get("trunk", "realmlp")
        for params in (shared_params, given) if same else (given,):
            own = params.get("trunk_params") or {}
            if not isinstance(own, dict):
                raise ValueError(f"trunk_params must be a dict, got {own!r}")
            trunk.update(own)
        # The two networks share one embedding, wherever its settings are given.
        shared = {key: trunk.pop(key) for key in _EMBEDDING_KEYS if key in trunk}
        return {**defaults, **shared, **given, "trunk_params": trunk}

    # ------------------------------------------------------------------ #
    # Input routing (see the module docstring)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_numeric_cols(cols: Any, pre: TabularPreprocessor, param: str) -> list[int] | None:
        """Column names -> ascending positions in the model's numeric block.

        The block is the input's columns ``pre.numeric_idx_``; any
        one-hot columns ``cat_encoding`` produces are appended *after* it, so
        they never shift a named column's position (and are not addressable —
        they are categorical). ``None`` passes through: the option is off.
        """
        if cols is None:
            return None
        if isinstance(cols, str):
            raise ValueError(f"{param} must be a list of column names, got the string {cols!r}")
        names = [str(c) for c in cols]
        if not names:
            raise ValueError(f"{param} must name at least one column, got an empty list")
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"{param} has duplicate columns: {duplicates}")
        position = {pre.feature_names_in_[col]: i for i, col in enumerate(pre.numeric_idx_)}
        categorical = {pre.feature_names_in_[c] for c in pre.categorical_idx_}
        resolved = []
        for name in names:
            if name in position:
                check_one_column(pre.feature_names_in_, name)
                resolved.append(position[name])
            elif name in categorical:
                raise ValueError(
                    f"{param}: {name!r} is a categorical column. Input routing addresses "
                    "numeric columns only; categorical columns keep their own encoding"
                )
            else:
                known = list(position)
                shown = known[:20] + ["..."] if len(known) > 20 else known
                raise ValueError(
                    f"{param}: unknown column {name!r}. The numeric columns are {shown}"
                )
        return sorted(resolved)

    def _routing_params(self, pre: TabularPreprocessor) -> dict[str, Any]:
        """The ``model_params`` entries the routing options resolve to."""
        params: dict[str, Any] = {}
        emb_idx = self._resolve_numeric_cols(self.num_embedding_cols, pre, "num_embedding_cols")
        if emb_idx is not None:
            if self.num_embedding is None:
                raise ValueError(
                    "num_embedding_cols chooses which numeric columns the numeric "
                    "embedding applies to, so it needs num_embedding to be set "
                    "(e.g. num_embedding='pbld')"
                )
            params["num_embedding_idx"] = emb_idx
        skip_idx = self._resolve_numeric_cols(self.linear_skip_cols, pre, "linear_skip_cols")
        if skip_idx is not None:
            if not model_accepts(self.model, "linear_skip_idx"):
                raise ValueError(
                    f"linear_skip_cols is not supported by model={self.model!r}; the "
                    "additive linear skip is implemented on 'realmlp', 'realm' and 'tabm'"
                )
            params["linear_skip_idx"] = skip_idx
            if model_accepts(self.model, "linear_skip_lr_factor"):
                params["linear_skip_lr_factor"] = self.linear_skip_lr_factor
        est_idx = self._resolve_numeric_cols(self.estimate_cols, pre, "estimate_cols")
        rel_idx = self._resolve_numeric_cols(self.reliability_cols, pre, "reliability_cols")
        if est_idx is None and rel_idx is not None:
            raise ValueError("reliability_cols describes estimate_cols, which is not set")
        if est_idx is not None:
            if embedding_kind(self.model) != "flat":
                raise ValueError(f"estimate_cols is not supported by model={self.model!r}")
            if len(est_idx) < 2:
                raise ValueError("estimate_cols needs at least two columns to average")
            if set(est_idx) & set(rel_idx or ()):
                raise ValueError("a column cannot be in both estimate_cols and reliability_cols")
            params["_estimate_idx"] = est_idx
            params["_reliability_idx"] = rel_idx or []
        return params

    def _name_groups(
        self, groups: list[list[Any]], pre: TabularPreprocessor, params: dict[str, Any]
    ) -> list[list[Any]]:
        """Column names in ``tower_groups``/``first_layer_groups`` as embedding chunks.

        Groups without names (positions, or TabM's one number per chunk) pass
        through for the model to check.
        """
        listed = [g for g in groups if isinstance(g, list | tuple)]
        if not any(isinstance(item, str) for g in listed for item in g):
            return groups
        embedded = params.get("num_embedding_idx") or []  # in ascending order, like the chunks
        sources = pre.numeric_sources()
        chunks = [sources[i] for i in embedded]
        chunks += [name for i, name in enumerate(sources) if i not in set(embedded)]
        chunks += [pre.feature_names_in_[pre.categorical_idx_[pos]] for pos in pre.embed_pos_]
        if "_estimate_idx" in params:  # the averages join their first estimate
            chunks.append(sources[params["_estimate_idx"][0]])
        # A one-hot column with only missing values has no chunk; it leaves its group.
        known = {*chunks, *pre.feature_names_in_}
        unknown = {n for g in groups for n in g if isinstance(n, str)} - known
        if unknown:
            raise ValueError(f"column groups name unknown columns {sorted(unknown)}")
        found = [
            [i for item in group for i in (
                [j for j, name in enumerate(chunks) if name == item]
                if isinstance(item, str) else [item]
            )]
            for group in groups
        ]
        return [positions for positions, group in zip(found, groups, strict=True)
                if positions or not group]

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        eval_set: list[tuple[Any, Any] | tuple[Any, Any, Any]] | None = None,
        *,
        ple_bins: dict[str, Any] | None = None,
        init_model: BaseMasaModel | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        checkpoint_ignore: Sequence[str] = (),
        callbacks: Sequence[Callable[[EpochInfo], Any]] | None = None,
    ) -> BaseMasaModel:
        """Fit on arrays/DataFrames.

        Args:
            X: Feature matrix (DataFrame or 2-D array). Categorical columns
                are detected from dtypes (or ``categorical_features``) and
                embedded; numeric columns are imputed and scaled.
            y: Target vector (regression also accepts an (n, k) matrix).
                For binary classification, a floating 1-D vector with
                fractional values is treated as soft probabilities in
                ``[0, 1]`` and trained without hard label encoding. A
                floating (n, n_classes) matrix holds class probabilities.
            sample_weight: Optional per-row weights. Non-negative and finite;
                every objective — including customs — sees the weighted
                reduction ``(loss * w).sum() / w.sum()``. The classifier
                multiplies these by ``class_weight``. None means uniform, and
                any positive constant vector is canonicalized to the exact
                unweighted path. For classification and regression, rows held out by
                ``validation_fraction`` or ``validation_folds`` keep their ``sample_weight``
                without ``class_weight``. If any metric lacks a ``sample_weight`` keyword,
                a warning is given and all metrics score those rows without weights.
            eval_set: Optional list of ``(X, y)`` or ``(X, y, sample_weight)`` entries
                (pairs only for survival), evaluated after every
                epoch as ``valid_0``, ``valid_1``, ... in ``evals_result_``.
                The first metric on ``valid_0`` drives early stopping. With
                soft binary training targets, validation labels must still be
                hard 0/1 labels. A pair is always scored without weights.
                ``tabr``, ``modernnca`` and ``gnn`` find a training row among their
                training rows, label included. Only the whole training table, in its
                order, is recognized and scored without that; pass other rows.
                Without it, ``validation_fraction`` holds out a common set of rows,
                or ``validation_folds`` gives each member its own.
            ple_bins: Optional mapping from every embedded numeric column name
                to finite, strictly increasing bin edges in raw input coordinates.
                Requires num_embedding="ple". Converted through the train-fitted
                scaler; collapsed transformed edges are rejected. The caller
                must fit supervised knots inside the training boundary. None
                retains quantile fitting. Converted edges persist on save/load;
                refitting requires supplying this fit-time argument again.
            init_model: Optional fitted estimator of the same kind and network
                whose weights this fit starts from, such as one trained on
                auxiliary rows. Its preprocessing (scales, categories, PLE bins),
                class order, target scale and the keys that ``gnn`` found
                in the data are kept,
                because the weights depend on them (``MasaSurvival`` takes its curve
                from the new rows instead); the optimizer and the schedule
                start anew. ``model_params`` may change dropout rates, learning-rate
                factors, initialization and loss terms, but nothing else that the
                network computes. It has ``n_ens`` members, or one that every member
                starts from; then only what differs in their training tells the
                members apart (dropout, or minibatches with ``ens_mode="loop"``).
                ``refit`` needs it again.
            checkpoint_dir: Optional folder for progress files, one per member
                or vectorized group. Calling the same ``fit`` again with the
                same folder continues after the last saved epoch and ends at
                the model an uninterrupted fit gives. A folder that belongs to
                other data or settings is an error that names the differences.
            checkpoint_ignore: Names from that error, inside a custom objective or
                metric, whose values do not affect the training (a start time, a
                list of past scores): the fit continues although they differ.
            callbacks: Functions called after every epoch with an
                :class:`~masamlp.core.callbacks.EpochInfo`: the epoch, member
                numbers, training loss, metric history and a getter for the
                weights. ``info.stop()`` ends that training loop (one member, or
                all vectorized members); with ``checkpoint_dir``, the same call
                continues it until a callback stops it again. With several GPUs,
                members call from their own threads.

        With ``n_ens > 1``, members train with seeds ``random_state + i`` and
        each early-stops independently. ``best_iterations_``, ``best_scores_``
        and ``member_evals_results_`` hold one entry per member;
        ``evals_result_``/``best_iteration_`` report the first member, and
        ``model_`` is ``models_[0]``. ``member_params`` gives each member its
        own training settings or architecture. With ``snapshots``, every member
        predicts with a mixture of epochs, whose weights ``snapshot_weights_`` lists;
        ``models_`` and the ``best_*`` attributes stay those of the best epoch.
        ``ens_mode="vectorized"`` trains all members in one vmapped pass for a
        ~k× speedup, but only for BatchNorm-free models (grn/realmlp/
        ft_transformer/gandalf/lnn); resnet/danet/modernnca keep the default
        ``ens_mode="loop"`` (a clear error is raised before training otherwise).
        """
        before = dict(vars(self))
        try:
            seeded = self.random_state is not None
            members = any(o and "random_state" in o for o in self.member_params or ())
            rng = preserve_rng(seeded or members, move_on=not seeded)
            with rng, preserve_threads(), single_precision():
                return self._fit_checked(
                    X, y, sample_weight, eval_set, ple_bins, init_model,
                    checkpoint_dir, checkpoint_ignore, callbacks,
                )
        except BaseException:  # a model that was fitted before still predicts as it did
            vars(self).clear()
            vars(self).update(before)
            raise

    def _fit_checked(
        self,
        X: Any,
        y: Any,
        sample_weight: Any,
        eval_set: list[tuple[Any, Any] | tuple[Any, Any, Any]] | None,
        ple_bins: dict[str, Any] | None,
        init_model: BaseMasaModel | None,
        checkpoint_dir: str | os.PathLike[str] | None,
        checkpoint_ignore: Sequence[str],
        callbacks: Sequence[Callable[[EpochInfo], Any]] | None,
    ) -> BaseMasaModel:
        if self.cat_min_count is not None:
            if self.model == "gnn":
                raise ValueError("cat_min_count would join unrelated gnn rows; use "
                                 "model_params['id_min_count'] instead")
            if reads_tokens(self.model):
                raise ValueError("gpt cannot generate a merged category; use cat_min_count=None")
        scalers = (self.numeric_scaler,)
        if isinstance(self.numeric_scaler, (tuple, list)):
            scalers = tuple(self.numeric_scaler)
            if self.model != "xrfm":
                raise ValueError("a numeric_scaler tuple requires model='xrfm'")
            if (not scalers or any(not isinstance(s, str) for s in scalers)
                    or len(set(scalers)) != len(scalers)):
                raise ValueError("numeric_scaler needs a non-empty tuple of distinct names")
        resolve_epoch_count(self.n_epochs, self.stop_epoch)
        if isinstance(self.early_stopping_rounds, str):
            if self.early_stopping_rounds != "cycle":
                raise ValueError(
                    "early_stopping_rounds must be a number of epochs, 'cycle' or None, got "
                    f"{self.early_stopping_rounds!r}"
                )
            cycle_ends(self.lr_scheduler, self.n_epochs)
        if not is_solved(self.model):  # which has no epochs, as the error below says
            resolve_snapshots(self.snapshots, self.lr_scheduler, self.n_epochs)
        survival = not (is_classifier(self) or is_regressor(self))
        check_pairs(eval_set, survival=survival)
        k = self._fold_count(eval_set, checkpoint_dir)
        if self.snapshots is not None and self.epoch_selection == "ensemble" and self.n_ens > 1:
            raise ValueError("snapshots gives every member epochs of its own; it needs "
                             "epoch_selection='member'")
        self._check_validation_fraction()
        if ple_bins is not None and self.num_embedding != "ple":
            raise ValueError("ple_bins requires num_embedding='ple'")
        if init_model is not None:
            check_cat_min_count(self.cat_min_count)
            self._check_init_model(init_model)
            if ple_bins is not None:
                raise ValueError("ple_bins cannot be given with init_model, which has its own")
        seed_everything(self.random_state)
        check_rows(X)
        check_index_order(X, y, sample_weight, survival=survival)
        X = as_table(X, same_values=init_model is None or init_model.preprocessor_.same_values_)
        y_arr = self._read_target(y)
        if survival:
            check_survival_answers(X, y_arr, sample_weight)
        else:
            check_target_column(X, y, sample_weight, classifier=is_classifier(self))
        # Only this call to fit repeats a mixture. A later fit chooses its own.
        refit_weights = vars(self).pop("_refit_weights", None)
        selects_epoch = refit_weights is None and self._selects_epoch()
        check_scale = bool(eval_set) and not is_classifier(self) and not in_group()
        if selects_epoch and not eval_set and self.validation_fraction is not None:
            if checkpoint_dir is not None and self.random_state is None:
                raise ValueError(
                    "checkpoint_dir with validation_fraction needs a random_state: without "
                    "one, every fit holds out other rows"
                )
            X, y_arr, sample_weight, eval_set = self._hold_out(
                X, y_arr, sample_weight, init_model
            )
        elif self.validation_fraction is not None and not eval_set:
            warn(
                "validation_fraction holds out nothing: only early_stopping_rounds, "
                "restore_best and snapshots use validation rows",
            )

        alternatives = []
        if init_model is not None:
            pre: TabularPreprocessor = init_model.preprocessor_
        elif reads_tokens(self.model):
            exact = bool((self.model_params or {}).get("exact_numbers", False))
            pre = FieldTokenizer(self.categorical_features, exact_numbers=exact)
        else:
            preprocessors = [TabularPreprocessor(
                scaler,
                self.categorical_features,
                cat_encoding=self.cat_encoding,
                onehot_max_categories=self.onehot_max_categories,
                numeric_missing=self.numeric_missing,
                cat_missing=self.cat_missing,
                cat_min_count=self.cat_min_count,
                common_scale_cols=(
                    None if self.estimate_cols is None else [str(c) for c in self.estimate_cols]
                ),
            ) for scaler in scalers]
            pre, *alternatives = preprocessors
        if init_model is None:
            with unrepeated():
                for each in (pre, *alternatives):
                    each.fit(X)

        def transform(data):
            with unrepeated(), validation_rows():
                numbers, codes = pre.transform(data)
                if alternatives:
                    # Even one-hot columns can differ between scalers. Keep each block intact.
                    blocks = [numbers, *(p.transform(data)[0] for p in alternatives)]
                    numbers = np.concatenate(blocks, axis=1)
            return numbers, codes

        onehot = [] if reads_tokens(self.model) else pre.onehot_pos_
        sizes = [len(pre.categories_[pos]) for pos in onehot]
        onehot_width = sum(1 if size == 2 else size for size in sizes)
        if onehot_width > WIDE_INPUT:
            advice = "a lower onehot_max_categories" if self.cat_encoding == "hybrid" else (
                "cat_encoding='hybrid'"
            )
            warn(
                f"cat_encoding={self.cat_encoding!r} turns {len(sizes)} categorical columns "
                f"into {onehot_width} inputs, all held in memory; {advice} embeds the "
                "columns with many categories instead",
            )
        if self.model == "gnn" and max(sizes, default=0) >= 16:
            warn(
                f"cat_encoding={self.cat_encoding!r} turns categories into two-valued inputs, "
                "and model='gnn' connects no rows through those; cat_encoding='hybrid' or "
                "'embedding' keeps the columns with many categories whole",
            )
        x_num, x_cat = transform(X)
        n_num = x_num.shape[1] // len(scalers)
        width = n_num + sum(pre.cat_cardinalities_) - len(pre.cat_cardinalities_)
        # The members' settings are checked later on.
        nets = [member.get("model_params") for member in self.member_params or []
                if isinstance(member, dict)]
        metrics = []
        for own in nets or [None]:
            params = {**(self.model_params or {}), **(own if isinstance(own, dict) else {})}
            fixed = params.get("settings")
            metrics.append((fixed if isinstance(fixed, dict) else params).get("metric"))
        if self.model == "xrfm" and "full" in metrics and width > WIDE_INPUT:
            warn(
                f"metric='full' of model='xrfm' holds a matrix of {width} x {width} inputs, one "
                "for each number and each category, and all inputs of every training row; "
                "'auto' and 'diag' need neither",
            )
        if self.model == "xrfm" and scalers == ("quantile",) and x_num.shape[1]:
            warn(
                "model='xrfm' measures distances, and the default numeric_scaler='quantile' puts "
                "the largest value of a column far from all others, even if half of the rows have "
                "it; start from MasaRegressor(**xrfm_params()) or use 'standard' or 'midrank'",
            )
        n_rows = x_num.shape[0]
        check_consistent_length(n_rows, y_arr)
        weight = as_sample_weight(sample_weight, n_rows)

        start = {} if init_model is None else {"init_model": init_model}
        objective, y_enc = self._setup_target(y_arr, weight, **start)
        if init_model is not None and init_model.transform_name_ != objective.transform_name:
            raise ValueError(
                f"init_model was trained with the output transform {init_model.transform_name_!r}; "
                f"this objective has {objective.transform_name!r}"
            )
        if self.model in ("tabr", "modernnca", "gnn") and getattr(
            self, "_uses_soft_targets_", False
        ):
            raise ValueError(
                "soft targets are not supported for retrieval models (tabr, modernnca, gnn)"
            )
        if reads_tokens(self.model):
            self._check_generative(objective)
        if is_solved(self.model):
            self._check_solved(objective, init_model)
        row_weight = None if weight is None else torch.from_numpy(weight)
        weight = self._adjust_weight(weight, y_enc)
        if weight is not None and not weight.any():
            raise ValueError("sample_weight times class_weight leaves no row with a weight")
        out_dim = objective.out_dim(y_enc)
        n_targets = 1 if y_enc.ndim == 1 else y_enc.shape[1]
        retrieves = self.model in ("tabr", "modernnca")
        if retrieves and not is_classifier(self) and out_dim != n_targets:
            raise ValueError(
                f"model={self.model!r} reads the targets of training rows, one output for each; "
                f"objective {objective.name!r} has {out_dim} output(s) for {n_targets} target(s)"
            )
        metrics = self._resolve_metrics(objective)

        if selects_epoch and not eval_set and k is None:
            option = "restore_best" if self.restore_best else "snapshots"
            if self.early_stopping_rounds is not None:
                option = "early_stopping_rounds"
            folds = ", or validation_folds for other rows in every member"
            raise ValueError(
                f"{option} requires eval_set; pass eval_set=[(X_val, y_val)], or set "
                "validation_fraction to hold out a share of the training rows"
                + folds * hasattr(self, "validation_folds")
            )
        patience = self.early_stopping_rounds
        if patience is None and selects_epoch:
            patience = max(1, self.n_epochs)  # tracks the best epoch, never stops

        train = TabularData(
            x_num=torch.from_numpy(x_num),
            x_cat=torch.from_numpy(x_cat),
            y=objective.prepare_target(y_enc),
            weight=torch.from_numpy(weight) if weight is not None else None,
        )
        eval_sets: list[EvalSet] = []
        watched = None  # the first of them with other rows than those of the training
        for i, pair in enumerate(eval_set or []):
            if len(pair) not in (2, 3):
                raise ValueError(f"eval_set[{i}] must be (X, y) or (X, y, sample_weight)")
            check_rows(pair[0])
            check_index_order(*pair, valid=i, survival=survival)
            xe_num, xe_cat = transform(pair[0])
            ye, we = eval_target(pair, self._read_target(pair[1]), i)
            check_consistent_length(xe_num.shape[0], ye)
            # A vector of hard labels is valid even after training on a class matrix.
            if is_regressor(self) or (ye.ndim == 2 and is_classifier(self)):
                expected = len(self.classes_) if is_classifier(self) else n_targets
                actual = 1 if ye.ndim == 1 else ye.shape[1]
                if actual != expected:
                    unit = "output" if actual == 1 else "outputs"
                    raise ValueError(
                        f"eval_set[{i}] has {actual} {unit} per row but training has {expected}"
                    )
            eval_sets.append(
                EvalSet(
                    name=f"valid_{i}",
                    data=TabularData(torch.from_numpy(xe_num), torch.from_numpy(xe_cat)),
                    y_metric=self._encode_eval_target(ye),
                    weight=we,
                )
            )
            if i == 0 and check_scale:
                warn_target_scale(y_arr, ye, weight, we, survival=survival)
            # Compared after the transform: X[:800] is a new object each time.
            if i == 0 or (watched is None and not selects_epoch):
                valid = (xe_num, xe_cat, ye)
                if we is not None and np.any(we == 0):
                    valid = tuple(a[we > 0] for a in valid)
                share = _training_rows((x_num, x_cat, y_arr), valid, weight)
                if share < 0.5:
                    watched = i
                elif selects_epoch:
                    warn(
                        f"{share:.0%} of the rows of the first eval_set are training rows "
                        "themselves, so the best epoch is chosen on rows that the network trains "
                        "on. Put rows it does not train on first",
                        topic="training rows in eval_set",
                    )
        splits = []
        if k is not None:
            if getattr(self, "_uses_soft_targets_", False):
                raise ValueError("validation_folds needs hard class labels; pass an eval_set")
            if objective.torch_modules():
                raise ValueError("objective modules share state across members; use cross_fit "
                                 "instead of validation_folds")
            labels = y_enc if is_classifier(self) else self._strata(y_arr)
            counts = np.ones(n_rows, dtype=bool) if row_weight is None else row_weight.numpy() > 0
            folds = _validation_folds(labels, counts, k, self.n_ens, self.random_state)
            # Keep zero-weight placeholders out of transforms that combine rows.
            positive = counts if weight is None else weight > 0
            target = y_enc if is_classifier(self) else self._encode_eval_target(y_arr)
            scoring = self._held_out_weights(sample_weight)
            for draw in folds:
                for j in range(k):
                    held = np.flatnonzero(draw == j)
                    splits.append((np.flatnonzero(positive & (draw != j)), held))
                    data = TabularData(train.x_num[held], train.x_cat[held])
                    we = _score_weight(scoring, held)
                    eval_sets.append(EvalSet("valid_0", data, target[held], weight=we))
        for sets in ([[es] for es in eval_sets] if splits else [eval_sets]):
            _check_metrics_are_defined(
                metrics, sets, selects_epoch, partial(self._why_undefined, out_dim=out_dim)
            )
        for i, es in enumerate(eval_sets if splits else eval_sets[:1]):
            if selects_epoch and (few := self._too_few(es.targets()) or _uneven(es.weight)):
                if splits:
                    warn(f"the fold of member {i} has {few}. Use fewer validation_folds")
                else:
                    soft = getattr(self, "_uses_soft_targets_", False)
                    other = ", or average the models of cross_fit"
                    if not self._takes_cross_fit or (
                        is_classifier(self) and (soft or y_arr.ndim == 2)  # it takes hard labels
                    ):
                        other = ""
                    warn(f"{es.name} has {few}. Hold out more rows{other}")
                break  # the folds are of one size

        if not isinstance(self.n_ens, int) or self.n_ens < 1:
            raise ValueError(
                f"n_ens must be a positive int, got {self.n_ens!r} ({type(self.n_ens).__name__})"
            )
        if self.ens_mode not in ("loop", "vectorized"):
            raise ValueError(f"ens_mode must be 'loop' or 'vectorized', got {self.ens_mode!r}")
        if not isinstance(self.eval_every, int) or self.eval_every < 1:
            raise ValueError(f"eval_every must be a positive int, got {self.eval_every!r}")
        if self.epoch_selection not in ("member", "ensemble"):
            raise ValueError(
                f"epoch_selection must be 'member' or 'ensemble', got {self.epoch_selection!r}"
            )
        if self.batch_transform is not None and not callable(self.batch_transform):
            raise TypeError(
                f"batch_transform must be a function or None, got {self.batch_transform!r}"
            )
        if self.ema_debias and self.ema_decay is None:
            raise ValueError("ema_debias needs ema_decay")
        shared_epoch = self.epoch_selection == "ensemble" and self.n_ens > 1
        if shared_epoch and self.ens_mode != "vectorized":
            raise ValueError("epoch_selection='ensemble' needs ens_mode='vectorized'")
        overrides = self._member_overrides(objective)
        if shared_epoch and len({o.get("stop_epoch", self.stop_epoch) for o in overrides}) > 1:
            raise ValueError("epoch_selection='ensemble' needs the same stop_epoch for all members")
        if selects_epoch and self.snapshots is not None and not isinstance(self.snapshots, str):
            for member, override in enumerate(overrides):
                stop = override.get("stop_epoch", self.stop_epoch)
                if stop is not None and min(self.snapshots) > stop:
                    raise ValueError(
                        f"snapshots={as_list(self.snapshots)} names no epoch that member {member} "
                        f"reaches: it has stop_epoch={stop}"
                    )
        routing = self._routing_params(pre)
        # A single member with member_params trains like a member of a larger pack.
        vectorized = self.ens_mode == "vectorized" and (
            self.n_ens > 1 or self.member_params is not None
        )
        quantile_bins: dict[Any, Any] = {}
        found_keys: dict[Any, Any] = {}
        label_bins = []
        if reads_tokens(self.model) and not hasattr(self, "classes_"):
            from masamlp.models.gpt import find_label_bins

            if out_dim > 1:
                raise ValueError(f"model={self.model!r} takes one target, got {out_dim}")
            # A continued network keeps its own bins, including after a fit with folds.
            before = None if init_model is None else init_model.resolved_member_model_params_
            for i in range(self.n_ens if splits or before else 1):
                start = None if not before else before[i % len(before)]["label_bins"]
                rows = splits[i][0] if splits else slice(None)
                w = None if train.weight is None else train.weight[rows]
                label_bins.append(find_label_bins(train.y[rows], w, start))

        def corpus_target(y: np.ndarray) -> torch.Tensor:
            """Targets for a model that keeps training rows: class indices for the
            label embedding; in regression the (standardized) float targets."""
            if hasattr(self, "classes_"):
                return torch.from_numpy(np.asarray(y, dtype=np.int64))
            return objective.prepare_target(y)

        def resolve_params(member_model_params: dict[str, Any], member: int = 0) -> dict[str, Any]:
            params = {
                **routing,  # what model_params says about the same option wins
                **self._with_model_defaults(member_model_params),
            }
            nets = [(self.model, params)]
            inner, name = inner_network(self.model, params)
            if params.get(inner) and isinstance(params[inner], dict):
                params[inner] = dict(params[inner])  # a copy: it may be the caller's
                nets.append((name, params[inner]))
            for name, net in nets:
                # A model without the argument rejects any other rate than the usual one.
                if net.get("linear_skip_idx") is not None and (
                    self.linear_skip_lr_factor != 1.0
                    or model_accepts(name, "linear_skip_lr_factor", by_name=True)
                ):
                    net.setdefault("linear_skip_lr_factor", self.linear_skip_lr_factor)
            if self.model == "gnn":
                names = [str(name) for name in pre.numeric_sources()]
                for j in range(len(names) - len(pre.missing_pos_), len(names)):
                    names[j] += " (missing)"
                embedded = [pre.feature_names_in_[pre.categorical_idx_[j]] for j in pre.embed_pos_]
                params["column_names"] = [*names, *map(str, embedded)]
            if self.model in ("gnn", "modernnca", "xrfm"):
                params["transform_name"] = objective.transform_name
            if self.model == "gnn":
                from masamlp.models.gnn import find_keys

                params["robust"] = objective.name in ("mae", "huber", "quantile")
                # A network that exists has its keys; only the copies are looked for.
                own = {} if init_model is None else {"n_keys": 0, "key_columns": None}
                search = {**params, **own}
                key = repr([search.get(k) for k in ("n_keys", "pair_keys", "key_columns")])
                if key not in found_keys:
                    found_keys[key] = find_keys(
                        train.x_num, train.x_cat, corpus_target(y_enc), train.weight, search
                    )
                params["found_keys"] = found_keys[key]
                if init_model is not None:
                    before = init_model.resolved_member_model_params_
                    before = before[member % len(before)]["found_keys"]
                    # The keys belong to the network, the copies to these rows.
                    params["found_keys"] = {**before, "copies": found_keys[key]["copies"]}
            if isinstance(params.get("num_embedding_idx"), list | tuple):
                # The embedding keeps table order; bins and groups must agree with it.
                params["num_embedding_idx"] = sorted(params["num_embedding_idx"])
            if self.num_embedding == "ple":
                from masamlp.data.ple import explicit_ple_bins, quantile_ple_bins

                n_bins = params.get("n_bins", 48)
                if not isinstance(n_bins, int) or isinstance(n_bins, bool):
                    raise ValueError(f"model_params['n_bins'] must be an int, got {n_bins!r}")
                # One-hot categorical blocks are already feature representations;
                # PLE applies only to the original numeric columns.
                n_numeric = len(pre.numeric_idx_)
                if "num_embedding_idx" not in params and x_num.shape[1] > n_numeric > 0:
                    params["num_embedding_idx"] = list(range(n_numeric))
                embedded_idx = params.get("num_embedding_idx")
                # 2026-09-05 WP5: opt-in explicit knots must not be overwritten.
                key = (n_bins, None if embedded_idx is None else tuple(embedded_idx))
                if init_model is not None:
                    fitted_params = init_model.resolved_member_model_params_
                    key = member % len(fitted_params)
                    quantile_bins[key] = fitted_params[key]["_ple_bins"]
                elif key not in quantile_bins and ple_bins is None:
                    block = x_num[:, :n_numeric] if embedded_idx is None else x_num[:, embedded_idx]
                    quantile_bins[key] = quantile_ple_bins(block, n_bins)
                elif key not in quantile_bins:
                    indices = list(range(x_num.shape[1])) if embedded_idx is None else embedded_idx
                    with validation_rows():
                        quantile_bins[key] = explicit_ple_bins(ple_bins, pre, X, indices)
                params["_ple_bins"] = quantile_bins[key]
            if self.model == "tabm" and (
                params.get("variant", "mini") == "full"
                or params.get("official_adapter_init", False)
            ):
                params["_num_input_chunks"] = pre.numeric_chunk_sizes()
            for option in ("tower_groups", "first_layer_groups"):
                if params.get(option) is not None and not isinstance(pre, FieldTokenizer):
                    params[option] = self._name_groups(params[option], pre, params)
            if isinstance(pre, FieldTokenizer):
                params["_field_slots"] = pre.field_slots_
                if bool(params.get("exact_numbers", False)) != pre.exact_numbers:
                    raise ValueError(
                        "exact_numbers decides how the columns are read: it goes into "
                        "model_params, the same for every member and for init_model"
                    )
                if pre.exact_numbers:
                    params["slot_centers"] = pre.slot_centers_
                if label_bins:
                    params["label_bins"] = label_bins[member % len(label_bins)]
            return params

        resolved_params = resolve_params({})
        member_model_params = [
            resolve_params(o.get("model_params", {}), i)
            if o.get("model_params") or init_model is not None or len(label_bins) > 1
            else resolved_params
            for i, o in enumerate(overrides)
        ]
        if init_model is not None:
            self._check_init_network(init_model, member_model_params)
        objectives = []
        for override in overrides:
            member_objective = objective
            if "label_smoothing" in override:
                member_objective = copy.copy(objective)
                member_objective.label_smoothing = override["label_smoothing"]
            objectives.append(member_objective)

        # Vectorized members share the batch order unless they hold out different rows.
        members: list[torch.nn.Module] = []
        seeds = [
            o.get("random_state", None if self.random_state is None else self.random_state + i)
            for i, o in enumerate(overrides)
        ]
        seeds = [None if seed is None else index(seed) for seed in seeds]  # such as np.int64
        fresh = None
        if self.random_state is None and len({seed is None for seed in seeds}) == 2:
            fresh = int(torch.randint(2**31, ()))  # for what follows the seeded members
        if any(seed is not None for seed in seeds):  # which would seed the members without one
            seeds = [int(torch.randint(2**31, ())) if seed is None else seed for seed in seeds]
        for member, seed in enumerate(seeds):
            seed_everything(seed)
            model = build_model(
                self.model,
                member_model_params[member],
                n_num=n_num,
                cat_cardinalities=pre.cat_cardinalities_,
                out_dim=out_dim,
                num_embedding=self.num_embedding,
            )
            # A registered factory may declare the corpus only on the instance.
            if splits and (hasattr(model, "set_candidates") or getattr(model, "solved", False)):
                raise ValueError(f"model={self.model!r} cannot use validation_folds; use cross_fit")
            rows = splits[member][0] if splits else slice(None)
            self._check_skip_rate(model, member_model_params[member])
            if self.snapshots is not None and not is_built_in(model):
                # A copy may be wrong: it reads a view of a weight of the network it was made
                # from, or its hooks do.
                raise ValueError(
                    "snapshots needs one of masamlp's own networks without a registered part, "
                    f"which model={self.model!r} with these model_params is not. "
                    "Use snapshots=None, for example with n_ens=2"
                )
            if getattr(model, "needs_data_init", False):
                # Data-driven initialization (RealMLP-TD's layerwise `std` +
                # `he+5`). Gated on the model asking for it so a model that
                # does not consumes no RNG here and stays byte-identical to
                # pre-0.9.0. A capped random subsample keeps the extra
                # forward pass cheap: it only feeds per-unit std estimates
                # and the he+5 row draws. Rows without weight do not count.
                used = rows
                if not splits:
                    used = np.arange(n_rows) if weight is None else np.flatnonzero(weight > 0)
                if len(used) > DATA_INIT_ROWS:
                    sample = used[torch.randperm(len(used))[:DATA_INIT_ROWS].numpy()]
                else:
                    sample = used if 0 < len(used) < n_rows else slice(None)
                model.data_init(torch.from_numpy(x_num[sample]), torch.from_numpy(x_cat[sample]))
            if (
                hasattr(model, "output_layer")
                and not getattr(model, "preserve_output_bias_init", False)
            ):
                w = None if weight is None else weight[rows]
                bias = np.asarray(objectives[member].init_bias(y_enc[rows], w), dtype=np.float32)
                if bias.shape == (out_dim,):
                    with torch.no_grad():
                        model.output_layer.bias.copy_(torch.from_numpy(bias))
            needs_rows = (hasattr(model, "fit_init") or hasattr(model, "set_class_shares")
                          or init_model is not None)
            own = train.slice(torch.from_numpy(rows)) if splits and needs_rows else train
            if hasattr(model, "fit_init"):
                shares = "first" in inspect.signature(model.fit_init).parameters
                model.fit_init(own, *(members[:1] if shares and not splits else ()))
            if hasattr(model, "set_class_shares"):
                model.set_class_shares(own.y, None if row_weight is None else row_weight[rows])
            if init_model is not None:
                start = init_model.models_[member % len(init_model.models_)]
                _copy_weights(start, model)
                if hasattr(model, "continue_from"):
                    model.continue_from(start)
                self._adapt_start(model, own)
            members.append(model)
        if fresh is not None:
            seed_everything(fresh)

        if vectorized:
            # Fail fast, before any training or candidate setup, with a
            # model-aware message (BatchNorm / retrieval models are ineligible).
            from masamlp.core.ensemble import check_vectorizable

            check_vectorizable(members[0], self.model)

        plan = None if vectorized else resolve_device_plan(self.device, self.n_ens)
        if plan is not None and objective.torch_modules():
            warn(
                "objectives with torch modules share state across members and "
                "cannot train sharded; training sequentially on one device",
            )
            plan = None

        if hasattr(members[0], "set_candidates"):
            # Retrieval models (TabR/ModernNCA) keep the training set as their
            # retrieval corpus. ``candidate_budget`` bounds that corpus with a
            # seeded, class-stratified subsample — and subsamples the aligned
            # training rows with it so each row's self-exclusion index stays
            # valid — to fix modernnca OOM / tabr superlinearity at scale.
            cand_idx = self._candidate_corpus_index(y_enc, train.weight)
            if cand_idx is not None:
                if checkpoint_dir is not None and self.random_state is None:
                    raise ValueError(
                        "checkpoint_dir with candidate_budget needs a random_state: without "
                        "one, every call draws other candidates and none can continue"
                    )
                train = train.slice(torch.from_numpy(cand_idx))
                y_enc = y_enc[cand_idx]
            rows = torch.arange(n_rows)
            if cand_idx is not None:
                rows = torch.full((n_rows,), -1)
                rows[cand_idx] = torch.arange(len(cand_idx))
            whole = torch.from_numpy(x_num), torch.from_numpy(x_cat)
            for es in eval_sets:
                if all(map(torch.equal, (es.data.x_num, es.data.x_cat), whole)):
                    es.rows = rows  # the training table: no row may read its own label
            cand_y = corpus_target(y_enc)
            if plan is None:  # one copy on the device, for all members and for the batches
                device = resolve_device(self.device)
                train, cand_y = train.to(device), cand_y.to(device)
            for model in members:
                model.set_candidates(train.x_num, train.x_cat, cand_y, train.weight)

        batch_size = self.batch_size
        if splits and batch_size == "auto":  # one answer for sides that differ by a row
            smallest = min(len(rows) for rows, _ in splits)
            full = smallest <= TrainerConfig.full_batch_threshold
            batch_size = None if full else TrainerConfig.default_batch_size

        def member_config(
            member: int,
            seed: int | None,
            device: str | torch.device | None = None,
            seed_scope: str = "global",
        ) -> TrainerConfig:
            override = overrides[member]
            stop = override.get("stop_epoch", self.stop_epoch)
            return TrainerConfig(
                n_epochs=self.n_epochs,
                stop_epoch=stop,
                batch_size=batch_size,
                eval_batch_size=self.eval_batch_size,
                learning_rate=override.get("learning_rate", self.learning_rate),
                weight_decay=override.get("weight_decay", self.weight_decay),
                optimizer=self.optimizer,
                optimizer_fused=self.optimizer_fused,
                betas=self.optimizer_betas,
                lr_scheduler=self.lr_scheduler,
                weight_decay_schedule=self.weight_decay_schedule,
                weight_decay_mode=self.weight_decay_mode,
                param_factors=self.param_factors,
                label_smoothing_schedule=self.label_smoothing_schedule,
                drop_last=self.drop_last,
                share_training_batches=self.share_training_batches,
                batch_transform=self.batch_transform,
                grad_clip=self.grad_clip,
                ema_decay=self.ema_decay,
                ema_debias=self.ema_debias,
                device=self.device if device is None else device,
                amp=self.amp,
                amp_predict=self.amp_predict,
                xla_fuse_steps=self.xla_fuse_steps,
                compile=self.compile,
                early_stopping_rounds=patience,
                snapshots=as_list(self.snapshots),  # members are compared by their settings
                refit_epochs=None if refit_weights is None else tuple(
                    e for e in refit_weights[member] if e != stop
                ),
                eval_every=self.eval_every,
                random_state=seed,
                seed_scope=seed_scope,
                verbose=self.verbose,
                n_threads=self.n_threads,
            )

        inverse = self._inverse_target()
        tolerate = getattr(self, "_tolerate_divergence", False)
        checkpoints: list[Any] = [None] * self.n_ens
        if checkpoint_dir is not None:
            from masamlp import __version__

            settings = {k: v for k, v in self.get_params(deep=False).items()
                        if k not in NEUTRAL_PARAMS}
            if refit_weights is not None:
                settings["refit_epochs"] = [sorted(w) for w in refit_weights]
            names = [metric.name for metric in metrics]
            if isinstance(self.eval_metric, list | tuple):
                settings["eval_metric"] = {
                    name if names.count(name) == 1 else f"{name}.{i}": metric
                    for i, (name, metric) in enumerate(zip(names, self.eval_metric, strict=True))
                }
            if self.param_factors:  # the first match wins, so the order counts
                settings["param_factors"] = list(self.param_factors.items())
            arrays = [train.x_num, train.x_cat, train.y, train.weight]
            if not is_classifier(self):  # train.y has no unit, unlike the metrics
                arrays.append(np.asarray(y_arr, dtype=np.float64))
            if splits:
                arrays.append(folds)
            else:
                settings.pop("validation_folds", None)  # existing checkpoints
            for es in eval_sets:
                arrays += [es.data.x_num, es.data.x_cat, es.y_metric]
                if es.weight is not None:
                    arrays.append(es.weight)
            begins = None if init_model is None else [
                list(state_now(model).items()) for model in init_model.models_
            ]
            mark = fingerprint(
                {"masamlp version": __version__, "class": type(self), "tolerate": tolerate,
                 "ple_bins": ple_bins, **settings,
                 "init_model": begins,
                 # Options that name columns, as the positions they stand for.
                 "resolved": member_model_params,
                 "metric names": names},  # the saved history uses them
                arrays,
                trained=[p for module in objective.torch_modules()
                         for p in module.parameters() if p.requires_grad],
            )
            del begins
            folder = Path(checkpoint_dir).absolute()  # a callback may change the directory
            checkpoints = [
                FitCheckpoint(folder / f"member{i:03d}.pt", mark, checkpoint_ignore)
                for i in range(self.n_ens)
            ]
        results: list[Any] = [None] * self.n_ens
        groups = [[member] for member in range(self.n_ens)]
        train_rows = [torch.from_numpy(rows) for rows, _ in splits]
        if vectorized:
            groups = self._vectorized_groups(member_model_params)
        if checkpoint_dir is not None and len(groups) > 1:
            for group in groups:  # one of another fit is an error before any member trains
                checkpoints[group[0]].load()

        def config_for(i: int) -> TrainerConfig:
            if plan is not None:
                return member_config(i, seeds[i], device=plan[i], seed_scope="device")
            return member_config(i, seeds[i])

        def fit_one(i: int) -> None:
            results[i] = fit_member(
                members[i],
                objectives[i],
                train.slice(train_rows[i]) if splits else train,
                [eval_sets[i]] if splits else eval_sets,
                metrics,
                config_for(i),
                inverse,
                tolerate_divergence=tolerate,
                checkpoint=checkpoints[i],
                on_epoch=epoch_hook(callbacks, [i]),
            )

        start_member = 0
        if alternatives:
            # Finish (or restore) the first search before dispatching the other members.
            members[0].scalers = scalers
            fit_one(0)
            winner = 0 if results[0].diverged else members[0].scaler_index()
            members[0].scalers = ()
            pre = preprocessors[winner]
            start_member = 1
            if self.n_ens > 1:
                for data in [train, *(es.data for es in eval_sets)]:
                    data.x_num = data.x_num.chunk(len(scalers), dim=1)[winner].contiguous()

        if vectorized:
            from masamlp.core.ensemble import fit_vectorized

            if shared_epoch and len(groups) > 1:
                raise ValueError(
                    "epoch_selection='ensemble' needs members with the same network graph and "
                    "no smaller ens_chunk_size, so that all of them train together"
                )
            seed = self.random_state
            batch_seed = int(torch.randint(2**63 - 1, ())) if seed is None else index(seed)
            for group in groups:
                fitted = fit_vectorized(
                    [members[i] for i in group],
                    [objectives[i] for i in group],
                    train,
                    [eval_sets[i] for i in group] if splits else eval_sets,
                    metrics,
                    # Every group shuffles alike, but draws its own dropout masks.
                    [member_config(i, None if seed is None else seed + group[0]) for i in group],
                    inverse,
                    tolerate_divergence=tolerate,
                    checkpoint=checkpoints[group[0]],
                    on_epoch=epoch_hook(callbacks, group),
                    shared_epoch=shared_epoch,
                    batch_seed=batch_seed,
                    train_rows=[train_rows[i] for i in group] if splits else None,
                )
                for i, result in zip(group, fitted, strict=True):
                    results[i] = result
        elif plan is not None:
            # Multiple GPUs detected: shard members across them, one
            # worker thread per device (see core/parallel.py).
            from masamlp.core.parallel import fit_members_sharded

            remaining = range(start_member, self.n_ens)
            results[start_member:] = fit_members_sharded(
                members[start_member:],
                objectives[start_member:],
                train,
                eval_sets,
                metrics,
                [config_for(i) for i in remaining],
                plan[start_member:],
                inverse,
                tolerate_divergence=tolerate,
                checkpoints=checkpoints[start_member:],
                hooks=[epoch_hook(callbacks, [i]) for i in remaining],
                train_rows=train_rows or None,
            )
        else:
            for i in range(start_member, self.n_ens):
                fit_one(i)
        if all(result.diverged for result in results):
            raise NonFiniteError(
                "Training loss became non-finite for every member; try a lower learning_rate. "
                "If training used float16, try amp=False"
            )

        ended = [i for i, r in enumerate(results) if r.diverged_at is not None and not r.diverged]
        if ended:
            who = f" of the members {ended}" if self.n_ens > 1 else ""
            at, best = (
                ", ".join(str(getattr(results[i], name)) for i in ended)
                for name in ("diverged_at", "best_iteration")
            )
            warn(
                f"the training{who} diverged at epoch {at}: the loss or the predictions were not "
                f"finite. The best epoch before, {best}, is kept and takes part in the "
                "predictions, also if it is a bad one: see best_scores_ of the fitted estimator. "
                "Try a lower learning_rate or grad_clip. "
                "If training used float16, try amp=False",
                each=True,
            )

        if init_model is not None and len(init_model.models_) == 1:
            start = init_model.models_[0]
            copies = [i for i, member in enumerate(members)
                      if any(_same_training(start, member, other) for other in members[:i])]
            if copies:
                warn(
                    f"members {copies} are copies of earlier ones: they started from the same "
                    "weights of init_model, and nothing in their training differed. Dropout, "
                    "ens_mode='loop' with minibatches, member_params or an init_model with "
                    "n_ens members makes them differ",
                )

        if watched is not None and not selects_epoch:
            _warn_of_a_worse_last_epoch(results, eval_sets[watched].name, metrics[0])
        elif (watched is None and not splits and is_classifier(self)
              and not self._uses_soft_targets_
              and type(objective) in (BinaryLogistic, MulticlassSoftmax)
              and not is_solved(self.model) and not reads_tokens(self.model)
              and not hasattr(members[0], "set_candidates")):
            # A fixed stop_epoch (including a refit) sets best_iteration too.
            losses = [r.last_loss for r, obj in zip(results, objectives, strict=True)
                      if not r.diverged and r.best_iteration is None and not obj.label_smoothing]
            if losses:
                _warn_of_memorization(losses, y_enc, weight)

        weights, others = refit_weights, None
        if refit_weights is not None:
            others = []
            for model, result in zip(members, results, strict=True):
                others.append(networks(model, result.kept))
                result.kept = None
        elif self.snapshots is not None:
            weights, others = self._mix_epochs(
                members, results, objective, eval_sets if splits else [eval_sets[0]] * self.n_ens,
                metrics[0], inverse
            )

        self.snapshot_weights_, self._snapshot_models = weights, others
        self.preprocessor_ = pre
        self.models_ = members
        self.model_ = members[0]
        self.resolved_model_params_ = resolved_params
        self.objective_ = objective
        self.transform_name_ = objective.transform_name
        self.out_dim_ = out_dim
        self.n_features_in_ = pre.n_features_in_
        self.feature_names_in_ = np.asarray(pre.feature_names_in_, dtype=object)
        self.resolved_member_model_params_ = member_model_params
        self.dropped_params_: list[str] = []
        self.used_init_model_ = init_model is not None
        self.used_sample_weight_ = sample_weight is not None
        self.used_ple_bins_ = ple_bins is not None
        self.batch_size_ = self.batch_size
        if all(result.full_batch for result in results if not result.diverged):
            self.batch_size_ = None  # refit makes one step per epoch too, on more rows
        elif self.batch_size == "auto":
            self.batch_size_ = TrainerConfig.default_batch_size
        self.ens_groups_ = groups
        self._member_results = results
        self._eval_rows = eval_sets[0].rows if eval_sets else None
        self.member_evals_results_ = [result.evals_result for result in results]
        self.best_iterations_ = [result.best_iteration for result in results]
        self.best_scores_ = [result.best_score for result in results]
        self.diverged_at_ = [result.diverged_at for result in results]
        # The unsuffixed attributes describe the first member.
        self.evals_result_ = self.member_evals_results_[0]
        self.best_iteration_ = self.best_iterations_[0]
        self.best_score_ = self.best_scores_[0]
        if splits:
            from masamlp.crossfit import _mean_of_folds

            parts = []
            for nets, valid in zip(self._mixtures(), eval_sets, strict=True):
                pred = sum(
                    w * self._predict_valid(net, valid, objective).astype(np.float64)
                    for net, w in nets
                ).astype(np.float32)
                if is_classifier(self) and pred.ndim == 1:
                    pred = np.stack([1 - pred, pred], axis=1)
                parts.append(inverse(pred) if inverse else pred)
            self.oof_prediction_ = _mean_of_folds(parts, splits, n_rows)
            self.validation_folds_ = folds
        else:
            vars(self).pop("validation_folds_", None)
            vars(self).pop("oof_prediction_", None)
        unwatched = watched is None and not splits and all(
            r.best_iteration is None and np.isfinite(r.last_loss) for r in results if not r.diverged
        )
        self._learn_from_training_rows(X, y_arr, weight, unwatched=unwatched)
        return self

    def _predict_valid(
        self, model: torch.nn.Module, valid: EvalSet, objective: BaseObjective
    ) -> np.ndarray:
        return predict_transformed(
            model, valid.data, lambda raw: apply_transform(raw, objective.transform_name),
            self.eval_batch_size,
            autocast_dtype=resolve_predict_amp(self.amp_predict, module_device(model)),
            rows=valid.rows,
        )

    def _snapshot_scoring(self, valid, objective, metric, inverse, count):
        predict = partial(self._predict_valid, valid=valid, objective=objective)

        def score(pred: np.ndarray) -> float:
            return evaluate_metric(
                metric, valid.y_metric, inverse(pred) if inverse else pred, valid.weight
            )

        return predict, score

    def _mix_epochs(
        self,
        members: list[torch.nn.Module],
        results: list[TrainResult],
        objective: BaseObjective,
        validation: list[EvalSet],
        metric: BaseMetric,
        inverse: Callable[[np.ndarray], np.ndarray] | None,
    ) -> tuple[list[dict[int, float]], list[dict[int, torch.nn.Module]]]:
        """The epochs that ``snapshots`` mixes for each member, chosen on what ``predict``
        returns for ``valid``. The fit can have scored other predictions: model="gpt" with
        fewer column orders, a vectorized one without ``amp_predict``."""

        mixtures = []
        for model, result, valid in zip(members, results, validation, strict=True):
            mixture = {}, {}  # of a member that diverged at once
            if result.kept is not None and result.best_iteration is not None:
                predict, score = self._snapshot_scoring(
                    valid, objective, metric, inverse, len(result.kept) + 1
                )
                mixture = mix_epochs(
                    model, result.best_iteration + 1, result.kept, predict, score, metric.minimize
                )
            result.kept = None
            mixtures.append(mixture)
        weights, networks = map(list, zip(*mixtures, strict=True))
        return weights, networks

    def refit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        ple_bins: dict[str, Any] | None = None,
        init_model: BaseMasaModel | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        checkpoint_ignore: Sequence[str] = (),
    ) -> BaseMasaModel:
        """Train a copy on all given rows, with the epochs or xRFM settings chosen by ``fit``.

        For xRFM the copy repeats each member's metric updates and final solve with
        the chosen scaler, without searching again. Classes fit a new calibration.

        Each member stops at its best epoch. With ``snapshots``, it repeats its
        mixture with the same weights and stops at the last epoch in it.
        ``models_`` and ``best_iterations_`` then refer to those last epochs.
        Set ``snapshots=None`` on the original fit before refitting for the best epoch alone.

        The copy keeps the seeds and schedules. It uses no ``eval_set`` and
        leaves no rows to score it. ``batch_size="auto"`` keeps the size from the original
        fit, and a fit that made one step per epoch, all rows in one batch, is refit
        that way. Otherwise more rows mean more optimizer steps per epoch. The other
        arguments of ``fit`` have to be given again, such as ``sample_weight``.
        """
        check_is_fitted(self, "models_")
        weights = getattr(self, "snapshot_weights_", None) if self.snapshots is not None else None
        if self.snapshots is not None and weights is None:
            raise ValueError(
                "this model was fitted without snapshots. To choose weights, fit again with "
                "snapshots and validation rows. To repeat the best epoch alone, set "
                "snapshots=None before refit"
            )
        best = getattr(self, "best_iterations_", None)
        if best is None:  # fitted before 0.16
            if self.n_ens > 1:
                raise ValueError(
                    "this ensemble was fitted by masamlp < 0.16, which kept the best epoch "
                    "of its first member only; fit it again before refit"
                )
            best = [self.best_iteration_]
        if len(best) != self.n_ens:
            raise ValueError(
                f"this model was fitted with n_ens={len(best)}, and it is {self.n_ens} now: set "
                "it back, or fit again"
            )
        if (self.model == "xrfm") != hasattr(self.models_[0], "refit_params"):
            raise ValueError("this model was fitted as another model; fit it again before refit")
        if self.model != "xrfm" and any(epoch is None for epoch in best):
            if is_solved(self.model):
                raise ValueError(
                    f"{self.model!r} has no epochs to repeat: for a model of all rows, "
                    "fit a new one on them"
                )
            raise ValueError(
                "refit needs a best epoch: fit with eval_set and restore_best=True "
                "or early_stopping_rounds"
            )
        if getattr(self, "used_init_model_", False) and init_model is None:
            raise ValueError("this model was fitted from an init_model; pass it to refit too")
        if getattr(self, "used_sample_weight_", False) and sample_weight is None:
            warn(
                "this model was fitted with a sample_weight, which refit does not repeat: pass "
                "the weights of these rows to it too",
            )
        if getattr(self, "used_ple_bins_", False) and ple_bins is None:
            warn(
                "this model was fitted with ple_bins, which refit does not repeat: without them "
                "it takes quantiles of the new rows"
            )
        missing = [name for name in self._missing_params() if name != "eval_metric"]
        if missing:
            raise ValueError(
                f"{missing} could not be saved with this model; set them again with "
                "set_params before refit"
            )
        ended = {i: at for i, at in enumerate(getattr(self, "diverged_at_", None) or ())
                 if at is not None}
        if ended:
            who = f" of the members {list(ended)}" if self.n_ens > 1 else ""
            until = "the best epoch before" if weights is None else "the last epoch in the mixture"
            warn(
                f"the training{who} diverged at epoch {', '.join(map(str, ended.values()))} of "
                f"the fit. The refit trains until {until}, with more steps if there "
                "are more rows, so it may diverge as well, or end just before. Better fit again "
                "with a lower learning_rate or grad_clip. "
                "If training used float16, try amp=False",
                each=True,
            )
        copied = clone(self).set_params(
            early_stopping_rounds=None,
            restore_best=False,
            **self._refit_params(),
        )
        # A subclass need not list these among its arguments.
        copied.validation_fraction = None
        copied.snapshots = copy.deepcopy(self.snapshots)
        if weights is not None:
            copied._refit_weights = copy.deepcopy(weights)
        if hasattr(copied, "validation_folds"):
            copied.validation_folds = None
        members = copied.member_params or [{} for _ in range(self.n_ens)]
        if self.model == "xrfm":
            copied.numeric_scaler = self.preprocessor_.numeric_scaler
            for member, model in zip(members, self.models_, strict=True):
                member["model_params"] = {**(member.get("model_params") or {}),
                                          **copy.deepcopy(model.refit_params())}
            if self.n_ens == 1 and self.member_params is None:
                copied.model_params = {**(copied.model_params or {}), **members[0]["model_params"]}
            else:
                copied.member_params = members
        else:
            stops = [max(w) for w in weights] if weights is not None else [e + 1 for e in best]
            if self.n_ens == 1 and self.member_params is None:
                copied.set_params(stop_epoch=stops[0])
            else:
                copied.set_params(stop_epoch=None, member_params=[
                    {**member, "stop_epoch": stop}
                    for member, stop in zip(members, stops, strict=True)
                ])
        start = {} if init_model is None else {"init_model": init_model}
        try:
            return copied.fit(
                X, y, sample_weight, ple_bins=ple_bins, checkpoint_dir=checkpoint_dir,
                checkpoint_ignore=checkpoint_ignore, **start,
            )
        except NonFiniteError as err:
            raise NonFiniteError(
                f"{err}. The refit repeats the settings that the first fit chose: fit a new model "
                "on these rows to search again" if self.model == "xrfm" else
                f"{err}. The best epochs belong to the settings of the fit: after a change, fit "
                "again before the refit"
            ) from err

    def _refit_params(self) -> dict[str, Any]:
        """What ``fit`` chose from the number of its rows and :meth:`refit` keeps."""
        return {"batch_size": getattr(self, "batch_size_", self.batch_size)}

    def _adapt_start(self, model: torch.nn.Module, train: TabularData) -> None:
        """Hook: change what ``model`` got from an ``init_model`` before it trains."""

    def _check_init_model(self, init_model: Any) -> None:
        """What the weights of ``init_model`` need in order to mean the same here."""
        if not isinstance(init_model, BaseMasaModel) or any(
            hasattr(init_model, name) != hasattr(self, name)
            for name in ("class_weight", "n_intervals")  # each belongs to one kind
        ):
            raise TypeError(
                f"init_model must be a fitted {type(self).__name__}, got {init_model!r:.80}"
            )
        if not hasattr(init_model, "models_"):
            raise ValueError("init_model must be fitted")
        ours, theirs = (  # as lists: saving a model turns tuples into lists
            {name: as_list(getattr(est, name)) for name in INIT_MODEL_PARAMS}
            for est in (self, init_model)
        )
        other = [name for name in INIT_MODEL_PARAMS if ours[name] != theirs[name]]
        if other:
            raise ValueError(f"init_model was fitted with other values of {other}")
        if len(init_model.models_) not in (1, self.n_ens):
            raise ValueError(
                f"init_model has {len(init_model.models_)} members; n_ens={self.n_ens} needs "
                "as many, or one"
            )

    def _check_skip_rate(self, model: torch.nn.Module, params: dict[str, Any]) -> None:
        """A registered function may pass its params to a network that nobody knows here."""
        given = any(
            "linear_skip_lr_factor" in own for own in (params, *params.values())
            if isinstance(own, dict)
        )
        rate = self.linear_skip_lr_factor
        if (
            rate != 1.0 and not given and getattr(model, "skip_weight", None) is not None
            and getattr(model, "linear_skip_lr_factor", rate) != rate
        ):
            raise ValueError(
                f"linear_skip_lr_factor={rate} does not reach the linear skip of model="
                f"{self.model!r}; set it in model_params, next to linear_skip_idx"
            )

    def _check_init_network(self, init_model: BaseMasaModel, params: list[dict[str, Any]]) -> None:
        """Weights of the same shape may still belong to other columns or functions."""
        options = {  # as the estimator calls them
            "num_embedding_idx": "num_embedding_cols",
            "linear_skip_idx": "linear_skip_cols",
            "_reliability_idx": "reliability_cols",
        }
        fitted = getattr(init_model, "resolved_member_model_params_", None)
        fitted = fitted or [init_model.resolved_model_params_]  # fitted before 0.16
        for member, own in enumerate(params):
            ours = network_params(self.model, own)
            theirs = network_params(self.model, fitted[member % len(fitted)])
            start = init_model.models_[member % len(init_model.models_)]
            if ours != theirs and isinstance(start, RealMLPNet):  # maybe pickled before 0.17
                from masamlp.core.serialization import former_meaning

                then = copy.deepcopy(fitted[member % len(fitted)])
                former_meaning(then, start.state_dict())
                theirs = network_params(self.model, then)
            other = [options.get(name, name) for name in sorted(ours.keys() | theirs.keys())
                     if ours.get(name) != theirs.get(name)]
            if other:
                raise ValueError(
                    f"init_model has another network: it was fitted with other values of {other}"
                )

    def _missing_params(self) -> list[str]:
        """Parameters that ``save_model`` dropped and nobody has set again."""
        dropped = getattr(self, "dropped_params_", [])
        defaults = type(self)().get_params(deep=False) if dropped else {}
        return [name for name in dropped if getattr(self, name) is defaults[name]]

    def _check_generative(self, objective: BaseObjective) -> None:
        """Generative models have their own loss, so nothing may reshape the one on y."""
        if self.objective is not None:
            raise ValueError(f"model={self.model!r} has a loss of its own: it needs objective=None")
        if getattr(self, "_uses_soft_targets_", False):
            raise ValueError(f"model={self.model!r} does not support soft targets")
        if self.num_embedding is not None:
            raise ValueError(f"num_embedding does not apply to model={self.model!r}")
        smoothing = [getattr(objective, "label_smoothing", 0.0)]
        smoothing += [m.get("label_smoothing", 0.0) for m in self.member_params or []]
        if any(smoothing):
            raise ValueError(f"label_smoothing does not apply to model={self.model!r}")

    def _check_solved(self, objective: BaseObjective, init_model: BaseMasaModel | None) -> None:
        """Solved models have a fixed loss and no training that could be changed."""
        if type(objective) not in (SquaredError, BinaryLogistic, MulticlassSoftmax):
            raise ValueError(
                f"model={self.model!r} is solved for least squares: it needs "
                "objective='squared_error' or the default classification objective, "
                f"got {objective.name!r}"
            )
        smoothing = [getattr(objective, "label_smoothing", 0.0)]
        smoothing += [m.get("label_smoothing", 0.0) for m in self.member_params or []]
        given = {
            "label_smoothing": any(smoothing),
            "batch_transform": self.batch_transform is not None,
            "param_factors": bool(self.param_factors),
            "ema_decay": self.ema_decay is not None,
            "snapshots": self.snapshots is not None,
            "validation_fraction": self.validation_fraction is not None,
            "init_model": init_model is not None,
        }
        unused = [name for name, value in given.items() if value]
        if unused:
            raise ValueError(
                f"{unused} do not apply to model={self.model!r}, which is solved, not trained"
            )

    def _member_overrides(self, objective: BaseObjective) -> list[dict[str, Any]]:
        """Validated ``member_params``, one (possibly empty) dict per member."""
        if self.member_params is None:
            return [{} for _ in range(self.n_ens)]
        if len(self.member_params) != self.n_ens:
            raise ValueError(
                f"member_params has {len(self.member_params)} entries for n_ens={self.n_ens}; "
                "it needs one dict per member"
            )
        overrides = []
        for member in self.member_params:
            if not isinstance(member, dict):
                raise ValueError(f"member_params entries must be dicts, got {member!r}")
            unknown = sorted(set(member) - set(MEMBER_PARAM_KEYS))
            if unknown:
                raise ValueError(
                    f"member_params cannot set {unknown}; it accepts {list(MEMBER_PARAM_KEYS)} "
                    "(architecture settings go inside model_params)"
                )
            if "label_smoothing" in member:
                if not hasattr(objective, "label_smoothing"):
                    raise ValueError("label_smoothing needs a built-in classification objective")
                if not 0.0 <= member["label_smoothing"] < 1.0:
                    raise ValueError("label_smoothing must be in [0, 1)")
            resolve_epoch_count(self.n_epochs, member.get("stop_epoch", self.stop_epoch))
            overrides.append(dict(member))
        return overrides

    def _vectorized_groups(self, member_model_params: list[dict[str, Any]]) -> list[list[int]]:
        """Members that can train in one vmapped pass, split into chunks."""
        chunk = self.ens_chunk_size
        if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, int)
                                  or chunk < 1):
            raise ValueError(f"ens_chunk_size must be None or a positive int, got {chunk!r}")
        by_graph: dict[str, list[int]] = {}
        for i, params in enumerate(member_model_params):
            by_graph.setdefault(graph_key(self.model, params), []).append(i)
        return [
            group[start:start + (chunk or len(group))]
            for group in by_graph.values()
            for start in range(0, len(group), chunk or len(group))
        ]

    def _resolve_metrics(self, objective: BaseObjective) -> list[BaseMetric]:
        spec = self.eval_metric
        if spec is None:
            return [self._default_metric(objective)]
        items = spec if isinstance(spec, list | tuple) else [spec]
        metrics: list[BaseMetric] = []
        for item in items:
            if isinstance(item, str):
                metrics.append(self._get_metric(item))
            elif isinstance(item, BaseMetric):
                metrics.append(item)
            elif callable(item):
                metrics.append(make_metric(item))
            else:
                raise TypeError(
                    f"eval_metric entries must be str/BaseMetric/callable, got {item!r}"
                )
        return metrics

    def _fold_count(self, eval_set: Any, checkpoint_dir: str | os.PathLike | None) -> int | None:
        k = getattr(self, "validation_folds", None)
        if k is None:
            return None
        if not isinstance(k, int) or k < 2:
            raise ValueError("validation_folds must be an integer of at least 2 or None")
        if isinstance(self.n_ens, int) and (self.n_ens < k or self.n_ens % k):
            raise ValueError("set n_ens to a positive multiple of validation_folds")
        if self.validation_fraction is not None:
            raise ValueError("choose either validation_fraction or validation_folds")
        if eval_set:
            return None
        if not self._selects_epoch():
            warn("validation_folds holds out nothing: only early_stopping_rounds, "
                 "restore_best and snapshots use validation rows")
            return None
        if self.epoch_selection == "ensemble":
            raise ValueError("validation_folds needs epoch_selection='member'")
        if is_solved(self.model):
            raise ValueError(f"model={self.model!r} cannot use validation_folds; use cross_fit")
        if checkpoint_dir is not None and self.random_state is None:
            raise ValueError("checkpoint_dir with validation_folds needs a random_state")
        return k

    def _check_validation_fraction(self) -> None:
        fraction = self.validation_fraction
        if fraction is not None and (not isinstance(fraction, Real) or not 0 < fraction < 1):
            raise ValueError(
                f"validation_fraction must be a number between 0 and 1, got {fraction!r}"
            )

    def _held_out_weights(self, sample_weight: Any) -> np.ndarray | None:
        """Keep metric precision and decide once for all folds and scores of this fit."""
        if sample_weight is None or not (is_classifier(self) or is_regressor(self)):
            return None
        w = np.array(sample_weight, dtype=np.float64).reshape(-1)
        positive = w[w > 0]
        if np.all(positive == positive[0]):
            return None
        if name := self._metric_without_weight():
            warn(f"eval_metric {name!r}: held-out rows are scored without weights for all "
                 "metrics. Add an optional sample_weight=None argument to the metric")
            return None
        return w

    def _metric_without_weight(self) -> str | None:
        """The name of a metric of the user's own that takes no weights."""
        spec = self.eval_metric
        for metric in spec if isinstance(spec, list | tuple) else [spec]:
            if callable(metric) and not accepts_weight(metric):
                return getattr(metric, "name", getattr(metric, "__name__", "custom_metric"))
        return None

    def _hold_out(
        self, X: Any, y: np.ndarray, sample_weight: Any, init_model: BaseMasaModel | None = None
    ) -> tuple[Any, np.ndarray, np.ndarray | None, list[tuple[Any, ...]]]:
        """The training rows and an ``eval_set`` of ``validation_fraction`` of them."""
        check_consistent_length(len(X), y)
        weight = as_sample_weight(sample_weight, len(y))
        train, held = self._hold_out_indices(y, weight)
        if isinstance(X, pd.DataFrame):
            take = X.iloc
        else:
            take = _as_the_preprocessing_reads(X, init_model)
        we = _score_weight(self._held_out_weights(sample_weight), held)
        pair = (take[held], y[held])
        return (
            take[train], y[train], None if weight is None else weight[train],
            [pair if we is None else (*pair, we)],
        )

    def _hold_out_indices(self, y, weight):
        fraction = self.validation_fraction
        # A row without weight has no say in the choice of the epoch either.
        rows = np.arange(len(y)) if weight is None else np.flatnonzero(weight > 0)
        labels = self._strata(y[rows])
        if is_classifier(self):
            labels = y[rows]
            if labels.ndim != 1 or (
                np.issubdtype(y.dtype, np.floating) and np.any(labels != np.floor(labels))
            ):
                raise ValueError(
                    "validation_fraction needs a vector of hard class labels; pass "
                    "eval_set=[(X_val, y_val)] with soft targets"
                )
        n_train, n_classes = len(rows) - int(np.ceil(fraction * len(rows))), len(np.unique(labels))
        if n_train < n_classes:
            raise ValueError(
                f"validation_fraction={fraction} leaves {n_train} row(s) to train on, which "
                f"is too few for {n_classes} classes"
            )
        kept = _stratified_draw(rows, labels, n_train, self.random_state, spare_one=True)
        held = np.setdiff1d(rows, kept)
        train = np.setdiff1d(np.arange(len(y)), held)
        return train, held

    def _candidate_corpus_index(
        self, y_enc: np.ndarray, weight: torch.Tensor | None
    ) -> np.ndarray | None:
        """Seeded corpus subsample (class-stratified for classification) for
        retrieval models, or ``None`` when ``candidate_budget`` imposes no
        bound. Only for ``tabr``/``modernnca``/``gnn``; ignored otherwise."""
        budget, n_rows = self.candidate_budget, len(y_enc)
        if budget is None or n_rows <= budget:
            return None
        if not isinstance(budget, int) or budget < 1:
            raise ValueError(f"candidate_budget must be a positive int, got {budget!r}")
        from sklearn.model_selection import train_test_split

        rows = np.arange(n_rows)
        if weight is not None:  # a row without weight teaches nothing
            rows = np.flatnonzero(weight.numpy() > 0)
            if len(rows) <= budget:
                return rows
        stratify = y_enc[rows] if hasattr(self, "classes_") else None
        if stratify is not None:
            counts = np.unique(stratify, return_counts=True)[1]
            # train_test_split wants two rows of a class, and one of each class left over.
            if budget >= len(counts) and (
                counts.min() == 1 or len(rows) - budget < len(counts)
            ):
                return _stratified_draw(rows, stratify, budget, self.random_state)
        idx, _ = train_test_split(
            rows,
            train_size=budget,
            random_state=self.random_state,
            stratify=stratify,
        )
        return np.sort(idx)

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _check_fitted(self) -> None:
        if not hasattr(self, "model_"):
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet; call fit first"
            )

    def _member_predictions(
        self,
        X: Any,
        transform: Callable[[torch.Tensor], torch.Tensor],
        rows: torch.Tensor | None = None,
    ) -> list[np.ndarray]:
        """One array per fitted outer-ensemble member, order preserved. ``transform`` maps
        raw outputs to what the caller wants — ``apply_transform`` for averaged
        predictions, ``transform_members`` for the per-member API. ``snapshots`` average
        what it returns."""
        self._check_fitted()
        check_rows(X)
        mixtures = self._mixtures()
        networks = [network for nets in mixtures for network, _ in nets]
        x_num, x_cat = self.preprocessor_.transform(X)
        data = TabularData(torch.from_numpy(x_num), torch.from_numpy(x_cat))
        preds = iter(self._network_predictions(networks, data, transform, rows))

        def mean(weights: list[float]) -> np.ndarray:
            # In float64: three probabilities near 1 can add up to more than 1 in float32.
            total = sum(weight * next(preds).astype(np.float64) for weight in weights)
            return total.astype(np.float32)

        return [
            next(preds) if len(nets) == 1 else mean([weight for _, weight in nets])
            for nets in mixtures
        ]

    def _mixtures(self) -> list[list[tuple[torch.nn.Module, float]]]:
        """The networks and weights for each member, in the order of its mixture."""
        members = getattr(self, "models_", None) or [self.model_]
        if getattr(self, "snapshot_weights_", None) is None:
            return [[(model, 1.0)] for model in members]
        return [  # a member that diverged at once has no weights
            [(others.get(epoch, model), weight) for epoch, weight in weights.items()]
            or [(model, 1.0)]
            for model, others, weights in zip(
                members, self._snapshot_models, self.snapshot_weights_, strict=True
            )
        ]

    def _network_predictions(
        self,
        networks: list[torch.nn.Module],
        data: TabularData,
        transform: Callable[[torch.Tensor], torch.Tensor],
        rows: torch.Tensor | None,
    ) -> list[np.ndarray]:
        """Run every network over the encoded rows, batched, on its prediction device."""
        member_cuda = {d for m in networks if (d := module_device(m)).type == "cuda"}
        if (
            isinstance(self.device, str)
            and self.device in ("auto", "cuda")
            and len(member_cuda) > 1
        ):
            # Members are still sharded from a multi-GPU fit: predict on
            # their resident devices instead of dragging them onto one.
            # (An explicit device, e.g. "cpu", takes the branch below.)
            from masamlp.core.parallel import predict_members_grouped

            return predict_members_grouped(
                networks,
                data,
                transform,
                self.eval_batch_size,
                amp_predict=self.amp_predict,
                rows=rows,
            )
        device = resolve_device(self.device)
        if device.index is None and device.type == "cuda":
            device = torch.device("cuda", torch.cuda.current_device())
        elif device.index is None and device.type == "mps":
            device = torch.device("mps", 0)
        autocast_dtype = resolve_predict_amp(self.amp_predict, device)
        preds = []
        if any(module_device(model) != device for model in networks):
            move_corpus(networks, device)
        # See Trainer.fit.
        on_cpu = device.type == "cpu" or (is_solved(self.model) and device.type != "cuda")
        with preserve_threads(self.n_threads if on_cpu else None):
            for model in networks:
                if module_device(model) != device:
                    # Skipping the no-op move keeps the retrieval models'
                    # eval cache alive across predict calls (.to() always
                    # runs _apply, which invalidates it).
                    model.to(device)
                preds.append(
                    predict_transformed(
                        model,
                        data,
                        transform,
                        self.eval_batch_size,
                        autocast_dtype=autocast_dtype,
                        rows=rows,
                    )
                )
        return preds

    def _member_averages(
        self, X: Any, rows: torch.Tensor | None = None
    ) -> tuple[list[np.ndarray], list[int]]:
        """The prediction of every outer member, averaged over its ``k`` inner ones,
        and its weight in the ensemble: ``k``, or 1 if all have the same ``k``. ``rows``
        as in ``EvalSet``."""
        self._check_fitted()
        name = self.transform_name_

        def transform(raw: torch.Tensor) -> torch.Tensor:
            # Only the shape of the output tells k, so it travels as a last column.
            pred = apply_transform(raw, name).float()
            k = raw.shape[1] if raw.ndim == 3 else 1
            return torch.cat([pred, pred.new_full((len(pred), 1), k)], dim=1)

        preds = self._member_predictions(X, transform, rows)
        weights = [round(float(pred[0, -1])) for pred in preds]  # snapshots average k too
        if len(set(weights)) == 1:
            weights = [1] * len(weights)
        return [p[:, 0] if p.shape[1] == 2 else p[:, :-1] for p in preds], weights

    def _predict_transformed(self, X: Any) -> np.ndarray:
        self._check_fitted()
        if len(getattr(self, "models_", None) or [self.model_]) == 1:
            transform = self.transform_name_
            return self._member_predictions(X, lambda raw: apply_transform(raw, transform))[0]
        # Ensemble average on the transformed scale (probabilities for
        # classification), matching pytabkit's RealMLP ensembling. Every inner
        # member counts the same, as in the mean of the per-member predictions.
        preds, weights = self._member_averages(X)
        if set(weights) == {1}:
            return np.mean(preds, axis=0)
        return np.average(preds, axis=0, weights=weights).astype(preds[0].dtype)

    def _predict_members_transformed(self, X: Any) -> np.ndarray:
        """Per-member prediction-scale outputs, ``(n, n_ens * k, out_dim)``,
        outer-major (the ``k`` weight-shared inner members of ``models_[0]``
        first). The inner axis survives because ``transform_members`` skips
        the member mean that ``apply_transform`` performs (ADR 0005 §6);
        models without inner ensembling contribute one member each."""
        self._check_fitted()
        transform = self.transform_name_
        preds = self._member_predictions(X, lambda raw: transform_members(raw, transform))
        blocks = []
        for pred in preds:
            if pred.ndim == 1:  # (n,) — a squeezed single-column 2D output
                pred = pred[:, None, None]
            elif pred.ndim == 2:  # (n, out) — no inner axis
                pred = pred[:, None, :]
            blocks.append(pred)
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def save_model(self, path: str) -> None:
        """Save to a directory (manifest.json and a folder with the preprocessor state and
        model_state.pt), in place of the model that is there. Custom objective/metric objects
        are not serialized — prediction still works via the stored output transform. A save that
        was killed can leave its folder behind: the manifest names the one in use."""
        from masamlp.core import serialization

        self._check_fitted()
        with serialization.replacing(path) as folder:
            self._save_files(folder)

    def _save_files(self, folder: Path) -> None:
        from masamlp.core import serialization

        serialization.save_model_dir(self, folder)

    def _load_files(self, folder: Path) -> None:
        """What :meth:`_save_files` of a subclass adds."""

    @classmethod
    def load_model(cls, path: str) -> BaseMasaModel:
        from masamlp.core import serialization

        return serialization.load_model_dir(path, cls)


def _as_the_preprocessing_reads(X: Any, init_model: BaseMasaModel | None) -> np.ndarray:
    """Rows that are no DataFrame, before some are taken: all of them decide on the types."""
    if init_model is not None and not init_model.preprocessor_.times_in_seconds_:
        return np.asarray(X)  # fitted before 0.17, on rows read this way
    return as_matrix(X)


def _score_weight(weight: np.ndarray | None, rows: np.ndarray) -> np.ndarray | None:
    """A fold can be uniform even when the full table is not."""
    if weight is None:
        return None
    w = weight[rows]
    return None if np.all(w == w[0]) else w


def _uneven(weight: np.ndarray | None) -> str | None:
    """Says so if a few rows hold so much of the weight that they alone choose the epoch: by the
    effective number of rows, which for equal weights is their number."""
    if weight is None:
        return None
    w = weight / weight.max()
    n = w.sum() ** 2 / (w @ w)
    if n >= 10:
        return None
    return (
        f"only the weight of about {n:.0f} equal {'row' if n < 1.5 else 'rows'}, because a few "
        "rows hold most of it: too few to be sure of the best epoch"
    )


def _check_metrics_are_defined(
    metrics: list[BaseMetric],
    eval_sets: list[EvalSet],
    selects_epoch: bool,
    why_undefined: Callable[[BaseMetric, np.ndarray], tuple[str, str] | None],
) -> None:
    """Warn about every eval set on which a metric is undefined, and raise if it is needed
    there to select the epoch."""
    for es in eval_sets:
        if es.weight is not None:
            for metric in metrics:
                check_weighted_metric(metric)
        targets = es.targets()
        reasons = ((metric, why_undefined(metric, targets)) for metric in metrics)
        metric, why = next((found for found in reasons if found[1] is not None), (None, None))
        if why is None:
            continue
        problem = f"eval_metric {metric.name!r} is undefined on {es.name}, {why[0]}"
        if selects_epoch and es is eval_sets[0] and metric is metrics[0]:
            raise ValueError(f"{problem}, so it cannot select the best epoch; {why[1]}")
        warn(f"{problem}; its score there is nan")


def _defines_auc(metric: AUC, y: np.ndarray, out_dim: int) -> bool:
    if type(metric).__call__ is AUC.__call__:
        return len(np.unique(y if out_dim > 2 else y == 1)) > 1
    # A subclass may read the labels its own way, or score a single class: it is asked with
    # even predictions, in the shape that the trainer gives them.
    even = np.full((len(y), out_dim) if out_dim > 1 else len(y), 1 / max(out_dim, 2), np.float32)
    try:
        return not np.isnan(evaluate_metric(metric, y, even))
    except Exception:  # not about the labels: real predictions may well be scored
        return True


def _shuffled_classes(
    labels: np.ndarray, rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = rng.permutation(len(labels))
    _, codes, counts = np.unique(labels[order], return_inverse=True, return_counts=True)
    return order, np.argsort(codes, kind="stable"), counts


def _validation_folds(
    labels: np.ndarray, positive: np.ndarray, k: int, n_ens: int, random_state: int | None,
) -> np.ndarray:
    rows = np.flatnonzero(positive)
    rng = check_random_state(random_state)
    folds = np.full((n_ens // k, len(labels)), -1, dtype=np.int64)
    for draw in folds:
        order, by_class, counts = _shuffled_classes(labels[rows], rng)
        # Deal across class boundaries so both classes and total sizes balance.
        eligible = rows[order[by_class[np.repeat(counts > 1, counts)]]]
        if len(eligible) < k:
            raise ValueError("too few rows for validation_folds; use fewer folds or an eval_set")
        draw[eligible] = np.arange(len(eligible)) % k
    return folds


def _stratified_draw(
    rows: np.ndarray,
    labels: np.ndarray,
    size: int,
    random_state: int | None,
    spare_one: bool = False,
) -> np.ndarray:
    """``size`` of ``rows``, sorted: the classes in proportion, at least one row of each.
    With ``spare_one``, at least one row of each class with several is left out too, if
    that many rows are left out."""
    order, by_class, counts = _shuffled_classes(labels, check_random_state(random_state))
    place = np.empty(len(rows))  # of a row among those of its class, from 0 to below 1
    place[by_class] = np.concatenate([np.arange(count) / count for count in counts])
    several = counts > 1
    if spare_one and several.sum() <= len(rows) - size:
        place[by_class[(np.cumsum(counts) - 1)[several]]] = 1.0  # the last of its class
    return np.sort(rows[order[np.argsort(place, kind="stable")[:size]]])


def _training_rows(
    train: tuple[np.ndarray, ...], valid: tuple[np.ndarray, ...], weight: np.ndarray | None
) -> float:
    """The share of the validation rows that, with their target, occur among the training rows
    of a weight above 0. It is 0 if in one of the tables many rows are equal by nature."""
    counts = np.ones(len(train[-1]), dtype=bool) if weight is None else weight > 0
    if all(a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
           for a, b in zip(train, valid, strict=True)):
        return counts.mean()
    if train[-1].shape[1:] != valid[-1].shape[1:]:
        return 0.0
    dtype = np.result_type(train[-1], valid[-1])
    if dtype.kind == "f":
        dtype = np.float32  # for a copy of the targets that was made for another library

    def hashes(parts):  # each block alone, without a copy of the table
        with np.errstate(over="ignore"):
            blocks = (*parts[:-1], parts[-1].astype(dtype, copy=False))
        columns = [pd.util.hash_pandas_object(pd.DataFrame(a, copy=False), index=False)
                   for a in blocks if a.ndim == 1 or a.shape[1]]
        return pd.util.hash_pandas_object(pd.concat(columns, axis=1), index=False)

    rows, others = hashes(train)[counts], hashes(valid)
    if any((~part.duplicated(keep=False)).mean() < 0.9 for part in (rows, others)):
        return 0.0
    return others.isin(rows).mean()


def _warn_of_memorization(
    losses: list[float], y: np.ndarray, weight: np.ndarray | None
) -> None:
    counts = np.bincount(y, weights=weight)
    p = counts[counts > 0] / counts.sum()
    entropy = -(p @ np.log(p))
    if any(loss < 0.1 * entropy for loss in losses):
        warn(
            "the training loss ended near 0. Either the classes are easy to tell apart, or the "
            "network knows its rows by heart, and is far too sure of new ones: fit saw no other "
            "rows to tell which. Set validation_fraction=0.2, restore_best=True, and then "
            "refit(X, y)",
            topic="memorized training rows",
        )


def _warn_of_a_worse_last_epoch(
    results: list[TrainResult], valid: str, metric: BaseMetric
) -> None:
    """Say so if the first member would have been clearly better at an earlier epoch."""
    history = next(r for r in results if not r.diverged).evals_result[valid]
    name, scores = next(iter(history.items()))
    if not scores or not np.isfinite(scores[-1]):
        return
    best = np.nanmin(scores) if metric.minimize else np.nanmax(scores)
    if abs(scores[-1] - best) > 0.05 * abs(best) > 0:
        first = "" if valid == "valid_0" else f", if the pair of {valid} comes first"
        warn(
            f"fit keeps the last epoch, but an earlier one was better on {valid}: {name} was "
            f"{best:.4g} there and is {scores[-1]:.4g} now. An eval_set alone chooses no epoch: "
            f"restore_best=True keeps the best one{first}",
            each=True,
            topic="a worse last epoch",
        )


def _same_training(start: torch.nn.Module, a: torch.nn.Module, b: torch.nn.Module) -> bool:
    """Whether two networks that started alike differ by no more than rounding, which
    batched kernels do not repeat exactly for every member."""

    def distances(x: torch.nn.Module, y: torch.nn.Module) -> Iterator[float]:
        for p, q in zip(x.parameters(), y.parameters(), strict=True):
            yield float(torch.dist(p.detach().cpu(), q.detach().cpu()))

    limit = 1e-3 * max(distances(start, a))
    return all(distance <= limit for distance in distances(a, b))


def _without_numbers(name: str) -> str:
    return re.sub(r"\d+", "", name)


def _copy_weights(source: torch.nn.Module, target: torch.nn.Module) -> None:
    """Everything ``source`` learned; ``target`` keeps what its own rows define."""
    own = getattr(target, "static_state_keys", ())
    state = {name: value for name, value in source.state_dict().items() if name not in own}
    expected = [name for name in target.state_dict() if name not in own]
    try:
        if set(state) != set(expected):
            # Layers without weights, such as dropout, count in the names: match by order.
            a, b = (sorted(names, key=_without_numbers) for names in (state, expected))
            if list(map(_without_numbers, a)) != list(map(_without_numbers, b)):
                raise RuntimeError(f"only one of them has {sorted(set(state) ^ set(expected))}")
            state = {name: state[known] for known, name in zip(a, b, strict=True)}
        target.load_state_dict(state, strict=False)
    except RuntimeError as err:
        raise ValueError(f"init_model has another network: {err}") from err


def resolve_custom_objective(
    fn: Any, transform: str, out_dim: int | None, target_dtype: str
) -> BaseObjective:
    """Wrap a user callable with task-appropriate defaults (used by the
    subclasses); pass-through for BaseObjective instances."""
    if isinstance(fn, BaseObjective):
        return fn
    return make_objective(fn, transform=transform, out_dim=out_dim, target_dtype=target_dtype)
