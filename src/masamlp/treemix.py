"""Choose a mixture on validation rows, then include those rows in the refits."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from math import ceil
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.utils.validation import check_is_fitted

from masamlp.classifier import MasaClassifier
from masamlp.core.serialization import (
    _MANIFEST,
    _json_default,
    _json_safe_params,
    reading,
    replacing,
)
from masamlp.data.preprocessing import (
    TabularPreprocessor,
    _cat_key,
    _category_column,
    _factorize,
    _lookup_codes,
    _numeric_column,
    _plain,
    as_matrix,
)
from masamlp.presets import realmlp_td_params, xrfm_params
from masamlp.regressor import MasaRegressor
from masamlp.utils.notices import unrepeated, validation_rows, warn
from masamlp.utils.random import as_seed
from masamlp.utils.validation import (
    as_table,
    as_target,
    check_consistent_length,
    check_index_order,
    check_rows,
    check_target_column,
    regression_target,
    row_weights,
    warn_target_scale,
)

# LightGBM would follow the names of the first two instead of the number that TreeMix sets for
# the refit, and ignore those of the others next to the settings below or its own defaults. (It
# trains with num_threads, but the predictions take n_jobs.)
_OTHER_NAMES = {
    "n_estimators": (
        "num_iterations", "num_iteration", "n_iter", "num_tree", "num_trees", "num_round",
        "num_rounds", "nrounds", "num_boost_round", "max_iter",
    ),
    "early_stopping_rounds": ("early_stopping_round", "early_stopping", "n_iter_no_change"),
    "learning_rate": ("shrinkage_rate", "eta"),
    "num_leaves": ("num_leaf", "max_leaves", "max_leaf", "max_leaf_nodes"),
    "min_child_samples": ("min_data_per_leaf",),
    "min_child_weight": ("min_sum_hessian_per_leaf",),
    "reg_alpha": ("l1_regularization",),
    "reg_lambda": ("l2_regularization",),
    "n_jobs": ("num_threads", "num_thread", "nthread", "nthreads"),
}  # fmt: skip


def _tree_settings(given, random_state):
    """The settings of the trees and the rounds of patience, checked before any model trains."""
    settings = dict(n_estimators=5000, learning_rate=0.05, num_leaves=63, colsample_bytree=0.8,
                    subsample=0.8, subsample_freq=1, n_jobs=1, verbose=-1,
                    random_state=random_state, early_stopping_rounds=200)
    settings.update(given or {})
    for name, others in _OTHER_NAMES.items():
        for other in others:
            if other in settings:
                raise ValueError(f"tree_params takes {other!r} under the name {name!r}")
    for name in ("n_estimators", "early_stopping_rounds"):
        if not isinstance(settings[name], Integral) or settings[name] < 1:
            raise ValueError(
                f"{name} in tree_params must be a whole number of 1 or more, got {settings[name]!r}"
            )
    kinds = [settings.get(name) for name in ("boosting_type", "boosting", "boost")]
    if "dart" in kinds:
        raise ValueError("the trees choose their number by early stopping, and 'dart' has none")
    if "goss" in (*kinds, settings.get("data_sample_strategy")) and not (
        {"subsample_freq", "bagging_freq"} & set(given)
    ):
        settings["subsample_freq"] = 0  # it draws the rows itself
    return settings, settings.pop("early_stopping_rounds")


def _lightgbm():
    try:
        import lightgbm
    except (ImportError, OSError) as exc:  # OSError: its OpenMP library is not there
        raise ImportError(
            f"TreeMix needs LightGBM ({exc}). Run pip install lightgbm, "
            "on a Mac also brew install libomp"
        ) from exc
    return lightgbm


def _one_pair(eval_set):
    """The validation rows, given as in the other estimators or as the pair alone."""

    def is_pair(item):
        return isinstance(item, list | tuple) and len(item) in (2, 3)

    pair = eval_set
    if isinstance(pair, list | tuple) and len(pair) == 1:
        pair = pair[0]
    if not is_pair(pair) or (all(map(is_pair, pair)) and getattr(pair[0][0], "ndim", 0) == 2):
        raise ValueError("eval_set needs exactly one (X_valid, y_valid) pair")
    return (*pair, None) if len(pair) == 2 else pair


def _fingerprint(X):
    """Ordered values without the index or column names, one column at a time."""
    try:
        digest = hashlib.blake2b(digest_size=8)
        if isinstance(X, list | tuple):
            columns = (pd.Series(col, dtype=object) for col in zip(*X, strict=True))
        else:
            df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, copy=False)
            columns = (col for _, col in df.items())
        for col in columns:
            values = col.to_numpy(copy=False)
            if values.dtype.kind in "biuf":  # the same for a float32 copy or df.to_numpy()
                with np.errstate(all="ignore"):
                    values = values.astype(np.float32)
            else:
                values = pd.util.hash_pandas_object(col, index=False).to_numpy()
            digest.update(np.ascontiguousarray(values))
        return [len(X), digest.hexdigest()]
    except Exception:
        return None  # e.g. unhashable cells


def _take(X, rows):
    return X.iloc[rows] if isinstance(X, pd.DataFrame) else as_matrix(X)[rows]


def _positive(X, y, weight, *, classes=False):
    check_consistent_length(len(X), y)
    if np.all(weight > 0):
        return X, y, weight
    rows = np.flatnonzero(weight > 0)
    if classes:
        # Like MasaClassifier, keep a column even for a label with no positive rows.
        # Only its name matters. Give its placeholder an ordinary input.
        labels, first = np.unique(y, return_index=True)
        missing = first[~np.isin(labels, y[rows])]
        if len(missing):
            inputs = np.r_[rows, np.repeat(rows[0], len(missing))]
            rows = np.r_[rows, missing]
            return _take(X, inputs), y[rows], weight[rows]
    return _take(X, rows), y[rows], weight[rows]


def _share(left, right, loss):
    return min((0, 0.25, 0.5, 0.75, 1), key=lambda s: loss((1 - s) * left + s * right))


def _joined(train, valid, categorical, decimals):
    # Join by position. In particular, pandas can turn two categorical columns
    # with different sets of integer levels into a column of numbers.
    columns = {}
    for i in range(train.shape[1]):
        a, b = train.iloc[:, i], valid.iloc[:, i]
        if a.dtype == b.dtype != object:
            columns[i] = pd.concat([a, b], ignore_index=True)
        elif i not in categorical:
            columns[i] = np.concatenate([_numeric_column(c) for c in (a, b)])
        else:
            # Objects avoid any promotion to float, even for big integers. A category that the
            # first fit found under another type, such as 1 for True, gets the value of `train`.
            a, rest = _category_column(a), _category_column(b)
            values = pd.Series(_factorize(a)[1], dtype=object)
            found = _lookup_codes(b, {_cat_key(_plain(v)): k for k, v in enumerate(values)}, -1,
                                  decimal=i in decimals)
            cells = np.where(found >= 0, values.reindex(found).to_numpy(), rest.to_numpy(object))
            # As a Series of objects, categories that are dates stay categories.
            joined = pd.Series(np.concatenate([a.to_numpy(object), cells]), dtype=object)
            if isinstance(train.dtypes.iloc[i], pd.CategoricalDtype):  # even if they are numbers
                levels = pd.Index(joined.dropna().unique(), dtype=object)
                joined = joined.astype(pd.CategoricalDtype(levels))
            columns[i] = joined
    result = pd.DataFrame(columns)
    result.columns = train.columns
    return result


def _trees(df, categorical, decimals, levels=None):
    # Every level of the column, even if the network groups rare ones, in the order of pandas.
    # Levels and columns get names that LightGBM can store: the keys of the network, and positions.
    columns = {}
    for i in range(df.shape[1]):
        col = df.iloc[:, i]
        if i in categorical:
            if levels is None:
                levels_here = pd.Categorical(_category_column(col).array)
                raw = levels_here.remove_unused_categories().categories
                keys = list(dict.fromkeys(_cat_key(_plain(v)) for v in raw))
            else:
                keys = levels[categorical.index(i)]
            codes = _lookup_codes(col, {key: j for j, key in enumerate(keys)}, -1,
                                  decimal=i in decimals)
            value = pd.Categorical.from_codes(codes, keys)
        else:
            value = _numeric_column(col)
        columns[str(i)] = value
    return pd.DataFrame(columns)


class _TreeMix(BaseEstimator):
    _task: str

    def __init__(
        self,
        *,
        network_params: dict[str, Any] | None = None,
        tree_params: dict[str, Any] | None = None,
        xrfm: str | bool = "auto",
        validation_fraction: float | None = None,
        device: str = "auto",
        random_state: int = 42,
        verbose: int = 0,
    ) -> None:
        self.network_params = network_params
        self.tree_params = tree_params
        self.xrfm = xrfm
        self.validation_fraction = validation_fraction
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: Any, y: Any, sample_weight: Any = None, eval_set: Any = None) -> _TreeMix:
        """Select on one validation table, then refit on both tables.

        With ``sample_weight``, pass ``eval_set=[(X_valid, y_valid, w_valid)]`` on
        the same weight scale. Without an explicit table, ``validation_fraction``
        holds out rows with their weights for selection and refitting.
        """
        check_rows(X)
        check_index_order(X, y, sample_weight)
        target = as_target if self._task == "classification" else regression_target
        X, original = as_table(X), y
        y = target(y)
        if self._task == "classification" and (
            y.ndim != 1 or (np.issubdtype(y.dtype, np.floating) and np.any(y != np.floor(y)))
        ):
            raise ValueError(
                "TreeMixClassifier needs a vector of hard class labels. For a target of "
                "numbers use TreeMixRegressor"
            )
        check_target_column(X, original, sample_weight, classifier=self._task == "classification")
        mark = None
        w = None if sample_weight is None else row_weights(sample_weight, len(y), "training")
        given = eval_set is not None
        if eval_set is None:
            if self.validation_fraction is None:
                raise ValueError(
                    f"{type(self).__name__} chooses on validation rows: pass "
                    "eval_set=[(X_valid, y_valid)], or set validation_fraction=0.25"
                )
            kind = MasaClassifier if self._task == "classification" else MasaRegressor
            net = kind(
                validation_fraction=self.validation_fraction,
                random_state=as_seed(self.random_state),
            )
            net._check_validation_fraction()
            check_consistent_length(len(X), y)
            train, held = net._hold_out_indices(y, w)
            valid, yv = _take(X, held), y[held]
            X, y = _take(X, train), y[train]
            wv = None
            if w is not None:
                w, wv = w[train], w[held]
        else:
            valid, yv, wv = _one_pair(eval_set)
            check_index_order(valid, yv, wv, valid=0)
            valid, yv = as_table(valid), target(yv)
            mark = _fingerprint(valid)
            if (w is None) != (wv is None):
                raise ValueError(
                    "For the refit, give both sample_weight and eval_set=[(X_valid, y_valid, "
                    "w_valid)] or neither weight vector"
                )
            if wv is not None:
                wv = row_weights(wv, len(yv), "eval_set[0]")
        if w is not None:
            X, y, w = _positive(X, y, w, classes=self._task == "classification")
            valid, yv, wv = _positive(valid, yv, wv)
            # LightGBM thresholds depend on absolute weight. Keep the two tables on
            # one scale through the refit, rounding only after the division.
            scale = w[w > 0].mean()
            w, wv = (w / scale).astype("float32"), (wv / scale).astype("float32")
            if np.all(w == 1) and np.all(wv == 1):
                w = wv = None
        if self.xrfm != "auto" and not isinstance(self.xrfm, bool):
            raise ValueError("xrfm must be 'auto', True or False")
        with unrepeated(), validation_rows(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
            self._fit(X, y, valid, yv, w, wv, given)
        self._validation_mark = mark
        return self

    def _fit(self, X, y, valid, yv, w, wv, given):
        lgb = _lightgbm()
        classifier = self._task == "classification"
        kind = MasaClassifier if classifier else MasaRegressor
        tree = lgb.LGBMClassifier if classifier else lgb.LGBMRegressor
        seed = as_seed(self.random_state)
        settings, patience = _tree_settings(self.tree_params, seed)
        common = dict(device=self.device, random_state=seed)
        for name in (*common, "validation_fraction"):
            if name in (self.network_params or {}):
                raise ValueError(f"set {name} on {type(self).__name__}, for all its models")
        params = realmlp_td_params(self._task)
        params.update(common, snapshots="cycle", early_stopping_rounds="cycle")
        architecture = params["model_params"]
        params.update(self.network_params or {})
        own = (self.network_params or {}).get("model_params") or {}
        params["model_params"] = {**architecture, **own} if params["model"] == "realmlp" else own
        net = kind(**params)
        if not net._selects_epoch():
            raise ValueError(
                "the refit repeats the epochs that validate best: keep snapshots or "
                "early_stopping_rounds in network_params, or set restore_best=True"
            )
        if given and wv is not None and np.ptp(wv) and (name := net._metric_without_weight()):
            raise ValueError(  # now, not after the trees
                f"eval_metric {name!r} in network_params needs an optional sample_weight=None "
                "argument. Add it to the metric, or leave out both weight vectors"
            )
        scoring = wv if given else net._held_out_weights(wv)
        if classifier:
            _, yt = net._setup_target(y)
            target = net._encode_eval_target(yv)
            if isinstance(weight := settings.get("class_weight"), dict):  # LightGBM gets codes
                codes = {label: k for k, label in enumerate(net.classes_.tolist())}
                if unknown := [label for label in weight if label not in codes]:
                    raise ValueError(f"class_weight key {unknown[0]!r} is not a training label")
                settings["class_weight"] = {codes[label]: w for label, w in weight.items()}
            # Keep the training dtype when joining, even if validation labels
            # arrived in a different integer or string dtype.
            y, yv = net.classes_[yt], net.classes_[target]
            labels = np.arange(len(net.classes_))
            # A leaf moves by the sum of its residuals over that of p(1 - p). Where a class is rare,
            # p(1 - p) is near 0, and LightGBM's limit of 0.001 for the sum lets one row of that
            # class move a leaf very far. A limit of 1 was measured with 26 or more such rows and
            # without weights. With very few rows, or small weights, no split would reach it.
            # LightGBM follows its other names for this setting, if given, before this one.
            few = 25 <= np.bincount(yt).min() < 0.1 * len(yt)
            unweighted = w is None and settings.get("class_weight") is None
            if len(labels) == 2 and few and unweighted:
                settings.setdefault("min_child_weight", 1)
        else:
            if y.ndim != 1 or yv.ndim != 1:
                raise ValueError("TreeMixRegressor supports only one output")
            if given:
                warn_target_scale(y, yv, w, wv)
            yt, target = y, (yv := net._encode_eval_target(yv))

        def loss(p):
            if classifier:
                return float(log_loss(target, p, labels=labels, sample_weight=wv))
            return float(np.sqrt(mean_squared_error(target, p, sample_weight=wv)))

        def predict(model):
            return model.predict_proba(valid) if classifier else model.predict(valid)

        scores = {}

        def report(name, start, prediction=None):
            value = "-"
            if prediction is not None:
                scores[name] = loss(prediction)
                value = f"{scores[name]:.6g}"
            if self.verbose:
                print(f"{name} {perf_counter() - start:.2f}s validation loss {value}", flush=True)

        # The trees go first: they take less time, and LightGBM checks its settings only here.
        start = perf_counter()
        check_rows(valid)
        pre = TabularPreprocessor("none", net.categorical_features).fit(X)
        cats = pre.categorical_idx_  # those of the network
        decimals = pre.decimal_categories_
        train, later = pre._as_frame(X, fitting=True), pre._as_frame(valid)
        n = len(train) if w is None else np.count_nonzero(w)
        check_consistent_length(len(train), y)
        check_consistent_length(len(later), yv)
        pre._check_columns(valid, later)
        rows = _trees(train, cats, decimals)
        levels = [list(rows.iloc[:, i].cat.categories) for i in cats]
        validation = _trees(later, cats, decimals, levels)
        trees = tree(**settings).fit(
            rows, yt, sample_weight=w, eval_set=[(validation, target)],
            eval_sample_weight=None if wv is None else [wv],
            callbacks=[lgb.early_stopping(patience, verbose=False)],
        )
        q = self._tree_prediction(trees.booster_, validation).astype("float32")
        if classifier and (callable(settings.get("objective")) or q.min() < 0 or q.max() > 1):
            raise ValueError("the objective in tree_params gives no class probabilities")
        report("trees", start, q)
        del rows, validation

        start = perf_counter()
        net._takes_cross_fit = False  # so its warnings do not advise that
        net.fit(X, y, sample_weight=w, eval_set=[(valid, yv, scoring)])
        p = predict(net)
        report("network", start, p)
        s = _share(p, q, loss)
        two = (1 - s) * p + s * q
        scores["with_trees"] = loss(two)

        k = 0
        if self.xrfm is True or (self.xrfm == "auto" and n <= 10_000):
            start = perf_counter()
            kernel_params = dict(xrfm_params(), **common,
                                 categorical_features=net.categorical_features)
            kernel = kind(**kernel_params).fit(X, y, sample_weight=w)
            pred = predict(kernel)
            report("xrfm", start, pred)
            k = _share(two, pred, loss)
            score = loss((1 - k) * two + k * pred)
            if n > 4000 and score > 0.995 * scores["with_trees"]:
                k, score = 0, scores["with_trees"]
            scores["with_xrfm"] = score

        all_x = _joined(train, later, cats, decimals)
        all_y = np.concatenate([y, yv])
        refit = {} if w is None else {"sample_weight": np.concatenate([w, wv])}
        r = 0.75 if n > 3000 else 0.5
        models, weights = {}, {}
        if s < 1 and k < 1:
            start = perf_counter()
            models["network"] = net
            weights["network"] = (1 - k) * (1 - s)
            # On more rows the refit takes long. Not where the network adds little to the trees.
            if n <= 4000 or not s or scores["with_trees"] <= 0.995 * scores["trees"]:
                models["network_refit"] = net.refit(all_x, all_y, **refit)
                weights["network"] = (1 - k) * (1 - s) * (1 - r)
                weights["network_refit"] = (1 - k) * (1 - s) * r
                report("network_refit", start)
        if s and k < 1:
            start = perf_counter()
            settings["n_estimators"] = ceil(trees.best_iteration_ * (n + len(later)) / n)
            models["trees"] = trees.booster_
            models["trees_refit"] = tree(**settings).fit(
                _trees(all_x, cats, decimals), np.concatenate([yt, target]), **refit
            ).booster_
            weights["trees"] = (1 - k) * s * (1 - r)
            weights["trees_refit"] = (1 - k) * s * r
            report("trees_refit", start)
        if k:
            start = perf_counter()
            if n <= 4000:
                models["xrfm_refit"] = kernel.refit(all_x, all_y, **refit)
            else:
                width = kernel.model_.refit_params()["settings"]["bandwidth"]
                kernel_params["model_params"] = {
                    **kernel_params.get("model_params", {}), "bandwidths": [width]
                }
                models["xrfm_refit"] = kind(**kernel_params).fit(all_x, all_y, **refit)
            weights["xrfm_refit"] = k
            report("xrfm_refit", start)
        self.weights_, self.models_, self.validation_scores_ = weights, models, scores
        self.feature_names_in_, self.n_features_in_ = net.feature_names_in_, net.n_features_in_
        self._categorical = cats
        self._dates, self._decimals = pre.dates_, decimals
        self._blank_share = net.preprocessor_.blank_share_
        self._ranges = ranges = net.preprocessor_.ranges_
        for i, (low, high, count, type_) in ranges.items():
            # The refits learned from the validation rows too.
            more = _numeric_column(later.iloc[:, i])
            more = np.append(more[np.isfinite(more)], [low, high]).astype(float)
            ranges[i] = float(more.min()), float(more.max()), count + more.size - 2, type_
        self._dataframe = isinstance(X, pd.DataFrame)
        if classifier:
            self.classes_ = net.classes_
        if self.verbose:
            print("shares", weights)
        return self

    def _tree_prediction(self, booster, rows):
        p = booster.predict(rows, num_threads=(self.tree_params or {}).get("n_jobs", 1))
        if self._task == "classification" and p.ndim == 1:
            return np.column_stack([1 - p, p])
        return p

    def _predict(self, X):
        check_is_fitted(self, "models_")
        X = as_table(X)
        if not self._dataframe and isinstance(X, pd.DataFrame):
            # The refits saw a joined frame with positional names.
            X = X.set_axis(range(X.shape[1]), axis=1)
        if "trees" in self.models_:
            # The checks of the network, for trees without one.
            pre = TabularPreprocessor()
            pre.times_in_seconds_ = pre.exact_values_ = pre.same_values_ = True
            pre.dates_, pre.decimal_categories_ = self._dates, self._decimals
            pre.fitted_dataframe_, pre.n_features_in_ = self._dataframe, self.n_features_in_
            pre.feature_names_in_ = list(self.feature_names_in_)
            pre.categorical_idx_, pre.rare_keys_ = self._categorical, {}
            pre.categories_ = self.models_["trees_refit"].pandas_categorical
            pre.blank_share_ = getattr(self, "_blank_share", {})
            pre.numeric_idx_ = [i for i in range(pre.n_features_in_) if i not in self._categorical]
            df = pre._as_frame(X)
            if "network" not in self.models_:
                pre._check_columns(X, df)

        def predict(name):
            model = self.models_[name]
            if name.startswith("trees"):
                rows = _trees(df, self._categorical, self._decimals, model.pandas_categorical)
                if name == "trees" and "network" not in self.models_:
                    pre.ranges_ = getattr(self, "_ranges", {})
                    counts = pre._range_counts(len(rows))
                    if counts is not None:
                        for i in pre.numeric_idx_:
                            pre._count_range(counts, i, rows[str(i)].to_numpy())
                        pre._warn_range(counts, len(rows))
                return self._tree_prediction(model, rows)
            model.set_params(device=self.device)
            return model.predict_proba(X) if self._task == "classification" else model.predict(X)

        # Match the recipe's rounding: first mix each fit with its refit in
        # their own dtype, then add the trees (float64), then the kernel.
        k = self.weights_.get("xrfm_refit", 0)
        total = 0.0
        with unrepeated():
            for name in ("network", "trees"):
                if name in self.models_:
                    refit = name + "_refit"
                    weight, pair = self.weights_[name], predict(name)
                    if refit in self.models_:
                        weight += self.weights_[refit]
                        r = self.weights_[refit] / weight
                        pair = (1 - r) * pair + r * predict(refit)
                    total += (weight / (1 - k) * pair).astype(np.float64)
            if k:
                total = (1 - k) * total + k * predict("xrfm_refit")
        mark = getattr(self, "_validation_mark", None)
        if mark and len(X) == mark[0] and _fingerprint(X) == mark:
            warn(
                "X equals the X of the eval_set. If these are the same rows, TreeMix trained on "
                "them in the refits, and a score here can be too good: judge on other rows. "
                "validation_scores_ has the losses on them before the refits."
            )
        return total

    def predict(self, X: Any) -> np.ndarray:
        """The most probable class or the prediction on the original target scale."""
        p = self._predict(X)
        return self.classes_[p.argmax(axis=1)] if self._task == "classification" else p

    def save_model(self, path: str | os.PathLike[str]) -> None:
        """Save the predicting models together, with the trees in LightGBM text format."""
        from masamlp import __version__

        check_is_fitted(self, "models_")
        params = self.get_params()
        for name in ("network_params", "tree_params"):
            if isinstance((given := params[name] or {}).get("class_weight"), dict):
                # JSON turns the labels into text.
                params[name] = {**given, "class_weight": list(given["class_weight"].items())}
        params, dropped = _json_safe_params(params)
        if dropped:
            warn(
                f"{dropped} hold custom objects and were not saved. "
                "The loaded model can predict. Set them again before another fit"
            )
        with replacing(path) as folder:
            stored = dict(library="masamlp", version=__version__, estimator=type(self).__name__,
                          params=params, weights=self.weights_, scores=self.validation_scores_,
                          names=self.feature_names_in_.tolist(), categorical=self._categorical,
                          dataframe=self._dataframe, dates=self._dates, decimals=self._decimals,
                          validation_mark=getattr(self, "_validation_mark", None), levels={},
                          blank_share=getattr(self, "_blank_share", {}),
                          ranges=getattr(self, "_ranges", {}))
            if hasattr(self, "classes_"):
                dtype = self.classes_.dtype
                stored.update(classes=self.classes_.tolist(),
                              classes_dtype=None if dtype.kind == "T" else dtype.str)
            for name, model in self.models_.items():
                if name.startswith("trees"):
                    model.save_model(str(folder / f"{name}.txt"))
                    stored["levels"][name] = model.pandas_categorical
                else:
                    (folder / name).mkdir()
                    model._save_files(folder / name)
            (folder / _MANIFEST).write_text(json.dumps(stored, default=_json_default))

    @classmethod
    def load_model(cls, path: str | os.PathLike[str]) -> _TreeMix:
        """Load a mixture saved by :meth:`save_model`. Only stored trees require LightGBM."""

        def read(stored: dict[str, Any], folder: Path):
            if (name := stored.get("estimator")) != cls.__name__:
                raise ValueError(f"{path} holds a {name}, load it with {name}.load_model")
            for name in ("network_params", "tree_params"):
                given = stored["params"].get(name) or {}
                if isinstance(given.get("class_weight"), list):
                    given["class_weight"] = dict(given["class_weight"])
            mix = cls(**stored["params"])
            kind = MasaClassifier if cls._task == "classification" else MasaRegressor
            mix.weights_, mix.validation_scores_ = stored["weights"], stored["scores"]
            mix.feature_names_in_ = np.asarray(stored["names"], dtype=object)
            mix.n_features_in_ = len(mix.feature_names_in_)
            mix._validation_mark = stored.get("validation_mark")
            mix._dates = stored["dates"]
            mix._decimals = stored["decimals"]
            mix._ranges = {int(i): v for i, v in stored.get("ranges", {}).items()}
            mix._blank_share = {int(i): v for i, v in stored.get("blank_share", {}).items()}
            mix._categorical, mix._dataframe = stored["categorical"], stored["dataframe"]
            if "classes" in stored:
                mix.classes_ = np.asarray(stored["classes"], dtype=stored["classes_dtype"])
            mix.models_ = {}
            for key in mix.weights_:
                if key.startswith("trees"):
                    booster = _lightgbm().Booster(model_str=(folder / f"{key}.txt").read_text())
                    booster.pandas_categorical = stored["levels"][key]
                    mix.models_[key] = booster
                else:
                    mix.models_[key] = kind.load_model(folder / key)
            return mix

        return reading(path, read)


class TreeMixClassifier(ClassifierMixin, _TreeMix):
    """Mix RealMLP, LightGBM and optionally xRFM by validation log loss."""

    _task = "classification"

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities in the order of classes_."""
        return self._predict(X)


class TreeMixRegressor(RegressorMixin, _TreeMix):
    """Mix RealMLP, LightGBM and optionally xRFM by validation RMSE."""

    _task = "regression"
