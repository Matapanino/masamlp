"""Choose a mixture on validation rows, then include those rows in the refits."""

from __future__ import annotations

import json
import os
import warnings
from math import ceil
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
from masamlp.data.preprocessing import TabularPreprocessor, _cat_key, _lookup_codes, _seconds
from masamlp.presets import realmlp_td_params, xrfm_params
from masamlp.regressor import MasaRegressor
from masamlp.utils.notices import unrepeated, warn
from masamlp.utils.validation import as_target


def _lightgbm():
    try:
        import lightgbm
    except (ImportError, OSError) as exc:  # OSError: its OpenMP library is not there
        raise ImportError(
            f"TreeMix needs LightGBM ({exc}). Run pip install lightgbm, "
            "on a Mac also brew install libomp"
        ) from exc
    return lightgbm


def _share(left, right, loss):
    return min((0, 0.25, 0.5, 0.75, 1), key=lambda s: loss((1 - s) * left + s * right))


def _joined(train, valid, categorical):
    # Join by position. In particular, pandas can turn two categorical columns
    # with different sets of integer levels into a column of numbers.
    columns = {}
    for i in range(train.shape[1]):
        a, b = train.iloc[:, i], valid.iloc[:, i]
        if i in categorical and a.dtype != b.dtype:
            # Avoid any promotion to float before the join, even for big integers.
            columns[i] = np.concatenate([a.to_numpy(object), b.to_numpy(object)])
        else:
            if a.dtype.kind in "mM" and b.dtype.kind == "O" and b.isna().all():
                b = pd.Series(pd.NaT, index=b.index, dtype=a.dtype)
            col = pd.concat([a, b], ignore_index=True)
            if i not in categorical and col.dtype.kind == "O":
                col = col.to_numpy(dtype=np.float64, na_value=np.nan)
            columns[i] = col
    result = pd.DataFrame(columns)
    result.columns = train.columns
    return result


def _trees(df, categorical, levels=None):
    # Every level of the column, even if the network groups rare ones, in the order of pandas.
    # Levels and columns get names that LightGBM can store: the keys of the network, and positions.
    columns = {}
    for i, dtype in enumerate(df.dtypes):
        col = df.iloc[:, i]
        if i in categorical:
            if levels is None:
                raw = pd.Categorical(col.array).remove_unused_categories().categories
                keys = list(dict.fromkeys(map(_cat_key, raw)))
            else:
                keys = levels[categorical.index(i)]
            codes = _lookup_codes(col, {key: j for j, key in enumerate(keys)}, -1)
            value = pd.Categorical.from_codes(codes, keys)
        elif dtype.kind in "mM":
            value = _seconds(col)
        else:
            value = col.to_numpy(dtype=np.float64, na_value=np.nan)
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
        device: str = "auto",
        random_state: int = 42,
        verbose: int = 0,
    ) -> None:
        self.network_params = network_params
        self.tree_params = tree_params
        self.xrfm = xrfm
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: Any, y: Any, *, eval_set: Any) -> _TreeMix:
        """Select on one (X_valid, y_valid) pair, then refit on both tables."""
        pair = eval_set[0] if isinstance(eval_set, list) and len(eval_set) == 1 else eval_set
        if not isinstance(pair, tuple) or len(pair) != 2 or (
            all(isinstance(item, tuple) and len(item) == 2 for item in pair)
            and getattr(pair[0][0], "ndim", 0) == 2
        ):
            raise ValueError("eval_set needs exactly one (X_valid, y_valid) pair")
        if self.xrfm != "auto" and not isinstance(self.xrfm, bool):
            raise ValueError("xrfm must be 'auto', True or False")
        with unrepeated(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
            warnings.filterwarnings("ignore", message="the training loss ended near 0.*")
            warnings.filterwarnings("ignore", message="fit keeps the last epoch.*")
            return self._fit(X, as_target(y), pair[0], as_target(pair[1]))

    def _fit(self, X, y, valid, yv):
        lgb = _lightgbm()
        classifier = self._task == "classification"
        kind = MasaClassifier if classifier else MasaRegressor
        tree = lgb.LGBMClassifier if classifier else lgb.LGBMRegressor
        common = dict(device=self.device, random_state=self.random_state)
        for name in common:
            if name in (self.network_params or {}):
                raise ValueError(f"set {name} on {type(self).__name__}, for all its models")
        params = realmlp_td_params(self._task)
        params.update(common, snapshots="cycle", early_stopping_rounds="cycle")
        architecture = params["model_params"]
        params.update(self.network_params or {})
        params["model_params"] = {**architecture, **(params["model_params"] or {})}
        net = kind(**params)
        if classifier:
            _, yt = net._setup_target(y)
            if net._uses_soft_targets_:
                raise ValueError("TreeMixClassifier needs hard class labels")
            target = net._encode_eval_target(yv)
            # Keep the training dtype when joining, even if validation labels
            # arrived in a different integer or string dtype.
            y, yv = net.classes_[yt], net.classes_[target]
            labels = np.arange(len(net.classes_))
        else:
            if y.ndim != 1 or yv.ndim != 1:
                raise ValueError("TreeMixRegressor supports only one output")
            yt, target = y, yv

        def loss(p):
            if classifier:
                return float(log_loss(target, p, labels=labels))
            return float(np.sqrt(mean_squared_error(target, p)))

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

        start = perf_counter()
        net.fit(X, y, eval_set=[(valid, yv)])
        p = predict(net)
        report("network", start, p)
        pre = net.preprocessor_
        cats = pre.categorical_idx_
        train, held = pre._as_frame(X, fitting=True), pre._as_frame(valid)
        n = len(train)

        start = perf_counter()
        settings = dict(n_estimators=5000, learning_rate=0.05, num_leaves=63,
                        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                        n_jobs=1, verbose=-1, random_state=self.random_state)
        settings.update(self.tree_params or {})
        patience = settings.pop("early_stopping_rounds", 200)
        rows = _trees(train, cats)
        levels = [list(rows.iloc[:, i].cat.categories) for i in cats]
        validation = _trees(held, cats, levels)
        trees = tree(**settings).fit(
            rows, yt, eval_set=[(validation, target)],
            callbacks=[lgb.early_stopping(patience, verbose=False)],
        )
        q = self._tree_prediction(trees.booster_, validation).astype("float32")
        report("trees", start, q)
        s = _share(p, q, loss)
        two = (1 - s) * p + s * q
        scores["with_trees"] = loss(two)

        k = 0
        if self.xrfm is True or (self.xrfm == "auto" and n <= 10_000):
            start = perf_counter()
            kernel_params = dict(xrfm_params(), **common,
                                 categorical_features=net.categorical_features)
            kernel = kind(**kernel_params).fit(X, y)
            pred = predict(kernel)
            report("xrfm", start, pred)
            k = _share(two, pred, loss)
            score = loss((1 - k) * two + k * pred)
            if n > 4000 and score > 0.995 * scores["with_trees"]:
                k, score = 0, scores["with_trees"]
            scores["with_xrfm"] = score

        all_x = _joined(train, held, cats)
        all_y = np.concatenate([y, yv])
        r = 0.75 if n > 3000 else 0.5
        models, weights = {}, {}
        if s < 1 and k < 1:
            start = perf_counter()
            models["network"] = net
            models["network_refit"] = net.refit(all_x, all_y)
            weights["network"] = (1 - k) * (1 - s) * (1 - r)
            weights["network_refit"] = (1 - k) * (1 - s) * r
            report("network_refit", start)
        if s and k < 1:
            start = perf_counter()
            settings["n_estimators"] = ceil(trees.best_iteration_ * len(all_x) / n)
            models["trees"] = trees.booster_
            models["trees_refit"] = tree(**settings).fit(
                _trees(all_x, cats), np.concatenate([yt, target])
            ).booster_
            weights["trees"] = (1 - k) * s * (1 - r)
            weights["trees_refit"] = (1 - k) * s * r
            report("trees_refit", start)
        if k:
            start = perf_counter()
            if n <= 4000:
                models["xrfm_refit"] = kernel.refit(all_x, all_y)
            else:
                width = kernel.model_.refit_params()["settings"]["bandwidth"]
                kernel_params["model_params"] = {
                    **kernel_params.get("model_params", {}), "bandwidths": [width]
                }
                models["xrfm_refit"] = kind(**kernel_params).fit(all_x, all_y)
            weights["xrfm_refit"] = k
            report("xrfm_refit", start)
        self.weights_, self.models_, self.validation_scores_ = weights, models, scores
        self.feature_names_in_, self.n_features_in_ = net.feature_names_in_, net.n_features_in_
        self._categorical = cats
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
        if isinstance(X, pd.DataFrame) and not self._dataframe:
            # The refits saw a joined frame with positional names.
            X = X.set_axis(range(X.shape[1]), axis=1)
        if "trees" in self.models_:
            pre = TabularPreprocessor()
            pre.times_in_seconds_ = pre.exact_values_ = True
            df = pre._as_frame(X)
            if df.shape[1] != self.n_features_in_:
                raise ValueError(f"X has {df.shape[1]} features, expected {self.n_features_in_}")
            if isinstance(X, pd.DataFrame) and not np.array_equal(
                self.feature_names_in_, [str(c) for c in df.columns]
            ):
                raise ValueError("DataFrame columns must match the fitted names and order")

        def predict(name):
            model = self.models_[name]
            if name.startswith("trees"):
                rows = _trees(df, self._categorical, model.pandas_categorical)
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
                    weight = self.weights_[name] + self.weights_[refit]
                    r = self.weights_[refit] / weight
                    pair = (1 - r) * predict(name) + r * predict(refit)
                    total += (weight / (1 - k) * pair).astype(np.float64)
            if k:
                total = (1 - k) * total + k * predict("xrfm_refit")
        return total

    def predict(self, X: Any) -> np.ndarray:
        """The most probable class or the prediction on the original target scale."""
        p = self._predict(X)
        return self.classes_[p.argmax(axis=1)] if self._task == "classification" else p

    def save_model(self, path: str | os.PathLike[str]) -> None:
        """Save the predicting models together, with the trees in LightGBM text format."""
        from masamlp import __version__

        check_is_fitted(self, "models_")
        params, dropped = _json_safe_params(self.get_params())
        if dropped:
            warn(
                f"{dropped} hold custom objects and were not saved. "
                "The loaded model can predict. Set them again before another fit"
            )
        with replacing(path) as folder:
            stored = dict(library="masamlp", version=__version__, estimator=type(self).__name__,
                          params=params, weights=self.weights_, scores=self.validation_scores_,
                          names=self.feature_names_in_.tolist(), categorical=self._categorical,
                          dataframe=self._dataframe, levels={})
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
            mix = cls(**stored["params"])
            kind = MasaClassifier if cls._task == "classification" else MasaRegressor
            mix.weights_, mix.validation_scores_ = stored["weights"], stored["scores"]
            mix.feature_names_in_ = np.asarray(stored["names"], dtype=object)
            mix.n_features_in_ = len(mix.feature_names_in_)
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
