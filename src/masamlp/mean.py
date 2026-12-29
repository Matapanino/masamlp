"""Average the predictions of fitted models and save them together."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.utils.metaestimators import available_if

from masamlp.classifier import MasaClassifier
from masamlp.core.serialization import _MANIFEST, reading, replacing
from masamlp.regressor import MasaRegressor


class FittedMean:
    """A weighted mean of fitted models, for example a first fit and its refit.

    Args:
        models: Fitted MasaClassifiers with the same classes in the same order,
            or fitted MasaRegressors with the same number of outputs.
        weights: One nonnegative weight per model. By default all count alike.

    Attributes:
        models_: The models in the order given.
        weights_: Their weights, scaled to sum to one.
        classes_: The classes of the first model, for classification only.
    """

    def __init__(
        self, models: Sequence[MasaClassifier | MasaRegressor], weights: Any = None
    ) -> None:
        self.models_ = list(models)
        if not self.models_:
            raise ValueError("pass at least one fitted model")
        first = self.models_[0]
        kind = type(first)
        if kind not in (MasaClassifier, MasaRegressor) or any(
            type(m) is not kind for m in self.models_
        ):
            raise TypeError(
                "pass only fitted MasaClassifier models or only fitted MasaRegressor models, "
                "without subclasses"
            )
        for model in self.models_:
            model._check_fitted()
        if kind is MasaClassifier:
            self.classes_ = first.classes_
            if any(m.classes_.tolist() != self.classes_.tolist() for m in self.models_):
                raise ValueError("use classifiers with the same classes_ in the same order")
        elif any(m.out_dim_ != first.out_dim_ for m in self.models_):
            raise ValueError("use regressors with the same number of outputs")

        n = len(self.models_)
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        if w.shape != (n,) or not np.isfinite(w.sum()) or w.min() < 0 or w.sum() == 0:
            raise ValueError(
                f"pass {n} finite, nonnegative weights, one per model, with at least one positive"
            )
        self.weights_ = w / w.sum()

    def _mean(self, predictions: list[np.ndarray]) -> np.ndarray:
        values = np.asarray(predictions)
        return np.average(values, axis=0, weights=self.weights_).astype(values.dtype)

    @available_if(lambda self: hasattr(self, "classes_"))
    def predict_proba(self, X: Any) -> np.ndarray:
        """The weighted mean of the class probabilities."""
        return self._mean([model.predict_proba(X) for model in self.models_])

    def predict(self, X: Any) -> np.ndarray:
        """The most probable class or the weighted mean on the original target scale."""
        if hasattr(self, "classes_"):
            return self.classes_[self.predict_proba(X).argmax(axis=1)]
        return self._mean([model.predict(X) for model in self.models_])

    def save_model(self, path: str | os.PathLike[str]) -> None:
        """Save the mean to a directory, with one folder per model."""
        from masamlp import __version__

        with replacing(path) as folder:
            for i, model in enumerate(self.models_):
                member = folder / str(i)
                member.mkdir()
                model._save_files(member)
            (folder / _MANIFEST).write_text(json.dumps({
                "library": "masamlp",
                "version": __version__,
                "estimator": type(self).__name__,
                "models": type(self.models_[0]).__name__,
                "weights": self.weights_.tolist(),
            }))  # fmt: skip

    @classmethod
    def load_model(cls, path: str | os.PathLike[str]) -> FittedMean:
        """Load a mean saved by :meth:`save_model`."""

        def read(stored: dict[str, Any], folder: Path) -> FittedMean:
            if (kind := stored.get("estimator")) != cls.__name__:
                raise ValueError(f"{path} holds a {kind}, load it with {kind}.load_model")
            kind = MasaClassifier if stored["models"] == "MasaClassifier" else MasaRegressor
            models = [kind.load_model(folder / str(i)) for i in range(len(stored["weights"]))]
            mean = cls(models, stored["weights"])
            # Normalizing twice can change the last bit of the predictions.
            mean.weights_ = np.asarray(stored["weights"], dtype=np.float64)
            return mean

        return reading(path, read)
