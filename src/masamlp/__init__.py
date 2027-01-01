"""masaMLP: extensible tabular deep learning.

RealMLP, TabM, FT-Transformer, TabR, ModernNCA and more behind
sklearn-compatible estimators with first-class sample_weight, custom
objectives, custom metrics, and early stopping on any metric — the sibling
library of repleafgbm.
"""

from masamlp.classifier import MasaClassifier
from masamlp.competing import CompetingRisks
from masamlp.core.metrics import BaseMetric, get_metric, make_metric
from masamlp.core.objectives import (
    BaseObjective,
    BinaryLogistic,
    Huber,
    MulticlassSoftmax,
    PoissonRegression,
    Quantile,
    get_objective,
    make_objective,
)
from masamlp.crossfit import CrossFitted, cross_fit, time_folds
from masamlp.mean import FittedMean
from masamlp.models import register_model
from masamlp.presets import (
    gpt_params,
    modernnca_params,
    realm_td_params,
    realmlp_params,
    realmlp_td_params,
    tabm_params,
    xrfm_params,
)
from masamlp.realpack import RealPackClassifier, RealPackRegressor, realpack_search_space
from masamlp.regressor import MasaRegressor
from masamlp.survival import MasaSurvival, interval_times
from masamlp.treemix import TreeMixClassifier, TreeMixRegressor

__version__ = "0.25.0.dev0"

__all__ = [
    "MasaRegressor",
    "MasaClassifier",
    "MasaSurvival",
    "interval_times",
    "CompetingRisks",
    "RealPackClassifier",
    "RealPackRegressor",
    "TreeMixClassifier",
    "TreeMixRegressor",
    "BaseMetric",
    "get_metric",
    "make_metric",
    "BaseObjective",
    "get_objective",
    "make_objective",
    "Huber",
    "Quantile",
    "PoissonRegression",
    "BinaryLogistic",
    "MulticlassSoftmax",
    "cross_fit",
    "CrossFitted",
    "FittedMean",
    "time_folds",
    "register_model",
    "realmlp_params",
    "realmlp_td_params",
    "realm_td_params",
    "modernnca_params",
    "gpt_params",
    "tabm_params",
    "xrfm_params",
    "realpack_search_space",
    "__version__",
]
