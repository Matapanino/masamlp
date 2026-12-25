"""Model registry.

Third-party architectures plug into the estimators the same way built-ins
do: ``register_model("name")(MyModule)`` where ``MyModule.__init__`` accepts
``(embedding: FeatureEmbedding, out_dim: int, **model_params)`` and
``forward`` takes ``(x_num, x_cat)`` and returns raw ``(n, out_dim)``
outputs. An ``output_layer`` attribute (the final ``nn.Linear``) is optional
but enables head-bias initialization at the target's optimum. Token-based
models (attention over per-feature embeddings) instead set a class attribute
``embedding_kind = "tokens"`` and accept ``(embedding_config: dict, out_dim,
**model_params)``, constructing a :class:`~masamlp.models.base.TokenEmbedding`
from the config with their own token width.

Models may instead return per-member outputs ``(n, k, out_dim)`` — dim 1 is
treated as a weight-shared inner ensemble (ADR 0005). The trainer either
broadcasts each row batch or gathers independently shuffled member rows;
losses flatten per member, so aligned ``sample_weight`` and custom objectives
work unchanged. Predictions are averaged member-wise on the prediction
scale. ``tabm`` and ``realm`` are the built-in examples.

A model with a closed-form fit sets the class attribute ``solved = True`` and implements
``solve(train: TabularData, generator: torch.Generator)``, which the trainer calls once,
on the training device, in place of all epochs, with ``self.verbose`` set if it should
report its progress. The objective must be squared error or a
built-in classification one. ``xrfm`` is the built-in example.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable

from torch import nn

from masamlp.models.auxiliary import AuxiliaryOrdinalNet
from masamlp.models.base import (
    FeatureEmbedding,
    LinearTokens,
    PeriodicEmbedding,
    PiecewiseLinearEmbedding,
    PLREmbedding,
    TokenEmbedding,
    TrunkWrapper,
    compute_quantile_bins,
)
from masamlp.models.danet import DANet
from masamlp.models.ft_transformer import FTTransformer
from masamlp.models.gandalf import GandalfNet, GatedFeatureLearningUnit
from masamlp.models.gnn import TabularGNN
from masamlp.models.gpt import TabularGPT
from masamlp.models.grn import GatedResidualBlock, GRNNet
from masamlp.models.hierarchical import HierarchicalRealMLPNet
from masamlp.models.layers import (
    GhostBatchNorm1d,
    ScalingLayer,
    entmax15,
    sparsemax,
    t_softmax,
)
from masamlp.models.lnn import CfCCell, TabularLNN
from masamlp.models.modernnca import ModernNCA
from masamlp.models.realm import BatchEnsembleLinear, EnsembleNTPHead, RealMNet
from masamlp.models.realmlp import NTPLinear, RealMLPNet
from masamlp.models.resnet import TabularResNet
from masamlp.models.tab_transformer import TabTransformer
from masamlp.models.tabm import EnsembleHead, TabM
from masamlp.models.tabr import TabR
from masamlp.models.xrfm import TabularXRFM

_MODEL_REGISTRY: dict[str, Callable[..., nn.Module]] = {}

# FeatureEmbedding options accepted inside model_params for every model.
_EMBEDDING_KEYS = (
    "d_num_embedding",
    "n_frequencies",
    "sigma",
    "cat_emb_dim",
    "unknown_category_zero",
    "num_scaling",
    "num_embedding_idx",
    "n_bins",
    "n_mixtures",
    "mixture_hidden",
)

_INTERNAL_EMBEDDING_KEYS = (
    "_ple_bins", "_num_input_chunks", "_field_slots", "_estimate_idx", "_reliability_idx",
)

# Constructor parameters filled in by build_model, not user-facing knobs.
_NON_PARAM_KEYS = frozenset(
    {
        "self",
        "embedding",
        "embedding_config",
        "out_dim",
        "n_label_classes",
        "transform_name",
        "robust",
        "found_keys",
        "column_names",
        "n_num",
        "slot_sizes",
        "field_slots",
        "slot_centers",
        "label_bins",
    }
)

# Besides dropout rates and ``*_lr_factor``s, what a fit from ``init_model`` may set anew.
# Everything here steers the start, the training or the retrieval of its rows, or asks
# for a choice that comes with the fitted model.
_FREE_PARAMS = frozenset(
    {
        "sigma",
        "init_mode",
        "zero_init_output",
        "preserve_output_bias_init",
        "member_init",
        "adapter_std",
        "official_adapter_init",
        "feature_sparsity",
        "learnable_sparsity",
        "pytabkit_decay",
        "official_weight_decay",
        "auxiliary_weight",
        "p_label_last",
        "p_label_first",
        "gen_weight",
        "read",
        "label_bins",
        "brier_coefficient",
        "mixture_alpha",
        "shrinkage",
        "virtual_batch_size",
        "sample_rate",
        "context_size",
        "neighbor_rows",
        "candidate_chunk_size",
        "n_fit_orders",
        "fuse_projections",
        "transform_name",
        "robust",
        "n_bins",
        "_ple_bins",
        "found_keys",
    }
)


def register_model(name: str) -> Callable[[Callable[..., nn.Module]], Callable[..., nn.Module]]:
    """Make a network of yours available as ``model=name``. ``docs/design.md`` says where it has
    to keep values that change in the training, or its predictions are wrong without an error."""

    def decorator(builder: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        if name in _MODEL_REGISTRY:
            text = f"Model {name!r} is already registered"
            if _MODEL_REGISTRY[name].__module__.startswith(__name__):
                text += (
                    ", by masamlp itself. Give yours another name, also as \"model\" in the "
                    "manifest.json of estimators that were saved under this one"
                )
            raise ValueError(text)
        _MODEL_REGISTRY[name] = builder
        return builder

    return decorator


register_model("auxiliary_ordinal")(AuxiliaryOrdinalNet)
register_model("resnet")(TabularResNet)
register_model("danet")(DANet)
register_model("lnn")(TabularLNN)
register_model("realmlp")(RealMLPNet)
register_model("hierarchical_realmlp")(HierarchicalRealMLPNet)
register_model("realm")(RealMNet)
register_model("tabr")(TabR)
register_model("ft_transformer")(FTTransformer)
register_model("tab_transformer")(TabTransformer)
register_model("modernnca")(ModernNCA)
register_model("gandalf")(GandalfNet)
register_model("grn")(GRNNet)
register_model("tabm")(TabM)
register_model("gpt")(TabularGPT)
register_model("gnn")(TabularGNN)
register_model("xrfm")(TabularXRFM)


def graph_key(name: str, params: dict) -> str:
    """Equal keys mean the members can train in one vectorized pass."""
    shared = getattr(_MODEL_REGISTRY.get(name), "shared_graph_params", None)
    params = params if shared is None else shared(params)
    # Arrays and tensors by value: their repr shortens and rounds.
    return json.dumps(params, sort_keys=True, default=_plain)


def network_params(name: str, params: dict) -> dict:
    """What decides how the model ``name`` reads its weights, defaults included."""
    full: dict = {}
    for builder in (FeatureEmbedding, _MODEL_REGISTRY.get(name)):
        signature = inspect.signature(builder).parameters if builder is not None else {}
        full.update({k: p.default for k, p in signature.items() if p.default is not p.empty})
    full.update(params)
    key, inner = inner_network(name, full)
    if key is None and full.get("backbone_params"):
        key, inner = "backbone_params", "realmlp"  # what a dict of that name is for
    if key in full and isinstance(full[key] or {}, dict):
        full[key] = network_params(inner, full[key] or {})
    fixed = {
        key: value for key, value in full.items()
        if key not in _FREE_PARAMS and "dropout" not in key and not key.endswith("lr_factor")
    }
    # As a saved model holds them: a tuple becomes a list.
    return json.loads(json.dumps(fixed, default=_plain))


def _plain(value: object) -> object:
    return value.tolist() if hasattr(value, "tolist") else repr(value)


def _check_model_params(name: str, builder: Callable[..., nn.Module], params: dict) -> None:
    """Reject unknown model_params up front with the valid keys spelled out,
    instead of the bare TypeError the constructor would raise."""
    signature = inspect.signature(builder).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.values()):
        return
    unknown = sorted(k for k in params if k not in signature)
    if unknown:
        valid = sorted(k for k in signature if k not in _NON_PARAM_KEYS)
        raise ValueError(
            f"Unknown model_params {unknown} for model {name!r}. Valid keys: {valid}, "
            f"plus the shared embedding keys {sorted(_EMBEDDING_KEYS)}. "
            "See docs/parameters.md."
        )


def embedding_kind(name: str) -> str:
    """How the model reads its inputs: ``"flat"`` (one vector per row),
    ``"tokens"`` (one per column) or ``"fields"`` (FieldTokenizer slots)."""
    return getattr(_MODEL_REGISTRY.get(name), "embedding_kind", "flat")


def reads_tokens(name: str) -> bool:
    """Whether the model takes FieldTokenizer slots instead of scaled inputs."""
    return embedding_kind(name) == "fields"


def model_accepts(name: str, param: str, by_name: bool = False) -> bool:
    """Whether the registered model ``name`` accepts ``param`` in
    ``model_params`` — used to reject an estimator-level option a model does
    not implement with a message naming the option the user actually typed.
    With ``by_name``, a model's ``**kwargs`` do not count."""
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(_MODEL_REGISTRY)}")
    signature = inspect.signature(_MODEL_REGISTRY[name]).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.values()) and not by_name:
        return True
    return param in signature


def is_solved(name: str) -> bool:
    """Whether the model has a ``solve(train, generator)`` that takes the place of
    gradient training (class attribute ``solved = True``)."""
    return getattr(_MODEL_REGISTRY.get(name), "solved", False)


def wraps_trunk(name: str) -> bool:
    """Whether the model is built around another registered one."""
    builder = _MODEL_REGISTRY.get(name)
    return isinstance(builder, type) and issubclass(builder, TrunkWrapper)


def inner_network(name: str, params: dict) -> tuple[str | None, str | None]:
    """Which of ``params`` holds the ``model_params`` of a network inside the model
    ``name``, and the name of that network. Any other registered model may use the same
    key for an argument of its own."""
    if wraps_trunk(name):
        return "trunk_params", params.get("trunk", "realmlp")
    builder = _MODEL_REGISTRY.get(name)
    if isinstance(builder, type) and issubclass(
        builder, HierarchicalRealMLPNet | AuxiliaryOrdinalNet
    ):
        return "backbone_params", "realmlp"
    return None, None


def _made_by(builder: Callable[..., nn.Module], model: nn.Module) -> nn.Module:
    """Mark a network of a registered builder. It can do anything, also if its parts are ours."""
    ours = isinstance(builder, type) and builder.__module__.startswith("masamlp.")
    if not ours:  # a function may have the __module__ of what it wraps
        model.from_registered_builder = True
    return model


def build_model(
    name: str,
    model_params: dict[str, object] | None,
    n_num: int,
    cat_cardinalities: list[int],
    out_dim: int,
    num_embedding: str | None = None,
) -> nn.Module:
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(_MODEL_REGISTRY)}")
    builder = _MODEL_REGISTRY[name]
    params = dict(model_params or {})
    embed_kwargs = {k: params.pop(k) for k in _EMBEDDING_KEYS if k in params}
    private_embed_kwargs = {
        k: params.pop(k) for k in _INTERNAL_EMBEDDING_KEYS if k in params
    }
    # n_bins controls fitting in sklearn.py. Once fitted, FeatureEmbedding
    # only needs the serialized boundaries themselves.
    embed_kwargs.pop("n_bins", None)
    if "_ple_bins" in private_embed_kwargs:
        embed_kwargs["ple_bins"] = private_embed_kwargs["_ple_bins"]
    if "_num_input_chunks" in private_embed_kwargs:
        embed_kwargs["num_input_chunks"] = private_embed_kwargs["_num_input_chunks"]
    if "_estimate_idx" in private_embed_kwargs:
        embed_kwargs["estimate_idx"] = private_embed_kwargs["_estimate_idx"]
        embed_kwargs["reliability_idx"] = private_embed_kwargs["_reliability_idx"]
    elif embed_kwargs.keys() & {"n_mixtures", "mixture_hidden"}:
        raise ValueError("n_mixtures and mixture_hidden need the estimator option estimate_cols")
    _check_model_params(name, builder, params)
    if getattr(builder, "embedding_kind", "flat") == "tokens":
        # num_embedding_idx (num_embedding_cols): whether a token-based model
        # can express "route only some numeric columns through num_embedding"
        # depends on whether it tokenizes numerics at all -- TokenEmbedding
        # itself raises for models that don't (e.g. tab_transformer).
        config = {
            "n_num": n_num,
            "cat_cardinalities": cat_cardinalities,
            "num_embedding": num_embedding,
            **embed_kwargs,
        }
        return _made_by(builder, builder(embedding_config=config, out_dim=out_dim, **params))
    if getattr(builder, "embedding_kind", "flat") == "fields":
        if num_embedding is not None or embed_kwargs:
            raise ValueError(
                f"model={name!r} reads columns as tokens; num_embedding and the shared "
                "embedding model_params do not apply"
            )
        slots = private_embed_kwargs["_field_slots"]
        return _made_by(builder, builder(cat_cardinalities, slots, out_dim, **params))
    if hasattr(builder, "n_extra_numeric"):
        # Inputs the model computes itself, next to the numeric columns and
        # past the numeric embedding, whose bins and indices the caller set.
        if n_num == 0 or embed_kwargs.get("ple_bins") == []:  # nothing to embed
            num_embedding = None
        elif num_embedding is not None and embed_kwargs.get("num_embedding_idx") is None:
            embed_kwargs["num_embedding_idx"] = list(range(n_num))
        params["n_num"] = n_num
        n_extra = builder.n_extra_numeric(params, n_num + len(cat_cardinalities))
    else:
        n_extra = 0
    embedding = FeatureEmbedding(
        n_num + n_extra, cat_cardinalities, num_embedding=num_embedding, **embed_kwargs
    )
    embedding.n_extra = n_extra
    return _made_by(builder, builder(embedding=embedding, out_dim=out_dim, **params))


def build_trunk(
    name: str, params: dict | None, embedding: FeatureEmbedding, out_dim: int
) -> nn.Module:
    """A registered model as the inner network of another one."""
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r} as trunk. Available: {sorted(_MODEL_REGISTRY)}")
    builder, params = _MODEL_REGISTRY[name], dict(params or {})
    problem = None
    if embedding_kind(name) != "flat":
        problem = "reads one token per column; a trunk reads one vector per row"
    elif hasattr(builder, "set_candidates"):
        problem = "retrieves training rows itself"
    elif wraps_trunk(name):
        problem = "is itself wrapped around a trunk"
    elif hasattr(builder, "fit_init"):
        problem = "prepares itself on the training rows (fit_init), which a trunk cannot"
    elif (
        hasattr(builder, "training_terms")
        or getattr(builder, "computes_loss", False)
        or params.get("mixture_alpha")
    ):
        problem = "brings a loss of its own"
    if problem:
        raise ValueError(f"trunk={name!r} does not work here: it {problem}")
    for option in ("tower_groups", "first_layer_groups"):
        if params.get(option) is not None:
            raise ValueError(f"trunk_params cannot hold {option}: the trunk has inputs of its own")
    _check_model_params(name, builder, params)
    trunk = _made_by(builder, builder(embedding=embedding, out_dim=out_dim, **params))
    if hasattr(trunk, "training_terms"):  # an option may add them to the instance
        raise ValueError(f"trunk={name!r} does not work here: it brings a loss of its own")
    return trunk


__all__ = [
    "AuxiliaryOrdinalNet",
    "FeatureEmbedding",
    "TokenEmbedding",
    "LinearTokens",
    "PeriodicEmbedding",
    "PiecewiseLinearEmbedding",
    "PLREmbedding",
    "compute_quantile_bins",
    "GhostBatchNorm1d",
    "ScalingLayer",
    "sparsemax",
    "entmax15",
    "TabularResNet",
    "DANet",
    "TabularLNN",
    "CfCCell",
    "RealMLPNet",
    "HierarchicalRealMLPNet",
    "NTPLinear",
    "RealMNet",
    "BatchEnsembleLinear",
    "EnsembleNTPHead",
    "TabR",
    "FTTransformer",
    "TabTransformer",
    "TabM",
    "TabularGPT",
    "TabularGNN",
    "TabularXRFM",
    "EnsembleHead",
    "ModernNCA",
    "GandalfNet",
    "GatedFeatureLearningUnit",
    "GRNNet",
    "GatedResidualBlock",
    "t_softmax",
    "register_model",
    "build_model",
    "model_accepts",
    "reads_tokens",
]
