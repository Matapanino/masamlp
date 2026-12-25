"""Estimator-parameter presets for published training recipes.

Presets return plain kwargs dicts so they stay transparent and overridable:

    from masamlp import MasaClassifier
    from masamlp.presets import realmlp_params

    clf = MasaClassifier(**{**realmlp_params("classification"), "n_epochs": 128})
"""

from __future__ import annotations

import math
from typing import Any


def modernnca_params() -> dict[str, Any]:
    """Opt-in TALENT ModernNCA model/optimizer recipe (39b54024).

    Matches ``TALENT/configs/default/modernNCA.json``; preprocessing,
    stopping and batch size remain caller choices. To compare one factor
    at a time, take only the embedding fields, learning_rate, or weight_decay.
    """
    return {
        "model": "modernnca",
        "num_embedding": "plr-lite",
        "model_params": {
            "dim": 128, "dropout": 0.1, "d_block": 512, "n_blocks": 0,
            "temperature": 1.0, "sample_rate": 0.5,
            "n_frequencies": 77, "sigma": 0.04431360576139521, "d_num_embedding": 34,
        },
        "optimizer": "adamw", "learning_rate": 0.01, "weight_decay": 2e-4,
    }


def realmlp_params(task: str = "regression") -> dict[str, Any]:
    """The RealMLP-TD-S training recipe (Holzmüller et al. 2024).

    Robust-scale-smooth-clip preprocessing over one-hot categories, the
    coslog4 per-step schedule, Adam with ``betas=(0.9, 0.95)``, base lr 0.04
    (classification, with label smoothing 0.1) / 0.07 (regression), batch
    size 256 for 256 epochs. For ``"survival"``, which the paper does not cover, those of
    classification without the smoothing. Architecture defaults (scaling layer, SELU/Mish,
    zero-init output) come with ``model="realmlp"``. Add
    ``model_params={"num_embedding": "pbld"}`` — via ``num_embedding="pbld"``
    on the estimator — to move toward RealMLP-TD.
    """
    if task not in ("regression", "classification", "survival"):
        raise ValueError("task must be 'regression', 'classification' or 'survival'")
    regression = task == "regression"
    params: dict[str, Any] = {
        "model": "realmlp",
        "numeric_scaler": "rssc",
        "cat_encoding": "onehot",
        "n_epochs": 256,
        "batch_size": 256,
        "optimizer": "adam",
        "optimizer_betas": (0.9, 0.95),
        "lr_scheduler": "coslog4",
        "learning_rate": 0.07 if regression else 0.04,
    }
    if task == "classification":
        params["label_smoothing"] = 0.1
    if task == "survival":
        params["model_params"] = {"activation": "selu"}  # MasaClassifier has it by default
    return params


def realmlp_td_params(task: str = "regression", pytabkit_fidelity: bool = False) -> dict[str, Any]:
    """The full RealMLP-TD recipe (Holzmüller et al. 2024, per pytabkit's
    defaults), on top of TD-S: parametric activations (lr x0.1), scheduled
    dropout 0.15 (flat_cos), weight decay 2e-2 (flat_cos, none on biases),
    PBLD numeric embeddings (sigma 0.1, 16 frequencies, 4 dims, lr x0.1),
    hybrid categorical encoding (one-hot up to 9 categories, embeddings of
    size 8 above), lr 0.04 (classification) / 0.2 (regression), and output
    clipping for regression. ``"survival"``, which the paper does not cover, takes the
    settings of classification without label smoothing.

    Every value above matches pytabkit's ``DefaultParams.RealMLP_TD_CLASS``
    /``_REG``. Three *structural* choices did not, up to 0.8.0, and are what
    ``pytabkit_fidelity=True`` switches on (0.9.0):

    * ``init_mode="std+he5"`` — pytabkit's data-driven layerwise init
      (``weight_init_mode='std'``, ``bias_init_mode='he+5'``) instead of the
      standalone TD-S reference's ``N(0, 1)`` draw;
    * ``zero_init_output=False`` — TD initializes its output layer like any
      other layer (only TD-**S** zeroes it);
    * ``scale_position="first_layer"`` — TD's ``add_front_scale`` diagonal
      gain sits on the first hidden layer's *input*, i.e. after the PBLD
      embedding, not on the raw numerics.

    It also sets ``onehot_max_categories=8`` (pytabkit's
    ``max_one_hot_cat_size=9`` counts its reserved missing slot) and
    ``drop_last=True`` (its dataloader default). The weight decay is
    unchanged: AdamW is decoupled and lr-scaled, but pytabkit additionally
    squares its per-parameter lr/wd factors. This preset alone does not
    reproduce that decay rule or guarantee full pytabkit equivalence.

    The default (``pytabkit_fidelity=False``) is unchanged from 0.8.0, so
    existing results reproduce.
    """
    if task not in ("regression", "classification", "survival"):
        raise ValueError("task must be 'regression', 'classification' or 'survival'")
    regression = task == "regression"
    params: dict[str, Any] = {
        "model": "realmlp",
        "model_params": {
            "num_scaling": True,
            "activation": "mish" if regression else "selu",
            "use_parametric_act": True,
            "act_lr_factor": 0.1,
            "dropout": 0.15,
            "dropout_schedule": "flat_cos",
            "plr_lr_factor": 0.1,
            "d_num_embedding": 4,
            "n_frequencies": 16,
            "sigma": 0.1,
            "cat_emb_dim": 8,
        },
        "num_embedding": "pbld",
        "numeric_scaler": "rssc",
        "cat_encoding": "hybrid",
        "n_epochs": 256,
        "batch_size": 256,
        "optimizer": "adamw",
        "optimizer_betas": (0.9, 0.95),
        "lr_scheduler": "coslog4",
        "learning_rate": 0.2 if regression else 0.04,
        "weight_decay": 2e-2,
        "weight_decay_schedule": "flat_cos",
    }
    if task == "classification":
        params["label_smoothing"] = 0.1
    elif regression:
        params["clip_predictions"] = True
    if pytabkit_fidelity:
        params["model_params"] = {
            **params["model_params"],
            "init_mode": "std+he5",
            "zero_init_output": False,
            "scale_position": "first_layer",
        }
        params["onehot_max_categories"] = 8
        params["drop_last"] = True
    return params


def realm_td_params(
    task: str = "regression", pytabkit_fidelity: bool = False, k: int = 8
) -> dict[str, Any]:
    """The RealMLP-TD recipe on the **RealM** architecture: the same backbone
    and the same training recipe as :func:`realmlp_td_params`, with the
    single model replaced by a ``k``-member full BatchEnsemble.

    Only the architecture changes — every training knob (coslog4 lr,
    flat_cos weight decay and dropout, PBLD embeddings, label smoothing,
    ``pytabkit_fidelity``) is inherited unchanged, because RealM's members
    train as ordinary predictors on the mean of their per-member losses.

    The three ensembling knobs are spelled out so they are easy to override:

    * ``k`` (default 8) — members. Parameter cost stays near one backbone but
      compute is ~k member-forwards, and one ``(n, k, d)`` activation grows
      linearly in ``k``; ``k=32`` is a scale-up confirmation, not a first try.
    * ``adapter_lr_factor`` (default 1.0) — learning-rate factor for every
      per-member parameter. The TabM-style tuning space is {1, 2, 4}.
    * ``member_init`` (default ``"auto"``) — the first adapter's init;
      ``"auto"`` picks ``"normal"`` here, because the recipe uses PBLD
      numeric embeddings.
    """
    params = realmlp_td_params(task, pytabkit_fidelity=pytabkit_fidelity)
    params["model"] = "realm"
    params["model_params"] = {
        **params["model_params"],
        "k": k,
        "adapter_lr_factor": 1.0,
        "member_init": "auto",
    }
    return params


def tabm_params(k: int = 32) -> dict[str, Any]:
    """Default recipe of the TabM authors (TabM with piecewise-linear embeddings).

    The learning rate is constant, so training runs until the validation score has
    not improved for 16 epochs: ``fit`` needs an ``eval_set``, or the estimator a
    ``validation_fraction``. Tune the learning rate (1e-4 to 5e-3), weight decay
    (0, or 1e-4 to 1e-1), ``d`` and ``n_blocks`` first.
    A ``k`` of 16 or 24 is enough for exploration.
    """
    return {
        "model": "tabm",
        "num_embedding": "ple",
        "model_params": {
            "variant": "full", "k": k, "d": 512, "dropout": 0.1,
            "n_bins": 48, "d_num_embedding": 16,
        },
        "n_epochs": 256,
        "early_stopping_rounds": 16,
        "batch_size": 256,
        "optimizer": "adamw",
        "learning_rate": 2e-3,
        "weight_decay": 3e-4,
        "grad_clip": 1.0,
    }


def gpt_params() -> dict[str, Any]:
    """Starting recipe for ``model="gpt"``, the generative classifier: a short
    one-cycle schedule with gradient clipping. Meant for large tables on a GPU;
    for small ones, reduce ``d_model``/``n_layers`` and train longer."""
    return {
        "model": "gpt",
        "model_params": {"d_model": 256, "n_layers": 6, "n_heads": 8, "dropout": 0.1},
        "n_epochs": 10,
        "batch_size": 1024,
        "optimizer": "adamw",
        "learning_rate": 2e-3,
        "weight_decay": 0.01,
        "lr_scheduler": "onecycle",
        "grad_clip": 1.0,
    }


def xrfm_params() -> dict[str, Any]:
    """Preprocessing for ``model="xrfm"``, whose kernel measures distances. On
    standardized columns, two rows are on average as far apart as two different
    categories in the 0/1 columns that the model makes itself. The default quantile
    scaler would put the two values of a 0/1 column 5 apart or more, and
    ``cat_encoding="onehot"`` scales the categories too."""
    return {"model": "xrfm", "numeric_scaler": "standard", "cat_encoding": "embedding"}


def aoarm_params(n_rows: int | None = None) -> dict[str, Any]:
    """Starting recipe for ``model="gpt"`` as an any-order autoregressive model of the row
    and its label, for both estimators: ``label_position="any"`` and ``exact_numbers``.

    ``n_rows``, the number of training rows, sets the size of the network, the batch size
    and the epochs, so that a small table too gets about a thousand updates (at most 60
    epochs). Without it, the size and schedule of :func:`gpt_params`.
    """
    params = gpt_params()
    params["model_params"].update(label_position="any", exact_numbers=True)
    if n_rows is None or n_rows >= 200_000:
        return params
    if n_rows >= 20_000:
        size, batch = {"d_model": 128, "n_layers": 4, "n_heads": 8}, 256
    else:
        size, batch = {"d_model": 64, "n_layers": 3, "n_heads": 4}, 64 if n_rows >= 2000 else 32
    params["model_params"].update(size)
    epochs = min(max(math.ceil(1000 * batch / n_rows), 10), 60)
    return {**params, "batch_size": batch, "n_epochs": epochs}
