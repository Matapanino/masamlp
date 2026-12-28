"""RealMLP — Holzmüller et al. 2024, "Better by Default: Strong Pre-Tuned
MLPs and Boosted Trees on Tabular Data" (arXiv:2407.04491).

The architecture follows the author's MIT-licensed standalone TD-S reference
(dholzmueller/realmlp-td-s_standalone): a learnable per-feature scaling
layer (via ``FeatureEmbedding``'s ``num_scaling``), neural-tangent-
parametrized linear layers, SELU/Mish activations, and a zero-initialized
output layer. The RealMLP-TD extras (per pytabkit's Apache-2.0
implementation) are available as options: parametric activations
(``x + (act(x) - x) * alpha`` with per-unit learnable ``alpha``, trained at
``act_lr_factor``), flat_cos-scheduled dropout, PBLD numeric embeddings with
their own learning-rate factor, and — at the trainer level — flat_cos
weight decay with zero decay on biases.

The matching training recipes live in :mod:`masamlp.presets`
(``realmlp_params`` for TD-S, ``realmlp_td_params`` for TD).

Since 0.9.0 the remaining TD fidelity knobs are options, all defaulting to
the 0.8.0 behaviour: ``init_mode="std+he5"`` for pytabkit's data-driven
layerwise init, ``zero_init_output=False`` for TD's non-zero output layer,
``scale_position="first_layer"`` to put the diagonal gain on the first
layer's input (where TD puts it) rather than on the raw numerics (where
TD-S puts it), and explicit ``scale_lr_factor`` / ``first_layer_lr_factor``
/ ``bias_lr_factor``.

0.9.1 adds the opt-in **input routing** half of the architecture:
``linear_skip_idx`` puts a zero-initialized linear map from a subset of the
numeric inputs straight onto the logits
(``raw = trunk(x) + x_skip @ W_skip + b_skip``), trained in its own param
group at ``linear_skip_lr_factor`` with no weight decay. Its counterpart on
the input side is :class:`~masamlp.models.base.FeatureEmbedding`'s
``num_embedding_idx``, which restricts the numeric embedding to a subset of
the columns. Both default to ``None`` = the 0.9.0 model, byte for byte.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cached_property
from typing import NamedTuple

import torch
from torch import Tensor, nn

from masamlp.core.schedules import resolve_schedule
from masamlp.models.base import FeatureEmbedding, _resolve_column_idx
from masamlp.models.layers import Mish, ScalingLayer, mish

_ACTIVATIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "mish": mish,
    "selu": torch.selu,
    "relu": torch.relu,
    "silu": torch.nn.functional.silu,
}


#: ``init_mode`` values.  ``"ntp"`` is the standalone TD-S reference's
#: ``N(0, 1)`` draw for both weight and bias — masaMLP's behaviour through
#: 0.8.0.  ``"std+he5"`` is pytabkit's RealMLP-**TD** default
#: (``weight_init_mode="std"``, ``bias_init_mode="he+5"``): a sequential,
#: layer-by-layer, *data-driven* init that needs a batch of training rows.
#: ``"std+negud2"`` keeps those weights and selects pytabkit's tuned
#: ``bias_init_mode="neg-uniform-dynamic-2"`` instead.
_INIT_MODES = ("ntp", "std+he5", "std+negud2")


def _heplus_bias(pre: Tensor, n_simplex: int = 5) -> Tensor:
    """pytabkit's ``he+5`` bias: for every unit, minus a random Exp(1)-simplex
    convex combination of ``n_simplex`` sampled pre-activations of that unit.

    This puts each unit's activation threshold at a random data point, so
    roughly half the units start on the active side of the nonlinearity.
    """
    n_rows, n_units = pre.shape
    idx = torch.randint(0, n_rows, (n_units, n_simplex), device=pre.device)
    w = torch.distributions.Exponential(1.0).sample((n_units, n_simplex)).to(pre.device)
    w = w / w.sum(dim=1, keepdim=True)
    cols = torch.arange(n_units, device=pre.device)
    picked = torch.stack([pre[idx[:, i], cols] for i in range(n_simplex)], dim=1)
    return -(picked * w.to(pre.dtype)).sum(dim=1)


def _data_init_bias(pre: Tensor, mode: str) -> Tensor:
    if mode == "he+5":
        return _heplus_bias(pre)
    if mode == "neg-uniform-dynamic-2":
        # pytabkit/models/nn_models/nn.py:252. The mean lies outside the
        # std multiplier, unlike the older "neg-uniform-dynamic" option.
        mean = pre.mean(dim=0)
        std = pre.std(dim=0, correction=0)
        return -mean - std * math.sqrt(3) * torch.rand(pre.shape[1], device=pre.device)
    raise ValueError(f"Unknown bias_init_mode {mode!r}")


class NTPLinear(nn.Module):
    """Linear layer in the neural-tangent parametrization: weights are drawn
    from N(0, 1) and the forward pass scales by ``1/sqrt(in_features)``,
    which shifts the effective per-layer learning rates.

    Construction always uses the ``"ntp"`` draw (``W, b ~ N(0, 1)``).  The
    data-driven ``"std+he5"`` / ``"std+negud2"`` init is applied afterwards by
    :meth:`RealMLPNet.data_init`, which needs the activations reaching this
    layer and therefore cannot run at construction time.
    """

    def __init__(self, in_features: int, out_features: int, zero_init: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        factor = 0.0 if zero_init else 1.0
        self.weight = nn.Parameter(factor * torch.randn(in_features, out_features))
        self.bias = nn.Parameter(factor * torch.randn(out_features))

    def forward(self, x: Tensor) -> Tensor:
        return (1.0 / math.sqrt(self.in_features)) * (x @ self.weight) + self.bias

    @torch.no_grad()
    def data_init_(self, x: Tensor, bias_init_mode: str = "he+5") -> Tensor:
        """pytabkit's ``std`` weight + selected bias init, given the batch of
        activations ``x`` that reaches this layer.  Returns this layer's
        output on ``x`` so the caller can walk the trunk.

        ``std``: redraw ``W ~ N(0, 1)`` and divide each output column by the
        sample std of that column's pre-activation, so every unit's
        pre-activation has **unit std** on the init batch
        (``pytabkit/models/nn_models/nn.py:166-169``).
        """
        w = torch.randn_like(self.weight)
        pre = (x @ w) / math.sqrt(self.in_features)
        std = pre.std(dim=0, correction=0, keepdim=True)
        # A constant unit has no variance to normalize; keep its random weight scale.
        std = torch.where(std == 0, torch.ones_like(std), std.clamp_min(1e-30))
        self.weight.copy_(w / std)
        pre = pre / std
        self.bias.copy_(_data_init_bias(pre, bias_init_mode))
        return pre + self.bias


def _first_layer_coordinates(
    groups: list[list[int]], chunks: list[int], param: str = "first_layer_groups"
) -> list[list[int]]:
    """Expand a complete disjoint partition of embedding chunks to coordinates."""
    message = f"{param} must partition every embedding feature chunk exactly once"
    if not isinstance(groups, (list, tuple)) or not groups:
        raise ValueError(message)
    seen: list[int] = []
    expanded: list[list[int]] = []
    offsets = [0]
    for width in chunks:
        offsets.append(offsets[-1] + width)
    for group in groups:
        if not isinstance(group, (list, tuple)) or not group:
            raise ValueError(message)
        coordinates = []
        for feature in group:
            if (isinstance(feature, bool) or not isinstance(feature, int)
                    or feature < 0 or feature >= len(chunks)):
                raise ValueError(message)
            seen.append(feature)
            coordinates.extend(range(offsets[feature], offsets[feature + 1]))
        expanded.append(coordinates)
    if sorted(seen) != list(range(len(chunks))):
        raise ValueError(message)
    return expanded


class GroupedNTPLinear(NTPLinear):
    """NTP layer with disjoint input groups and group-specific fan-in scaling.

    Hidden units are assigned contiguous, nearly equal blocks in group order.
    Multiplication by a fixed mask enforces the restriction after every optimizer
    step, including weight decay. Data-driven initialization uses the same mask.
    """

    def __init__(self, in_features: int, out_features: int, groups: list[list[int]]) -> None:
        if len(groups) > out_features:
            raise ValueError("first_layer_groups needs at least one hidden unit per group")
        super().__init__(in_features, out_features)
        mask = torch.zeros(in_features, out_features)
        scale = torch.empty(out_features)
        start = 0
        for i, inputs in enumerate(groups):
            width = out_features // len(groups) + int(i < out_features % len(groups))
            mask[inputs, start:start + width] = 1
            scale[start:start + width] = 1 / math.sqrt(len(inputs))
            start += width
        self.register_buffer("group_mask", mask)
        self.register_buffer("group_scale", scale)

    def forward(self, x: Tensor) -> Tensor:
        return (x @ (self.weight * self.group_mask)) * self.group_scale + self.bias

    @torch.no_grad()
    def data_init_(self, x: Tensor, bias_init_mode: str = "he+5") -> Tensor:
        w = torch.randn_like(self.weight)
        pre = (x @ (w * self.group_mask)) * self.group_scale
        std = pre.std(dim=0, correction=0, keepdim=True)
        # A constant unit has no variance to normalize; keep its random weight scale.
        std = torch.where(std == 0, torch.ones_like(std), std.clamp_min(1e-30))
        self.weight.copy_(w / std)
        pre = pre / std
        self.bias.copy_(_data_init_bias(pre, bias_init_mode))
        return pre + self.bias


class ParametricActivation(nn.Module):
    """RealMLP-TD: ``x + (act(x) - x) * alpha`` with per-unit learnable
    ``alpha`` (init 1 — plain activation), so each unit can interpolate
    between identity and the nonlinearity."""

    def __init__(self, n_units: int, fn: Callable[[Tensor], Tensor]) -> None:
        super().__init__()
        self.fn = fn
        self.alpha = nn.Parameter(torch.ones(n_units))

    def forward(self, x: Tensor) -> Tensor:
        return x + (self.fn(x) - x) * self.alpha


class ScheduledDropout(nn.Module):
    """Dropout whose probability is scaled by a factor the trainer updates
    per step (RealMLP-TD's flat_cos or an opt-in shared schedule).

    The probability lives in a 0-dim buffer (non-persistent — absent from
    state_dicts, moves with ``.to()``): ``F.dropout`` takes ``p`` as an op
    attribute, so a per-step Python float would bake a new constant into
    every compiled XLA graph and recompile every step; a tensor operand
    keeps one graph on every device."""

    def __init__(self, p: float) -> None:
        super().__init__()
        self.base_p = p
        self.register_buffer("_keep", torch.tensor(1.0 - p), persistent=False)

    def set_factor(self, factor: float) -> None:
        self._keep.fill_(1.0 - self.base_p * factor)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x
        keep = self._keep.to(x.dtype)
        return x * (torch.rand_like(x) < keep) / keep


class _RealMLPTower(nn.Module):
    """A complete RealMLP trunk over fixed, whole embedding feature chunks."""

    def __init__(
        self,
        coordinates: list[int],
        hidden_sizes: tuple[int, ...] | list[int],
        activation: str,
        use_parametric_act: bool,
        dropout: float,
        dropout_schedule: str,
    ) -> None:
        super().__init__()
        self.register_buffer("indices", torch.tensor(sorted(coordinates), dtype=torch.int64))
        fn = _ACTIVATIONS[activation]
        act_cls = {"mish": Mish, "selu": nn.SELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        layers: list[nn.Module] = []
        d_in = len(coordinates)
        for width in hidden_sizes:
            layers.append(NTPLinear(d_in, width))
            layers.append(ParametricActivation(width, fn) if use_parametric_act else act_cls())
            if dropout > 0:
                layers.append(
                    ScheduledDropout(dropout)
                    if dropout_schedule != "none"
                    else nn.Dropout(dropout)
                )
            d_in = width
        self.trunk = nn.Sequential(*layers)

    def forward(self, h: Tensor) -> Tensor:
        return self.trunk(h.index_select(1, self.indices))


class BinaryColumns(NamedTuple):
    """Valid only for slices of one encoded table, never stored on the model."""

    source: Tensor  # input positions before num_embedding_idx
    levels: Tensor  # (2, binary features), before learnable scaling
    binary: Tensor  # positions within the PLR
    other: Tensor
    order: Tensor  # first-layer rows, binary first, then all remaining coordinates


class RealMLPNet(nn.Module):
    def __init__(
        self,
        embedding: FeatureEmbedding,
        out_dim: int,
        hidden_sizes: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "mish",
        dropout: float = 0.0,
        dropout_schedule: str = "none",
        use_parametric_act: bool = False,
        act_lr_factor: float = 0.1,
        plr_lr_factor: float = 1.0,
        init_mode: str = "ntp",
        zero_init_output: bool = True,
        scale_position: str = "input",
        scale_lr_factor: float = 6.0,
        first_layer_lr_factor: float = 1.0,
        bias_lr_factor: float = 0.1,
        linear_skip_idx: list[int] | None = None,
        linear_skip_lr_factor: float = 1.0,
        first_layer_groups: list[list[int]] | None = None,
        tower_groups: list[list[int]] | None = None,
        *,
        tower_remainder: bool = False,
        tower_hidden_sizes: tuple[int, ...] | list[int] | None = None,
        preserve_output_bias_init: bool = False,
        pytabkit_decay: bool = False,
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unknown activation {activation!r}. Expected {set(_ACTIVATIONS)}")
        resolve_schedule(dropout_schedule, parameter="dropout_schedule")
        if init_mode not in _INIT_MODES:
            raise ValueError(f"Unknown init_mode {init_mode!r}. Expected one of {_INIT_MODES}")
        if scale_position not in ("input", "first_layer"):
            raise ValueError(
                f"Unknown scale_position {scale_position!r}. Expected 'input' or 'first_layer'"
            )
        tower_coordinates = None
        if tower_groups is None and (tower_remainder or tower_hidden_sizes is not None):
            raise ValueError("tower_remainder and tower_hidden_sizes need tower_groups")
        tower_widths = hidden_sizes if tower_hidden_sizes is None else tower_hidden_sizes
        if tower_groups is not None:
            if first_layer_groups is not None:
                raise ValueError("tower_groups and first_layer_groups are mutually exclusive")
            if any(not sizes or min(sizes) < 1 for sizes in (hidden_sizes, tower_widths)):
                raise ValueError("tower_groups requires hidden_sizes with positive widths")
            tower_coordinates = _first_layer_coordinates(
                tower_groups, embedding.feature_chunk_sizes, "tower_groups"
            )
        self.embedding = embedding
        self.dropout_schedule = dropout_schedule
        self.act_lr_factor = act_lr_factor
        self.plr_lr_factor = plr_lr_factor
        self.init_mode = init_mode
        # Estimator hook (sklearn.py): only a model that answers True gets a
        # batch of rows, so every other model's RNG stream is untouched.
        self.needs_data_init = init_mode != "ntp"
        self.zero_init_output = zero_init_output
        # The estimator normally applies an output-prior bias after this
        # hook. Preserve the tuned bias only for the explicitly new mode;
        # the existing std+he5 recipe keeps its historical prior handling
        # unless the caller asks for the model's own bias.
        self.preserve_output_bias_init = preserve_output_bias_init or (
            init_mode == "std+negud2" and not zero_init_output
        )
        self.pytabkit_decay = pytabkit_decay
        self.scale_position = scale_position
        self.scale_lr_factor = scale_lr_factor
        self.first_layer_lr_factor = first_layer_lr_factor
        self.bias_lr_factor = bias_lr_factor
        # RealMLP-TD-S scales the RAW numeric inputs; pytabkit's RealMLP-TD
        # puts its ``add_front_scale`` diagonal gain on the FIRST LAYER's
        # input instead — i.e. after the PBLD numeric embedding and beside
        # the one-hots and categorical embeddings
        # (``pytabkit/models/nn_models/models.py:279-280``).  With
        # ``scale_position="first_layer"`` the embedding's scaling layer is
        # relocated here; ``ScalingLayer`` holds no RNG draw, so moving it
        # leaves every other parameter's initialization byte-unchanged.
        self.front_scale: nn.Module | None = None
        if scale_position == "first_layer" and embedding.scaling is not None:
            embedding.scaling = None
        fn = _ACTIVATIONS[activation]
        act_cls = {"mish": Mish, "selu": nn.SELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        layers: list[nn.Module] = []
        d_in = embedding.d_out
        groups = None
        if first_layer_groups is not None:
            if not hidden_sizes:
                raise ValueError("first_layer_groups requires a hidden layer")
            groups = _first_layer_coordinates(first_layer_groups, embedding.feature_chunk_sizes)
            if len(groups) > hidden_sizes[0]:
                raise ValueError("first_layer_groups needs at least one hidden unit per group")
        self.towers: nn.ModuleList | None = None
        self.trunk: nn.Sequential | None = None
        if tower_coordinates is not None and (len(tower_coordinates) > 1 or tower_remainder):
            self.towers = nn.ModuleList([
                _RealMLPTower(coordinates, tower_widths, activation, use_parametric_act,
                              dropout, dropout_schedule)
                for coordinates in tower_coordinates
            ])
        if self.towers is None or tower_remainder:
            # None and one full group retain the original dense construction,
            # including parameter registration order and every RNG draw.
            for i, width in enumerate(tower_widths if self.towers is None else hidden_sizes):
                if i == 0 and groups is not None and len(groups) > 1:
                    layers.append(GroupedNTPLinear(d_in, width, groups))
                else:
                    layers.append(NTPLinear(d_in, width))
                layers.append(ParametricActivation(width, fn) if use_parametric_act else act_cls())
                if dropout > 0:
                    layers.append(
                        ScheduledDropout(dropout)
                        if dropout_schedule != "none"
                        else nn.Dropout(dropout)
                    )
                d_in = width
            if layers and groups is None:
                layers[0].in_features = getattr(embedding, "fan_in", embedding.d_out)
            self.trunk = nn.Sequential(*layers)
        self.remainder_layer: NTPLinear | None = None
        if self.towers is not None:
            if self.trunk is not None:
                self.remainder_layer = NTPLinear(d_in, out_dim, zero_init=zero_init_output)
                nn.init.zeros_(self.remainder_layer.bias)  # one start value: the output layer's
            d_in = len(self.towers) * tower_widths[-1]
        self.output_layer = NTPLinear(d_in, out_dim, zero_init=zero_init_output)
        if scale_position == "first_layer" and getattr(embedding, "num_scaling", True):
            self.front_scale = ScalingLayer(embedding.d_out)
        # Additive linear skip (0.9.1): a linear map from a subset of the
        # model's numeric inputs straight onto the logits. Zero-initialized,
        # so switching it on draws no random numbers and costs nothing at
        # init — every other parameter stays byte-identical, and the head's
        # bias initialization is unaffected. Selection goes through a fixed
        # int64 buffer (no data-dependent shapes; moves with ``.to()``).
        self.linear_skip_idx = _resolve_column_idx(
            linear_skip_idx, embedding.n_num, "linear_skip_idx"
        )
        self.linear_skip_lr_factor = linear_skip_lr_factor
        self.skip_weight: nn.Parameter | None = None
        self.skip_bias: nn.Parameter | None = None
        if self.linear_skip_idx is not None:
            self.register_buffer(
                "_skip_idx",
                torch.tensor(self.linear_skip_idx, dtype=torch.int64),
                persistent=False,
            )
            self.skip_weight = nn.Parameter(torch.zeros(len(self.linear_skip_idx), out_dim))
            self.skip_bias = nn.Parameter(torch.zeros(out_dim))

    @staticmethod
    def shared_graph_params(params: dict) -> dict:
        """``params`` without the settings that members trained in one
        vectorized pass may choose freely: initialization, optimizer factors
        and the rate of a scheduled dropout never change the forward graph."""
        free = {
            "act_lr_factor", "plr_lr_factor", "scale_lr_factor", "first_layer_lr_factor",
            "bias_lr_factor", "linear_skip_lr_factor", "pytabkit_decay", "init_mode",
            "zero_init_output", "preserve_output_bias_init", "sigma",
        }  # fmt: skip
        shared = {key: value for key, value in params.items() if key not in free}
        if shared.get("dropout", 0) > 0 and shared.get("dropout_schedule", "none") != "none":
            shared["dropout"] = "scheduled"
        return shared

    @cached_property
    def _scheduled_dropouts(self) -> list[nn.Module]:
        return [m for m in self.modules() if isinstance(m, ScheduledDropout)]

    def set_schedule_t(self, t: float) -> None:
        """Trainer hook: update scheduled dropout with training progress."""
        schedule = resolve_schedule(self.dropout_schedule, parameter="dropout_schedule")
        if schedule is not None:
            factor = schedule(t)
            for module in self._scheduled_dropouts:
                module.set_factor(factor)

    def _binary_first(self, x: Tensor, cats: Tensor, cols: BinaryColumns) -> Tensor:
        """Project both possible embeddings per column through their own weight rows."""
        emb = self.embedding
        first = self.trunk[0]
        levels = cols.levels
        # Compare before scaling: even at scale zero the two scale gradients differ.
        indicators = x.index_select(1, cols.source).unsqueeze(-1) == levels.T
        if emb.scaling is not None:
            levels = levels * emb.scaling.scale.index_select(0, cols.source)
        values = emb.num_embedding._project(levels, cols.binary)
        rest = emb(x, cats, plr_columns=cols.other)
        n = values.shape[1] * values.shape[2]
        if self.front_scale is not None:
            gain = self.front_scale.scale.index_select(0, cols.order)
            values = values * gain[:n].view(values.shape[1:])
            rest = rest * gain[n:]

        # Keep both contributions instead of subtracting them (cancellation).
        weights = first.weight.index_select(0, cols.order)
        binary_w, rest_w = weights.split([n, rest.shape[1]])
        per_column = binary_w.view(*values.shape[1:], weights.shape[1])
        projected = torch.bmm(values.transpose(0, 1), per_column).flatten(0, 1)
        pre = indicators.flatten(1).to(x.dtype) @ projected
        if rest.shape[1]:
            pre = torch.addmm(pre, rest, rest_w)
        return (1.0 / math.sqrt(first.in_features)) * pre + first.bias

    def forward(self, x_num: Tensor, x_cat: Tensor,
                *, binary: BinaryColumns | None = None) -> Tensor:
        if binary is not None:
            h = self._binary_first(x_num, x_cat, binary)
            for i in range(1, len(self.trunk)):
                h = self.trunk[i](h)
            out = self.output_layer(h)
        else:
            h = self.embedding(x_num, x_cat)
            if self.front_scale is not None:
                h = self.front_scale(h)
            if self.towers is None:
                out = self.output_layer(self.trunk(h))
            else:
                # The packed head's 1/sqrt(G * width) becomes 1/sqrt(width)
                # for each additive readout, with one shared output bias.
                out = self.output_layer(
                    math.sqrt(len(self.towers))
                    * torch.cat([tower(h) for tower in self.towers], dim=1)
                )
                remainder = getattr(self, "remainder_layer", None)  # absent from pre-0.16 pickles
                if remainder is not None:
                    out = out + remainder(self.trunk(h))
        if self.skip_weight is not None:
            # The skip reads the numeric input as the preprocessor produced
            # it — before the learnable scaling layer and before any numeric
            # embedding — so its weights are plain per-unit output coefficients.
            skip = x_num.index_select(1, self._skip_idx)
            out = out + skip @ self.skip_weight + self.skip_bias
        return out

    @torch.no_grad()
    def data_init(self, x_num: Tensor, x_cat: Tensor) -> None:
        """Estimator hook: run pytabkit's data-driven RealMLP-TD init.

        A no-op under the default ``init_mode="ntp"``. Under ``"std+he5"``
        or ``"std+negud2"``
        the trunk is walked layer by layer on the given batch of *already
        preprocessed* rows: each :class:`NTPLinear` is re-initialized so its
        pre-activations have unit std. Biases use ``he+5`` random data
        points or ``neg-uniform-dynamic-2`` mean/std offsets, respectively,
        using the activations the previous (already re-initialized) layers
        actually produce. A zero-initialized output layer is left alone.
        """
        if self.init_mode == "ntp":
            return
        bias_mode = "neg-uniform-dynamic-2" if self.init_mode == "std+negud2" else "he+5"
        was_training = self.training
        self.eval()                      # dropout must be identity during the walk
        h = self.embedding(x_num, x_cat)
        if self.front_scale is not None:
            h = self.front_scale(h)
        dense = h
        for module in self.trunk or ():
            dense = (
                module.data_init_(dense, bias_mode)
                if isinstance(module, NTPLinear) else module(dense)
            )
        if self.towers is None:
            h = dense
        else:
            if self.remainder_layer is not None and not self.zero_init_output:
                self.remainder_layer.data_init_(dense, bias_mode)
                self.remainder_layer.bias.zero_()
            outputs = []
            for tower in self.towers:
                branch = h.index_select(1, tower.indices)
                for module in tower.trunk:
                    branch = (
                        module.data_init_(branch, bias_mode)
                        if isinstance(module, NTPLinear) else module(branch)
                    )
                outputs.append(branch)
            h = math.sqrt(len(self.towers)) * torch.cat(outputs, dim=1)
        if not self.zero_init_output:
            self.output_layer.data_init_(h, bias_mode)
        if was_training:
            self.train()

    def param_groups(self) -> list[dict]:
        """RealMLP's per-group hyperparameters: the scaling layer at
        ``scale_lr_factor`` (6x by default), NTP weights 1x, NTP biases
        ``bias_lr_factor`` (0.1x) with no weight decay, parametric
        activations at ``act_lr_factor``, numeric embeddings at
        ``plr_lr_factor``.

        ``first_layer_lr_factor`` multiplies the first trunk layer's weight
        **and** bias factors — as pytabkit does
        (``pytabkit/models/nn_models/models.py:283-284``) — and never the
        scaling layer or the numeric embedding.

        The additive linear skip (``linear_skip_idx``) gets its own group at
        ``linear_skip_lr_factor`` with **zero weight decay**: it is a small,
        directly interpretable linear term whose scale should be set by the
        data, not shrunk by the trunk's regularizer.
        """
        ntp = [m for m in self.modules() if isinstance(m, NTPLinear)]
        first_layer = next((m for m in self.trunk or () if isinstance(m, NTPLinear)), None)
        first = [first_layer] if first_layer is not None else []
        first += [tower.trunk[0] for tower in self.towers or ()]
        rest = [m for m in ntp if m not in first]
        weights = [m.weight for m in rest]
        biases = [m.bias for m in rest]
        scale = (
            list(self.embedding.scaling.parameters())
            if self.embedding.scaling is not None
            else []
        )
        if self.front_scale is not None:
            scale = scale + list(self.front_scale.parameters())
        act = [
            m.alpha for m in self.modules() if isinstance(m, ParametricActivation)
        ]
        plr = (
            list(self.embedding.num_embedding.parameters())
            if self.embedding.num_embedding is not None
            else []
        )
        skip = [self.skip_weight, self.skip_bias] if self.skip_weight is not None else []
        first_w = [m.weight for m in first]
        first_b = [m.bias for m in first]
        assigned = {
            id(p) for p in weights + biases + scale + act + plr + skip + first_w + first_b
        }
        other = [p for p in self.parameters() if p.requires_grad and id(p) not in assigned]
        ff = self.first_layer_lr_factor
        groups = [
            {"params": scale, "lr_factor": self.scale_lr_factor},
            # The first layer keeps its own groups only when it is priced
            # differently; at ff == 1.0 it rejoins the shared groups so the
            # optimizer sees exactly the 0.8.0 group structure.
            *(
                [
                    {"params": first_w, "lr_factor": ff},
                    {"params": first_b, "lr_factor": self.bias_lr_factor * ff,
                     "wd_factor": 0.0},
                    {"params": weights, "lr_factor": 1.0},
                    {"params": biases, "lr_factor": self.bias_lr_factor, "wd_factor": 0.0},
                ]
                if ff != 1.0
                else [
                    {"params": first_w + weights, "lr_factor": 1.0},
                    {"params": first_b + biases, "lr_factor": self.bias_lr_factor,
                     "wd_factor": 0.0},
                ]
            ),
            {"params": act, "lr_factor": self.act_lr_factor},
            {"params": plr, "lr_factor": self.plr_lr_factor},
            {"params": skip, "lr_factor": self.linear_skip_lr_factor, "wd_factor": 0.0},
            {"params": other, "lr_factor": 1.0},
        ]
        return [g for g in groups if g["params"]]
