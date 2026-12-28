"""Feature embedding shared by every model.

Numeric features pass through optionally as piecewise-linear, periodic, or PLR-family
embeddings (Gorishniy et al. 2022, "On Embeddings for Numerical Features in
Tabular Deep Learning"; PLE-vB updated for TabM, and PBLD per Holzmüller et al.
2024 / pytabkit);
categorical features get per-column ``nn.Embedding`` with row 0 reserved for
unknown/missing. An optional RealMLP-style learnable per-feature scale is
applied to numeric inputs first. The output is a flat ``(n, d_out)`` tensor
the model trunks consume.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from masamlp.models.layers import ScalingLayer

#: num_embedding option -> (activation, cos_bias, densenet, lite)
_PLR_VARIANTS = {
    "pl": ("linear", False, False, False),
    "plr": ("relu", False, False, False),
    "plr-lite": ("relu", False, False, True),
    "pbld": ("linear", True, True, False),
}


def compute_quantile_bins(x: Tensor, n_bins: int = 48) -> list[Tensor]:
    """Compute the quantile boundaries used by the TabM PLE-vB recipe.

    Quantiles are computed together at ``linspace(0, 1, n_bins + 1)`` and
    duplicate boundaries are removed per feature, matching
    ``rtdl_num_embeddings.compute_bins``'s quantile route.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D, got shape {tuple(x.shape)}")
    if len(x) < 2:
        raise ValueError(f"x must have at least two rows, got {len(x)}")
    if x.shape[1] < 1:
        raise ValueError("x must have at least one feature")
    if not torch.isfinite(x).all():
        raise ValueError("x must contain only finite values")
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or not 1 < n_bins < len(x):
        raise ValueError(f"n_bins must be > 1 and < len(x), got {n_bins!r}")
    if (x == x[0]).all(dim=0).any():
        raise ValueError("every feature must have at least two distinct values")
    quantiles = torch.quantile(
        x, torch.linspace(0.0, 1.0, n_bins + 1, device=x.device, dtype=x.dtype), dim=0
    ).T
    bins = [column.unique() for column in quantiles]
    if any(len(edges) < 2 or not (edges.diff() > 0).all() for edges in bins):
        raise RuntimeError("quantile bin boundaries must be strictly increasing")
    return bins


class LinearFeatureEmbedding(nn.Module):
    """A separate ``x_i * weight_i + bias_i`` embedding for each feature."""

    def __init__(self, n_features: int, d_embedding: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_embedding))
        self.bias = nn.Parameter(torch.empty(n_features, d_embedding))
        bound = 1.0 / math.sqrt(d_embedding)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return torch.addcmul(self.bias, self.weight, x.unsqueeze(-1))


class PiecewiseLinearEmbedding(nn.Module):
    """Quantile-bin piecewise-linear embedding, TabM's version B.

    The fixed encoding is projected separately per feature. The projection
    starts at zero and is added to an ordinary linear embedding, so the
    module initially behaves exactly like :class:`LinearFeatureEmbedding`.
    No activation is applied.
    """

    def __init__(self, bins: list[Tensor] | list[list[float]], d_embedding: int) -> None:
        super().__init__()
        if not bins:
            raise ValueError("bins must contain at least one feature")
        if d_embedding < 1:
            raise ValueError(f"d_embedding must be positive, got {d_embedding}")
        edges = [torch.as_tensor(value, dtype=torch.float32) for value in bins]
        if any(
            value.ndim != 1
            or len(value) < 2
            or not torch.isfinite(value).all()
            or not (value.diff() > 0).all()
            for value in edges
        ):
            raise ValueError("each feature's bin boundaries must be finite and increasing")

        self.n_features = len(edges)
        self.d_embedding = d_embedding
        n_feature_bins = [len(value) - 1 for value in edges]
        max_n_bins = max(n_feature_bins)
        encoding_weight = torch.zeros(self.n_features, max_n_bins)
        encoding_bias = torch.zeros_like(encoding_weight)
        for feature, value in enumerate(edges):
            self.register_buffer(f"bin_edges_{feature}", value.clone())
            weight = value.diff().reciprocal()
            bias = -value[:-1] * weight
            encoding_weight[feature, -1] = weight[-1]
            encoding_bias[feature, -1] = bias[-1]
            encoding_weight[feature, : n_feature_bins[feature] - 1] = weight[:-1]
            encoding_bias[feature, : n_feature_bins[feature] - 1] = bias[:-1]
        self.register_buffer("encoding_weight", encoding_weight)
        self.register_buffer("encoding_bias", encoding_bias)
        single_bin_mask = torch.tensor(n_feature_bins) == 1
        self.register_buffer(
            "single_bin_mask", single_bin_mask if single_bin_mask.any() else None
        )

        self.linear = LinearFeatureEmbedding(self.n_features, d_embedding)
        self.ple_weight = nn.Parameter(
            torch.empty(self.n_features, max_n_bins, d_embedding)
        )
        # Match the oracle's RNG consumption before version B zeros the PLE projection.
        nn.init.uniform_(self.ple_weight, -max_n_bins**-0.5, max_n_bins**-0.5)
        nn.init.zeros_(self.ple_weight)

    @property
    def bins(self) -> list[Tensor]:
        return [getattr(self, f"bin_edges_{i}") for i in range(self.n_features)]

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(
                f"x must have shape (batch, {self.n_features}), got {tuple(x.shape)}"
            )
        encoded = torch.addcmul(self.encoding_bias, self.encoding_weight, x.unsqueeze(-1))
        if encoded.shape[-1] > 1:
            last = encoded[..., -1:].clamp_min(0.0)
            if self.single_bin_mask is not None:
                last = torch.where(
                    self.single_bin_mask[..., None], encoded[..., -1:], last
                )
            encoded = torch.cat(
                [
                    encoded[..., :1].clamp_max(1.0),
                    encoded[..., 1:-1].clamp(0.0, 1.0),
                    last,
                ],
                dim=-1,
            )
        return encoded

    def forward(self, x: Tensor) -> Tensor:
        piecewise = torch.einsum("bfn,fnd->bfd", self.encode(x), self.ple_weight)
        return self.linear(x) + piecewise


def _fitted_ple(
    bins: list[list[float]] | list[Tensor] | None, n_features: int, d_embedding: int
) -> PiecewiseLinearEmbedding:
    if bins is None:
        raise ValueError(
            "num_embedding='ple' needs fitted quantile bins; use an estimator's "
            "fit method or construct PiecewiseLinearEmbedding directly"
        )
    if len(bins) != n_features:
        raise ValueError(f"ple_bins has {len(bins)} features, expected {n_features}")
    return PiecewiseLinearEmbedding(bins, d_embedding)


def _auto_emb_dim(cardinality: int) -> int:
    return int(min(32, max(2, round(1.6 * cardinality**0.56))))


def _resolve_column_idx(idx: object, n_num: int, param: str) -> list[int] | None:
    """Validate an input-routing column subset (positions in the numeric
    block) and return it sorted. ``None`` passes through — the option is off.

    Shared by :class:`FeatureEmbedding`'s ``num_embedding_idx`` and
    RealMLP's ``linear_skip_idx`` so both reject the same mistakes with the
    same wording. The estimators resolve column *names* to these positions
    (see ``masamlp.sklearn``); building a model directly takes positions.
    """
    if idx is None:
        return None
    if isinstance(idx, int | str):
        raise ValueError(f"{param} must be a list of column positions, got {idx!r}")
    positions = [int(i) for i in idx]
    if not positions:
        raise ValueError(f"{param} must name at least one column, got an empty list")
    if len(set(positions)) != len(positions):
        raise ValueError(f"{param} has duplicate columns: {positions}")
    bad = sorted(i for i in positions if not 0 <= i < n_num)
    if bad:
        raise ValueError(
            f"{param} positions {bad} are out of range for {n_num} numeric columns"
        )
    return sorted(positions)


class LinearSkip(nn.Module):
    """Zero-initialized linear map from some numeric inputs onto the output of a
    model with members: ``(n, f)`` or ``(n, k, f)`` in, ``(n, 1 or k, out_dim)`` out."""

    def __init__(self, idx: list[int], n_num: int, out_dim: int, lr_factor: float) -> None:
        super().__init__()
        self.idx = _resolve_column_idx(idx, n_num, "linear_skip_idx")
        self.lr_factor = lr_factor
        self.register_buffer("_idx", torch.tensor(self.idx, dtype=torch.int64), persistent=False)
        self.weight = nn.Parameter(torch.zeros(len(self.idx), out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x_num: Tensor) -> Tensor:
        out = x_num.index_select(-1, self._idx) @ self.weight + self.bias
        return out if x_num.ndim == 3 else out.unsqueeze(1)

    def param_group(self) -> dict:
        return {"params": [self.weight, self.bias], "lr_factor": self.lr_factor, "wd_factor": 0.0}


class PeriodicEmbedding(nn.Module):
    """Per-feature ``[cos(2*pi*c*x), sin(2*pi*c*x)]`` with learnable
    frequencies ``c ~ N(0, sigma^2)``; output ``(n, F, 2*n_frequencies)``."""

    def __init__(self, n_features: int, n_frequencies: int = 16, sigma: float = 0.1) -> None:
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)

    def forward(self, x: Tensor) -> Tensor:
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.frequencies
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class PLREmbedding(nn.Module):
    """The PL / PLR / PBLD family: periodic features -> per-feature linear
    (-> activation), flattened to ``(n, F * d_embedding)``.

    - ``cos_bias=False``: first layer is ``[cos(2*pi*c*x), sin(2*pi*c*x)]``.
    - ``cos_bias=True`` (PBLD): ``cos(2*pi*c*x + b)`` with ``b ~ U[-pi, pi]``.
    - ``densenet=True`` (PBLD): the raw feature value is concatenated, taking
      one of the ``d_embedding`` output slots.
    - ``lite=True`` (rtdl's PLR "lite"): the linear layer is shared across
      features instead of per-feature (ModernNCA's default choice).
    - ``flatten=False`` keeps per-feature tokens ``(n, F, d_embedding)`` for
      token-based models (FT-Transformer).
    """

    def __init__(
        self,
        n_features: int,
        d_embedding: int = 16,
        n_frequencies: int = 16,
        sigma: float = 0.1,
        activation: str = "relu",
        cos_bias: bool = False,
        densenet: bool = False,
        lite: bool = False,
        flatten: bool = True,
    ) -> None:
        super().__init__()
        if activation not in ("relu", "linear"):
            raise ValueError(f"Unknown PLR activation {activation!r}")
        if densenet and d_embedding < 2:
            raise ValueError("densenet needs d_embedding >= 2")
        self.activation = activation
        self.cos_bias = cos_bias
        self.densenet = densenet
        self.lite = lite
        self.flatten = flatten
        self.frequencies = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        # Smaller values than U[0, 2pi] behave better under weight decay.
        self.cos_bias_param = (
            nn.Parameter(math.pi * (2.0 * torch.rand(n_features, n_frequencies) - 1.0))
            if cos_bias
            else None
        )
        d_first = n_frequencies if cos_bias else 2 * n_frequencies
        d_linear = d_embedding - 1 if densenet else d_embedding
        bound = 1.0 / math.sqrt(d_first)
        w_shape = (d_first, d_linear) if lite else (n_features, d_first, d_linear)
        b_shape = (d_linear,) if lite else (n_features, d_linear)
        self.weight = nn.Parameter((2.0 * torch.rand(*w_shape) - 1.0) * bound)
        self.bias = nn.Parameter((2.0 * torch.rand(*b_shape) - 1.0) * bound)

    def _project(self, x: Tensor, idx: Tensor | None = None) -> Tensor:
        def select(t: Tensor) -> Tensor:
            return t if idx is None else t.index_select(0, idx)

        angles = 2.0 * math.pi * x.unsqueeze(-1) * select(self.frequencies)
        if self.cos_bias_param is not None:
            periodic = torch.cos(angles + select(self.cos_bias_param))
        else:
            periodic = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.lite:
            out = periodic @ self.weight + self.bias
        else:
            out = torch.einsum("bfk,fkd->bfd", periodic, select(self.weight)) + select(self.bias)
        if self.activation == "relu":
            out = torch.relu(out)
        if self.densenet:
            out = torch.cat([out, x.unsqueeze(-1)], dim=-1)
        return out

    def forward(self, x: Tensor) -> Tensor:
        out = self._project(x)
        return out.flatten(1) if self.flatten else out


class EstimateMixer(nn.Module):
    """``n_mixtures`` weighted averages of columns that estimate one quantity.

    A small network turns the estimates and their reliabilities into softmax
    weights for every row, so an average never leaves the range of the row's
    estimates. It starts close to equal weights. The estimates must share one
    scale (the estimators' ``estimate_cols`` sees to that).
    """

    def __init__(
        self, estimate_idx: list[int], reliability_idx: list[int], n_mixtures: int, hidden: int
    ) -> None:
        super().__init__()
        inputs = [*estimate_idx, *reliability_idx]
        self.shape = (n_mixtures, len(estimate_idx))
        self.register_buffer("_inputs", torch.tensor(inputs), persistent=False)
        self.conditioner = nn.Sequential(
            nn.Linear(len(inputs), hidden), nn.Tanh(), nn.Linear(hidden, math.prod(self.shape))
        )
        nn.init.normal_(self.conditioner[-1].weight, std=0.01)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, x_num: Tensor) -> Tensor:
        inputs = x_num.index_select(1, self._inputs)
        weights = self.conditioner(inputs).unflatten(1, self.shape).softmax(dim=-1)
        return (weights * inputs[:, None, : self.shape[1]]).sum(dim=-1)


class FeatureEmbedding(nn.Module):
    """Numeric (raw / PLE / periodic / PLR) + categorical embeddings,
    concatenated. ``num_scaling=True`` prepends a learnable per-feature scale
    on the numeric inputs (RealMLP).

    ``cat_cardinalities`` already include the reserved unknown/missing slot
    (index 0), matching ``TabularPreprocessor.cat_cardinalities_``.

    ``num_embedding_idx`` (0.9.1) restricts the numeric embedding to a subset
    of the numeric columns — every other numeric column **bypasses** it and
    enters the trunk linearly, still under ``num_scaling``. Output layout is
    then ``[embedded columns | bypassing columns | categorical embeddings]``,
    each block in ascending column order. ``None`` (the default) embeds every
    numeric column, exactly as before.

    ``estimate_idx`` appends ``n_mixtures`` outputs from an
    :class:`EstimateMixer` over those numeric columns, as one last chunk.
    """

    unknown_category_zero = False  # pickles from before 0.16 lack the attribute
    n_extra = 0  # inputs a wrapping model computes, the last numeric columns

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        num_embedding: str | None = None,
        d_num_embedding: int = 16,
        n_frequencies: int = 16,
        sigma: float = 0.1,
        cat_emb_dim: int | None = None,
        num_scaling: bool | None = None,
        num_embedding_idx: list[int] | None = None,
        ple_bins: list[list[float]] | list[Tensor] | None = None,
        num_input_chunks: list[int] | None = None,
        *,
        unknown_category_zero: bool = False,
        estimate_idx: list[int] | None = None,
        reliability_idx: list[int] | None = None,
        n_mixtures: int = 2,
        mixture_hidden: int = 32,
    ) -> None:
        super().__init__()
        if n_num == 0 and not cat_cardinalities:
            raise ValueError("model needs at least one numeric or categorical feature")
        if num_embedding == "ple" and ple_bins is not None and len(ple_bins) == 0:
            num_embedding = None  # fitted on a table without numeric columns
        self.unknown_category_zero = unknown_category_zero
        self.n_num = n_num
        self.has_num_embedding = num_embedding is not None and n_num > 0
        self.num_input_chunks = list(num_input_chunks or [1] * n_num)
        if any(size < 1 for size in self.num_input_chunks) or sum(
            self.num_input_chunks
        ) != n_num:
            raise ValueError(
                f"num_input_chunks must be positive and sum to {n_num}, "
                f"got {self.num_input_chunks}"
            )
        self.num_embedding_idx = _resolve_column_idx(
            num_embedding_idx, n_num, "num_embedding_idx"
        )
        if self.num_embedding_idx is not None and num_embedding is None:
            raise ValueError(
                "num_embedding_idx routes a subset of the numeric columns through the "
                "numeric embedding, so it needs num_embedding to be set"
            )
        # None: no scale here, but one that sits elsewhere is not refused.
        self.num_scaling = num_scaling is None or bool(num_scaling)
        self.scaling = ScalingLayer(n_num) if num_scaling and n_num > 0 else None
        self.num_embedding: nn.Module | None = None
        # Selection runs through fixed int64 buffers: no data-dependent
        # shapes in ``forward`` (one XLA graph per batch shape) and the
        # indices follow ``.to(device)``. Non-persistent — they are rebuilt
        # from ``num_embedding_idx`` when a saved model is loaded.
        n_embedded = n_num if self.num_embedding_idx is None else len(self.num_embedding_idx)
        self.n_bypass = n_num - n_embedded
        if self.num_embedding_idx is not None:
            taken = set(self.num_embedding_idx)
            self.register_buffer(
                "_emb_idx",
                torch.tensor(self.num_embedding_idx, dtype=torch.int64),
                persistent=False,
            )
            self.register_buffer(
                "_rest_idx",
                torch.tensor(
                    [j for j in range(n_num) if j not in taken], dtype=torch.int64
                ),
                persistent=False,
            )
        d_num = n_num
        embedded_chunk_sizes: list[int] = []
        if n_num > 0 and num_embedding is not None:
            if num_embedding == "ple":
                self.num_embedding = _fitted_ple(ple_bins, n_embedded, d_num_embedding)
                d_num = n_embedded * d_num_embedding + self.n_bypass
                embedded_chunk_sizes = [d_num_embedding] * n_embedded
            elif num_embedding == "periodic":
                self.num_embedding = PeriodicEmbedding(n_embedded, n_frequencies, sigma)
                d_num = n_embedded * 2 * n_frequencies + self.n_bypass
                embedded_chunk_sizes = [2 * n_frequencies] * n_embedded
            elif num_embedding in _PLR_VARIANTS:
                act, cos_bias, densenet, lite = _PLR_VARIANTS[num_embedding]
                self.num_embedding = PLREmbedding(
                    n_embedded,
                    d_num_embedding,
                    n_frequencies,
                    sigma,
                    activation=act,
                    cos_bias=cos_bias,
                    densenet=densenet,
                    lite=lite,
                )
                d_num = n_embedded * d_num_embedding + self.n_bypass
                embedded_chunk_sizes = [d_num_embedding] * n_embedded
            else:
                raise ValueError(
                    f"Unknown num_embedding {num_embedding!r}. Expected one of "
                    f"{('ple', 'plr', 'plr-lite', 'pl', 'pbld', 'periodic')} or None"
                )
        self.cat_embeddings = nn.ModuleList(
            [
                nn.Embedding(card, cat_emb_dim if cat_emb_dim is not None else _auto_emb_dim(card))
                for card in cat_cardinalities
            ]
        )
        self.d_out = d_num + sum(emb.embedding_dim for emb in self.cat_embeddings)
        if self.num_embedding is None:
            numeric_chunks = self.num_input_chunks
        else:
            embedded = (
                set(range(n_num))
                if self.num_embedding_idx is None
                else set(self.num_embedding_idx)
            )
            bypass_chunks: list[int] = []
            start = 0
            for size in self.num_input_chunks:
                kept = sum(i not in embedded for i in range(start, start + size))
                if kept:
                    bypass_chunks.append(kept)
                start += size
            numeric_chunks = embedded_chunk_sizes + bypass_chunks
        self.feature_chunk_sizes = numeric_chunks + [
            emb.embedding_dim for emb in self.cat_embeddings
        ]
        self.mixer: EstimateMixer | None = None
        if estimate_idx is not None:
            if n_mixtures < 1 or mixture_hidden < 1:
                raise ValueError("n_mixtures and mixture_hidden must be at least 1")
            self.mixer = EstimateMixer(
                estimate_idx, reliability_idx or [], n_mixtures, mixture_hidden
            )
            self.d_out += n_mixtures
            self.feature_chunk_sizes.append(n_mixtures)
        if sum(self.feature_chunk_sizes) != self.d_out:
            raise RuntimeError("feature chunk sizes do not cover the embedding output")

    @property
    def fan_in(self) -> int:
        """Inputs of the first layer that belong to the table. A layer that
        divides by the root of their number must not count the inputs a
        wrapping model adds, or the table's own would shrink."""
        return self.d_out - self.n_extra

    def adapter_feature_groups(self) -> list[list[int]]:
        """Output coordinates per original feature, including split embedding routes.

        Keep legacy ``feature_chunk_sizes`` unchanged for existing model initializers.
        The opt-in mini adapter uses these groups to share one draw across all
        embedded one-hot coordinates (and any bypass coordinates) of a feature.
        """
        source = [j for j, size in enumerate(self.num_input_chunks) for _ in range(size)]
        n_mixtures = self.mixer.shape[0] if self.mixer is not None else 0
        if self.num_embedding is None:
            output = source
        else:
            selected = (list(range(self.n_num)) if self.num_embedding_idx is None
                        else self.num_embedding_idx)
            selected_set = set(selected)
            width = (self.d_out - sum(e.embedding_dim for e in self.cat_embeddings)
                     - self.n_bypass - n_mixtures) // len(selected)
            output = [source[i] for i in selected for _ in range(width)]
            output += [group for i, group in enumerate(source) if i not in selected_set]
        for j, emb in enumerate(self.cat_embeddings, start=len(self.num_input_chunks)):
            output.extend([j] * emb.embedding_dim)
        output.extend([-1] * n_mixtures)
        groups: dict[int, list[int]] = {}
        for coordinate, group in enumerate(output):
            groups.setdefault(group, []).append(coordinate)
        return list(groups.values())

    def forward(self, x_num: Tensor, x_cat: Tensor,
                *, plr_columns: Tensor | None = None) -> Tensor:
        parts: list[Tensor] = []
        # Before the learnable scaling, which would break the common scale.
        mixer = getattr(self, "mixer", None)  # absent from pre-0.16 pickles
        mixtures = mixer(x_num) if mixer is not None else None
        if self.n_num > 0:
            if self.scaling is not None:
                x_num = self.scaling(x_num)
            if self.num_embedding is not None:
                x_emb = (
                    x_num
                    if self.num_embedding_idx is None
                    else x_num.index_select(1, self._emb_idx)
                )
                if plr_columns is None:
                    num = self.num_embedding(x_emb)
                    parts.append(num.flatten(1) if num.ndim == 3 else num)
                elif plr_columns.numel():
                    # RealMLP handles the remaining columns in its first linear layer.
                    values = x_emb.index_select(1, plr_columns)
                    parts.append(self.num_embedding._project(values, plr_columns).flatten(1))
                if self.n_bypass:
                    parts.append(x_num.index_select(1, self._rest_idx))
            else:
                parts.append(x_num)
        for j, emb in enumerate(self.cat_embeddings):
            cat = emb(x_cat[:, j])
            if self.unknown_category_zero:
                cat = cat.masked_fill((x_cat[:, j] == 0).unsqueeze(-1), 0.0)
            parts.append(cat)
        if mixtures is not None:
            parts.append(mixtures)
        if not parts:
            return x_num[:, :0]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class LinearTokens(nn.Module):
    """Per-feature linear tokens ``x_i * w_i + b_i`` (rtdl's
    LinearEmbeddings), output ``(n, F, d_token)``."""

    def __init__(self, n_features: int, d_token: int) -> None:
        super().__init__()
        bound = 1.0 / math.sqrt(d_token)
        self.weight = nn.Parameter((2.0 * torch.rand(n_features, d_token) - 1.0) * bound)
        self.bias = nn.Parameter((2.0 * torch.rand(n_features, d_token) - 1.0) * bound)

    def forward(self, x: Tensor) -> Tensor:
        return x.unsqueeze(-1) * self.weight + self.bias


class TokenEmbedding(nn.Module):
    """Per-feature tokens for attention-based models.

    Categorical features always become ``d_token``-dim embedding tokens
    (index 0 reserved for unknown/missing). Numeric features either become
    tokens too (``tokenize_numeric=True``, FT-Transformer style — linear
    tokens by default, or a PLR-family embedding with
    ``d_embedding=d_token``) or stay a flat vector (TabTransformer style,
    optionally passed through a flat numeric embedding).

    ``num_embedding_idx`` (0.9.4) restricts the PLR-family tokenizer to a
    subset of the numeric columns when ``tokenize_numeric=True``: the listed
    columns still become PLR tokens, every other numeric column becomes a
    plain linear token (the FT-Transformer paper's own numeric tokenizer,
    ``x_j * w_j + b_j``) instead of bypassing tokenization entirely — every
    numeric column still gets exactly one token either way. ``None`` (the
    default) tokenizes every numeric column through ``num_embedding``,
    unchanged from before. Rejected when ``tokenize_numeric=False``
    (TabTransformer): numerics never become tokens there, so there is no
    per-column token to route. Only ``"ple"``, whose bins belong to single
    columns, takes it there and leaves the other columns as they are.

    ``forward`` returns ``(tokens, num_flat)`` with shapes
    ``(n, n_tokens, d_token)`` and ``(n, d_num_flat)``.
    """

    unknown_category_zero = False  # pickles from before 0.16 lack the attribute

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        d_token: int,
        num_embedding: str | None = None,
        d_num_embedding: int = 16,
        n_frequencies: int = 16,
        sigma: float = 0.1,
        cat_emb_dim: int | None = None,  # ignored: tokens are d_token wide
        num_scaling: bool = False,
        tokenize_numeric: bool = True,
        num_embedding_idx: list[int] | None = None,
        *,
        unknown_category_zero: bool = False,
        categorical_bias: bool = False,
        ple_bins: list[list[float]] | list[Tensor] | None = None,
    ) -> None:
        super().__init__()
        if n_num == 0 and not cat_cardinalities:
            raise ValueError("model needs at least one numeric or categorical feature")
        if num_embedding == "ple" and ple_bins is not None and len(ple_bins) == 0:
            num_embedding = None  # fitted on a table without numeric columns
        self.unknown_category_zero = unknown_category_zero
        self.n_num = n_num
        self.tokenize_numeric = tokenize_numeric
        self.scaling = ScalingLayer(n_num) if num_scaling and n_num > 0 else None
        self.num_tokens: nn.Module | None = None
        self.num_bypass_tokens: nn.Module | None = None
        self.num_flat_embedding: FeatureEmbedding | None = None
        self.d_num_flat = 0
        self.num_embedding_idx = _resolve_column_idx(
            num_embedding_idx, n_num, "num_embedding_idx"
        )
        if self.num_embedding_idx is not None:
            # Quantile bins belong to the columns they were fitted on.
            if not tokenize_numeric and num_embedding != "ple":
                raise ValueError(
                    "num_embedding_idx (num_embedding_cols) is not supported here: "
                    "numeric features never become tokens in this model (they bypass "
                    "into the flat head), so there is no per-column token to route"
                )
            if num_embedding is None:
                raise ValueError(
                    "num_embedding_idx routes a subset of the numeric columns through "
                    "the numeric embedding, so it needs num_embedding to be set"
                )
        n_embedded = n_num if self.num_embedding_idx is None else len(self.num_embedding_idx)
        n_bypass = n_num - n_embedded
        if self.num_embedding_idx is not None and tokenize_numeric:
            taken = set(self.num_embedding_idx)
            # Fixed int64 buffers, not a data-dependent gather: no shape
            # variation in ``forward`` (one XLA graph per batch shape), and
            # the indices follow ``.to(device)`` with the rest of the module.
            self.register_buffer(
                "_emb_idx",
                torch.tensor(self.num_embedding_idx, dtype=torch.int64),
                persistent=False,
            )
            self.register_buffer(
                "_rest_idx",
                torch.tensor(
                    [j for j in range(n_num) if j not in taken], dtype=torch.int64
                ),
                persistent=False,
            )
        if n_num > 0:
            if tokenize_numeric:
                if num_embedding is None:
                    self.num_tokens = LinearTokens(n_num, d_token)
                elif num_embedding in _PLR_VARIANTS:
                    act, cos_bias, densenet, lite = _PLR_VARIANTS[num_embedding]
                    self.num_tokens = PLREmbedding(
                        n_embedded,
                        d_embedding=d_token,
                        n_frequencies=n_frequencies,
                        sigma=sigma,
                        activation=act,
                        cos_bias=cos_bias,
                        densenet=densenet,
                        lite=lite,
                        flatten=False,
                    )
                elif num_embedding == "ple":
                    self.num_tokens = _fitted_ple(ple_bins, n_embedded, d_token)
                else:
                    raise ValueError(
                        f"num_embedding {num_embedding!r} is not supported for "
                        "token-based models; use 'ple', 'plr', 'plr-lite', 'pl', 'pbld', or None"
                    )
                if n_bypass:
                    self.num_bypass_tokens = LinearTokens(n_bypass, d_token)
            else:
                # Flat numeric path (TabTransformer): reuse the flat embedding
                # without its categorical part or double scaling.
                self.num_flat_embedding = FeatureEmbedding(
                    n_num,
                    [],
                    num_embedding=num_embedding,
                    d_num_embedding=d_num_embedding,
                    n_frequencies=n_frequencies,
                    sigma=sigma,
                    num_embedding_idx=self.num_embedding_idx,
                    ple_bins=ple_bins,
                )
                self.d_num_flat = self.num_flat_embedding.d_out
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(card, d_token) for card in cat_cardinalities]
        )
        bound = 1.0 / math.sqrt(d_token)
        for emb in self.cat_embeddings:
            nn.init.uniform_(emb.weight, -bound, bound)
        self.cat_bias = (nn.Parameter(torch.empty(len(cat_cardinalities), d_token))
                         if categorical_bias and cat_cardinalities else None)
        if self.cat_bias is not None:
            nn.init.uniform_(self.cat_bias, -bound, bound)
        self.d_token = d_token
        self.n_tokens = (n_num if tokenize_numeric else 0) + len(cat_cardinalities)

    def forward(self, x_num: Tensor, x_cat: Tensor) -> tuple[Tensor, Tensor]:
        tokens: list[Tensor] = []
        num_flat = x_num.new_zeros(x_num.shape[0], 0)
        if self.n_num > 0:
            if self.scaling is not None:
                x_num = self.scaling(x_num)
            if self.num_tokens is not None:
                if self.num_embedding_idx is None:
                    tokens.append(self.num_tokens(x_num))
                else:
                    x_emb = x_num.index_select(1, self._emb_idx)
                    tokens.append(self.num_tokens(x_emb))
                    if self.num_bypass_tokens is not None:
                        x_rest = x_num.index_select(1, self._rest_idx)
                        tokens.append(self.num_bypass_tokens(x_rest))
            else:
                num_flat = self.num_flat_embedding(x_num, x_num.new_zeros(
                    x_num.shape[0], 0, dtype=torch.int64))
        if self.cat_embeddings:
            cat = torch.stack(
                [emb(x_cat[:, j]) for j, emb in enumerate(self.cat_embeddings)], dim=1
            )
            cat_bias = getattr(self, "cat_bias", None)  # absent from pre-0.16 pickles
            if cat_bias is not None:
                cat = cat + cat_bias
            if self.unknown_category_zero:
                cat = cat.masked_fill((x_cat == 0).unsqueeze(-1), 0.0)
            tokens.append(cat)
        if tokens:
            out = tokens[0] if len(tokens) == 1 else torch.cat(tokens, dim=1)
        else:
            out = x_num.new_zeros(x_num.shape[0], 0, self.d_token)
        return out, num_flat


class TrunkWrapper:
    """Mixin of a model that adds inputs or outputs to another one, its
    ``trunk``, which answers what the estimator and the trainer ask."""

    trunk: nn.Module

    @property
    def output_layer(self) -> nn.Module:
        return self.trunk.output_layer

    @property
    def preserve_output_bias_init(self) -> bool:
        return getattr(self.trunk, "preserve_output_bias_init", False)

    @property
    def pytabkit_decay(self) -> bool:
        return getattr(self.trunk, "pytabkit_decay", False)

    @property
    def amp_auto(self) -> bool | str | dict:
        policy = getattr(self.trunk, "amp_auto", True)
        return True if policy == "fp16" else policy  # fp16 is not measured with messages

    def set_schedule_t(self, t: float) -> None:
        if hasattr(self.trunk, "set_schedule_t"):
            self.trunk.set_schedule_t(t)

    def _trunk_groups(self) -> list[dict]:
        if hasattr(self.trunk, "param_groups"):
            return [dict(group) for group in self.trunk.param_groups()]
        return [{"params": list(self.trunk.parameters())}]
