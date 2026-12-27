"""TabM — Gorishniy et al. 2024, "TabM: Advancing Tabular Deep Learning
with Parameter-Efficient Ensembling" (arXiv:2410.24210).

``variant="mini"`` preserves masaMLP's original TabM-mini byte for byte: one
member adapter before a shared plain MLP and independent heads.
``variant="full"`` is the paper's headline TabM: every backbone linear has a
shared weight plus member-specific ``r``, ``s``, and bias parameters, followed
by an independent head. Both variants keep a static ``(n, k, d)`` member axis.

Contract notes (masaMLP, ADR 0005):
- ``forward`` always returns per-member outputs ``(n, k, out_dim)``. The
  trainer hides the member dim from the loss (``weighted_loss``), so
  every objective — including customs — works unchanged; ``apply_transform``
  averages members on the prediction scale at eval/predict time.
- ``output_layer`` is the per-member head; its ``(k, out_dim)`` bias receives
  the ``(out_dim,)`` class-prior init by broadcast (``torch.Tensor.copy_``).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from masamlp.core.training_terms import RowTerm, TrainingTerms
from masamlp.models.base import LinearSkip


class EnsembleHead(nn.Module):
    """k independent linear heads applied to shared per-member features.
    Input ``(n, k, d)`` -> ``(n, k, out)`` via ``weight`` ``(k, out, d)``."""

    def __init__(self, d: int, out_dim: int, k: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, out_dim, d))
        self.bias = nn.Parameter(torch.zeros(k, out_dim))
        bound = 1.0 / math.sqrt(d)
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum("nkd,kod->nko", x, self.weight) + self.bias


def _init_chunked_(tensor: Tensor, chunks: list[int], distribution: str) -> None:
    if sum(chunks) != tensor.shape[-1]:
        raise ValueError(f"chunks sum to {sum(chunks)}, expected {tensor.shape[-1]}")
    start = 0
    with torch.no_grad():
        for size in chunks:
            value = torch.empty(*tensor.shape[:-1], 1)
            if distribution == "normal":
                value.normal_()
            elif distribution == "signs":
                value.bernoulli_(0.5).mul_(2.0).add_(-1.0)
            else:
                raise ValueError(f"Unknown adapter distribution {distribution!r}")
            tensor[..., start : start + size] = value
            start += size


class BatchEnsembleLinear(nn.Module):
    """Plain TabM linear: ``s * W(r * x) + b`` with one shared ``W``.

    A buffer ``group_mask`` of the shape of ``W``, if registered, fixes which
    inputs a unit is connected to.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        k: int,
        first_r_init: str = "ones",
        first_r_chunks: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.r = nn.Parameter(torch.empty(k, in_features))
        self.s = nn.Parameter(torch.empty(k, out_features))
        self.bias = nn.Parameter(torch.empty(k, out_features))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if first_r_init == "ones":
            nn.init.ones_(self.r)
        elif first_r_chunks is None:
            if first_r_init == "normal":
                nn.init.normal_(self.r)
            elif first_r_init == "signs":
                with torch.no_grad():
                    self.r.bernoulli_(0.5).mul_(2.0).add_(-1.0)
            else:
                raise ValueError(f"Unknown adapter initialization {first_r_init!r}")
        else:
            _init_chunked_(self.r, first_r_chunks, first_r_init)
        nn.init.ones_(self.s)
        initial_bias = torch.empty(out_features)
        nn.init.uniform_(initial_bias, -bound, bound)
        with torch.no_grad():
            self.bias.copy_(initial_bias)

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight * self.group_mask if hasattr(self, "group_mask") else self.weight
        x = (x * self.r) @ weight.T
        return x * self.s + self.bias

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:
        # Names of a masked layer up to 0.16.
        for old, new in (("original", "weight"), ("0.mask", "group_mask")):
            old = f"{prefix}parametrizations.weight.{old}"
            if old in state_dict:
                state_dict[prefix + new] = state_dict.pop(old)
        super()._load_from_state_dict(state_dict, prefix, *args)


class FullEnsembleHead(nn.Module):
    """Independent full-TabM heads with official uniform weight and bias."""

    def __init__(self, d: int, out_dim: int, k: int) -> None:
        super().__init__()
        bound = 1.0 / math.sqrt(d)
        self.weight = nn.Parameter(torch.empty(k, out_dim, d))
        self.bias = nn.Parameter(torch.empty(k, out_dim))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum("nkd,kod->nko", x, self.weight) + self.bias


class TabM(nn.Module):
    """Weight-shared ensemble with optional trainer-owned binary mixture risk.

    ``mixture_alpha`` is a full-only model configuration scalar, not tensor
    state. The trainer combines flattened BinaryLogistic losses with stable
    BCE of the shared rows' probability mean; objectives never see a member
    dimension. This avoids a signed replacement through nonnegative RowTerm
    coefficients. Brier remains an additive per-member term. Positive alpha
    requires shared batches and outer loop execution when n_ens > 1. Zero
    leaves the loss, RNG consumption, state dict and vectorized support intact.
    """

    supports_member_batches = True
    amp_auto = "fp16"  # as FTTransformer: .36 and .37 of the time

    def __init__(
        self,
        embedding: nn.Module,
        out_dim: int,
        variant: str = "mini",
        k: int = 32,
        d: int = 512,
        n_blocks: int | None = None,
        dropout: float = 0.1,
        adapter_std: float = 0.5,
        first_layer_groups: list[int] | None = None,
        member_feature_mask: list[list[bool]] | None = None,
        brier_coefficient: float = 0.0,
        mixture_alpha: float = 0.0,
        *,
        official_weight_decay: bool = False,
        official_adapter_init: bool = False,
        linear_skip_idx: list[int] | None = None,
        linear_skip_lr_factor: float = 1.0,
        preserve_output_bias_init: bool | None = None,
    ) -> None:
        super().__init__()
        if variant not in ("mini", "full"):
            raise ValueError(f"variant must be 'mini' or 'full', got {variant!r}")
        if official_adapter_init and variant != "mini":
            raise ValueError("official_adapter_init is a mini-only option; full already uses it")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if not math.isfinite(mixture_alpha) or not 0.0 <= mixture_alpha <= 1.0:
            raise ValueError("mixture_alpha must be finite and in [0, 1]")
        if mixture_alpha and variant != "full":
            raise ValueError("mixture_alpha > 0 requires variant='full'")
        if mixture_alpha and out_dim != 1:
            raise ValueError("mixture_alpha > 0 requires a single binary logit output")
        self.mixture_alpha = float(mixture_alpha)
        if variant != "full" and (first_layer_groups is not None or
                                  member_feature_mask is not None or brier_coefficient != 0):
            raise ValueError("structured views and Brier terms require variant='full'")
        if not math.isfinite(brier_coefficient) or brier_coefficient < 0:
            raise ValueError("brier_coefficient must be finite and nonnegative")
        if brier_coefficient and out_dim != 1:
            raise ValueError("Brier terms require a single binary logit output")
        self.brier_coefficient = float(brier_coefficient)
        if self.brier_coefficient:
            self.training_terms = self._brier_terms
        if n_blocks is None:
            n_blocks = 2 if variant == "full" and embedding.has_num_embedding else 3
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
        self.embedding = embedding
        self.official_weight_decay = official_weight_decay
        self.k = k
        self.variant = variant
        widths = [embedding.d_out] + [d] * n_blocks
        if variant == "mini":
            # Keep this construction order identical to masaMLP 0.9.2.
            self.adapter = nn.Parameter(torch.empty(k, embedding.d_out))
            with torch.no_grad():
                self.adapter.normal_(1.0, adapter_std)
            self.backbone = nn.ModuleList(
                nn.Linear(widths[i], widths[i + 1]) for i in range(n_blocks)
            )
            self.dropout = nn.Dropout(dropout)
            self.output_layer = EnsembleHead(d, out_dim, k)
        else:
            first_r_init = "normal" if embedding.has_num_embedding else "signs"
            self.backbone = nn.ModuleList(
                BatchEnsembleLinear(
                    widths[i],
                    widths[i + 1],
                    k,
                    first_r_init=first_r_init if i == 0 else "ones",
                    first_r_chunks=embedding.feature_chunk_sizes if i == 0 else None,
                )
                for i in range(n_blocks)
            )
            self.dropout = nn.Dropout(dropout)
            self.output_layer = FullEnsembleHead(d, out_dim, k)
        # The official full head begins with independent uniform biases rather
        # than the estimator's optional target-prior bias initialization.
        self.preserve_output_bias_init = (
            variant == "full" if preserve_output_bias_init is None else preserve_output_bias_init
        )

        # Opt-in restrictions are applied after the ordinary initialization:
        # omitted options preserve the exact original RNG and state-dict paths.
        chunks = embedding.feature_chunk_sizes
        if official_adapter_init:
            groups = embedding.adapter_feature_groups()
            initialized = torch.empty_like(self.adapter)
            _init_chunked_(
                initialized, [len(group) for group in groups],
                "normal" if embedding.has_num_embedding else "signs",
            )
            with torch.no_grad():
                self.adapter[:, [i for group in groups for i in group]] = initialized
        if first_layer_groups is not None:
            if (len(first_layer_groups) != len(chunks) or
                    any(type(g) is not int or g < -1 for g in first_layer_groups)):
                raise ValueError("first_layer_groups needs one integer >= -1 per feature chunk")
            groups = sorted(set(first_layer_groups) - {-1})
            if not groups or d < len(groups):
                raise ValueError("first_layer_groups requires between one and d non-shared groups")
            columns = torch.tensor([g for g, size in zip(first_layer_groups, chunks, strict=True)
                                    for _ in range(size)])
            rows = torch.tensor([groups[j % len(groups)] for j in range(d)])
            mask = ((rows[:, None] == columns[None, :]) | (columns[None, :] == -1)).float()
            # Keep fan-in scale comparable to the unrestricted first layer.
            with torch.no_grad():
                self.backbone[0].weight.mul_((embedding.d_out / mask.sum(1)).sqrt()[:, None])
            self.backbone[0].register_buffer("group_mask", mask)
        if member_feature_mask is not None:
            if (len(member_feature_mask) != k or
                    any(len(row) != len(chunks) or not any(row) or
                        any(type(value) is not bool for value in row)
                        for row in member_feature_mask)):
                raise ValueError("member_feature_mask needs k nonempty boolean feature-chunk rows")
            mask = torch.tensor(member_feature_mask, dtype=torch.float32)
            self.register_buffer("_member_feature_mask", mask.repeat_interleave(
                torch.tensor(chunks), dim=1))
        if linear_skip_idx is not None:
            self.linear_skip = LinearSkip(
                linear_skip_idx, embedding.n_num, out_dim, linear_skip_lr_factor
            )

    def param_groups(self) -> list[dict]:
        skip = getattr(self, "linear_skip", None)
        skipped = {id(p) for p in skip.parameters()} if skip is not None else set()
        trained = [p for p in self.parameters() if p.requires_grad and id(p) not in skipped]
        own = [skip.param_group()] if skip is not None else []
        if not self.official_weight_decay:
            return [{"params": trained}, *own]
        from masamlp.models.base import (
            LinearFeatureEmbedding,
            LinearTokens,
            PeriodicEmbedding,
            PLREmbedding,
        )
        exempt = set()
        for module in self.modules():
            for name, p in module.named_parameters(recurse=False):
                if (name.endswith("bias") or isinstance(module, (
                    nn.BatchNorm1d, nn.LayerNorm, nn.InstanceNorm1d,
                    LinearFeatureEmbedding, LinearTokens, PeriodicEmbedding,
                )) or (isinstance(module, PLREmbedding) and
                       name in ("frequencies", "cos_bias_param"))):
                    exempt.add(id(p))
        return [{"params": [p for p in trained if (id(p) in exempt) == no_decay],
                 "wd_factor": 0.0 if no_decay else 1.0} for no_decay in (False, True)] + own

    def _brier_terms(self, batch, raw: Tensor) -> TrainingTerms:
        """Optional binary Brier loss; trainer owns row/member/weight reduction."""
        target = batch.y
        if target.ndim == 1:
            target = target[:, None]
        values = (raw.squeeze(-1).float().sigmoid() - target.float()).square()
        return TrainingTerms(auxiliary=(RowTerm(values, self.brier_coefficient),))

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        member_batches = x_num.ndim == 3
        if member_batches:
            n, k = x_num.shape[:2]
            if k != self.k or x_cat.ndim != 3 or x_cat.shape[:2] != (n, k):
                raise ValueError(
                    f"member batches must have leading shape (n, {self.k})"
                )
            x = self.embedding(x_num.flatten(0, 1), x_cat.flatten(0, 1)).unflatten(
                0, (n, k)
            )
        else:
            x = self.embedding(x_num, x_cat).unsqueeze(1)
        if self.variant == "mini":
            x = x * self.adapter
        if hasattr(self, "_member_feature_mask"):
            x = x * self._member_feature_mask
        for layer in self.backbone:
            x = self.dropout(torch.relu(layer(x)))
        out = self.output_layer(x)
        skip = getattr(self, "linear_skip", None)
        return out if skip is None else out + skip(x_num)
