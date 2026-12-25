"""FT-Transformer — Gorishniy et al. 2021, "Revisiting Deep Learning Models
for Tabular Data" (arXiv:2106.11959).

Follows the MIT-licensed reference package (rtdl_revisiting_models): every
feature becomes a ``d_block``-dim token (linear tokens for numeric features
by default; the PLR family via ``num_embedding`` upgrades them), a [CLS]
token is prepended, and PreNorm transformer blocks with ReGLU feed-forwards
process the sequence. Two reference details are kept: the very first block
skips the attention normalization (crucial in the PreNorm setup), and the
last block computes attention only for the [CLS] query. Attention itself is
torch-native ``nn.MultiheadAttention``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from masamlp.models.base import TokenEmbedding
from masamlp.models.tabm import EnsembleHead


class _ReGLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        a, b = x.chunk(2, dim=-1)
        return a * torch.relu(b)


class _ReferenceAttention(nn.Module):
    """rtdl's independent Linear projections and optional multihead output map."""

    def __init__(self, d: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if n_heads < 1 or d % n_heads:
            raise ValueError("attention_n_heads must be positive and divide d_block")
        self.W_q = nn.Linear(d, d)
        self.W_k = nn.Linear(d, d)
        self.W_v = nn.Linear(d, d)
        self.W_out = nn.Linear(d, d) if n_heads > 1 else None
        for layer in (self.W_q, self.W_k, self.W_v, self.W_out):
            if layer is not None:
                nn.init.zeros_(layer.bias)
        self.n_heads = n_heads
        self.dropout = dropout

    def forward(self, query: Tensor, key: Tensor, value: Tensor,
                need_weights: bool = False) -> tuple[Tensor, None]:
        """``need_weights`` computes them one by one as ``nn.MultiheadAttention`` does."""
        def split(x: Tensor) -> Tensor:
            return x.reshape(x.shape[0], x.shape[1], self.n_heads, -1).transpose(1, 2)

        q, k, v = split(self.W_q(query)), split(self.W_k(key)), split(self.W_v(value))
        if need_weights:
            weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), -1)
            result = F.dropout(weights, self.dropout, self.training) @ v
        else:
            result = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0
            )
        result = result.transpose(1, 2).reshape(query.shape)
        return (self.W_out(result) if self.W_out is not None else result), None


class _FTBlock(nn.Module):
    plain_attention = False  # True: without the kernels of PyTorch, see fit_vectorized

    def __init__(
        self,
        d_block: int,
        n_heads: int,
        attention_dropout: float,
        ffn_d_hidden: int,
        ffn_dropout: float,
        residual_dropout: float,
        prenorm_attention: bool,
        official_attention: bool = False,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_block) if prenorm_attention else None
        self.attention = _ReferenceAttention(d_block, n_heads, attention_dropout) \
            if official_attention else nn.MultiheadAttention(
            d_block, n_heads, dropout=attention_dropout, batch_first=True
        )
        self.attention_residual_dropout = nn.Dropout(residual_dropout)
        self.ffn_norm = nn.LayerNorm(d_block)
        self.ffn = nn.Sequential(
            nn.Linear(d_block, 2 * ffn_d_hidden),  # ReGLU halves the width
            _ReGLU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(ffn_d_hidden, d_block),
        )
        self.ffn_residual_dropout = nn.Dropout(residual_dropout)

    def forward(self, x: Tensor, query_only_cls: bool = False) -> Tensor:
        identity = x
        z = x if self.attention_norm is None else self.attention_norm(x)
        query = z[:, :1] if query_only_cls else z
        attn, _ = self.attention(query, z, z, need_weights=self.plain_attention)
        if query_only_cls:
            # Only the [CLS] representation is needed downstream.
            x = identity[:, :1] + self.attention_residual_dropout(attn)
        else:
            x = identity + self.attention_residual_dropout(attn)
        identity = x
        x = identity + self.ffn_residual_dropout(self.ffn(self.ffn_norm(x)))
        return x


class FTTransformer(nn.Module):
    """Defaults are the reference's ``get_default_kwargs(n_blocks=3)``."""

    embedding_kind = "tokens"
    # amp="auto" accepts bf16 but not fp16: fp16 autocast measured slower AND
    # less accurate on T4 (2026-07-03 verdict: fit 19.4s->24.7s, rmse
    # 0.296->0.345 at 30k rows); bf16 GPUs keep AMP. amp=True still forces it.
    amp_auto = "bf16"

    def __init__(
        self,
        embedding_config: dict,
        out_dim: int,
        n_blocks: int = 3,
        d_block: int = 192,
        attention_n_heads: int = 8,
        attention_dropout: float = 0.2,
        ffn_d_hidden_multiplier: float = 4 / 3,
        ffn_dropout: float = 0.1,
        residual_dropout: float = 0.0,
        k: int = 1,
        adapter_std: float = 0.5,
        official_weight_decay: bool = False,
        categorical_bias: bool = False,
        official_attention: bool = False,
    ) -> None:
        super().__init__()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.official_weight_decay = official_weight_decay
        self.k = k
        self.embedding = TokenEmbedding(
            d_token=d_block, tokenize_numeric=True, categorical_bias=categorical_bias,
            **embedding_config
        )
        self.cls_token = nn.Parameter(torch.empty(d_block))
        nn.init.uniform_(self.cls_token, -1.0 / math.sqrt(d_block), 1.0 / math.sqrt(d_block))
        # TabM-style inner ensemble (ADR 0005 §4). k>1 adds a per-member
        # multiplicative adapter on the feature tokens — the only source of
        # member diversity — while the [CLS] query and the whole backbone
        # (blocks + head_norm) stay shared; each member gets its own linear head
        # via EnsembleHead. k=1 builds the EXACT legacy module tree (single
        # nn.Linear head, no adapter) so pre-0.6.0 checkpoints still load and
        # every existing ftt result is byte-unchanged.
        if k > 1:
            self.adapter = nn.Parameter(torch.empty(k, 1, d_block))
            with torch.no_grad():
                self.adapter.normal_(1.0, adapter_std)
        ffn_d_hidden = int(d_block * ffn_d_hidden_multiplier)
        self.blocks = nn.ModuleList(
            _FTBlock(
                d_block,
                attention_n_heads,
                attention_dropout,
                ffn_d_hidden,
                ffn_dropout,
                residual_dropout,
                prenorm_attention=i > 0,  # the first normalization is skipped
                official_attention=official_attention,
            )
            for i in range(n_blocks)
        )
        self.head_norm = nn.LayerNorm(d_block)
        self.output_layer = (
            EnsembleHead(d_block, out_dim, k) if k > 1 else nn.Linear(d_block, out_dim)
        )

    def param_groups(self) -> list[dict]:
        if not self.official_weight_decay:
            return [{"params": [p for p in self.parameters() if p.requires_grad]}]
        exempt = {id(self.cls_token), *(id(p) for p in self.embedding.parameters())}
        for block in self.blocks:
            for norm in (block.attention_norm, block.ffn_norm):
                if norm is not None:
                    exempt.update(id(p) for p in norm.parameters())
        # The official rule leaves the final head normalization weight decayed.
        exempt.update(id(p) for name, p in self.named_parameters() if name.endswith("bias"))
        return [{"params": [p for p in self.parameters() if p.requires_grad and
                            (id(p) in exempt) == no_decay],
                 "wd_factor": 0.0 if no_decay else 1.0} for no_decay in (False, True)]

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        tokens, _ = self.embedding(x_num, x_cat)           # (n, s, d)
        n = tokens.shape[0]
        if self.k > 1:
            # Per-member adapter, then fold members into the batch dim so the
            # SHARED attention runs once over (n*k) sequences — a plain batched
            # forward, not a vmap over k modules, which is why it sidesteps the
            # flash-SDPA vmap bug that blocks ens_mode="vectorized" on attention.
            tokens = tokens.unsqueeze(1) * self.adapter    # (n, k, s, d)
            tokens = tokens.reshape(n * self.k, *tokens.shape[2:])  # (n*k, s, d)
        cls = self.cls_token.expand(tokens.shape[0], 1, -1)
        x = torch.cat([cls, tokens], dim=1)
        n_blocks = len(self.blocks)
        for i, block in enumerate(self.blocks):
            x = block(x, query_only_cls=i + 1 == n_blocks)
        h = torch.relu(self.head_norm(x[:, 0]))            # (n*k, d) or (n, d)
        if self.k > 1:
            h = h.reshape(n, self.k, -1)                   # (n, k, d)
        return self.output_layer(h)                        # (n, k, out) or (n, out)
