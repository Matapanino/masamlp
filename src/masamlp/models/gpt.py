"""A class-conditional autoregressive Transformer over a row's columns.

The model learns ``p(x | y)``, one column at a time given the label and the
columns already read, and classifies with Bayes' rule:
``log p(x | y) + log p(y)``. Every training row reads its columns in a fresh
random order; predictions average the log-likelihood over a fixed set of orders
and their reverses. Its mistakes differ from those of models trained on
``p(y | x)``, which is what it is for: a member of a blend.

Inputs are the token slots of :class:`~masamlp.data.tokenizer.FieldTokenizer`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from masamlp.data.dataset import TabularData


def _mean(score: Callable[[Tensor], Tensor], orders: Tensor) -> Tensor:
    """The mean of ``score(order)``. One or two columns have fewer orders than
    ``orders`` has rows; equal rows are scored once."""
    scores: dict[tuple[int, ...], Tensor] = {}
    keys = [tuple(order) for order in orders.tolist()]
    for key, order in zip(keys, orders, strict=True):
        if key not in scores:
            scores[key] = score(order)
    return sum(scores[key] for key in keys) / len(keys)


class _Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, h: Tensor, past: list[Tensor] | None = None) -> Tensor:
        """``past`` holds the keys and values of the slots read so far; ``h`` is
        then the next slot alone, and ``past`` grows by it."""
        n, s, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(n, s, 3, self.n_heads, d // self.n_heads).permute(
            2, 0, 3, 1, 4
        )
        if past is not None:
            if past:
                k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
            past[:] = [k, v]
        drop = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=past is None)
        h = h + F.dropout(self.proj(a.transpose(1, 2).reshape(n, s, d)), drop)
        return h + F.dropout(self.ff(self.norm2(h)), drop)


class TabularGPT(nn.Module):
    """Generative classifier; ``forward`` returns log-posterior logits.

    Args:
        slot_sizes: Codes per token slot, including 0 for "unseen".
        field_slots: Slots per column. A column's slots always stay in order.
        out_dim: 1 for two classes (log odds), else the number of classes.
        d_model, n_layers, n_heads, ff_factor, dropout: Transformer size.
        n_orders: Column orders averaged at prediction (even: each order is
            paired with its reverse).
        n_fit_orders: Orders used for ``eval_set`` scores during ``fit``.
    """

    #: The estimator feeds token slots instead of scaled numerics + categories.
    embedding_kind = "fields"
    #: ``forward(x_num, x_cat, y)`` returns the per-row training loss.
    computes_loss = True
    #: Set it on a fitted model to predict with another number of column orders. Fewer
    #: are the first of its own, more are its own and then always the same others.
    n_orders: int | None = None
    # Counted from the training rows before the first step, then constant.
    static_state_keys = ("log_prior", "has_weight")
    supports_vectorized = False

    def __init__(
        self,
        slot_sizes: list[int],
        field_slots: list[int],
        out_dim: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        ff_factor: float = 4.0,
        dropout: float = 0.1,
        n_orders: int = 8,
        n_fit_orders: int = 2,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        for name, value in (("n_orders", n_orders), ("n_fit_orders", n_fit_orders)):
            if value < 1 or (value > 1 and value % 2):
                raise ValueError(f"{name} must be 1 or an even number, got {value}")
        if not slot_sizes:
            raise ValueError("model='gpt' needs at least one column")
        self.out_dim = out_dim
        self.n_classes = 2 if out_dim == 1 else out_dim
        self.n_fields = len(field_slots)
        self.n_fit_orders = n_fit_orders
        self.fitting = False
        n_slots, widest = len(slot_sizes), max(slot_sizes)
        sizes = torch.tensor(slot_sizes)
        field = torch.repeat_interleave(torch.arange(len(field_slots)), torch.tensor(field_slots))
        self.register_buffer("slot_field", field, persistent=False)
        self.register_buffer("offsets", sizes.cumsum(0) - sizes, persistent=False)
        # Code 0 is never a training target, so it takes no probability.
        codes = torch.arange(widest)
        valid = (codes > 0) & (codes < sizes[:, None])
        self.register_buffer("invalid_code", ~valid, persistent=False)
        self.register_buffer("log_prior", torch.full((self.n_classes,), -math.log(self.n_classes)))
        # A class without weight has a prior, but nothing taught its rows: none are drawn.
        self.register_buffer("has_weight", torch.ones(self.n_classes, dtype=torch.bool))
        self.register_buffer("eval_orders", self._random_orders(n_orders))

        self.label = nn.Embedding(self.n_classes, d_model)
        self.value = nn.Embedding(int(sizes.sum()), d_model)
        self.target_slot = nn.Embedding(n_slots, d_model)
        self.position = nn.Parameter(torch.empty(n_slots, d_model))
        d_ff = int(d_model * ff_factor)
        self.blocks = nn.ModuleList(
            _Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Parameter(torch.empty(n_slots, widest, d_model))
        self.head_bias = nn.Parameter(torch.zeros(n_slots, widest))
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.head, std=0.02)
        for block in self.blocks:
            for out in (block.proj, block.ff[-1]):
                nn.init.normal_(out.weight, std=0.02 / math.sqrt(2 * n_layers))

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args) -> None:
        if f"{prefix}log_prior" in state_dict:
            # In 0.16 a class without weight had no prior at all.
            prior = state_dict[f"{prefix}log_prior"]
            state_dict.setdefault(f"{prefix}has_weight", prior.isfinite())
        super()._load_from_state_dict(state_dict, prefix, *args)

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        if "has_weight" not in self._buffers:
            self.register_buffer("has_weight", self.log_prior.isfinite())

    def param_groups(self) -> list[dict]:
        """Weight decay on weight matrices only."""
        decay = [m.weight for m in self.modules() if isinstance(m, nn.Linear)] + [self.head]
        ids = {id(p) for p in decay}
        rest = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": decay}, {"params": rest, "wd_factor": 0.0}]

    def fit_init(self, train: TabularData, first: TabularGPT | None = None) -> None:
        """Class prior and each slot's marginal distribution, from weighted counts."""
        w = torch.ones(len(train)) if train.weight is None else train.weight
        w = w.double()  # float32 stops counting at 16.7 million rows
        w = w * (w > 0).sum() / w.sum()  # an average row weighs 1
        with torch.no_grad():
            prior = w.new_zeros(self.n_classes).index_add_(0, train.y.long(), w)
            self.has_weight.copy_(prior > 0)
            # At least half a row for each class, also for one without weight.
            prior = prior.clamp(min=0.5)
            self.log_prior.copy_(torch.log(prior / prior.sum()))
            for slot in range(len(self.offsets)):
                counts = w.new_zeros(self.head_bias.shape[1])
                counts.index_add_(0, train.x_cat[:, slot], w)
                counts = counts.masked_fill(self.invalid_code[slot], 0) + 0.5
                self.head_bias[slot] = torch.log(counts / counts.sum())

    # ------------------------------------------------------------------ #
    def _slot_order(self, field_keys: Tensor) -> Tensor:
        """Columns sorted by key; the slots of one column stay together."""
        return field_keys[:, self.slot_field].argsort(dim=1, stable=True)

    def _random_orders(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """``n`` random orders of the slots, each next to its reverse."""
        keys = torch.rand((n + 1) // 2, self.n_fields, generator=generator)
        both = torch.stack([keys, -keys], 1).flatten(0, 1)[:n]
        return self._slot_order(both.to(self.slot_field.device))

    def _orders(self) -> Tensor:
        """The orders that a prediction averages over."""
        if self.fitting:
            return self.eval_orders[: self.n_fit_orders]
        more = (self.n_orders or 0) - len(self.eval_orders)
        if more <= 0:
            return self.eval_orders[: self.n_orders]
        others = self._random_orders(more, torch.Generator().manual_seed(0))
        return torch.cat([self.eval_orders, others])

    def _hidden(self, x: Tensor, y: Tensor, order: Tensor) -> Tensor:
        """States that predict ``order``'s slots, each from the label and the
        slots before it. ``order`` may be a prefix of the slots."""
        length = order.shape[1]
        before = order[:, : length - 1]
        code = x.gather(1, before)
        value = self.value(code + self.offsets[before]) * (code > 0).unsqueeze(-1)
        h = torch.cat([self.label(y).unsqueeze(1), value], dim=1)
        h = h + self.target_slot(order) + self.position[:length]
        for block in self.blocks:
            h = block(h)
        return self.norm(h)

    def log_likelihood(self, x: Tensor, y: Tensor, order: Tensor) -> Tensor:
        """``log p(slot | y, slots before it in order)``, ``(n, n_slots)`` in
        slot order. Unseen codes contribute zero."""
        order = order.expand(len(x), -1)
        h = self._hidden(x, y, order)
        h = h.gather(1, order.argsort(dim=1).unsqueeze(-1).expand_as(h))
        logits = torch.einsum("nsd,scd->nsc", h, self.head) + self.head_bias
        logp = logits.float().masked_fill(self.invalid_code, -torch.inf).log_softmax(-1)
        seen = x > 0
        picked = logp.gather(-1, x.clamp(min=1).unsqueeze(-1)).squeeze(-1)
        return torch.where(seen, picked, 0.0)

    def class_log_likelihood(self, x: Tensor) -> Tensor:
        """``(n, n_slots, n_classes)``, averaged over the evaluation orders. Each order
        gives a distribution of the row; the mean of their logarithms does not."""
        orders = self._orders()
        by_class = []
        for k in range(self.n_classes):
            y = x.new_full((len(x),), k)
            by_class.append(_mean(partial(self.log_likelihood, x, y), orders))
        return torch.stack(by_class, dim=-1)

    def forward(self, x_num: Tensor, x_cat: Tensor, y: Tensor | None = None) -> Tensor:
        if y is not None:
            keys = torch.rand(len(x_cat), self.n_fields, device=x_cat.device)
            return -self.log_likelihood(x_cat, y.long(), self._slot_order(keys)).sum(1)
        joint = self.class_log_likelihood(x_cat).sum(1) + self.log_prior
        return joint[:, 1:] - joint[:, :1] if self.out_dim == 1 else joint

    def _given_first(self, given: Tensor, generator: torch.Generator) -> Tensor:
        """One random order of the columns, except that each row begins with those
        that ``given`` holds."""
        keys = torch.rand(1, self.n_fields, generator=generator).to(given.device)
        return (keys[:, self.slot_field] - (given >= 0).float()).argsort(dim=1, stable=True)

    @torch.no_grad()
    def sample_labels(self, given: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        """One label per row, drawn from ``p(y | given columns)``, and the order of the
        columns that gave them. :meth:`sample` draws the rest from the same distribution
        if it gets this order."""
        # Columns that are not given come last, and count nothing as code 0.
        x, order = given.clamp(min=0), self._given_first(given, generator)
        by_class = [
            self.log_likelihood(x, x.new_full((len(x),), k), order).sum(1)
            for k in range(self.n_classes)
        ]
        joint = (torch.stack(by_class, dim=1) + self.log_prior).masked_fill(
            ~self.has_weight, -torch.inf
        )
        p = joint.softmax(-1).cpu()
        return torch.multinomial(p, 1, generator=generator)[:, 0].to(given.device), order

    @torch.no_grad()
    def sample(
        self,
        y: Tensor,
        generator: torch.Generator,
        temperature: float = 1.0,
        given: Tensor | None = None,
        order: Tensor | None = None,
    ) -> Tensor:
        """Codes of one generated row per label. The rows of one call share a
        column order, but each reads its ``given`` columns first. ``order``: the one
        that :meth:`sample_labels` used for the same ``given``.

        ``given``: codes ``(n, n_slots)`` to keep. A negative entry is drawn, and
        does not become the code ``-1 - entry`` (-1: any code, as 0 is never drawn)."""
        device = self.head.device
        if given is None:
            given = torch.full((len(y), len(self.offsets)), -1, device=device)
        if order is None:
            order = self._given_first(given, generator)
        x = given.clamp(min=0)
        read = self.label(y)
        past: list[list[Tensor]] = [[] for _ in self.blocks]
        for i, slots in enumerate(order.T):
            h = (read + self.target_slot(slots) + self.position[i]).unsqueeze(1)
            for block, seen in zip(self.blocks, past, strict=True):
                h = block(h, seen)
            h = self.norm(h)[:, 0]
            entry = given.gather(1, slots.unsqueeze(1))[:, 0]
            for slot in slots[entry < 0].unique().tolist():
                rows = ((slots == slot) & (entry < 0)).nonzero()[:, 0]
                logits = (h[rows] @ self.head[slot].T + self.head_bias[slot]).float() / temperature
                logits = logits.masked_fill(self.invalid_code[slot], -torch.inf)
                never = (-1 - entry[rows]).unsqueeze(1)
                p = logits.scatter(1, never, -torch.inf).softmax(-1).cpu()
                x[rows, slot] = torch.multinomial(p, 1, generator=generator)[:, 0].to(device)
            code = x.gather(1, slots.unsqueeze(1))[:, 0]
            read = self.value(code + self.offsets[slots]) * (code > 0).unsqueeze(-1)
        return x
