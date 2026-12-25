"""A class-conditional autoregressive Transformer over a row's columns.

The model learns ``p(x | y)``, one column at a time given the label and the
columns already read, and classifies with Bayes' rule:
``log p(x | y) + log p(y)``. Every training row reads its columns in a fresh
random order; predictions average the log-likelihood over a fixed set of orders
and their reverses. Its mistakes differ from those of models trained on
``p(y | x)``, which is what it is for: a member of a blend.

With ``label_position="any"`` the label is one more column, read at any position:
an any-order autoregressive model of the row and its label. One network then learns
``p(y | x)``, ``p(x | y)`` and everything between, and predicts with the first. A numeric
label is read as a quantile bin, and predicted as the mean of a distribution over one
point per bin; its target is the two points around it, weighted so that they average to it.

Inputs are the token slots of :class:`~masamlp.data.tokenizer.FieldTokenizer`. With
``exact_numbers`` a slot can also hold the number that its code rounds: the number is
read next to the code, and the code is predicted with weights that change smoothly
from bin to bin.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from masamlp.data.dataset import TabularData

_N_WAVES = 16  # cosines of a number, for exact_numbers
_LABEL_BINS = 64


def find_label_bins(
    y: Tensor, weight: Tensor | None, start: list[list[float]] | None = None
) -> list[list[float]]:
    """Quantile bins of a numeric label ``(n, 1)``, a weight of 2 being the row twice: the
    lowest value of every bin but the first, and a point for each, its weighted mean. The
    outer two points are the smallest and the largest label. No bin is empty.

    ``start`` holds the bins of a network that exists. They stay, but the outer two
    points move out to cover ``y``."""
    w = np.ones(len(y)) if weight is None else weight.double().numpy()
    y, w = y.numpy()[w > 0, 0], w[w > 0]
    if start is not None:
        edges, points = start
        if len(points) > 1:
            low, high = float(y.min()), float(y.max())
            points = [min(points[0], low), *points[1:-1], max(points[-1], high)]
        return [edges, points]
    n_bins = int(np.clip(np.sqrt(len(y)), 16, _LABEL_BINS))
    distinct, order = np.unique(y), np.argsort(y)
    rows = np.cumsum(w[order])
    first = np.searchsorted(rows, np.linspace(0, 1, n_bins + 1) * rows[-1], side="right")
    edges = y[order][first.clip(max=len(y) - 1)]
    # A value that fills whole bins (many zeros, a cap) gets one of its own.
    repeated = edges[1:][edges[1:] == edges[:-1]]
    above = np.searchsorted(distinct, repeated, side="right").clip(max=len(distinct) - 1)
    edges = np.unique(np.concatenate([edges[1:-1], distinct[above]]))
    edges = edges[edges > distinct[0]]
    code = np.searchsorted(edges, y, side="right")
    points = np.bincount(code, w * y) / np.bincount(code, w)
    points[0], points[-1] = distinct[0], distinct[-1]
    return [edges.tolist(), points.tolist()]


def _in_average_rows(weight: Tensor | None, n: int) -> Tensor:
    """The weights in units of an average row that has one."""
    w = torch.ones(n) if weight is None else weight
    w = w.double()  # float32 stops counting at 16.7 million rows
    return w * (w > 0).sum() / w.sum()


def _log_share(rows: Tensor) -> Tensor:
    """At least half a row for each class, also for one without weight."""
    rows = rows.clamp(min=0.5)
    return torch.log(rows / rows.sum())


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

    def forward(self, h: Tensor, past: list[Tensor] | None = None, last: bool = False) -> Tensor:
        """``past`` holds the keys and values of the slots read so far; ``h`` is
        then the next slot alone, and ``past`` grows by it. ``last`` returns the last
        slot alone, which sees all others."""
        n, s, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(n, s, 3, self.n_heads, d // self.n_heads).permute(
            2, 0, 3, 1, 4
        )
        if past is not None:
            if past:
                k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
            past[:] = [k, v]
        if last:
            q, h = q[:, :, -1:], h[:, -1:]
        drop = self.dropout if self.training else 0.0
        causal = past is None and not last
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        h = h + F.dropout(self.proj(a.transpose(1, 2).flatten(2)), drop)
        return h + F.dropout(self.ff(self.norm2(h)), drop)


class TabularGPT(nn.Module):
    """Generative classifier; ``forward`` returns log-posterior logits, or the mean of a
    numeric label.

    Args:
        slot_sizes: Codes per token slot, including 0 for "unseen".
        field_slots: Slots per column. A column's slots always stay in order.
        out_dim: 1 for two classes (log odds), else the number of classes.
        d_model, n_layers, n_heads, ff_factor, dropout: Transformer size.
        n_orders: Column orders averaged at prediction (even: each order is
            paired with its reverse).
        n_fit_orders: Orders used for ``eval_set`` scores during ``fit``.
        label_position: ``"first"``: the label is given before the columns and never
            predicted. ``"any"``: it is a column of its own, which a training row reads
            last with probability ``p_label_last``, first with ``p_label_first`` and
            else at a random position, both ends included.
        gen_weight: Weight of the mean negative log-likelihood of the columns, next to
            that of the label (``"any"`` only).
        read: The prediction with ``"any"``: ``"last"`` (default) is ``p(y | x)`` where
            the label is read last, ``"first"`` Bayes' rule, ``"both"`` the average of
            the two log posteriors. Each needs rows that were trained in its order.
        exact_numbers: Numeric columns whose values hardly repeat are one slot, and every
            numeric column of one slot comes with its number (the estimator prepares both).
            The number is read by the slots after it; its own likelihood is that of its bin.
        slot_centers: With ``exact_numbers``: per slot, the scaled number that each code
            stands for, or ``None`` for a slot without a number.
        label_bins: For a numeric label: what :func:`find_label_bins` returns.
    """

    #: The estimator feeds token slots instead of scaled numerics + categories.
    embedding_kind = "fields"
    #: Models pickled by 0.16 do not hold these.
    any_order, has_numbers, read, numeric_label = False, False, "first", False
    #: Whether columns were trained to follow the label.
    columns_see_label = True
    #: ``forward(x_num, x_cat, y)`` returns the per-row training loss.
    computes_loss = True
    #: Set it on a fitted model to predict with another number of column orders. Fewer
    #: are the first of its own, more are its own and then always the same others.
    n_orders: int | None = None
    # Counted from the training rows before the first step, then constant.
    static_state_keys = ("log_prior", "has_weight", "log_share")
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
        label_position: str = "first",
        p_label_last: float = 0.5,
        p_label_first: float = 0.25,
        gen_weight: float = 1.0,
        read: str | None = None,
        exact_numbers: bool = False,
        slot_centers: list[list[float] | None] | None = None,
        label_bins: list[list[float]] | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        for name, value in (("n_orders", n_orders), ("n_fit_orders", n_fit_orders)):
            if value < 1 or (value > 1 and value % 2):
                raise ValueError(f"{name} must be 1 or an even number, got {value}")
        if not slot_sizes:
            raise ValueError("model='gpt' needs at least one column")
        if label_position not in ("first", "any"):
            raise ValueError(f"label_position must be 'first' or 'any', got {label_position!r}")
        self.any_order = label_position == "any"
        self.read = read or ("last" if self.any_order else "first")
        if self.read not in (("last", "first", "both") if self.any_order else ("first",)):
            raise ValueError(
                f"read must be 'last', 'first' or 'both', the first and the last with "
                f"label_position='any' only; got {read!r}"
            )
        if min(p_label_last, p_label_first) < 0 or p_label_last + p_label_first > 1:
            raise ValueError("p_label_last and p_label_first must be shares of the rows")
        if gen_weight < 0:
            raise ValueError(f"gen_weight must be >= 0, got {gen_weight}")
        if self.any_order:
            self.columns_see_label = p_label_last < 1 and gen_weight > 0
            if self.read != "last" and not self.columns_see_label:
                raise ValueError(
                    f"read={self.read!r} needs p_label_last < 1 and gen_weight > 0: otherwise no "
                    "column is trained to follow the label"
                )
            if self.read != "first" and p_label_first == 1:
                raise ValueError(
                    f"read={self.read!r} needs p_label_first < 1: otherwise the label is never "
                    "trained to follow the columns"
                )
        self.p_label_last, self.p_label_first = p_label_last, p_label_first
        self.gen_weight = gen_weight
        self.out_dim = out_dim
        self.n_classes = 2 if out_dim == 1 else out_dim
        self.numeric_label = label_bins is not None
        if label_bins is not None:
            if self.read != "last":
                raise ValueError(
                    "model='gpt' is a classifier unless label_position='any' and read='last': "
                    "a numeric label needs both"
                )
            edges, points = (torch.tensor(part, dtype=torch.float32) for part in label_bins)
            self.register_buffer("bin_edges", edges, persistent=False)
            self.register_buffer("label_points", points, persistent=False)
            self.n_classes = len(points)
        widest, n_columns = max(slot_sizes), len(slot_sizes)
        if self.any_order:  # the label's codes: 0 for unknown, then the classes
            slot_sizes = [*slot_sizes, self.n_classes + 1]
            field_slots = [*field_slots, 1]
        self.n_fields = len(field_slots)
        self.n_fit_orders = n_fit_orders
        self.fitting = False
        n_slots, sizes = len(slot_sizes), torch.tensor(slot_sizes)
        field = torch.repeat_interleave(torch.arange(len(field_slots)), torch.tensor(field_slots))
        self.register_buffer("slot_field", field, persistent=False)
        self.register_buffer("offsets", sizes.cumsum(0) - sizes, persistent=False)
        # Code 0 is never a training target, so it takes no probability.
        codes = torch.arange(widest)
        valid = (codes > 0) & (codes < sizes[:n_columns, None])
        self.register_buffer("invalid_code", ~valid, persistent=False)
        self.register_buffer("log_prior", torch.full((self.n_classes,), -math.log(self.n_classes)))
        # A class without weight has a prior, but nothing taught its rows: none are drawn.
        self.register_buffer("has_weight", torch.ones(self.n_classes, dtype=torch.bool))
        # The prior that labels are drawn from: without class_weight.
        self.register_buffer("log_share", self.log_prior.clone())
        self.register_buffer("eval_orders", self._random_orders(n_orders))

        # What stands before the first column: the label, or one token for every row.
        self.label = nn.Embedding(1 if self.any_order else self.n_classes, d_model)
        self.value = nn.Embedding(int(sizes.sum()), d_model)
        self.target_slot = nn.Embedding(n_slots, d_model)
        self.position = nn.Parameter(torch.empty(n_slots, d_model))
        d_ff = int(d_model * ff_factor)
        self.blocks = nn.ModuleList(
            _Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Parameter(torch.empty(n_columns, widest, d_model))
        self.head_bias = nn.Parameter(torch.zeros(n_columns, widest))
        if self.any_order:  # apart: many classes would widen the logits of every column
            self.label_head = nn.Linear(d_model, self.n_classes)
        numbers = {s: c for s, c in enumerate(slot_centers or []) if c and exact_numbers}
        self.has_numbers = bool(numbers)
        if numbers:
            centers = torch.zeros(len(numbers), widest)
            for row, known in zip(centers, numbers.values(), strict=True):
                row[1 : len(known) + 1] = torch.tensor(known)
            n_known = torch.tensor([len(known) for known in numbers.values()])
            self.register_buffer("number_slots", torch.tensor(list(numbers)), persistent=False)
            self.register_buffer("centers", centers, persistent=False)
            # Neither unseen nor missing, the codes without a number.
            is_number = (codes > 0) & (codes <= n_known[:, None])
            self.register_buffer("is_number", is_number, persistent=False)
            self.frequency = nn.Parameter(0.3 * torch.randn(_N_WAVES))
            self.phase = nn.Parameter(2 * math.pi * torch.rand(_N_WAVES))
            self.number_in = nn.Parameter(torch.empty(len(numbers), _N_WAVES + 1, d_model))
            self.number_out = nn.Parameter(torch.empty(len(numbers), _N_WAVES + 1, d_model))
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
        if self.has_numbers:
            nn.init.normal_(self.number_in, std=0.02)
            nn.init.normal_(self.number_out, std=0.02)
        for block in self.blocks:
            for out in (block.proj, block.ff[-1]):
                nn.init.normal_(out.weight, std=0.02 / math.sqrt(2 * n_layers))

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args) -> None:
        if f"{prefix}log_prior" in state_dict:
            # In 0.16 a class without weight had no prior at all.
            prior = state_dict[f"{prefix}log_prior"]
            state_dict.setdefault(f"{prefix}has_weight", prior.isfinite())
            state_dict.setdefault(f"{prefix}log_share", prior)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        if "has_weight" not in self._buffers:
            self.register_buffer("has_weight", self.log_prior.isfinite())
        if "log_share" not in self._buffers:
            self.register_buffer("log_share", self.log_prior.clone())

    def param_groups(self) -> list[dict]:
        """Weight decay on weight matrices only."""
        decay = [m.weight for m in self.modules() if isinstance(m, nn.Linear)] + [self.head]
        if self.has_numbers:
            decay.append(self.number_out)
        ids = {id(p) for p in decay}
        rest = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": decay}, {"params": rest, "wd_factor": 0.0}]

    def fit_init(self, train: TabularData, first: TabularGPT | None = None) -> None:
        """Class prior and each slot's marginal distribution, from weighted counts."""
        w = _in_average_rows(train.weight, len(train))
        with torch.no_grad():
            prior = self._class_rows(train.y, w)
            self.has_weight.copy_(prior > 0)
            if self.any_order:
                counts = prior + 0.5
                self.label_head.bias.copy_(torch.log(counts / counts.sum()))
            self.log_prior.copy_(_log_share(prior))
            for slot in range(len(self.head_bias)):
                counts = w.new_zeros(self.head_bias.shape[1])
                counts.index_add_(0, train.x_cat[:, slot], w)
                counts = counts.masked_fill(self.invalid_code[slot], 0) + 0.5
                self.head_bias[slot] = torch.log(counts / counts.sum())

    @torch.no_grad()
    def set_class_shares(self, y: Tensor, weight: Tensor | None) -> None:
        """Labels are drawn as often as the training rows had them. ``weight`` is without
        ``class_weight``, which changes what a mistake costs and not how common a class is."""
        rows = self._class_rows(y, _in_average_rows(weight, len(y)))
        self.log_share.copy_(_log_share(rows))

    def _class_rows(self, y: Tensor, w: Tensor) -> Tensor:
        index, share = self._label_target(y)
        share = (share * w.unsqueeze(1)).flatten()
        return w.new_zeros(self.n_classes).index_add_(0, index.flatten(), share)

    # ------------------------------------------------------------------ #
    def _slot_order(self, field_keys: Tensor) -> Tensor:
        """Columns sorted by key; the slots of one column stay together."""
        return field_keys[:, self.slot_field].argsort(dim=1, stable=True)

    def _random_orders(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """``n`` random orders of the slots, each next to its reverse."""
        keys = torch.rand((n + 1) // 2, self.n_fields, generator=generator)
        both = torch.stack([keys, -keys], 1).flatten(0, 1)[:n]
        if self.any_order:
            both[:, -1] = 2.0  # the label last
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

    def _classes(self, y: Tensor) -> Tensor:
        """What the columns read of the label."""
        if not self.numeric_label:
            return y.long()
        return torch.bucketize(y[:, 0].contiguous(), self.bin_edges, right=True)

    def _label_target(self, y: Tensor) -> tuple[Tensor, Tensor]:
        """What the label is predicted as: classes and their shares, ``(n, 1)`` each. For a
        numeric label ``(n, 2)``: the points around it, which average to it."""
        if not self.numeric_label:
            y = self._classes(y).unsqueeze(1)
            return y.clamp(min=0), (y >= 0).float()
        points = self.label_points
        low = (torch.bucketize(y.contiguous(), points) - 1).clamp(min=0)
        high = (low + 1).clamp(max=len(points) - 1)
        gap = (points[high] - points[low]).clamp(min=torch.finfo(points.dtype).tiny)
        share = ((y - points[low]) / gap).clamp(0, 1)
        return torch.cat([low, high], 1), torch.cat([1 - share, share], 1)

    def _with_label(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """The slots to read, and the index of the token before them. An unknown label
        is -1 (``label_position="any"`` only)."""
        if not self.any_order:
            return x, y
        return torch.cat([x, y.unsqueeze(1) + 1], dim=1), torch.zeros_like(y)

    def _unseen_last(self, x: Tensor, order: Tensor) -> Tensor:
        """``order``, one per row, with the slots that hold code 0 moved behind all others,
        where nothing reads them: no training row had such a token."""
        if self.any_order and self.p_label_last == 1:
            return order  # the label was never read earlier than last
        return order.gather(1, (x.gather(1, order) == 0).int().argsort(dim=1, stable=True))

    def _waves(self, z: Tensor) -> Tensor:
        """Smooth functions of a number: itself and cosines, ``(..., _N_WAVES + 1)``."""
        z = z.unsqueeze(-1)
        return torch.cat([z, torch.cos(2 * math.pi * self.frequency * z + self.phase)], -1)

    def _smooth(self, z: Tensor, weights: Tensor, rule: str) -> Tensor:
        """``einsum(rule)`` of the waves of ``z``. Autocast would round the numbers to 8 bits."""
        with torch.autocast(z.device.type, enabled=False):
            return torch.einsum(rule, self._waves(z.float()), weights.float())

    def _output_weights(self) -> Tensor:
        """The weights that turn a state into the logits of every column slot's codes."""
        if not self.has_numbers:
            return self.head
        smooth = self._smooth(self.centers, self.number_out, "scw,swd->scd")
        smooth = smooth * self.is_number.unsqueeze(-1)
        return self.head.index_add(0, self.number_slots, smooth.to(self.head.dtype))

    def _hidden(
        self, x: Tensor, y: Tensor, order: Tensor, z: Tensor | None = None, last: bool = False
    ) -> Tensor:
        """States that predict ``order``'s slots, each from the token before the row
        (``y``) and the slots before it. ``order`` may be a prefix of the slots; ``last``
        returns the state of its last slot alone."""
        length = order.shape[1]
        before = order[:, : length - 1]
        code = x.gather(1, before)
        value = self.value(code + self.offsets[before]) * (code > 0).unsqueeze(-1)
        if self.has_numbers:
            known = self.is_number.T.gather(0, x[:, self.number_slots]).unsqueeze(-1)
            number = self._smooth(z, self.number_in, "nsw,swd->nsd") * known
            by_slot = number.new_zeros(*x.shape, number.shape[-1])
            by_slot = by_slot.index_copy(1, self.number_slots, number)
            value = value + by_slot.gather(1, before.unsqueeze(-1).expand_as(value))
        h = torch.cat([self.label(y).unsqueeze(1), value], dim=1)
        h = h + self.target_slot(order) + self.position[:length]
        for block in self.blocks:
            h = block(h, last=last and block is self.blocks[-1])
        return self.norm(h)

    def log_likelihood(
        self, x: Tensor, y: Tensor, order: Tensor, z: Tensor | None = None
    ) -> Tensor:
        """``log p(slot | y, slots before it in order)``, ``(n, n_slots)`` in
        slot order. Unseen codes contribute zero. With ``label_position="any"``
        the last slot is the label, and only the slots after it are given ``y``. The term of
        a numeric label ``(n, 1)`` is a cross-entropy, see :meth:`_label_target`.
        ``z`` holds the numbers of the slots that have one."""
        if self.any_order:
            index, share = self._label_target(y)
        x, y = self._with_label(x, self._classes(y))
        order = self._unseen_last(x, order.expand(len(x), -1))
        h = self._hidden(x, y, order, z)
        h = h.gather(1, order.argsort(dim=1).unsqueeze(-1).expand_as(h))
        if self.any_order:
            own = self.label_head(h[:, -1]).float().log_softmax(-1)
            own = (own.gather(1, index) * share).sum(1, keepdim=True)
            x, h = x[:, :-1], h[:, :-1]
        logits = torch.einsum("nsd,scd->nsc", h, self._output_weights()) + self.head_bias
        logp = logits.float().masked_fill(self.invalid_code, -torch.inf).log_softmax(-1)
        seen = x > 0
        picked = logp.gather(-1, x.clamp(min=1).unsqueeze(-1)).squeeze(-1)
        terms = torch.where(seen, picked, 0.0)
        return torch.cat([terms, own], dim=1) if self.any_order else terms

    def class_log_likelihood(self, x: Tensor, z: Tensor | None = None) -> Tensor:
        """``log p(slot | y, slots before it)`` for every class, ``(n, n_slots, n_classes)``
        without the label's slot, averaged over the evaluation orders. Each order gives a
        distribution of the row; the mean of their logarithms does not."""
        orders, n_slots = self._orders(), x.shape[1]
        if self.any_order:
            orders = orders.roll(1, dims=1)  # the label first
        by_class = []
        for k in range(self.n_classes):
            y = x.new_full((len(x),), k)
            by_class.append(_mean(partial(self.log_likelihood, x, y, z=z), orders))
        return torch.stack(by_class, dim=-1)[:, :n_slots]

    def label_log_posterior(self, x: Tensor, z: Tensor | None = None) -> Tensor:
        """``log p(y | all columns)``, ``(n, n_classes)``: the label read last, averaged
        over the evaluation orders. For a numeric label the probabilities are averaged, so
        that the mean of the label is the mean over the orders."""
        gaps = (x == 0).any(dim=1).nonzero()[:, 0]
        known = F.pad(x[gaps], (0, 1), value=1)
        x, start = self._with_label(x, x.new_full((len(x),), -1))

        def score(order: Tensor) -> Tensor:
            order = order.expand(len(x), -1)
            h = self._hidden(x, start, order, z, last=True)[:, -1]
            if len(gaps):  # there the label comes before the columns with an unseen value
                order = self._unseen_last(known, order[gaps])
                numbers = None if z is None else z[gaps]
                own = self._hidden(x[gaps], start[gaps], order, numbers)
                h = h.index_copy(0, gaps, own[order == x.shape[1] - 1])
            logits = self.label_head(h).float()
            return logits.softmax(-1) if self.numeric_label else logits.log_softmax(-1)

        mean = _mean(score, self._orders())
        # The logarithm of zero has no gradient.
        return mean.clamp_min(torch.finfo(mean.dtype).tiny).log() if self.numeric_label else mean

    def forward(self, x_num: Tensor, x_cat: Tensor, y: Tensor | None = None) -> Tensor:
        if y is not None:
            keys = torch.rand(len(x_cat), self.n_fields, device=x_cat.device)
            if self.any_order:
                u, last = torch.rand_like(keys[:, 0]), self.p_label_last
                keys[:, -1].masked_fill_(u < last + self.p_label_first, -1.0)
                keys[:, -1].masked_fill_(u < last, 2.0)
            terms = -self.log_likelihood(x_cat, y, self._slot_order(keys), x_num)
            if self.any_order:
                columns = terms[:, :-1].sum(1) / (self.n_fields - 1)
                return terms[:, -1] + self.gen_weight * columns
            return terms.sum(1)
        if self.read != "last":
            joint = self.class_log_likelihood(x_cat, x_num).sum(1) + self.log_prior
        if self.read != "first":
            direct = self.label_log_posterior(x_cat, x_num)
            joint = direct if self.read == "last" else (direct + joint.log_softmax(-1)) / 2
        if self.numeric_label:
            # Not as a matrix product, which autocast would round to 8 bits.
            return (joint.softmax(-1) * self.label_points).sum(-1, keepdim=True)
        return joint[:, 1:] - joint[:, :1] if self.out_dim == 1 else joint

    def _given_first(self, given: Tensor, generator: torch.Generator) -> Tensor:
        """One random order of the columns, except that each row begins with those
        that ``given`` holds, and ends with those that it holds as unseen (code 0). A label
        that is a column comes first."""
        keys = torch.rand(1, self.n_fields, generator=generator).to(given.device)
        if self.any_order:
            keys[:, -1] = -1.0
            given = F.pad(given, (0, 1), value=1)
        place = (given == 0).float() - (given > 0).float()
        return (keys[:, self.slot_field] + place).argsort(dim=1, stable=True)

    @torch.no_grad()
    def sample_labels(
        self, given: Tensor, generator: torch.Generator, z: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """One label per row, drawn from ``p(y | given columns)`` with the prior of
        :meth:`set_class_shares`, and the order of the columns that gave them. :meth:`sample`
        draws the rest from the same distribution if it gets this order."""
        # Columns that are not given come last, and count nothing as code 0.
        x, order = given.clamp(min=0), self._given_first(given, generator)
        by_class = [
            self.log_likelihood(x, x.new_full((len(x),), k), order, z)[:, : x.shape[1]].sum(1)
            for k in range(self.n_classes)
        ]
        joint = (torch.stack(by_class, dim=1) + self.log_share).masked_fill(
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
        z: Tensor | None = None,
        order: Tensor | None = None,
    ) -> Tensor:
        """Codes of one generated row per label. The rows of one call share a
        column order, but each reads its ``given`` columns first. ``order``: the one
        that :meth:`sample_labels` used for the same ``given``.

        ``given``: codes ``(n, n_slots)`` to keep. A negative entry is drawn, and
        does not become the code ``-1 - entry`` (-1: any code, as 0 is never drawn).
        ``z``: the numbers of the given codes that have one. A drawn code stands for its
        bin's centre."""
        device = self.head.device
        n_slots = len(self.offsets) - self.any_order
        if given is None:
            given = torch.full((len(y), n_slots), -1, device=device)
        if order is None:
            order = self._given_first(given, generator)
        x, start = self._with_label(given.clamp(min=0), y)
        if self.any_order:
            given = F.pad(given, (0, 1))
        read = self.label(start)
        past: list[list[Tensor]] = [[] for _ in self.blocks]
        weights = self._output_weights()
        if self.has_numbers:
            z = x.new_zeros((len(x), len(self.number_slots)), dtype=torch.float32) if z is None \
                else z.clone()
            row_of = torch.full_like(self.offsets, -1)
            row_of[self.number_slots] = torch.arange(len(self.number_slots), device=device)
        for i, slots in enumerate(order.T):
            h = (read + self.target_slot(slots) + self.position[i]).unsqueeze(1)
            for block, seen in zip(self.blocks, past, strict=True):
                h = block(h, seen)
            h = self.norm(h)[:, 0]
            entry = given.gather(1, slots.unsqueeze(1))[:, 0]
            for slot in slots[entry < 0].unique().tolist():
                rows = ((slots == slot) & (entry < 0)).nonzero()[:, 0]
                logits = (h[rows] @ weights[slot].T + self.head_bias[slot]).float() / temperature
                logits = logits.masked_fill(self.invalid_code[slot], -torch.inf)
                never = (-1 - entry[rows]).unsqueeze(1)
                p = logits.scatter(1, never, -torch.inf).softmax(-1).cpu()
                x[rows, slot] = torch.multinomial(p, 1, generator=generator)[:, 0].to(device)
                if self.has_numbers and row_of[slot] >= 0:
                    z[rows, row_of[slot]] = self.centers[row_of[slot], x[rows, slot]]
            code = x.gather(1, slots.unsqueeze(1))[:, 0]
            read = self.value(code + self.offsets[slots]) * (code > 0).unsqueeze(-1)
            if self.has_numbers:
                j = row_of[slots]
                # A label may have more codes than any column with numbers.
                known = (j >= 0) & self.is_number[j, code.clamp(max=self.is_number.shape[1] - 1)]
                own = z.gather(1, j.clamp(min=0).unsqueeze(1))[:, 0]
                number = self._smooth(own, self.number_in[j], "nw,nwd->nd")
                read = read + number * known.unsqueeze(-1)
        return x[:, :n_slots]
