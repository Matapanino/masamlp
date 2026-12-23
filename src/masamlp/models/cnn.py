"""Convolution over windows of related columns (``model="cnn"``).

A table has no order of columns to slide a kernel over, so every column gets
a window of its own: itself and the ``kernel_size - 1`` columns that belong
with it. One shared kernel reads all windows, which is a ``Conv1d`` with its
stride equal to its width over the sequence of windows. An existing network,
the *trunk*, reads the result next to its ordinary inputs.

The signal is the *contrast* inside a window: how far a row departs from the
usual relation between two columns (one of two sensors is off, a total does
not fit its parts, the value is unusual for its category). A network on the
raw columns has to find such a pair among all of them and to cancel what the
two have in common before it sees any of it. Three things make one kernel fit
every window:

* **Partners** are chosen on the training rows, in two kinds of windows:
  ``"related"`` takes the most correlated columns, ``"target"`` those whose
  product with the column explains what an additive fit leaves of the target.
  A column without a partner above the noise level keeps an empty window.
* **One scale.** Every number is mapped to normal scores, whatever
  ``numeric_scaler`` does for the trunk.
* **Whitening.** A window enters as tokens and as the sum and the difference
  of the column and each partner, both divided by their standard deviations.

Categories take part through a learned token and through the shrunken mean of
their most related number, which uses no labels. A contrast with a missing
value is zero; it needs ``numeric_missing="indicator"`` to know of it.

Prior art: convolution over neighbors taken from a graph of the inputs
(Hechtlinger, Chakravarti & Qin 2017, arXiv:1704.08165). Written from the
idea; no code was reused.
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from masamlp.data.dataset import TabularData
from masamlp.models.base import FeatureEmbedding, TrunkWrapper

KINDS = ("related", "target", "random")
_TOKEN = 8
_PROFILES = 8  # weighted means over the windows, next to the maximum
_KNOTS = 32
_MAX_COLUMNS = 128  # windows per kind
_FIT_ROWS = 50_000  # rows that choose the windows
_INIT_ROWS = 8192  # rows that measure the size of the readout
_LEVELS = 16  # categories per column that take part in the choice
_MIN_COUNT = 10.0  # rows' worth of shrinkage of a category's mean
_START = 0.3  # size of the readout next to the trunk's own inputs
_CHUNK = 2048


class _NormalScores(nn.Module):
    """A monotone piecewise linear map of each number to normal scores,
    fitted on the observed training values. A missing value becomes 0."""

    def __init__(self, n_num: int, missing_idx: list[int]) -> None:
        super().__init__()
        for name in ("left", "slope", "rise"):
            self.register_buffer(name, torch.zeros(n_num, _KNOTS))
        self.register_buffer("lowest", torch.zeros(n_num))
        # The indicators are the last numeric columns, in the order of missing_idx.
        flag = torch.full((n_num,), n_num)
        flag[missing_idx] = torch.arange(n_num - len(missing_idx), n_num)
        self.register_buffer("flag", flag, persistent=False)
        self.any_missing = bool(missing_idx)

    def seen(self, x: Tensor) -> Tensor:
        """1 where the number was observed: its indicator is -1."""
        if not self.any_missing:
            return torch.ones_like(x)
        observed = x.new_full((len(x), 1), -1.0)
        return (torch.cat([x, observed], dim=1)[:, self.flag] < 0).to(x.dtype)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        parts = ((x.unsqueeze(-1) - self.left) * self.slope).clamp(0.0, 1.0) * self.rise
        seen = self.seen(x)
        return (self.lowest + parts.sum(-1)) * seen, seen

    def _all(self, x: Tensor) -> Tensor:
        return torch.cat([self(part)[0] for part in x.split(_CHUNK)])

    def fit(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the scores of ``x`` and what was observed."""
        seen = self.seen(x)
        for j in range(x.shape[1]):
            values = x[seen[:, j] > 0, j].sort().values
            if len(values) < 2 or values[0] == values[-1]:
                continue  # a constant stays 0
            knots = values[torch.linspace(0, len(values) - 1, _KNOTS + 1).round().long()].unique()
            rank = torch.searchsorted(values, knots) + torch.searchsorted(values, knots, right=True)
            share = (rank / len(values)).clamp(2e-3, 2 - 2e-3) - 1
            scores, k = math.sqrt(2) * torch.erfinv(share), len(knots) - 1
            self.left[j, :k], self.slope[j, :k] = knots[:-1], 1 / knots.diff()
            self.rise[j, :k], self.lowest[j] = scores.diff(), scores[0]
        z, n = self._all(x), seen.sum(0).clamp_min(1.0)
        mean = (z * seen).sum(0) / n
        std = (((z - mean).square() * seen).sum(0) / n).sqrt()
        std = torch.where(std > 0, std, 1.0)
        self.lowest.copy_((self.lowest - mean) / std)
        self.rise.div_(std[:, None])
        return self._all(x), seen


def _product_scores(e: Tensor, z: Tensor, corr: Tensor, y: Tensor) -> Tensor:
    """How well the product of two columns of ``e`` explains what an additive
    quadratic fit leaves of the target, in units of a correlation."""
    n, n_num = len(e), z.shape[1]
    if not y.is_floating_point():
        common = torch.bincount(y).topk(min(4, int(y.max()) + 1)).indices
        y = (y[:, None] == (common[:1] if len(common) == 2 else common)).float()
    y = y.reshape(n, -1)[:, :4].float()
    y = (y - y.mean(0)) / y.std(0).clamp_min(1e-6)
    design = torch.cat([e, z.square() - 1.0], dim=1)
    gram = design.T @ design / n + 1e-3 * torch.eye(design.shape[1])
    rest = y - design @ torch.linalg.solve(gram, design.T @ y / n)
    rest = rest / rest.std(0).clamp_min(1e-6)
    std = (1.0 + corr.square()).sqrt()
    known = corr[:n_num, :n_num]  # of two numbers, the fit has taken out both squares
    std[:n_num, :n_num] = (1.0 - known.square()).clamp_min(0.05) / std[:n_num, :n_num]
    scores = [((e * r[:, None]).T @ e / n / std).abs() for r in rest.T]
    return torch.stack(scores).amax(0)


class TabularCNN(TrunkWrapper, nn.Module):
    """See the module docstring.

    ``windows`` lists the kinds of windows, ``kernel_size`` counts the column
    itself and its partners, ``channels`` is the width of the convolution.
    ``channels=0`` leaves the convolution out: the trunk reads the whitened
    sums and differences themselves. ``"random"`` partners and
    ``kernel_size=1`` are controls that show what the choice of columns adds.
    ``trunk`` is any registered model that reads one vector per row, with
    ``trunk_params``.
    """

    def __init__(
        self,
        embedding: FeatureEmbedding,
        out_dim: int,
        n_num: int,
        windows: tuple[str, ...] | list[str] = ("related", "target"),
        kernel_size: int = 3,
        channels: int = 32,
        trunk: str = "realmlp",
        trunk_params: dict | None = None,
        missing_idx: list[int] | None = None,
    ) -> None:
        super().__init__()
        from masamlp.models import build_trunk

        self.trunk = build_trunk(trunk, trunk_params, embedding, out_dim)
        cards = [table.num_embeddings for table in embedding.cat_embeddings]
        self.windows, self.n_num, self.n_cols = tuple(windows), n_num, n_num + len(cards)
        self.channels = channels
        self.per_kind = min(self.n_cols, _MAX_COLUMNS)
        n_windows, partners = self.per_kind * len(self.windows), kernel_size - 1
        d_read = embedding.n_num - n_num

        self.scale = _NormalScores(n_num, missing_idx or [])
        self.register_buffer("own", torch.zeros(n_windows, dtype=torch.int64))
        # ``n_cols`` is the empty partner.
        self.register_buffer("partner", torch.full((n_windows, partners), self.n_cols))
        for name in ("sign", "gain_sum", "gain_diff"):
            self.register_buffer(name, torch.zeros(n_windows, partners))
        self.register_buffer("fill", torch.ones(n_windows))
        self.register_buffer("code", torch.zeros(sum(cards)))  # one number per category
        offsets = torch.tensor([sum(cards[:g]) for g in range(len(cards))], dtype=torch.int64)
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer("mean", torch.zeros(d_read))
        self.register_buffer("std", torch.ones(d_read))

        self.head = nn.Parameter(torch.zeros(d_read, out_dim))
        if not channels:
            return
        self.value = nn.Parameter(torch.randn(_TOKEN))
        self.missing = nn.Parameter(torch.randn(_TOKEN)) if missing_idx else None
        self.category = nn.Embedding(sum(cards), _TOKEN) if cards else None
        self.kernel = nn.Parameter(torch.randn(kernel_size * _TOKEN + 2 * partners, channels))
        self.shift = nn.Parameter(torch.zeros(n_windows, channels))
        profile = torch.randn(n_windows, _PROFILES)
        profile[:, 0] = 1.0  # a plain mean
        self.profile = nn.Parameter(profile)

    @staticmethod
    def n_extra_numeric(params: dict, n_cols: int) -> int:
        """Inputs this model adds to the trunk's numeric columns."""
        windows, size = params.get("windows", ("related", "target")), params.get("kernel_size", 3)
        channels = params.get("channels", 32)
        if isinstance(windows, str) or not windows or not set(windows) <= set(KINDS):
            raise ValueError(f"windows must list some of {KINDS}, got {windows!r}")
        for name, value, low in (("kernel_size", size, 1), ("channels", channels, 0)):
            if not isinstance(value, int) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an int of at least {low}, got {value!r}")
        if channels:
            return channels * (_PROFILES + 1)
        if size == 1:
            raise ValueError("channels=0 needs a kernel_size of at least 2")
        return min(n_cols, _MAX_COLUMNS) * len(windows) * 2 * (size - 1)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def _read(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        """What the windows say, ``(n, d_read)``, before it is scaled."""
        z, seen = self.scale(x_num)
        nothing = z.new_zeros(len(z), 1)
        at = x_cat + self.offsets
        numbers = torch.cat([z, self.code[at], nothing], dim=1)
        known = torch.cat([seen, torch.ones_like(at, dtype=z.dtype), nothing], dim=1)
        a, b = numbers[:, self.own].unsqueeze(-1), numbers[:, self.partner] * self.sign
        both = known[:, self.own].unsqueeze(-1) * known[:, self.partner]
        contrasts = torch.cat(
            [(a + b) * self.gain_sum * both, (a - b) * self.gain_diff * both], dim=-1
        )
        if not self.channels:
            return contrasts.flatten(1)

        tokens = z.unsqueeze(-1) * self.value
        if self.missing is not None:
            tokens = tokens + (1.0 - seen).unsqueeze(-1) * self.missing
        if self.category is not None:
            tokens = torch.cat([tokens, self.category(at)], dim=1)
        tokens = torch.cat([tokens, tokens.new_zeros(len(z), 1, _TOKEN)], dim=1)
        window = torch.cat(
            [tokens[:, self.own], tokens[:, self.partner].flatten(2), contrasts], dim=-1
        )
        hidden = F.silu(window @ self.kernel * self.fill[:, None] + self.shift)
        pooled = torch.einsum("npc,pk->nkc", hidden, self.profile).flatten(1)
        return torch.cat([pooled / math.sqrt(hidden.shape[1]), hidden.amax(1)], dim=1)

    def _scaled(self, read: Tensor) -> Tensor:
        return (read - self.mean) / self.std * (_START if self.channels else 1.0)

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        read = self._scaled(self._read(x_num, x_cat))
        raw = self.trunk(torch.cat([x_num, read], dim=1), x_cat)
        direct = read @ self.head / math.sqrt(read.shape[1])
        return raw + (direct if raw.ndim == 2 else direct.unsqueeze(1))

    # ------------------------------------------------------------------ #
    # What the training rows decide
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def fit_init(self, train: TabularData, first: TabularCNN | None = None) -> None:
        """Scales, windows, and the size of the readout. ``first`` is another
        member, ready for the same rows, whose windows serve here too."""
        x_num, x_cat, y = train.x_num, train.x_cat, train.y
        draw = torch.Generator().manual_seed(0)
        rows = torch.randperm(len(x_num), generator=draw)
        if train.weight is not None and bool((train.weight > 0).any()):
            rows = rows[train.weight.reshape(-1)[rows] > 0]
        rows = rows[:_FIT_ROWS]
        x_num, x_cat, y = x_num[rows], x_cat[rows], y[rows]
        chosen = ("own", "partner", "sign", "gain_sum", "gain_diff", "fill", "code")
        settings = ("windows", "n_cols")
        if (
            first is not None
            and first.partner.shape == self.partner.shape
            and all(getattr(first, name) == getattr(self, name) for name in settings)
        ):
            self.scale.load_state_dict(first.scale.state_dict())
            for name in chosen:
                getattr(self, name).copy_(getattr(first, name))
        else:
            self._choose_windows(x_num, x_cat, y)

        x_num, x_cat = x_num[:_INIT_ROWS], x_cat[:_INIT_ROWS]
        parts = zip(x_num.split(_CHUNK), x_cat.split(_CHUNK), strict=True)
        read = torch.cat([self._read(*part) for part in parts])
        self.mean.copy_(read.mean(0))
        self.std.copy_(read.std(0, correction=0).clamp_min(1e-3))
        if getattr(self.trunk, "needs_data_init", False):
            # Only now do its inputs exist. The output bias was set before.
            bias = None if self.preserve_output_bias_init else self.output_layer.bias.clone()
            self.trunk.data_init(torch.cat([x_num, self._scaled(read)], dim=1), x_cat)
            if bias is not None:
                self.output_layer.bias.copy_(bias)

    def _choose_windows(self, x_num: Tensor, x_cat: Tensor, y: Tensor) -> None:
        n, n_num, n_cols = len(x_num), self.n_num, self.n_cols
        z, seen = self.scale.fit(x_num)
        # Every column as standardized numbers: its scores, or an indicator of
        # each of its frequent categories.
        parts, owner = [z], [torch.arange(n_num)]
        for g in range(x_cat.shape[1]):
            counts = torch.bincount(x_cat[:, g])
            hot = (x_cat[:, [g]] == counts.topk(min(_LEVELS, len(counts))).indices).float()
            hot = hot[:, hot.std(0, correction=0) > 0]
            parts.append((hot - hot.mean(0)) / hot.std(0, correction=0))
            owner.append(torch.full((hot.shape[1],), n_num + g))
        e, owner = torch.cat(parts, dim=1), torch.cat(owner)
        width = e.shape[1]
        # The largest correlation among this many noise columns, and a standard error.
        limit = (math.sqrt(2.0 * math.log(max(width * width / 2, 2))) + 1.0) / math.sqrt(n)
        corr = e.T @ e / n
        squares = z.square().T @ seen  # over the rows where both numbers are known
        corr[:n_num, :n_num] = z.T @ z / (squares * squares.T).sqrt().clamp_min(1e-6)

        def by_column(score: Tensor) -> Tensor:
            half = score.new_zeros(n_cols, width).index_reduce_(0, owner, score, "amax")
            best = score.new_zeros(n_cols, n_cols).index_reduce_(1, owner, half, "amax")
            best.fill_diagonal_(0.0)
            return torch.where(best > limit, best, 0.0)

        related = by_column(corr.abs())
        # A copy has no contrast, and a weak relation is no relation.
        related = torch.where((related >= 0.1) & (related <= 0.999), related, 0.0)
        coded = self._code_categories(z, seen, x_cat, related)
        numbers = torch.cat([z, self.code[x_cat + self.offsets]], dim=1)
        rho = numbers.T @ numbers / n
        rho[:n_num, :n_num] = corr[:n_num, :n_num]
        for v, kind in enumerate(self.windows):
            if kind == "related":
                score = related
            elif kind == "target":
                score = by_column(_product_scores(e, z, corr, y))
            else:
                score = torch.rand(n_cols, n_cols, generator=torch.Generator().manual_seed(v))
                score.fill_diagonal_(0.0)
            self._fill_windows(slice(v * self.per_kind, (v + 1) * self.per_kind), score, rho, coded)

    def _code_categories(self, z: Tensor, seen: Tensor, x_cat: Tensor, related: Tensor) -> Tensor:
        """Gives each category the shrunken mean of the number most related to
        its column. Returns which columns hold a number now."""
        coded = torch.ones(self.n_cols, dtype=torch.bool)
        ends = [*self.offsets.tolist(), len(self.code)]
        for g, (start, end) in enumerate(itertools.pairwise(ends)):
            strength = related[self.n_num + g, : self.n_num]
            coded[self.n_num + g] = bool((strength > 0).any())
            if coded[self.n_num + g]:
                best, category = strength.argmax(), x_cat[:, g]
                total = torch.zeros(end - start).index_add_(0, category, z[:, best])
                count = torch.zeros(end - start).index_add_(0, category, seen[:, best])
                mean = total / (count + _MIN_COUNT)
                mean = mean - mean[category].mean()
                self.code[start:end] = mean / mean[category].std().clamp_min(1e-6)
        return coded

    def _fill_windows(self, at: slice, score: Tensor, rho: Tensor, coded: Tensor) -> None:
        """The columns with the best scores, each with its best partners."""
        n_cols, partners = self.n_cols, self.partner.shape[1]
        own = score.amax(1).argsort(descending=True, stable=True)[: self.per_kind].sort().values
        best = score[own].topk(min(partners, n_cols), dim=1)
        partner = torch.full((len(own), partners), n_cols)
        partner[:, : best.indices.shape[1]] = torch.where(best.values > 0, best.indices, n_cols)
        here, there = own[:, None].expand_as(partner), partner.clamp_max(n_cols - 1)
        pair = (partner < n_cols) & coded[here] & coded[there]
        rho = torch.where(pair, rho[here, there], 0.0)
        self.own[at], self.partner[at] = own, partner
        self.sign[at] = torch.where(rho < 0, -1.0, 1.0)
        self.gain_sum[at] = (2.0 * (1.0 + rho.abs())).rsqrt() * pair
        later = torch.where(here > partner, 1.0, -1.0)  # the later column minus the earlier one
        self.gain_diff[at] = (2.0 * (1.0 - rho.abs())).clamp_min(0.01).rsqrt() * later * pair
        filled = _TOKEN * (1 + (partner < n_cols).sum(1)) + 2 * pair.sum(1)
        self.fill[at] = filled.float().rsqrt()  # an empty window must not be a small one

    def window_list(self) -> list[dict]:
        """The windows with a partner: the ``kind``, the ``own`` column and its
        ``partners``, by position (numbers first, then categories)."""
        found = []
        for p, partner in enumerate(self.partner.tolist()):
            partners = tuple(j for j in partner if j < self.n_cols)
            if partners:
                kind = self.windows[p // self.per_kind]
                found.append({"kind": kind, "own": int(self.own[p]), "partners": partners})
        return found

    def param_groups(self) -> list[dict]:
        shift = [self.shift] if self.channels else []
        skip = {id(p) for p in [*self.trunk.parameters(), *shift]}
        groups = [
            *self._trunk_groups(),
            {"params": [p for p in self.parameters() if id(p) not in skip]},
        ]
        if shift:  # a bias: slower than the weights, as in RealMLP
            groups.append({"params": shift, "lr_factor": 0.1, "wd_factor": 0.0})
        return groups
