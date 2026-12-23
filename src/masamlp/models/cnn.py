"""Convolution over windows of related columns (``model="cnn"``).

A table has no order of columns to slide a kernel over, so a column gets a
window of its own: itself and the ``kernel_size - 1`` columns that belong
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
  A column without a partner above the noise level gets no window, and a
  table without windows trains the plain trunk.
* **One scale.** Every number is mapped to normal scores, whatever
  ``numeric_scaler`` does for the trunk.
* **Whitening.** A window enters as the difference of the column and each
  partner, divided by its standard deviation.

The trunk gets a weighted mean of what the kernel finds in all windows, and the
maximum: one pair that is far off counts, wherever it is.

A category takes part through the shrunken mean of its most related number,
which uses no labels. Where there is no such number the window holds learned
tokens instead of a contrast. A contrast with a missing value is zero; it
needs ``numeric_missing="indicator"`` to know of it.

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
_KNOTS = 32
_MAX_WINDOWS = 128  # per kind
_MAX_TARGETS = 32  # classes or outputs that take part in the choice
_FIT_ROWS = 50_000  # rows that choose the windows
_INIT_ROWS = 8192  # rows that measure the size of the readout
_LEVELS = 16  # categories per column that take part in the choice
_MIN_COUNT = 10.0  # rows a category needs for that, and the shrinkage of its mean
_MIN_MEETINGS = 5.0  # rows in which two unrelated categories are expected to meet
_COPY = 1 - 1e-6  # a correlation above this leaves no contrast
_START = 0.3  # size of the readout next to the trunk's own inputs
_CHUNK = 2048


def _settings(params: dict) -> tuple[tuple[str, ...], int, int]:
    windows, size = params.get("windows", ("related", "target")), params.get("kernel_size", 3)
    channels = params.get("channels", 32)
    if isinstance(windows, str) or not windows or not set(windows) <= set(KINDS):
        raise ValueError(f"windows must list some of {KINDS}, got {windows!r}")
    for name, value, low in (("kernel_size", size, 1), ("channels", channels, 0)):
        if not isinstance(value, int) or isinstance(value, bool) or value < low:
            raise ValueError(f"{name} must be an int of at least {low}, got {value!r}")
    if not channels and size == 1:
        raise ValueError("channels=0 needs a kernel_size of at least 2")
    return tuple(windows), size, channels


def _normal_scores(x: Tensor) -> Tensor:
    """Each column of ``x`` by rank; ties share their mean rank."""
    columns = []
    for values in x.T.contiguous():
        ordered = values.sort().values
        rank = torch.searchsorted(ordered, values)
        rank = rank + torch.searchsorted(ordered, values, right=True)
        columns.append(torch.erfinv((rank / len(x) - 1).clamp(-1 + 1 / len(x), 1 - 1 / len(x))))
    return math.sqrt(2) * torch.stack(columns, dim=1)


class _NormalScores(nn.Module):
    """A monotone piecewise linear map of some numeric columns to normal
    scores, fitted on the observed training values. A missing value is 0."""

    def __init__(self, columns: list[int], n_num: int, missing_idx: list[int]) -> None:
        super().__init__()
        for name in ("left", "slope", "rise"):
            self.register_buffer(name, torch.zeros(len(columns), _KNOTS))
        self.register_buffer("lowest", torch.zeros(len(columns)))
        self.register_buffer("columns", torch.tensor(columns, dtype=torch.int64), persistent=False)
        # The indicators are the last numeric columns, in the order of missing_idx.
        flag = torch.full((n_num,), n_num)
        flag[missing_idx] = torch.arange(n_num - len(missing_idx), n_num)
        self.register_buffer("flag", flag[columns], persistent=False)
        self.any_missing = bool(missing_idx)

    def seen(self, x: Tensor) -> Tensor:
        """1 where the number was observed: its indicator is -1."""
        if not self.any_missing:
            return x.new_ones(len(x), len(self.columns))
        observed = x.new_full((len(x), 1), -1.0)
        return (torch.cat([x, observed], dim=1)[:, self.flag] < 0).to(x.dtype)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        seen, x = self.seen(x), x[:, self.columns]
        parts = ((x.unsqueeze(-1) - self.left) * self.slope).clamp(0.0, 1.0) * self.rise
        return (self.lowest + parts.sum(-1)) * seen, seen

    def _all(self, x: Tensor) -> Tensor:
        return torch.cat([self(part)[0] for part in x.split(_CHUNK)])

    def fit(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the scores of ``x`` and what was observed."""
        seen = self.seen(x)
        # Knots at equal distances of the score, not of the rank: a few rows
        # in the tails hold a large part of the scale.
        at = 0.5 + 0.5 * torch.erf(torch.linspace(-3.2, 3.2, _KNOTS + 1) / math.sqrt(2))
        at[0], at[-1] = 0.0, 1.0
        for j, column in enumerate(self.columns.tolist()):
            values = x[seen[:, j] > 0, column].sort().values
            if len(values) < 2 or values[-1] - values[0] < 1e-30:
                continue  # a constant stays 0
            knots = values[(at * (len(values) - 1)).round().long()].unique()
            rank = torch.searchsorted(values, knots) + torch.searchsorted(values, knots, right=True)
            share = (rank / len(values) - 1).clamp(-1 + 1e-3, 1 - 1e-3)
            scores, k = math.sqrt(2) * torch.erfinv(share), len(knots) - 1
            self.left[j, :k], self.slope[j, :k] = knots[:-1], 1 / knots.diff().clamp_min(1e-30)
            self.rise[j, :k], self.lowest[j] = scores.diff(), scores[0]
        z, n = self._all(x), seen.sum(0).clamp_min(1.0)
        mean = (z * seen).sum(0) / n
        std = (((z - mean).square() * seen).sum(0) / n).sqrt()
        std = torch.where(std > 0, std, 1.0)
        self.lowest.copy_((self.lowest - mean) / std)
        self.rise.div_(std[:, None])
        return self._all(x), seen


def _choice_rows(n: int, weight: Tensor | None) -> tuple[Tensor, Tensor]:
    """The rows that take part in every choice, in random order, and their
    weights with a mean of 1."""
    draw = torch.Generator().manual_seed(0)
    if weight is None or not bool((weight > 0).any()):
        rows = torch.randperm(n, generator=draw)[:_FIT_ROWS]
        return rows, torch.ones(len(rows))
    weight = weight.reshape(-1).float()
    used = (weight > 0).nonzero()[:, 0]
    rows = used[torch.randperm(len(used), generator=draw)][:_FIT_ROWS]
    return rows, weight[rows] / weight[rows].mean()


def _moments(a: Tensor, known: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """Correlations of standardized columns over the rows where both are
    known, and the share of the rows (by weight) where they are."""
    n = len(a)
    together = (known * w).T @ known / n
    square = (a.square() * w).T @ known
    return (a * w).T @ a / (square * square.T).sqrt().clamp_min(1e-6), together


def _products(e: Tensor, z: Tensor, seen: Tensor, corr: Tensor, y: Tensor, w: Tensor) -> Tensor:
    """How well the product of two columns of ``e`` explains what an additive
    quadratic fit leaves of the target, times the share of rows that know
    both, in units of a correlation. The maximum over the targets."""
    n, n_num = len(e), z.shape[1]
    y = y - (y * w).mean(0)
    y = y / (y.square() * w).mean(0).sqrt().clamp_min(1e-6)
    design = torch.cat([e, (z.square() - 1.0) * seen], dim=1)
    gram = (design * w).T @ design / n + 1e-3 * torch.eye(design.shape[1])
    rest = y - design @ torch.linalg.solve(gram, (design * w).T @ y / n)
    rest = rest / (rest.square() * w).mean(0).sqrt().clamp_min(1e-6)
    std = (1.0 + corr.square()).sqrt()
    known = corr[:n_num, :n_num]  # of two numbers, the fit has taken out both squares
    std[:n_num, :n_num] = (1.0 - known.square()).clamp_min(0.05) / std[:n_num, :n_num]
    best = torch.zeros_like(corr)
    for r in rest.T:
        best = torch.maximum(best, ((e * r[:, None] * w).T @ e / n / std).abs())
    return best


@torch.no_grad()
def find_windows(
    x_num: Tensor, x_cat: Tensor, y: Tensor, weight: Tensor | None, params: dict
) -> dict[str, list]:
    """Which columns belong together, for the ``model_params`` of one member:
    ``windows`` as ``[kind, column, partners]`` and, for a category column,
    the number that stands for it, ``codes`` as ``[column, number]``. Columns
    are counted over ``x_num`` and then ``x_cat``. The network is built from
    the answer."""
    kinds, size, _ = _settings(params)
    n_num, n_cols = x_num.shape[1], x_num.shape[1] + x_cat.shape[1]
    if size == 1:  # a control: every column alone
        alone = range(min(n_cols, _MAX_WINDOWS))
        return {"windows": [[kinds[0], j, []] for j in alone], "codes": []}
    rows, w = _choice_rows(len(x_num), weight)
    x_num, x_cat, y, w = x_num[rows], x_cat[rows], y[rows], w[:, None]
    missing_idx = params.get("missing_idx") or []
    n = len(rows)
    n_eff = n * n / float(w.square().sum())

    # Every column as standardized numbers: its scores, or an indicator of
    # each of its frequent categories.
    scale = _NormalScores(list(range(n_num)), n_num, missing_idx)
    z, seen = scale.fit(x_num)
    mean = (z * w).sum(0) / (seen * w).sum(0).clamp_min(1e-6)
    z = (z - mean) * seen
    z = z / ((z.square() * w).sum(0) / (seen * w).sum(0).clamp_min(1e-6)).sqrt().clamp_min(1e-6)
    # A number with two values is a category that was encoded before.
    high = x_num == x_num.amax(0)
    binary = (high ^ (x_num == x_num.amin(0))).all(0)
    p = (high * w).sum(0) / n
    p = torch.where(binary, torch.minimum(p, 1 - p), 1.0)
    parts, known, share, owner = [z], [seen], [p], [torch.arange(n_num)]
    for g in range(x_cat.shape[1]):
        counts = torch.bincount(x_cat[:, g], weights=w[:, 0]).float() / n
        top = counts.topk(min(_LEVELS, len(counts)))
        level = top.indices[(top.values * n_eff >= _MIN_COUNT) & (top.values < 1 - 1e-6)]
        p = counts[level]
        parts.append(((x_cat[:, [g]] == level).float() - p) / (p * (1 - p)).sqrt())
        known.append(torch.ones(n, len(level)))
        share.append(p)
        owner.append(torch.full((len(level),), n_num + g))
    e, known, share, owner = (torch.cat(a, dim=-1) for a in (parts, known, share, owner))
    width = e.shape[1]
    corr, together = _moments(e, known, w)
    # The largest correlation among this many noise columns, and a standard
    # error. Two categories must meet often enough for a normal limit.
    levels = torch.cat([binary, binary.new_ones(width - n_num)])
    meet = share[:, None] * share * n_eff >= _MIN_MEETINGS
    unusable = levels[:, None] & levels & ~meet
    error = (n_eff * together).clamp_min(1.0).rsqrt()

    names = params.get("column_names") or list(range(n_cols))
    number = {name: k for k, name in enumerate(dict.fromkeys(names))}
    source = torch.tensor([number[name] for name in names])
    source[n_num - len(missing_idx) : n_num] = source[missing_idx]
    same = source[:, None] == source  # a column, its categories, its missing indicator

    def by_column(score: Tensor, n_scores: int = 1) -> Tensor:
        limit = math.sqrt(2.0 * math.log(max(width * width / 2 * n_scores, 2))) + 1.0
        score = torch.where((score > limit * error) & ~unusable, score, 0.0)
        return torch.where(same, 0.0, _by_owner(score, owner, n_cols))

    size_of = corr.abs()
    # A copy has no contrast: every category of one column is one of the other.
    twin = (size_of > _COPY).float()
    unmatched = 1.0 - _by_owner(twin, torch.arange(width), width, owner, n_cols)
    copied = _by_owner(unmatched, owner, n_cols, torch.arange(n_cols), n_cols) == 0
    # A weak relation is no relation.
    related = by_column(torch.where(size_of < 0.1, 0.0, size_of))
    related = torch.where(copied | copied.T, 0.0, related)
    codes = [
        [g, int(related[g, :n_num].argmax())]
        for g in range(n_num, n_cols)
        if n_num and related[g, :n_num].max() > 0
    ]
    windows = []
    for v, kind in enumerate(kinds):
        if kind == "related":
            score = related
        elif kind == "target":
            target = _choice_targets(y, w)
            score = _products(e, z, seen, corr, target, w) / together.clamp_min(1e-6)
            score = by_column(score, target.shape[1])
        else:
            score = torch.rand(n_cols, n_cols, generator=torch.Generator().manual_seed(v))
            score.fill_diagonal_(0.0)
        best = score.amax(1)
        own = best.argsort(descending=True, stable=True)[:_MAX_WINDOWS].sort().values
        for j in own[best[own] > 0].tolist():
            top = score[j].topk(min(size - 1, n_cols))
            windows.append([kind, j, top.indices[top.values > 0].tolist()])
    return {"windows": windows, "codes": codes}


def _by_owner(
    score: Tensor, rows: Tensor, n_rows: int, columns: Tensor | None = None, n_columns: int = 0
) -> Tensor:
    """The largest entry of each block of a matrix of non-negative scores."""
    columns, n_columns = (rows, n_rows) if columns is None else (columns, n_columns)
    half = score.new_zeros(n_rows, score.shape[1])
    half.scatter_reduce_(0, rows[:, None].expand_as(score), score, "amax")
    whole = score.new_zeros(n_rows, n_columns)
    return whole.scatter_reduce_(1, columns.expand_as(half), half, "amax")


def _choice_targets(y: Tensor, w: Tensor) -> Tensor:
    """The target as columns: normal scores of numbers, indicators of classes."""
    if y.is_floating_point():
        return _normal_scores(y.reshape(len(y), -1)[:, :_MAX_TARGETS].float())
    counts = torch.bincount(y, weights=w[:, 0])
    common = counts.topk(min(_MAX_TARGETS, len(counts))).indices
    return (y[:, None] == (common[:1] if len(counts) == 2 else common)).float()


class TabularCNN(TrunkWrapper, nn.Module):
    """See the module docstring.

    ``windows`` lists the kinds of windows, ``kernel_size`` counts the column
    itself and its partners, ``channels`` is the width of the convolution.
    ``channels=0`` leaves the convolution out: the trunk reads the whitened
    difference of every pair. ``"random"`` partners and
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
        column_names: list[str] | None = None,
        found_windows: dict[str, list] | None = None,
    ) -> None:
        super().__init__()
        from masamlp.models import build_trunk

        self.trunk = build_trunk(trunk, trunk_params, embedding, out_dim)
        self.found = found_windows or {"windows": [], "codes": []}
        self.channels, self.column_names = channels, column_names
        used = _windows_to_read(self.found["windows"], channels)
        self.n_windows, partners = len(used), kernel_size - 1 if channels else 1
        if not used:
            return
        codes = dict(map(tuple, self.found["codes"]))
        read = {j for own, other in used for j in (own, *other)}
        columns = sorted(read | {codes[j] for j in read if j in codes})
        numbers = [j for j in columns if j < n_num]
        self.n_num, self.n_cols = len(numbers), len(columns)
        place = {j: k for k, j in enumerate(columns)}
        cards = [embedding.cat_embeddings[j - n_num].num_embeddings for j in columns if j >= n_num]
        d_read = embedding.n_extra

        def fixed(name: str, values: list) -> None:
            self.register_buffer(name, torch.tensor(values, dtype=torch.int64), persistent=False)

        fixed("own", [place[own] for own, _ in used])
        # ``n_cols`` is the empty partner.
        rows = [[place[j] for j in other] for _, other in used]
        fixed("partner", [row + [self.n_cols] * (partners - len(row)) for row in rows])
        fixed("categories", [j - n_num for j in columns if j >= n_num])
        fixed("offsets", [sum(cards[:g]) for g in range(len(cards))])
        self.code_of = [place.get(codes.get(j)) for j in columns if j >= n_num]
        # A pair has a contrast if a number stands for both of its columns.
        # The others need tokens, and so does a column without partners.
        number = torch.tensor([j < n_num or j in codes for j in columns] + [False])
        self.register_buffer("pair", number[self.own][:, None] & number[self.partner], False)
        blind = (self.partner < self.n_cols) & ~self.pair
        alone = blind.any(1, keepdim=True) | (partners == 0)
        self.register_buffer("blind", torch.cat([alone, blind], dim=1), persistent=False)
        self.scale = _NormalScores(numbers, n_num, missing_idx or [])
        for name in ("sign", "gain"):
            self.register_buffer(name, torch.zeros(self.n_windows, partners))
        self.register_buffer("fill", torch.ones(self.n_windows))
        self.register_buffer("code", torch.zeros(sum(cards)))  # one number per category
        self.register_buffer("mean", torch.zeros(d_read))
        self.register_buffer("std", torch.ones(d_read))
        # Many readouts together weigh as much as the trunk's own inputs, no more.
        self.size = (_START if channels else 1.0) * min(1.0, math.sqrt(embedding.fan_in / d_read))

        if not channels:
            return
        self.tokens = bool(self.blind.any())
        if self.tokens:
            self.value = nn.Parameter(torch.randn(_TOKEN))
            self.missing = nn.Parameter(torch.randn(_TOKEN)) if missing_idx else None
            self.category = nn.Embedding(sum(cards), _TOKEN) if cards else None
        width = partners + kernel_size * _TOKEN * self.tokens
        self.kernel = nn.Parameter(torch.randn(width, channels))
        self.share = nn.Parameter(torch.ones(self.n_windows))  # of each window in the mean

    @staticmethod
    def n_extra_numeric(params: dict, n_cols: int) -> int:
        """Inputs this model adds to the trunk's numeric columns."""
        channels = _settings(params)[2]
        found = (params.get("found_windows") or {"windows": []})["windows"]
        used = _windows_to_read(found, channels)
        return 2 * channels * bool(used) if channels else len(used)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def _read(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        """What the windows say, ``(n, d_read)``, before it is scaled."""
        z, seen = self.scale(x_num)
        nothing = z.new_zeros(len(z), 1)
        at = x_cat[:, self.categories] + self.offsets
        numbers = torch.cat([z, self.code[at], nothing], dim=1)
        known = torch.cat([seen, torch.ones_like(at, dtype=z.dtype), nothing], dim=1)
        a, b = numbers[:, self.own].unsqueeze(-1), numbers[:, self.partner] * self.sign
        both = known[:, self.own].unsqueeze(-1) * known[:, self.partner]
        window = (a - b) * self.gain * both
        if not self.channels:
            return window.flatten(1)

        if self.tokens:
            tokens = z.unsqueeze(-1) * self.value
            if self.missing is not None:
                tokens = tokens + (1.0 - seen).unsqueeze(-1) * self.missing
            if self.category is not None:
                tokens = torch.cat([tokens, self.category(at)], dim=1)
            tokens = torch.cat([tokens, tokens.new_zeros(len(z), 1, _TOKEN)], dim=1)
            members = torch.cat([self.own[:, None], self.partner], dim=1)
            read = tokens[:, members] * self.blind.unsqueeze(-1)
            window = torch.cat([read.flatten(2), window], dim=-1)
        hidden = F.silu(window @ self.kernel * self.fill[:, None])
        mean = (hidden * self.share[:, None]).sum(1) / math.sqrt(self.n_windows)
        return torch.cat([mean, hidden.amax(1)], dim=1)

    def _scaled(self, read: Tensor) -> Tensor:
        return (read - self.mean) / self.std * self.size

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        if not self.n_windows:
            return self.trunk(x_num, x_cat)
        read = self._scaled(self._read(x_num, x_cat))
        return self.trunk(torch.cat([x_num, read], dim=1), x_cat)

    @property
    def needs_data_init(self) -> bool:
        """Without windows, the estimator initializes the trunk as usual."""
        return not self.n_windows and getattr(self.trunk, "needs_data_init", False)

    def data_init(self, x_num: Tensor, x_cat: Tensor) -> None:
        self.trunk.data_init(x_num, x_cat)

    # ------------------------------------------------------------------ #
    # What the training rows decide
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def fit_init(self, train: TabularData, first: TabularCNN | None = None) -> None:
        """Scales, contrasts and the size of the readout. ``first`` is another
        member, ready for the same rows, whose contrasts may serve here too."""
        if not self.n_windows:
            return
        rows, w = _choice_rows(len(train.x_num), train.weight)
        if (
            first is not None
            and first.found == self.found
            and torch.equal(first.own, self.own)
            and torch.equal(first.partner, self.partner)
        ):
            self.scale.load_state_dict(first.scale.state_dict())
            for name in ("sign", "gain", "fill", "code"):
                getattr(self, name).copy_(getattr(first, name))
        else:
            self._fit_contrasts(train.x_num[rows], train.x_cat[rows], w[:, None])
        x_num, x_cat = train.x_num[rows[:_INIT_ROWS]], train.x_cat[rows[:_INIT_ROWS]]
        parts = zip(x_num.split(_CHUNK), x_cat.split(_CHUNK), strict=True)
        read = torch.cat([self._read(*part) for part in parts])
        if self.channels:  # the contrasts themselves are whitened
            self.mean.copy_(read.mean(0))
            self.std.copy_(read.std(0, correction=0).clamp_min(1e-3))
        if getattr(self.trunk, "needs_data_init", False):
            # Only now do its inputs exist. The output bias was set before.
            bias = None if self.preserve_output_bias_init else self.output_layer.bias.clone()
            self.trunk.data_init(torch.cat([x_num, self._scaled(read)], dim=1), x_cat)
            if bias is not None:
                self.output_layer.bias.copy_(bias)

    def _fit_contrasts(self, x_num: Tensor, x_cat: Tensor, w: Tensor) -> None:
        z, seen = self.scale.fit(x_num)
        x_cat = x_cat[:, self.categories]
        ends = [*self.offsets.tolist(), len(self.code)]
        by = w[:, 0]
        for g, (start, end) in enumerate(itertools.pairwise(ends)):
            j = self.code_of[g]
            if j is None:
                continue
            # The shrunken mean, per category, of the number most related to the column.
            category = x_cat[:, g]
            total = torch.zeros(end - start).index_add_(0, category, z[:, j] * by)
            count = torch.zeros(end - start).index_add_(0, category, seen[:, j] * by)
            mean = total / (count + _MIN_COUNT)
            mean = mean - (mean[category] * by).mean()
            size = (mean[category].square() * by).mean().sqrt()
            self.code[start:end] = mean / size.clamp_min(1e-6)
        numbers = torch.cat([z, self.code[x_cat + self.offsets]], dim=1)
        known = torch.cat([seen, torch.ones_like(x_cat, dtype=z.dtype)], dim=1)
        rho = F.pad(_moments(numbers, known, w)[0], (0, 1, 0, 1))
        here, there = self.own[:, None].expand_as(self.partner), self.partner
        rho = torch.where(self.pair, rho[here, there], 0.0)
        self.sign.copy_(torch.where(rho < 0, -1.0, 1.0))
        self.gain.copy_((2.0 * (1.0 - rho.abs())).clamp_min(1e-6).rsqrt() * self.pair)
        filled = _TOKEN * self.blind.sum(1) + self.pair.sum(1)
        self.fill.copy_(filled.float().rsqrt())  # a short window must not be a small one

    def window_list(self) -> list[dict]:
        """The windows: the ``kind``, the ``own`` column and its ``partners``,
        by name."""
        names = self.column_names
        return [
            {
                "kind": kind,
                "own": names[own] if names else own,
                "partners": tuple(names[j] if names else j for j in other),
            }
            for kind, own, other in self.found["windows"]
        ]

    def param_groups(self) -> list[dict]:
        if not self.n_windows:
            return self._trunk_groups()
        trunk = {id(p) for p in self.trunk.parameters()}
        own = [p for p in self.parameters() if id(p) not in trunk]
        return [*self._trunk_groups(), *([{"params": own}] if own else [])]


def _windows_to_read(found: list, channels: int) -> list[tuple[int, list[int]]]:
    """``(column, partners)`` of every window; without a convolution, of every
    pair once."""
    if channels:
        return [(own, list(other)) for _, own, other in found]
    pairs = dict.fromkeys((min(a, b), max(a, b)) for _, a, other in found for b in other)
    return [(a, [b]) for a, b in pairs]
