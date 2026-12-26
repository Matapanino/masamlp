"""Graph network over the rows of a table (``model="gnn"``).

An existing network, the *trunk*, reads one row at a time. This model adds
what the other training rows say about a row, over two kinds of edges:

* **Shared values.** Rows that hold the same value of a column, or of a pair
  of columns, are connected through that value: a category, a number that
  repeats exactly, or an entity that only a pair of columns identifies.
* **Near rows** (an option, ``neighbor_heads``). Each head learns its own
  projection to a few dimensions, starting from a random subset of the columns,
  and weighs the training rows by a Gaussian kernel of the distance there.

What travels over an edge is halfway between the neighbor's target (less the
mean) and its *residual*, the target minus the trunk's prediction for it: the
residual holds what the row's own columns do not explain, and the target what
the trunk explained by overfitting those very rows. The sums are shrunk like a
random effect,

    D_i = sum_j k_ij w_j r_j / (sum_j k_ij w_j h_j + lambda),

with ``h`` the derivative of the output transform, again halfway between that
of the row and the mean one (and ``log(1 + D)`` for a
log link, the level a multiplicative group effect has), and are added to the
trunk's raw output with a weight that is **never negative**. How many rows
share a value needs no target; it enters the trunk as an ordinary input.

Two rules keep a row's own target out of its prediction. The row is left out
of its own sums, and the sums never enter the trunk: a network that receives
"the mean target of the others" and can also recognize the group recovers the
row's own target from the difference, whether one row, a batch or a fold was
left out. Inside a group, a higher own target means lower sums over the
others, so with a weight of zero or more the leak can only cost training
loss, and training can only switch the messages off. An exact copy of the row
would still show its target, so copies are left out together with it.

Prior art: random effects around a network (Simchoni & Rosset 2021,
arXiv:2206.03314), residual propagation (Jia & Benson 2020, arXiv:2002.08274;
Huang et al. 2021, arXiv:2010.13993) and learned soft neighborhoods
(ModernNCA, arXiv:2407.03257). Written from the ideas; no code was reused.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from masamlp.models.base import FeatureEmbedding, TrunkWrapper
from masamlp.models.retrieval import RetrievalBase, _ambient_autocast_dtype
from masamlp.utils.notices import warn

_N_KEYS = 16
_MIN_VALUES = 16  # shared values below which an embedding does the job
_MIN_PAIR_VALUES = 30  # shared values a pair needs before it is tested
_MIN_PEERS = 0.2  # rows of a numeric column whose exact value must repeat
_MAX_LEVELS = 256  # numeric levels kept apart inside a pair; more are binned
_N_BINS = 16
_KEY_WEIGHT = 0.5  # of the messages of a key that was found; a neighborhood starts lower
_MESSAGE_LR = 30.0  # times the trunk's: a handful of scalars that a short fit must settle
_MAX_MESSAGE_LR = 0.03  # logarithms and the like: a step of 1 is a jump, whatever the trunk's rate
_PAIR_COLUMNS = 24
_PAIR_EVIDENCE = 5.0  # standard errors; the largest of 45 noise pairs reaches 4.9
_COPIES = 0.9  # agreement of equal rows' classes beyond chance from which they are copies
_COPIED_SHARE = 0.05  # of a row's own target in the mean of its equals, for other targets
_COMMON_VALUE = 0.05  # share of the rows from which a target's value says nothing of copies
_ROBUST_LIMIT = 5.0  # robust standard deviations a residual may count for
_SELECTION_ROWS = 200_000
_EVAL_CONTEXTS = 4  # prediction reads this many times ``neighbor_rows``
_BLOCK = 2**18  # kernel entries that stay in the cache of a CPU core (1 MB)


class _Key(nn.Module):
    """Numbers the values of one column, or of a pair, seen in the corpus.

    ``forward`` returns the value's number, or ``n_values`` for a value the
    corpus does not hold. A missing or unknown category has no number: such
    rows have nothing in common. ``edges``: per column what :func:`_intervals`
    found in the rows that chose the key, or exact values of 200 rows would
    stand for the intervals of 3000.
    """

    def __init__(
        self,
        columns: tuple[int, ...],
        x_num: Tensor,
        x_cat: Tensor,
        edges: list[list[float] | None],
    ) -> None:
        super().__init__()
        self.columns = columns
        self.n_num = x_num.shape[1]
        self.binned = [cuts is not None for cuts in edges]  # intervals instead of exact values
        for side, (column, cuts) in enumerate(zip(columns, edges, strict=True)):
            if cuts is not None:
                levels = torch.tensor(cuts, dtype=x_num.dtype)
            else:
                levels = x_num[:, column].unique() if column < self.n_num else torch.empty(0)
            self.register_buffer(f"levels_{side}", levels, persistent=False)
        joint = self._joint(x_num, x_cat)
        self.register_buffer("values", joint[joint >= 0].unique(), persistent=False)
        self.n_values = len(self.values)

    def _codes(self, side: int, x_num: Tensor, x_cat: Tensor) -> Tensor:
        """0 for "no value", else 1 and up."""
        column = self.columns[side]
        if column >= self.n_num:
            return x_cat[:, column - self.n_num]
        levels, x = getattr(self, f"levels_{side}"), x_num[:, column].contiguous()
        if self.binned[side]:
            return torch.searchsorted(levels, x, right=True) + 1
        position = torch.searchsorted(levels, x).clamp(max=len(levels) - 1)
        return torch.where(levels[position] == x, position + 1, 0)

    def _joint(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        first = self._codes(0, x_num, x_cat)
        if len(self.columns) == 1:
            return torch.where(first > 0, first, -1)
        second = self._codes(1, x_num, x_cat)
        return torch.where((first > 0) & (second > 0), (first << 32) | second, -1)

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        joint = self._joint(x_num, x_cat)
        if self.n_values == 0:
            return torch.zeros_like(joint)
        position = torch.searchsorted(self.values, joint).clamp(max=self.n_values - 1)
        return torch.where(self.values[position] == joint, position, self.n_values)


def _bin_edges(x: Tensor) -> Tensor:
    ordered = x.sort().values
    cuts = torch.arange(1, _N_BINS) * (len(ordered) - 1) // _N_BINS
    return ordered[cuts].unique()


def _intervals(x_num: Tensor, column: int) -> Tensor | None:
    """The edges of the intervals that stand for the values of a number with many
    of them inside a pair. ``None``: the pair reads its exact values."""
    if column >= x_num.shape[1] or len(x_num[:, column].unique()) <= _MAX_LEVELS:
        return None
    return _bin_edges(x_num[:, column])


def _center(r: Tensor, weight: Tensor) -> Tensor:
    return r - (weight[:, None] * r).sum(0) / weight.sum()


def _spread(r: Tensor, weight: Tensor) -> float:
    """The outputs of a row are not independent (those of a one-hot target sum to
    one): the standard deviation of the product of two weighted rows, as a share
    of the product of their lengths."""
    if r.shape[1] == 1:
        return 1.0
    products = (weight.square()[:, None] * r).T @ r
    return float(products.square().sum().sqrt() / products.trace().clamp_min(1e-300))


def _group_statistics(
    codes: Tensor,
    n_codes: int,
    r: Tensor,
    weight: Tensor,
    present: Tensor | None = None,
    spread: float = 1.0,
) -> tuple[float, float, int]:
    """Mean product of two residuals from one group, its standard error under
    independence, and the number of groups that hold two rows or more.
    ``present``: the rows that belong to a group, if not all do."""
    if present is not None:
        codes, r, weight = codes[present], r[present], weight[present]
        r = _center(r, weight)

    def per_group(value: Tensor) -> Tensor:
        table = torch.zeros(n_codes, *value.shape[1:], dtype=torch.float64)
        return table.index_add_(0, codes, value)

    shared = int((torch.bincount(codes, minlength=n_codes) > 1).sum())
    pairs = float((per_group(weight).square() - per_group(weight * weight)).sum())
    if shared == 0 or pairs <= 0:
        return 0.0, math.inf, 0
    square = weight * weight * (r * r).sum(1)
    total, squares = per_group(weight[:, None] * r), per_group(square)
    tau2 = float((total.square().sum(1) - squares).sum()) / pairs
    products = max(float((squares.square() - per_group(square * square)).sum()), 0.0)
    return tau2, spread * math.sqrt(2.0 * products) / pairs, shared


def _number_equal_rows(x_num: Tensor, x_cat: Tensor) -> Tensor:
    """A number per row, the same for rows whose inputs all agree."""
    draw = torch.Generator().manual_seed(0)
    code = torch.zeros(len(x_num), dtype=torch.int64)
    for column in [*x_num.unbind(1), *x_cat.unbind(1)]:
        if column.is_floating_point():  # its bits; + 0.0 turns -0.0 into 0.0
            column = (column.float() + 0.0).contiguous().view(torch.int32)
        code = (code + column) * (2 * torch.randint(-(2**62), 2**62, (), generator=draw) + 1)
        code ^= code >> 32  # a sum of products would tell columns of -1 and 1 apart by 33 bits
    return code.unique(return_inverse=True)[1]


def _first_rows(equal: Tensor) -> Tensor:
    """One row of each number."""
    first = torch.full((int(equal.max()) + 1,), len(equal))
    return first.scatter_reduce_(0, equal, torch.arange(len(equal)), "amin")


def _are_copies(equal: Tensor, y: Tensor) -> bool:
    """Whether equal rows also hold the same target more often than chance and
    rounding explain: copies do, repeated measurements do not. Equal inputs with
    equal targets may always be either, so this is one decision for the table;
    leaving out only the rows that agree would show a row its target."""
    if not bool((torch.bincount(equal) > 1).any()):
        return False
    y = y.reshape(len(y), -1)
    target = _number_equal_rows(y, y[:, :0])
    _, cell, rows = (equal * (int(target.max()) + 1) + target).unique(
        return_inverse=True, return_counts=True
    )
    same = rows[cell] - 1  # equal rows that agree in every output, as copies do
    found = [_copied_pairs(equal, output, same) for output in y.unbind(1)]
    found = [pairs for pairs in found if pairs is not None]
    if not found:
        return _groups_agree(equal, target)
    # Agreement in every output by chance is no more frequent than in any one.
    copied, of = (max(pairs) for pairs in zip(*found, strict=True))
    return copied > _COPIED_SHARE * of


def _groups_agree(equal: Tensor, y: Tensor) -> bool:
    """The rule for classes, which also agree where the inputs predict them:
    nearly all groups of equal rows hold one target. Groups count alike, so a few
    rows that contradict each other decide nothing."""
    y = y.float()
    n = torch.bincount(equal)

    def agree(y: Tensor) -> float:
        low, high = (
            torch.zeros(len(n)).scatter_reduce_(0, equal, y, how, include_self=False)
            for how in ("amin", "amax")
        )
        return float((low == high)[n > 1].double().mean())

    draw = torch.Generator().manual_seed(0)
    chance = sum(agree(y[torch.randperm(len(y), generator=draw)]) for _ in range(4)) / 4
    return agree(y) - chance > _COPIES * (1.0 - chance)


def _copied_pairs(equal: Tensor, y: Tensor, same: Tensor) -> tuple[float, float] | None:
    """How many pairs of equal rows are copies, and of how many; ``None`` where
    ``y``, one output, cannot tell. All pairs of a row together count as one
    half. ``same``: the equal rows that agree with a row in every output. Values
    that many groups hold, such as the zeros of an amount, say nothing and are
    not counted. Of a rounded target, two measurements also agree by chance. How
    often follows from the distance that most equal rows are apart, and from the
    pairs at twice this distance: the logarithm of a normal density is a
    parabola."""
    if not y.is_floating_point():
        return None

    def cells(equal: Tensor, y: Tensor) -> tuple[Tensor, ...]:
        """Group by group its values in order, the rows that hold each, and how
        many groups do; and the place of every row in these."""
        values, rank = y.unique(return_inverse=True)
        cell, of_row, rows = (equal * len(values) + rank).unique(
            return_inverse=True, return_counts=True
        )
        rank = cell % len(values)
        return cell // len(values), values[rank].double(), rows, rank.bincount()[rank], of_row

    group, _, _, groups, of_row = cells(equal, y)
    kept = (groups <= max(_COMMON_VALUE * len(group), 2))[of_row]
    kept &= torch.bincount(equal[kept], minlength=int(equal.max()) + 1)[equal] > 1
    equal, y, same = equal[kept], y[kept], same[kept]
    if len(equal) == 0:
        return None
    group, value, rows, groups, _ = cells(equal, y)
    if float((groups - 1).double().mean()) >= _COMMON_VALUE * (len(group) - 1):
        return None
    others = (torch.bincount(equal) - 1).double()
    agree = float((same / others[equal]).sum()) / 2

    def apart(steps: int) -> tuple[Tensor, Tensor, Tensor]:
        """Of the values so many places apart in one group: their distance, how
        exactly float32 holds it, and the pairs of rows."""
        low, high = slice(None, -steps), slice(steps, None)
        pairs = rows[low] * rows[high] / others[group[low]] * (group[low] == group[high])
        error = value[low].abs().maximum(value[high].abs()) * 2.0**-22
        return value[high] - value[low], error, pairs

    distance, error, pairs = apart(1)
    gap, order = distance[pairs > 0].sort()
    if len(gap) == 0 and agree < (1.0 - 1e-9) * len(equal) / 2:
        return None  # equal rows share this output, but are no copies
    chance = 0.0  # as without rounding, where hardly two distances are the same
    if len(gap) > 1:
        new = F.pad((gap.diff() > error[pairs > 0][order][1:]).long(), (1, 0)).cumsum(0)
        common = gap[new == new.bincount().argmax()]
        if len(common) > 1:
            unit, near = float(common.median()), [0.0, 0.0]
            for distance, error, pairs in map(apart, range(1, 5)):
                error = (error + unit / 128).clamp(max=unit / 4)
                for i in range(2):
                    hit = (distance - (i + 1) * unit).abs() <= error
                    near[i] += float(pairs[hit].sum())
            unequal = rows * (others[group] + 1 - rows) / others[group]
            if near[1] < 1.0 and near[0] > float(unequal.sum()) / 4:
                return None  # measurements much finer than the unit agree nearly always
            # Half of the pairs that are one unit apart are so in one direction.
            chance = (near[0] / 2) ** (4 / 3) / max(near[1] / 2, 0.5) ** (1 / 3)
    return agree - chance - 3.0 * math.sqrt(chance), len(equal) / 2


def choose_keys(
    x_num: Tensor, x_cat: Tensor, r: Tensor, n_keys: int, pair_keys: bool,
    forbidden: Collection[int] = (), weight: Tensor | None = None,
) -> list[tuple[tuple[int, ...], float]]:  # fmt: skip
    """The columns and pairs whose equal values connect rows, with the
    variance between their groups, strongest evidence first.

    Any category, and any number that repeats, may serve. Leaving a row out of
    its own sums does not undo a choice made with its target: among hundreds of
    useless columns the luckiest agree with every row, and only the training
    rows. So a column needs more evidence the more of them compete, and a pair
    also needs to show more than either of its columns alone.
    """
    n, n_num = x_num.shape
    weight, whole = torch.ones(n) if weight is None else weight, x_num
    if n > _SELECTION_ROWS:
        rows = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:_SELECTION_ROWS]
        x_num, x_cat, r, weight = x_num[rows], x_cat[rows], r[rows], weight[rows]
        n = _SELECTION_ROWS
    r, weight = r.double(), weight.double()
    spread = _spread(r, weight)
    columns = [c for c in range(n_num + x_cat.shape[1]) if c not in forbidden]
    needed = 1.0 + math.sqrt(2.0 * math.log(max(len(columns), 2)))
    found: list[tuple[float, tuple[int, ...], float]] = []
    coarse: list[tuple[float, int, Tensor, int]] = []
    held: dict[int, Tensor | None] = {}  # rows with a category, where some have none
    for column in columns:
        x = x_num[:, column] if column < n_num else x_cat[:, column - n_num]
        values, codes, counts = x.unique(return_inverse=True, return_counts=True)
        if len(values) < 2:
            continue
        # A missing or unknown category (0) connects no rows.
        present = x > 0 if column >= n_num and values[0] == 0 else None
        tau2, error, shared = _group_statistics(codes, len(values), r, weight, present, spread)
        evidence = tau2 / error if error > 0 else 0.0
        if shared >= _MIN_VALUES and evidence >= needed:
            if column < n_num and len(whole) > n:  # a sample holds few of a value's rows
                counts = whole[:, column].unique(return_counts=True)[1]
            repeats = float(counts[counts > 1].sum() / counts.sum())
            if column >= n_num or repeats >= _MIN_PEERS:
                found.append((evidence, (column,), tau2))
        edges = _intervals(whole, column)
        if edges is not None:
            codes = torch.searchsorted(edges, x.contiguous(), right=True)
            tau2, error, _ = _group_statistics(codes, _N_BINS + 1, r, weight, None, spread)
            evidence = tau2 / error if error > 0 else 0.0
        coarse.append((evidence, column, codes, int(codes.max()) + 1))
        held[column] = present
    if pair_keys:
        coarse = sorted(coarse, key=lambda c: -c[0])[:_PAIR_COLUMNS]
        # What single columns explain is not evidence for a pair of them.
        rest = r.clone()
        for _, _, codes, size in coarse:
            total = torch.zeros(size, r.shape[1], dtype=torch.float64)
            total.index_add_(0, codes, weight[:, None] * rest)
            level = total / (torch.bincount(codes, weight, minlength=size)[:, None] + 10.0)
            rest -= level[codes]
        spread = _spread(rest, weight)
        alone = [
            _group_statistics(codes, size, rest, weight, held[c])[0]
            for _, c, codes, size in coarse
        ]
        for i, (_, a, codes_a, size_a) in enumerate(coarse):
            for j, (_, b, codes_b, size_b) in enumerate(coarse[:i]):
                joint, size = codes_a * size_b + codes_b, size_a * size_b
                if size < _MIN_PAIR_VALUES:
                    continue
                if size > 4 * n:
                    values, joint = joint.unique(return_inverse=True)
                    size = len(values)
                both = [held[c] for c in (a, b) if held[c] is not None]
                present = torch.stack(both).all(0) if both else None
                tau2, error, shared = _group_statistics(
                    joint, size, rest, weight, present, spread
                )
                gain = tau2 - max(alone[i], alone[j], 0.0)
                if shared >= _MIN_PAIR_VALUES and gain >= _PAIR_EVIDENCE * error > 0:
                    found.append((tau2 / error, (min(a, b), max(a, b)), tau2))
    found.sort(key=lambda f: (-f[0], f[1]))
    return [(columns, tau2) for _, columns, tau2 in found[:n_keys]]


def _without_outliers(r: Tensor, used: Tensor | None = None) -> Tensor:
    """Residuals limited to a few robust standard deviations per output.
    ``used``: the rows that say how large those are."""
    seen = r if used is None else r[used]
    center = seen.median(0).values
    limit = _ROBUST_LIMIT * 1.4826 * (seen - center).abs().median(0).values
    limit = torch.where(limit > 0, limit, torch.inf)
    return torch.minimum(torch.maximum(r, center - limit), center + limit)


def _as_targets(y: Tensor, transform_name: str, n_classes: int | None) -> Tensor:
    """``(n, K)`` on the scale of the predictions."""
    if transform_name == "softmax":
        return F.one_hot(y.long(), n_classes).float()
    y = y.float()
    return y[:, None] if y.ndim == 1 else y


def _check_int(name: str, value: object, low: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < low:
        raise ValueError(f"{name} must be an int of at least {low}, got {value!r}")


def _requested_keys(wanted: object, names: list[str]) -> tuple[list[tuple[int, ...]], set[int]]:
    """The option ``key_columns`` as positions: keys to have, columns to leave out."""
    wanted = {} if wanted is None else wanted
    if not isinstance(wanted, dict) or wanted.keys() - {"force", "forbid"}:
        raise ValueError(
            f"key_columns must be a dict with the lists 'force' and 'forbid', got {wanted!r}"
        )
    force, forbid = (wanted.get(option, []) for option in ("force", "forbid"))
    if not isinstance(force, list | tuple) or not isinstance(forbid, list | tuple):
        raise ValueError(f"key_columns needs a list of column names, got {wanted!r}")

    def positions(name: object) -> list[int]:
        found = [j for j, other in enumerate(names) if other == str(name)]
        if not found:
            raise ValueError(f"key_columns names {name!r}, which is no column of the table")
        return found

    forbidden = {j for name in forbid for j in positions(name)}
    forbidden |= {j for j, name in enumerate(names) if name in {f"{c} (missing)" for c in forbid}}
    forced: list[tuple[int, ...]] = []
    for item in force:
        inputs = [positions(name) for name in (item if isinstance(item, list | tuple) else [item])]
        if any(len(found) > 1 for found in inputs):
            raise ValueError(f"key_columns cannot force {item!r}: the network reads it one-hot")
        key = tuple(sorted({found[0] for found in inputs}))
        if len(key) != len(inputs) or len(key) not in (1, 2):
            raise ValueError(f"key_columns forces a column or a pair of columns, got {item!r}")
        if forbidden & set(key):
            raise ValueError(f"key_columns both forces and forbids {item!r}")
        forced.append(key)
    return list(dict.fromkeys(forced)), forbidden


@torch.no_grad()
def find_keys(
    x_num: Tensor, x_cat: Tensor, y: Tensor, weight: Tensor | None, params: dict
) -> dict[str, object]:
    """Which values connect the training rows, and the shrinkage their messages
    start with, for the ``model_params`` of one member. The network is built
    from the answer, so a table without such values trains the plain trunk."""
    n_keys = params.get("n_keys", _N_KEYS)
    _check_int("n_keys", n_keys, 0)
    names = params.get("column_names") or range(x_num.shape[1] + x_cat.shape[1])
    forced, forbidden = _requested_keys(params.get("key_columns"), list(map(str, names)))
    name = params["transform_name"]
    weight = torch.ones(len(y)) if weight is None else weight.reshape(-1)
    if bool((weight > 0).any()):
        used = weight > 0
        x_num, x_cat, y, weight = x_num[used], x_cat[used], y[used], weight[used]
    weight = weight.double() / weight.double().mean()  # as the messages count the rows
    equal = _number_equal_rows(x_num, x_cat)
    copies = _are_copies(equal, y)
    y = _as_targets(y, name, params.get("n_label_classes"))
    mean = (weight[:, None] * y).sum(0) / weight.sum()
    r = _without_outliers(y) if params["robust"] else y
    if copies:  # they say nothing about what connects different rows
        first = _first_rows(equal)
        weight = torch.zeros(len(first)).double().scatter_reduce_(0, equal, weight, "amax")
        x_num, x_cat, r = x_num[first], x_cat[first], r[first]
    r = _center(r.double(), weight)

    def edges(columns: Sequence[int]) -> list[list[float] | None]:
        cuts = [_intervals(x_num, c) if len(columns) == 2 else None for c in columns]
        return [None if cut is None else cut.tolist() for cut in cuts]

    keys = []
    for columns in forced:
        key = _Key(columns, x_num, x_cat, edges(columns))
        codes = key(x_num, x_cat)
        tau2 = _group_statistics(codes, key.n_values, r, weight, codes < key.n_values)[0]
        keys.append((columns, tau2))
    if n_keys > len(forced):
        found = choose_keys(
            x_num, x_cat, r, n_keys, params.get("pair_keys", True), forbidden, weight
        )
        keys = (keys + [key for key in found if key[0] not in forced])[:n_keys]
    slopes = {"sigmoid": mean * (1 - mean), "softmax": mean * (1 - mean), "exp": mean}
    slope = float(slopes.get(name, torch.ones(1)).mean().clamp_min(1e-6))
    variance = max(float((weight * r.square().sum(1)).sum() / weight.sum()), 1e-12)

    def digits(value: float) -> float:
        """Without the last ones, which depend on the number of threads."""
        return float(f"{value:.6g}")

    # Noise over between-group variance, the shrinkage of a random effect; 10
    # rows' worth for the neighborhoods, whose groups are not known yet.
    return {
        "keys": [
            [list(c), digits(slope * variance / max(tau2, 0.01 * variance)), edges(c)]
            for c, tau2 in keys
        ],
        "shrinkage": digits(10.0 * slope),
        "copies": copies,
    }


def _own(table: Tensor, rows: Tensor) -> Tensor:
    """What the rows themselves brought into ``table``: 0 for one outside the corpus (-1)."""
    return table[rows].masked_fill((rows < 0).view(-1, *[1] * (table.ndim - 1)), 0.0)


def _mean_and_slope(raw: Tensor, transform_name: str) -> tuple[Tensor, Tensor]:
    """The prediction and the derivative of the output transform."""
    if transform_name == "sigmoid":
        p = raw.sigmoid()
        return p, p * (1.0 - p)
    if transform_name == "softmax":
        p = raw.softmax(-1)
        return p, p * (1.0 - p)
    if transform_name == "exp":
        p = raw.clamp(max=30.0).exp()
        return p, p
    return raw, torch.ones_like(raw)


def _kernel_sums(
    z: Tensor, other: Tensor, values: Tensor, mine: Tensor | None, theirs: Tensor | None
) -> Tensor:
    """``(heads, B, K)`` sums of ``values`` over the rows at ``other``, weighed
    by a Gaussian kernel of their distance to ``z``. ``mine`` and ``theirs``:
    numbers of the rows on both sides if ``z`` are training rows; a row is left out of
    the sums of the rows that have its number."""
    whole = mine is not None and torch.is_grad_enabled()
    step = len(values) if whole else max(256, 2**25 // (len(z) * len(z[0]) + 1))
    total = 0.0
    for start in range(0, len(values), step):
        part = slice(start, start + step)
        there = other[:, part]
        squared = torch.baddbmm(
            (z * z).sum(-1)[:, :, None] + (there * there).sum(-1)[:, None],
            z, there.transpose(1, 2), alpha=-2.0,
        )  # fmt: skip
        if torch.is_grad_enabled():
            kernel = torch.exp(-0.5 * squared.clamp_min(0.0))
        else:
            kernel = squared.clamp_min_(0.0).mul_(-0.5).exp_()
        if mine is not None:
            kernel = kernel.masked_fill(mine[:, None] == theirs[part], 0.0)
        total = total + kernel @ values[part]
    return total


def _equal_pairs(mine: Tensor, theirs: Tensor) -> tuple[Tensor, Tensor]:
    """``(mine[:, None] == theirs).nonzero()`` without the matrix, which costs
    as much as a third of the kernel; in the order of ``theirs``."""
    ordered, order = mine.sort()
    first = torch.searchsorted(ordered, theirs)
    count = torch.searchsorted(ordered, theirs, right=True) - first
    column = torch.arange(len(theirs)).repeat_interleave(count)
    before = (count.cumsum(0) - count)[column]
    return order[first[column] + torch.arange(len(column)) - before], column


def _block_sums(
    z: Tensor, other: Tensor, values: Tensor, mine: Tensor | None, theirs: Tensor | None
) -> Tensor:
    """:func:`_kernel_sums` on a CPU."""
    none = torch.empty(0, dtype=torch.int64)
    own = (none, none) if mine is None else _equal_pairs(mine, theirs)
    return _BlockSums.apply(z, other, values, *own)


class _BlockSums(torch.autograd.Function):
    """Autograd passes over a dozen arrays as large as the kernel. The
    derivative needs only the kernel itself, and in blocks that stay in the
    cache most of the time that is left goes to the exponentials."""

    @staticmethod
    def forward(ctx, z, other, values, row, column):
        # -|z - other|^2 / 2 as one product: z other - |z|^2 / 2 - |other|^2 / 2.
        half_z, half_other = (-0.5 * (x * x).sum(-1, keepdim=True) for x in (z, other))
        here = torch.cat([z, half_z, torch.ones_like(half_z)], dim=-1)
        there = torch.cat([other, torch.ones_like(half_other), half_other], dim=-1)
        # Several threads share a block, and each brings a cache.
        step = max(32, _BLOCK * torch.get_num_threads() // max(z[..., 0].numel(), 1))
        own = torch.bincount(column // step, minlength=-(-len(values) // step)).tolist()
        total, kernels = z.new_zeros(*z.shape[:2], values.shape[1]), []
        for there_, values_, row_, column_ in zip(
            there.split(step, dim=1), values.split(step), row.split(own),
            (column % step).split(own), strict=True,
        ):  # fmt: skip
            kernel = torch.bmm(here, there_.transpose(1, 2)).clamp_(max=0.0).exp_()
            kernel[:, row_, column_] = 0.0
            total += kernel @ values_
            if any(ctx.needs_input_grad):
                kernels.append(kernel)
        ctx.save_for_backward(z, other, values, *kernels)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        """With ``w_ij = k_ij sum_c grad_ic values_jc``, the gradient of ``z_i``
        is ``sum_j w_ij (other_j - z_i)``, and that of ``other_j`` mirrors it.
        A column of ones gives the sums of ``w`` along with the products."""
        z, other, values, *kernels = ctx.saved_tensors
        here, there = (F.pad(x, (0, 1), value=1.0) for x in (z, other))
        grad_here, grad_there = torch.zeros_like(here), torch.zeros_like(there)
        step = kernels[0].shape[2]
        blocks = zip(
            kernels, there.split(step, dim=1), values.split(step), grad_there.split(step, dim=1),
            strict=True,
        )  # fmt: skip
        with torch.autocast("cpu", enabled=False):  # backward() may be called inside autocast
            for kernel, there_, values_, grad_ in blocks:
                w = (grad @ values_.T).mul_(kernel)
                grad_here.baddbmm_(w, there_)
                grad_.baddbmm_(w.transpose(1, 2), here)
        grad_z, grad_other = (
            g[..., :-1] - g[..., -1:] * x for g, x in ((grad_here, z), (grad_there, other))
        )
        return grad_z, grad_other, None, None, None


def _near_sums(
    z: Tensor, other: Tensor, values: Tensor, mine: Tensor | None, theirs: Tensor | None
) -> Tensor:
    """:func:`_kernel_sums`, the fast way on each device. Distances ignore a
    common shift, but squares of large numbers leave fp32 no digits for them."""
    center = other.detach().mean(1, keepdim=True)
    sums = _block_sums if z.device.type == "cpu" else _kernel_sums
    return sums(z - center, other - center, values, mine, theirs)


class TabularGNN(TrunkWrapper, RetrievalBase):
    """See the module docstring.

    ``trunk`` is any registered model that reads one vector per row
    (``"realmlp"``, ``"tabm"``, ``"resnet"``, ...), with ``trunk_params``.
    ``n_keys`` bounds the columns and pairs whose shared values become edges
    (0: none), ``pair_keys`` admits pairs, and ``key_columns`` names columns
    that must or must not be among them. A category with at most
    ``id_min_count`` rows reads as unknown in the trunk when its column
    is an edge: an embedding fitted on a handful of rows absorbs their
    level, and then no residual is left to pass on. ``neighbor_heads`` (0:
    none; 4 is a good number) and ``neighbor_dim`` shape the learned
    neighborhoods; ``neighbor_rows`` training rows are drawn for them at each
    step.
    """

    def __init__(
        self,
        embedding: FeatureEmbedding,
        out_dim: int,
        n_num: int,
        n_label_classes: int | None = None,
        transform_name: str = "identity",
        robust: bool = False,
        trunk: str = "realmlp",
        trunk_params: dict | None = None,
        n_keys: int = _N_KEYS,
        pair_keys: bool = True,
        key_columns: dict | None = None,  # find_keys has read it: found_keys is the answer
        id_min_count: int = 20,
        neighbor_heads: int = 0,
        neighbor_dim: int = 4,
        neighbor_rows: int = 1024,
        candidate_chunk_size: int = 8192,
        column_names: list[str] | None = None,
        found_keys: dict | None = None,
    ) -> None:
        super().__init__()
        from masamlp.models import build_trunk

        _check_int("n_keys", n_keys, 0)
        _check_int("id_min_count", id_min_count, 0)
        _check_int("neighbor_heads", neighbor_heads, 0)
        _check_int("neighbor_dim", neighbor_dim, 1)
        _check_int("neighbor_rows", neighbor_rows, 1)
        _check_int("candidate_chunk_size", candidate_chunk_size, 1)
        found = found_keys or {"keys": [], "shrinkage": 10.0}
        self.n_label_classes = n_label_classes
        self.out_dim = out_dim
        self.transform_name = transform_name
        self.robust = robust  # the loss does not follow outliers; nor may the messages
        self.n_keys = n_keys
        self.pair_keys = pair_keys
        self.id_min_count = id_min_count
        self.neighbor_heads = neighbor_heads
        self.neighbor_dim = neighbor_dim
        self.neighbor_rows = neighbor_rows
        self.candidate_chunk_size = candidate_chunk_size
        self.column_names = column_names
        self.key_columns = [tuple(columns) for columns, _, _ in found["keys"]]
        self.key_edges = [edges for _, _, edges in found["keys"]]
        self.copies = found.get("copies", False)  # leave the copies of a row out with it
        self.n_num = n_num
        self.trunk = build_trunk(trunk, trunk_params, embedding, out_dim)
        self.near: nn.Linear | None = None
        if neighbor_heads:
            self.near = nn.Linear(embedding.d_out, neighbor_heads * neighbor_dim, bias=False)
            self._start_on_few_columns(embedding)
        # One weight and one shrinkage per key, then per head. Positive by
        # construction: softplus and exp.
        start = [value for _, value, _ in found["keys"]] + [found["shrinkage"]] * neighbor_heads
        first = [_KEY_WEIGHT] * len(found["keys"]) + [1.0 / max(len(start), 1)] * neighbor_heads
        self.message_weight = nn.Parameter(torch.tensor([math.log(math.expm1(w)) for w in first]))
        self.message_shrinkage = nn.Parameter(torch.tensor(start).log())
        self._log_row = math.log(found["shrinkage"] / 10.0)  # what a row adds to the sums
        self.keys = nn.ModuleList()
        self.uses_targets = True
        self._stale = False  # a training step has passed since the tables were built
        self._corpus_ready = False
        self.register_load_state_dict_post_hook(_corpus_may_have_changed)

    @staticmethod
    def n_extra_numeric(params: dict, n_cols: int) -> int:
        """Inputs this model adds to the numeric columns: one count per key."""
        return len((params.get("found_keys") or {"keys": []})["keys"])

    @torch.no_grad()
    def _start_on_few_columns(self, embedding: FeatureEmbedding) -> None:
        """Every head starts on about sqrt(F) columns; the others start at
        zero and can grow. Heads that see different columns stay different.
        Up to half of them start on a pair of numbers that the search for
        keys has found to interact."""
        sizes = embedding.feature_chunk_sizes
        columns = [c for c in range(len(sizes)) if not 0 <= c - self.n_num < len(self.key_columns)]
        take = max(min(len(columns), 2), round(math.sqrt(len(columns))))
        keep = torch.zeros(self.neighbor_heads, len(sizes))
        for head in range(self.neighbor_heads):
            keep[head, torch.tensor(columns)[torch.randperm(len(columns))[:take]]] = 1.0
        embedded = embedding.num_embedding_idx or []  # these come first
        order = [*embedded, *(j for j in range(self.n_num) if j not in embedded)]
        pairs = [key for key in self.key_columns if len(key) == 2 and max(key) < self.n_num]
        for head, pair in enumerate(pairs[: self.neighbor_heads // 2]):
            keep[head] = 0.0
            keep[head, [order.index(j) for j in pair]] = 1.0
        keep = keep.repeat_interleave(torch.tensor(sizes), dim=1)
        self.near.weight.mul_(keep.repeat_interleave(self.neighbor_dim, dim=0))

    @property
    def needs_data_init(self) -> bool:
        return self.near is not None or getattr(self.trunk, "needs_data_init", False)

    def param_groups(self) -> list[dict]:
        groups = self._trunk_groups()
        if self.near is not None:
            groups.append({"params": [self.near.weight]})
        own = [self.message_weight, self.message_shrinkage]
        groups.append({"params": own, "lr_factor": _MESSAGE_LR, "max_lr": _MAX_MESSAGE_LR,
                       "wd_factor": 0.0})  # fmt: skip
        return groups

    @torch.no_grad()
    def data_init(self, x_num: Tensor, x_cat: Tensor) -> None:
        x_num = torch.cat([x_num, x_num.new_zeros(len(x_num), len(self.key_columns))], dim=1)
        if getattr(self.trunk, "needs_data_init", False):
            self.trunk.data_init(x_num, x_cat)
        if self.near is not None:
            # A width at which a row sees about 5 % of the others.
            spread = math.sqrt((0.05 ** (-2.0 / self.neighbor_dim) - 1.0) / 2.0)
            std = self.near(self.trunk.embedding(x_num, x_cat)).std(0, correction=0)
            self.near.weight.mul_((spread / std.clamp_min(1e-6))[:, None])

    @torch.no_grad()
    def continue_from(self, start: TabularGNN) -> None:
        """A category that was too rare among the rows of ``start`` read as
        unknown there. Its own embedding was never trained, and other rows may
        let the trunk read it: it begins as the unknown one."""
        if not start._corpus_ready:
            start._read_corpus()
        embedding, device = self.trunk.embedding, start.cand_y.device
        for column, table in enumerate(embedding.cat_embeddings):
            codes = torch.arange(len(table.weight), device=device)
            x_num = torch.zeros(len(codes), self.n_num, device=device)
            x_cat = torch.zeros_like(codes)[:, None].repeat(1, len(embedding.cat_embeddings))
            x_cat[:, column] = codes
            read = start._inputs(x_num, x_cat, start._nodes(x_num, x_cat), None)[1][:, column]
            unknown = 0.0 if embedding.unknown_category_zero else table.weight[0].clone()
            table.weight[(read != codes).to(table.weight.device)] = unknown

    # ------------------------------------------------------------------ #
    # The corpus: keys, value numbers, counts
    # ------------------------------------------------------------------ #
    def set_candidates(
        self, x_num: Tensor, x_cat: Tensor, y: Tensor, weight: Tensor | None = None
    ) -> None:
        super().set_candidates(x_num, x_cat, y)
        if weight is None:
            weight = torch.ones(len(y))
        weight = weight.float().reshape(-1).to(y.device)
        if not bool((weight > 0).any()):
            raise ValueError("model='gnn' needs a training row with a positive sample_weight")
        # The unit of the weights must not matter, as it does not in the loss.
        self.register_buffer("cand_w", weight / weight[weight > 0].mean())
        self._corpus_ready = False

    def _targets(self) -> Tensor:
        return _as_targets(self.cand_y, self.transform_name, self.n_label_classes)

    @torch.no_grad()
    def _read_corpus(self) -> None:
        """Number the values of the corpus. Derived from the stored rows, so
        a loaded model rebuilds it instead of carrying it in its file."""
        x_num, x_cat, device = self.cand_x_num.cpu(), self.cand_x_cat.cpu(), self.cand_y.device
        self.uses_targets = self._targets().shape[1] == self.out_dim
        used = (self.cand_w > 0).nonzero().flatten().cpu()  # a row without weight counts nowhere
        self.keys = nn.ModuleList([
            _Key(columns, x_num[used], x_cat[used], edges)
            for columns, edges in zip(self.key_columns, self.key_edges, strict=True)
        ])  # fmt: skip
        self.n_nodes = sum(key.n_values for key in self.keys)
        nodes = self._nodes(x_num, x_cat)
        equal = _number_equal_rows(x_num, x_cat) if self.copies else torch.arange(len(x_num))
        self.n_distinct = int(equal.max()) + 1
        # Copies count once: how often a row was copied may well be its target.
        once = used[_first_rows(equal[used].unique(return_inverse=True)[1])]
        counts = torch.bincount(nodes[once].flatten(), minlength=self.n_nodes + 1).float()
        counts[self.n_nodes] = 0.0  # the rows without a value have nothing in common
        counted = torch.zeros(self.n_distinct).index_fill_(0, equal[once], 1.0)[equal]
        context = used
        if len(used) > _EVAL_CONTEXTS * self.neighbor_rows:
            # A saved model draws them again: RandomState gives the same rows in every version.
            drawn = np.random.RandomState(0).permutation(len(used))
            context = used[torch.from_numpy(drawn[: _EVAL_CONTEXTS * self.neighbor_rows])]
        for name, value in (
            ("nodes", nodes.int()), ("node_counts", counts), ("counted", counted),
            ("used", used), ("context", context), ("equal", equal),
        ):  # fmt: skip
            self.register_buffer(name, value.to(device), persistent=False)
        self.keys.to(device)
        self._corpus_ready = True
        self.invalidate_eval_cache()
        if self.training and not self.uses_targets:
            warn(
                "model='gnn' passes residuals between rows only with one raw output per target; "
                "here it only counts shared values",
            )
        if self.training and self.n_keys and not self.keys and self.near is None:
            warn(
                "model='gnn' found no column whose values repeat: it trains its trunk alone "
                "(neighbor_heads=4 in model_params connects rows that are near)",
            )

    def _nodes(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        """``(B, keys)``: each row's value nodes; ``n_nodes`` for none."""
        columns, offset = [], 0
        for key in self.keys:
            value = key(x_num, x_cat)
            columns.append(torch.where(value == key.n_values, self.n_nodes, value + offset))
            offset += key.n_values
        if not columns:
            return torch.zeros(len(x_num), 0, dtype=torch.int64, device=x_num.device)
        return torch.stack(columns, dim=1)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def _inputs(
        self, x_num: Tensor, x_cat: Tensor, nodes: Tensor, rows: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """The trunk's inputs: the count of every key joins the numbers, and
        categories too rare for an embedding of their own read as unknown.
        ``rows``: their numbers if they are in the corpus, where a row must
        not count itself.
        Which categories are rare is a matter of the corpus, so that training
        and prediction read the same embedding."""
        total = self.node_counts[nodes]
        counts = total
        if rows is not None:
            counts = (total - _own(self.counted, rows)[:, None]).clamp_min(0.0)
        counts = (0.2 * torch.log1p(counts)).to(x_num.dtype)
        if self.id_min_count:
            x_cat = x_cat.clone()
            for c, key in enumerate(self.keys):
                column = key.columns[0] - self.n_num
                if len(key.columns) == 1 and column >= 0:
                    x_cat[:, column].masked_fill_(total[:, c] <= self.id_min_count, 0)
        return torch.cat([x_num, counts], dim=1), x_cat

    def _corpus_inputs(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        nodes = self.nodes[rows].long()
        return self._inputs(self.cand_x_num[rows], self.cand_x_cat[rows], nodes, rows)

    def _tables(self) -> dict[str, Tensor]:
        """What all training rows pass on, and its sums per value, from one
        pass without gradient. Rebuilt when the weights have moved: at the
        start of an epoch and before evaluation, not at every step."""
        if self._eval_cache is None:
            device = self.cand_y.device
            # Ordinary tensors even inside inference_mode: training reads them too.
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.autocast(device.type, enabled=False),
            ):
                was_training = self.trunk.training
                self.trunk.eval()
                predictions, slopes = [], []
                try:
                    for start, stop in self._chunk_bounds(len(self.cand_y)):
                        rows = torch.arange(start, stop, device=device)
                        raw = self.trunk(*self._corpus_inputs(rows)).float()
                        mean, slope = _mean_and_slope(raw, self.transform_name)
                        if raw.ndim == 3:  # a trunk with inner members
                            mean, slope = mean.mean(1), slope.mean(1)
                        predictions.append(mean)
                        slopes.append(slope)
                finally:
                    self.trunk.train(was_training)
                # Halfway between the target and the residual; _sum_messages centers it.
                residual = self._targets() - 0.5 * torch.cat(predictions)
                slope, weight = torch.cat(slopes), self.cand_w[:, None]
                slope = 0.5 * (slope + (weight * slope).sum(0) / weight.sum())
                self._eval_cache = self._sum_messages(residual, slope)
        return self._eval_cache

    def _sum_messages(self, residual: Tensor, slope: Tensor) -> dict[str, Tensor]:
        weight = self.cand_w[:, None]
        if self.robust:
            residual = _without_outliers(residual, self.cand_w > 0)
        residual = residual - (weight * residual).sum(0) / weight.sum()
        tables = {"r": weight * residual, "h": weight * slope}
        for name in ("r", "h"):
            total = tables[name].new_zeros(self.n_nodes + 1, self.out_dim)
            for nodes in self.nodes.unbind(1):
                total.index_add_(0, nodes.long(), tables[name])
            total[self.n_nodes] = 0.0
            tables[f"total_{name}"] = total
            tables[f"own_{name}"] = tables[name]
            if self.copies:
                sums = tables[name].new_zeros(self.n_distinct, self.out_dim)
                tables[f"own_{name}"] = sums.index_add_(0, self.equal, tables[name])[self.equal]
        return tables

    def _run_trunk(self, inputs: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor | None]:
        """The trunk's output, and the embedding it computed on the way if the
        neighborhoods can read the same one: under autocast theirs is fp32."""
        if self.near is None or _ambient_autocast_dtype(inputs[0].device.type) is not None:
            return self.trunk(*inputs), None
        embedded = []

        def keep(module: nn.Module, args: tuple, out: Tensor) -> None:
            if len(args) == 2 and args[0] is inputs[0] and args[1] is inputs[1]:
                embedded.append(out)

        hook = self.trunk.embedding.register_forward_hook(keep)
        try:
            out = self.trunk(*inputs)
        finally:
            hook.remove()
        return out, embedded[0] if embedded else None

    def _project(self, inputs: tuple[Tensor, Tensor], embedded: Tensor | None = None) -> Tensor:
        """``(heads, B, neighbor_dim)``"""
        z = self.near(self.trunk.embedding(*inputs) if embedded is None else embedded).float()
        return z.view(len(z), self.neighbor_heads, self.neighbor_dim).transpose(0, 1)

    def _messages(
        self, inputs: tuple[Tensor, Tensor], nodes: Tensor, rows: Tensor | None,
        tables: dict[str, Tensor], embedded: Tensor | None = None,
    ) -> Tensor:  # fmt: skip
        """The shrunken sums over the *other* training rows, weighted and
        added up. ``rows``: the corpus numbers of training rows."""
        weight = F.softplus(self.message_weight)[:, None]
        shrinkage = self._shrinkage()[:, None]
        out = weight.new_zeros(len(nodes), self.out_dim)
        n_used = nodes.shape[1]
        if n_used:
            r, h = tables["total_r"][nodes], tables["total_h"][nodes]
            if rows is not None:
                shared = (nodes < self.n_nodes)[:, :, None]
                r = (r - _own(tables["own_r"], rows)[:, None]) * shared
                h = ((h - _own(tables["own_h"], rows)[:, None]) * shared).clamp_min(0.0)
            out = out + (weight[:n_used] * self._level(r, h, shrinkage[:n_used])).sum(1)
        if self.near is not None:
            r, h = self._sum_near(self._project(inputs, embedded), rows, tables)
            head = slice(len(self.key_columns), None)
            out = out + (weight[head, None] * self._level(r, h, shrinkage[head, None])).sum(0)
        return out

    def _shrinkage(self) -> Tensor:
        """From ``exp(-10)`` rows, hardly any, to ``exp(20)``, which switch a
        message off. A fast rate can carry the logarithm to where ``exp`` is
        infinite or zero, and the gradient of the quotient is NaN. The gradient
        ignores the ends, so that a value beyond them finds the way back."""
        log = self.message_shrinkage
        ends = log.detach().clamp(self._log_row - 10.0, self._log_row + 20.0)
        return (log + (ends - log.detach())).exp()

    def _level(self, r: Tensor, h: Tensor, shrinkage: Tensor) -> Tensor:
        """What the sums say about the group, on the scale of the raw output.
        One step from the prediction is enough except for a log link, where
        ``y / mu - 1`` would be taken for ``log(y / mu)`` and then
        exponentiated."""
        level = r / (h + shrinkage)
        return torch.log1p(level.clamp_min(-0.999)) if self.transform_name == "exp" else level

    def _sum_near(
        self, z: Tensor, rows: Tensor | None, tables: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        """``(heads, B, K)`` kernel sums. Training draws ``neighbor_rows``
        rows; prediction reads more and scales down to as many, so that one
        shrinkage fits both."""
        n = len(self.used)
        size = min(self.neighbor_rows, n)
        if rows is None or not self.training:
            context = self.context
            cached = self._eval_cache_usable()
            other = tables.get("z") if cached else None
            if other is None:
                other = self._project(self._corpus_inputs(context))
                if cached:
                    tables["z"] = other
        else:
            context = self.used
            if size < n:
                context = context[torch.randint(n, (size,), device=z.device)]
            other = self._project(self._corpus_inputs(context))
        values = torch.cat([tables["r"][context], tables["h"][context]], dim=1)
        mine = theirs = None
        if rows is not None:
            mine = torch.where(rows < 0, -1, self.equal[rows])
            theirs = self.equal[context]
        sums = _near_sums(z, other, values, mine, theirs) * (size / len(context))
        r, h = sums.chunk(2, dim=-1)
        return r, h

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        if not self.has_candidates:
            raise RuntimeError("model='gnn' has no training rows; call set_candidates first")
        self._require_batch_indices()
        if not self._corpus_ready:
            with torch.inference_mode(False):
                self._read_corpus()
        rows = self.current_batch_indices if self.training else self.query_rows
        nodes = self.nodes[rows].long() if self.training else self._nodes(x_num, x_cat)
        inputs = self._inputs(x_num, x_cat, nodes, rows)
        out, embedded = self._run_trunk(inputs)
        if self.uses_targets and (self.keys or self.near is not None):
            tables = self._tables()
            with torch.autocast(x_num.device.type, enabled=False):
                sums = self._messages(inputs, nodes, rows, tables, embedded)
            out = out.float() + (sums[:, None] if out.ndim == 3 else sums)
        self._stale = self._stale or self.training
        return out

    def train(self, mode: bool = True) -> TabularGNN:
        if self._stale:
            self.invalidate_eval_cache()
            self._stale = False
        return nn.Module.train(self, mode)

    @torch.no_grad()
    def connections(self) -> list[dict]:
        """What connects rows, one entry per message: the names of the
        ``columns`` (``None`` for a learned neighborhood), the ``weight``
        that training gave the message and its ``shrinkage``."""
        weight = F.softplus(self.message_weight).tolist()
        shrinkage = self._shrinkage().tolist()
        names = self.column_names or range(self.n_num + self.cand_x_cat.shape[1])
        columns = [tuple(names[j] for j in key) for key in self.key_columns]
        return [
            {"columns": c, "weight": w, "shrinkage": s}
            for c, w, s in zip(
                [*columns, *[None] * self.neighbor_heads], weight, shrinkage, strict=True
            )
        ]


def _corpus_may_have_changed(module: TabularGNN, incompatible: object) -> None:
    if "cand_y" not in incompatible.missing_keys:
        module._corpus_ready = False
