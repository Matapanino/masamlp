"""Kernel regression with a learned metric: one dense leaf of xRFM.

The recursive feature machine (Radhakrishnan et al. 2022, arXiv:2212.13881) and xRFM
(Beaglehole et al. 2025, arXiv:2508.10053) alternate two steps: solve a kernel
regression, then stretch the input space along the directions in which the solution
changes most (the average outer product of its gradients). Nothing here is trained by
gradient steps: ``solved = True`` makes the trainer call :meth:`TabularXRFM.solve` once.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from masamlp.core.metrics import NonFiniteError
from masamlp.data.dataset import TabularData

# metric="auto" learns the full matrix up to this many inputs, one number per input beyond.
FULL_METRIC_WIDTH = 256
# Entries of a kernel matrix held at once by a prediction or the normal equations (float64).
BLOCK = 2**24
# Rows that suffice for the median distance and for scoring a setting.
_DISTANCE_ROWS, _SCORED_ROWS = 500, 10_000
# For a measurement: choose the ridge again where the final model has more rows than the
# selection, instead of keeping the one of the selection.
_RIDGE_AT_FULL_SIZE = False
# For a measurement: where the final model has more rows than the selection, keep the metric
# of the selection instead of learning it again from all rows.
_METRIC_OF_SELECTION = False


def distances(x: Tensor, z: Tensor, metric: Tensor) -> Tensor:
    """``sqrt((x - z)' M (x - z))`` for all pairs; a 1-D ``metric`` is a diagonal one."""

    def stretch(rows: Tensor) -> Tensor:
        return rows * metric if metric.ndim == 1 else rows @ metric

    stretched = stretch(z)
    squared = (x @ stretched.T).mul_(-2)
    squared.add_((stretch(x) * x).sum(1, keepdim=True)).add_((stretched * z).sum(1))
    return squared.clamp_min_(0).sqrt_()


def kernel(distance: Tensor, bandwidth: float, exponent: float) -> Tensor:
    """``exp(-(distance / bandwidth) ** exponent)``, written over ``distance``."""
    distance.div_(bandwidth)
    if exponent != 1:
        distance.pow_(exponent)
    return distance.neg_().exp_()


def evaluate(
    x: Tensor, z: Tensor, coef: Tensor, metric: Tensor, bandwidth: float, exponent: float
) -> Tensor:
    """``kernel(x, z) @ coef``, in blocks of rows."""
    return torch.cat([kernel(distances(rows.double(), z, metric), bandwidth, exponent) @ coef
                      for rows in x.split(max(1, BLOCK // max(1, len(z))))])


def squared_error(guess: Tensor, y: Tensor, weight: Tensor) -> float:
    """Weighted mean over the rows, summed over the columns."""
    return float(weight @ (guess - y).square().sum(1) / weight.sum())


def typical_distance(distance: Tensor, weight: Tensor, length: float) -> float:
    """Weighted median over all pairs of rows, or the mean where most rows are alike.
    Where all of them are, up to the rounding of rows of this ``length``, the length."""
    pairs = torch.outer(weight, weight).flatten()
    values, order = distance.flatten().sort()
    pairs = pairs[order]
    total = pairs.cumsum(0)
    half = total[-1] / 2 * (1 - 1e-9)  # rounding does not decide where a pair ends on it
    median = float(values[torch.searchsorted(total, half)])
    mean = float(values @ pairs / total[-1])
    typical = median if median > 1e-6 * mean else mean
    return typical if typical > 1e-6 * length else length or 1.0


def gradient_metric(
    x: Tensor, z: Tensor, coef: Tensor, weight: Tensor, metric: Tensor, bandwidth: float,
    exponent: float,
) -> Tensor | None:
    """Weighted sum over the rows ``x`` of the outer products of the gradients of
    ``kernel(x, z) @ coef`` (of their squares for a diagonal metric), divided by its
    largest entry. ``None`` for a constant fit."""
    total = torch.zeros_like(metric)
    size = max(1, BLOCK // len(z))
    for rows, w in zip(x.split(size), weight.split(size), strict=True):
        distance = distances(rows, z, metric)
        alike = distance < 1e-6 * bandwidth  # no direction, and its slope may be infinite
        slope = distance.pow(exponent - 2).mul_(kernel(distance, bandwidth, exponent))
        slope[alike] = 0
        for column in coef.T:
            gradient = (slope @ column)[:, None] * rows - slope @ (column[:, None] * z)
            if metric.ndim == 1:
                total += w @ (gradient * metric).square()
            else:
                gradient = gradient @ metric
                total += gradient.T @ (w[:, None] * gradient)
    top = float(total.max())
    return total / top if 0 < top < math.inf else None


def _factor(matrix: Tensor) -> bool:
    """Write the Cholesky factor over a symmetric ``matrix``; whether there is one."""
    info = torch.empty((), dtype=torch.int32, device=matrix.device)
    torch.linalg.cholesky_ex(matrix, out=(matrix, info))
    return int(info) == 0


def _factor_below(matrix: Tensor, size: int = 128) -> bool:
    """:func:`_factor` in blocks that read the matrix above its diagonal and write the
    factor on and below it. torch.linalg.cholesky_ex clears the other triangle."""
    for start in range(0, len(matrix), size):
        stop = start + size
        done = matrix[start:stop, :start]
        corner = matrix[start:stop, start:stop]
        lower, info = torch.linalg.cholesky_ex(torch.addmm(corner.mT, done, done.mT, alpha=-1))
        if int(info) != 0:
            return False
        corner.copy_(corner.triu(1) + lower)
        rest = torch.addmm(matrix[start:stop, stop:].mT, matrix[stop:, :start], done.mT, alpha=-1)
        matrix[stop:, start:stop] = torch.linalg.solve_triangular(
            lower.mT, rest, upper=True, left=False)
    return True


def solve_spd(
    system: Callable[[], Tensor], target: Tensor, factor: Callable[[Tensor], bool] = _factor
) -> Tensor:
    """Solve a positive semi-definite system in the memory of its matrix. ``system``
    builds the matrix again when rounding makes it indefinite and it needs a ridge."""
    for jitter in (0.0, 1e-10, 1e-8, 1e-6):
        matrix = system().mT  # symmetric; LAPACK factors columns in place
        matrix.diagonal().add_(jitter * float(matrix.diagonal().mean()))
        if factor(matrix):
            # torch.cholesky_solve would copy the matrix.
            half = torch.linalg.solve_triangular(matrix, target, upper=False)
            solution = torch.linalg.solve_triangular(matrix.mT, half, upper=True)
            if torch.isfinite(solution).all():
                return solution
    raise NonFiniteError("model='xrfm' found no finite solution; try larger ridges")


def solve_kept(matrix: Tensor, target: Tensor) -> Tensor:
    """:func:`solve_spd` for a ``matrix`` that is needed again. Half of it is overwritten,
    but never read; what is added to the matrix later must be symmetric too."""
    diagonal = matrix.diagonal().clone()

    def restore() -> Tensor:
        matrix.diagonal().copy_(diagonal)
        return matrix

    solution = solve_spd(restore, target, _factor_below)
    restore()
    return solution


def solve_dense(
    z: Tensor, y: Tensor, ridge: Tensor, metric: Tensor, bandwidth: float, exponent: float
) -> Tensor:
    """Coefficients of the kernel regression with one ``ridge`` per row."""

    def system() -> Tensor:
        gram = kernel(distances(z, z, metric), bandwidth, exponent)
        gram.diagonal().add_(ridge)
        return gram

    return solve_spd(system, y)


def _with_ridge(gram: Tensor, ridge: Tensor) -> Tensor:
    out = gram.clone()
    out.diagonal().add_(ridge)
    return out


def soft_logits(share: Tensor, theta: Tensor) -> Tensor:
    """Least squares class shares, which leave [0, 1], as logits:
    ``scale * log(softplus(share / width)) + shift``. The logarithm makes a perfect share
    its own probability; the soft floor keeps the order of the negative ones. One column
    is the share of the second of two classes. ``theta``: log scale, log width, shifts."""
    if share.shape[1] == 1:
        out = soft_logits(torch.cat([1 - share, share], dim=1), theta)
        return out[:, 1:] - out[:, :1]
    share = share / theta[1].exp()
    # log(softplus(t)) is t for very negative t, where softplus underflows.
    logs = torch.where(share < -30, share, F.softplus(share.clamp_min(-30)).log())
    return theta[0].exp() * logs + theta[2:]


def calibrate(share: Tensor, y: Tensor, weight: Tensor) -> Tensor:
    """The ``theta`` of :func:`soft_logits` with the least log loss; one row's worth of
    pull towards unchanged shares decides where the rows do not."""
    start = share.new_zeros(2 + max(2, share.shape[1]))
    start[1] = math.log(0.05)
    theta = nn.Parameter(start.clone())
    optimizer = torch.optim.LBFGS([theta], max_iter=200, line_search_fn="strong_wolfe")

    def loss() -> Tensor:
        optimizer.zero_grad()
        out = soft_logits(share, theta)
        if out.shape[1] == 1:
            rows = F.binary_cross_entropy_with_logits(out, y, reduction="none")[:, 0]
        else:
            rows = -(y * out.log_softmax(1)).sum(1)
        value = (weight @ rows + (theta - start).square().sum() / 2) / len(rows)
        value.backward()
        return value

    with torch.enable_grad():
        optimizer.step(loss)
    return theta.detach()


def _numbers(name: str, values: object, allowed: str) -> tuple[float, ...]:
    """One number or a sequence of them, all finite, as floats."""
    try:
        array = np.atleast_1d(np.asarray(values))
    except (TypeError, ValueError, RuntimeError):  # uneven lists, tensors out of reach
        array = np.empty(0)
    if (array.dtype.kind not in "iuf" or array.ndim > 1 or not np.isfinite(array).all()
            or not array.size or array.min() < 0 or (allowed == "positive" and not array.all())):
        raise ValueError(f"{name} must be {allowed} numbers, got {values!r}")
    return tuple(map(float, array))


def _thin(rows: Tensor, size: int) -> Tensor:
    """``size`` of the rows, evenly spaced."""
    return rows if len(rows) <= size else rows[torch.arange(size) * len(rows) // size]


class TabularXRFM(nn.Module):
    """``f(x) = offset + sum_i coef_i exp(-(|x - z_i|_M / L)^p)``, one-hot categories.

    One path of ``n_rounds`` metric updates is followed per bandwidth on at most
    ``selection_rows`` rows. Held-out training rows choose the bandwidth, the round and
    the ridge, and the path up to there is then repeated on all rows. Classes are fitted
    as 0/1 targets, and the same held-out rows fit the map from there to logits, as
    predicted by a solution of the final size if that has more rows.
    """

    embedding_kind = "tokens"  # the raw codes; no trainable embedding is built
    solved = True

    def __init__(
        self,
        embedding_config: dict,
        out_dim: int,
        transform_name: str = "identity",
        *,
        metric: str = "auto",
        n_rounds: int = 4,
        bandwidths: float | Sequence[float] = (0.5, 1.5, 5.0),
        ridges: float | Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0),
        exponent: float = 1.0,
        selection_rows: int = 4000,
        max_centers: int = 20_000,
    ) -> None:
        super().__init__()
        n_num, self.sizes = embedding_config["n_num"], embedding_config["cat_cardinalities"]
        unused = sorted(key for key, value in embedding_config.items()
                        if value is not None and key not in ("n_num", "cat_cardinalities"))
        if unused:
            raise ValueError(f"model='xrfm' embeds no columns; {unused} do not apply")
        if metric not in ("auto", "full", "diag"):
            raise ValueError(f"metric must be 'auto', 'full' or 'diag', got {metric!r}")
        self.bandwidths = _numbers("bandwidths", bandwidths, "positive")
        self.ridges = _numbers("ridges", ridges, "non-negative")
        if not 0 < exponent <= 2:
            raise ValueError(f"exponent must be in (0, 2], got {exponent!r}")
        for name, value, least in (("n_rounds", n_rounds, 0), ("max_centers", max_centers, 1),
                                   ("selection_rows", selection_rows, 10)):
            if not isinstance(value, int) or isinstance(value, bool) or value < least:
                raise ValueError(f"{name} must be an int of at least {least}, got {value!r}")
        self.out_dim, self.transform_name = out_dim, transform_name
        self.n_rounds, self.exponent = n_rounds, float(exponent)
        self.selection_rows, self.max_centers = selection_rows, max_centers
        # Code 0 stands for unknown and missing categories: zeros in every column.
        width = n_num + sum(size - 1 for size in self.sizes)
        full = metric == "full" or (metric == "auto" and width <= FULL_METRIC_WIDTH)
        self.register_buffer("metric", torch.eye(width) if full else torch.ones(width))
        self.register_buffer("bandwidth", torch.ones(()))
        self.register_buffer("centers", torch.zeros(0, width))
        # A float64 as the sum of two float32: MPS cannot hold the former, and with a
        # tiny ridge the coefficients of similar rows are huge and cancel.
        self.register_buffer("coefficients", torch.zeros(2, 0, out_dim))
        self.register_buffer("offset", torch.zeros(out_dim))
        # See soft_logits.
        self.register_buffer("calibration", torch.zeros(2 + max(2, out_dim)))
        # What was tried: bandwidth factor, round, ridge, held-out squared error.
        self.register_buffer("search", torch.zeros(0, 4))

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:
        for name, buffer in self._buffers.items():  # their sizes depend on the training rows
            if prefix + name in state_dict:
                self._buffers[name] = buffer.new_empty(state_dict[prefix + name].shape)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _inputs(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        """float32 inputs, on the device that computes with them in float64."""
        if x_num.device.type not in ("cpu", "cuda"):
            x_num, x_cat = x_num.cpu(), x_cat.cpu()
        x = torch.zeros(len(x_num), len(self.metric), device=x_num.device)
        column = x_num.shape[1]
        x[:, :column] = x_num
        for codes, size in zip(x_cat.unbind(1), self.sizes, strict=True):
            known = codes.nonzero()[:, 0]
            x[known, column - 1 + codes[known]] = 1
            column += size - 1
        return x

    def _identity(self, device: torch.device) -> Tensor:
        ones = torch.ones(len(self.metric), dtype=torch.float64, device=device)
        return ones if self.metric.ndim == 1 else torch.diag(ones)

    def _scale(
        self, z: Tensor, weight: Tensor, metric: Tensor, generator: torch.Generator
    ) -> float:
        rows = torch.randperm(len(z), generator=generator)[:_DISTANCE_ROWS].to(z.device)
        z = z[rows]
        length = float(distances(z, z.new_zeros(1, z.shape[1]), metric).square().mean().sqrt())
        return typical_distance(distances(z, z, metric), weight[rows], length)

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        x = self._inputs(x_num, x_cat)
        # In two steps: torch 2.14 copies MPS float32 to CPU float64 wrongly in one.
        z, metric = self.centers.to(x.device).double(), self.metric.to(x.device).double()
        coef = self.coefficients.to(x.device).double().sum(0)
        out = evaluate(x, z, coef, metric, float(self.bandwidth), self.exponent)
        out += self.offset.to(x.device)
        if self.transform_name != "identity":
            out = soft_logits(out, self.calibration.to(x.device).double())
        return out.float().to(x_num.device)

    # ------------------------------------------------------------------ the fit

    @torch.no_grad()
    def solve(self, train: TabularData, generator: torch.Generator) -> None:
        """Fit to the encoded targets in ``train.y``; rows without weight do not exist."""
        kept = slice(None) if train.weight is None else train.weight > 0
        x = self._inputs(train.x_num[kept], train.x_cat[kept])
        if len(x) < 10:
            raise ValueError("model='xrfm' needs at least 10 rows with a positive weight")
        truth = train.y[kept].to(x.device)
        if self.transform_name == "softmax" and not truth.is_floating_point():
            truth = F.one_hot(truth, self.out_dim)
        truth = truth.double().reshape(len(x), self.out_dim)
        # Only the ratios of weights count, as in the loss of the trained models.
        weight = (torch.ones(len(x), dtype=torch.float64, device=x.device)
                  if train.weight is None else train.weight[kept].to(x.device).double())
        weight = weight / weight.mean()

        if (len(self.bandwidths), len(self.ridges), self.n_rounds, self.transform_name) == (
                1, 1, 0, "identity"):  # nothing to choose and nothing to calibrate
            factor, path, ridge = self.bandwidths[0], [], self.ridges[0]
            clean, held, guess = None, torch.arange(0), None
        else:
            factor, path, ridge, clean, held, guess = self._select(x, truth, weight, generator)

        # More rows shrink the predictions less. Where the selection left some out, the
        # held-out rows are predicted again, by coefficients of the final size without them.
        ridges = self.ridges if _RIDGE_AT_FULL_SIZE else (ridge,)
        again = len(x) - len(held) > self.selection_rows and (
            self.transform_name != "identity" or len(ridges) > 1)
        rest = torch.ones(len(x), dtype=torch.bool, device=x.device)
        rest[held] = not again
        level = weight[rest] @ truth[rest] / weight[rest].sum()
        y = truth - level
        shift = weight @ y / len(x)  # what the held-out rows add to the level
        self.offset = (level + shift).to(self.offset)

        z, y_z, w_z = x, y - shift, weight
        if len(x) > self.max_centers:  # the metric learns from these rows: only from the rest
            rows = rest.nonzero()[:, 0]
            order = self._spread(truth[rows], generator).to(x.device)
            rows = _thin(rows[order], self.max_centers)
            z, y_z, w_z = x[rows], y[rows], weight[rows]
        z = z.double()
        metric = self._identity(x.device)
        if _METRIC_OF_SELECTION and path and len(x) - len(held) > self.selection_rows:
            metric, path = clean, []
        for path_ridge in path:
            bandwidth = factor * self._scale(z, w_z, metric, generator)
            coef = solve_dense(z, y_z, path_ridge / w_z, metric, bandwidth, self.exponent)
            found = gradient_metric(z, z, coef, w_z, metric, bandwidth, self.exponent)
            if found is None:
                break
            metric = found
        # Rounded to what a prediction will read, before the coefficients depend on them.
        self.metric = metric.to(self.metric)
        metric = self.metric.to(x.device).double()
        bandwidth = factor * self._scale(z, w_z, metric, generator)
        self.bandwidth = torch.full_like(self.bandwidth, bandwidth)
        setting = (metric, float(self.bandwidth), self.exponent)

        def score(
            centers: Tensor, fit: Callable[[float], Tensor], setting: tuple[Tensor, float, float]
        ) -> tuple[float, Tensor]:
            found = [(r, evaluate(x[held], centers, fit(r), *setting) + level) for r in ridges]
            return min(found, key=lambda pair: squared_error(pair[1], truth[held], weight[held]))

        if len(z) == len(x):
            if again:  # the final metric has seen the held-out rows, the selected one has not
                width = factor * self._scale(z[rest], weight[rest], clean, generator)
                unseen = (clean, width, self.exponent)
                ridge, guess = score(z[rest], lambda r: solve_dense(
                    z[rest], y[rest], r / weight[rest], *unseen), unseen)
            coef = solve_dense(z, y_z, ridge / weight, *setting)
        else:  # least squares over all rows with the landmarks as centers
            normal = kernel(distances(z, z, metric), *setting[1:]).mul_(ridge)
            size = max(1, BLOCK // len(z))
            target, ones = torch.zeros_like(y_z), torch.zeros_like(y_z[:, 0])

            def add(rows: Tensor) -> None:
                for part in rows.split(size):
                    gram = kernel(distances(x[part].double(), z, metric), *setting[1:])
                    target.add_(gram.T @ (weight[part, None] * y[part]))
                    ones.add_(gram.T @ weight[part])
                    gram *= weight[part, None].sqrt()
                    normal.addmm_(gram.T, gram)

            def fit(new: float) -> Tensor:
                nonlocal ridge
                if new != ridge:
                    for rows, block in zip(z.split(size), normal.split(size), strict=True):
                        block += kernel(distances(rows, z, metric), *setting[1:]) * (new - ridge)
                    ridge = new
                return solve_kept(normal, target)

            add(rest.nonzero()[:, 0])
            best = ridge
            if again:
                best, guess = score(z, fit, setting)
                add(held)
                target -= ones[:, None] * shift
            coef = fit(best)
        if self.transform_name != "identity":
            theta = calibrate(guess, truth[held], weight[held])
            self.calibration = theta.to(self.calibration)
        self.centers = z.to(self.centers)
        high = coef.float()
        self.coefficients = torch.stack([high, (coef - high).float()]).to(self.coefficients)

    def _spread(self, y: Tensor, generator: torch.Generator) -> Tensor:
        """Random row order that roughly follows the target: every k-th row is a balanced
        sample, and another one for another seed."""
        order = torch.randperm(len(y), generator=generator)
        key = y.argmax(1) if self.transform_name == "softmax" else y[:, 0]
        order = order[key.cpu()[order].argsort(stable=True)]
        jitter = 10 * torch.rand(len(y), generator=generator)
        return order[(torch.arange(len(y)) + jitter).argsort()]

    def _select(
        self, x: Tensor, y: Tensor, weight: Tensor, generator: torch.Generator
    ) -> tuple[float, list[float], float, Tensor, Tensor, Tensor]:
        """Bandwidth factor, the ridge of each metric update and the final ridge with the
        least squared error on held-out rows, the metric that was reached there, these
        rows, and what was predicted for them."""
        order = self._spread(y, generator)
        held = torch.arange(len(order)) % 5 == 2
        test = _thin(order[held], _SCORED_ROWS).to(x.device)
        rows = _thin(order[~held], self.selection_rows).to(x.device)
        z, w_z = x[rows].double(), weight[rows]
        level = w_z @ y[rows] / w_z.sum()
        x_test, y_test, w_test = x[test].double(), y[test] - level, weight[test]
        y_z = y[rows] - level

        tried, best, best_guess = [], (math.inf,), None
        for factor in self.bandwidths:
            metric, path = self._identity(x.device), []
            for step in range(self.n_rounds + 1):
                bandwidth = factor * self._scale(z, w_z, metric, generator)
                gram = kernel(distances(z, z, metric), bandwidth, self.exponent)
                cross = kernel(distances(x_test, z, metric), bandwidth, self.exponent)
                least = math.inf
                for ridge in self.ridges:
                    coef = solve_spd(lambda k=gram, r=ridge / w_z: _with_ridge(k, r), y_z)
                    guess = cross @ coef
                    error = squared_error(guess, y_test, w_test)
                    tried.append([factor, step, ridge, error])
                    if error < least:  # the gradients of this fit make the next metric
                        least, leader, path_ridge = error, coef, ridge
                    if error < best[0]:
                        best, best_guess = (error, factor, path.copy(), ridge, metric), guess
                path.append(path_ridge)
                if step < self.n_rounds:
                    metric = gradient_metric(z, z, leader, w_z, metric, bandwidth, self.exponent)
                    if metric is None:  # a constant fit has no direction to learn
                        break
        self.search = torch.tensor(tried).to(self.search)
        return *best[1:], test, best_guess + level
