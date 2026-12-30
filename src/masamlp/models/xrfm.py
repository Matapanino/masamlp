"""Kernel regression with a learned metric: one dense leaf of xRFM.

The recursive feature machine (Radhakrishnan et al. 2022, arXiv:2212.13881) and xRFM
(Beaglehole et al. 2025, arXiv:2508.10053) alternate two steps: solve a kernel
regression, then stretch the input space along the directions in which the solution
changes most (the average outer product of its gradients). Nothing here is trained by
gradient steps: ``solved = True`` makes the trainer call :meth:`TabularXRFM.solve` once.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from masamlp.core.metrics import NonFiniteError
from masamlp.data.dataset import TabularData

# metric="auto" also tries the full matrix up to this many inputs. With more of them and a
# diagonal metric, categories stay codes: their 0/1 inputs are not written out for all rows.
FULL_METRIC_WIDTH = 256
_DENSE_LEVELS = 100
_DENSE_ENTRIES = 8_000_000  # 64 MB in float64
# Entries of a kernel matrix held at once by a prediction or the normal equations (float64).
BLOCK = 2**24
_COLUMNS = 1024  # of the normal equations that are computed at once
# Rows that suffice for the median distance and for scoring a setting.
_DISTANCE_ROWS, _SCORED_ROWS = 500, 10_000
# Held-out rows with which classes choose their settings by the log loss: with fewer, the
# map to probabilities, fitted to the same rows, would fit them too closely.
_LOG_LOSS_ROWS = 1000
_NO_SOLUTION = "model='xrfm' found no finite solution; try larger ridges"


def distances(x: Tensor, z: Tensor, metric: Tensor, sizes: Sequence[int] = ()) -> Tensor:
    """``sqrt((x - z)' M (x - z))`` for all pairs; a 1-D ``metric`` is a diagonal one. Then
    the last columns may be codes: each stands for ``size - 1`` 0/1 inputs, code 0 for none."""
    (x, codes_x), (z, codes_z) = (_with_codes(rows, sizes) for rows in (x, z))
    metric, *factors = metric.split([metric.shape[-1] - sum(sizes) + len(sizes),
                                     *(size - 1 for size in sizes)], dim=-1)

    def stretch(rows: Tensor) -> Tensor:
        return rows * metric if metric.ndim == 1 else rows @ metric

    stretched = stretch(z)
    squared = (x @ stretched.T).mul_(-2)
    squared.add_((stretch(x) * x).sum(1, keepdim=True)).add_((stretched * z).sum(1))
    size = max(1, BLOCK // len(z))
    width = min(sum(n for n in sizes if n <= _DENSE_LEVELS),
                _DENSE_ENTRIES // (len(x) + len(z)) - 1)
    used = 0
    if width > 0:
        hot, cost = x.new_zeros(len(x), width), z.new_empty(len(z), width)
    for factor, of_x, of_z in zip(factors, codes_x, codes_z, strict=True):
        factor = F.pad(factor, (1, 0))
        if (n := len(factor)) <= min(width, _DENSE_LEVELS):
            if used + n > width:
                squared.addmm_(hot[:, :used], cost[:, :used].T)
                hot.zero_()
                used = 0
            # One column per code (including unknown). Equal codes cost exactly zero.
            part = slice(used, used + n)
            hot[:, part].scatter_(1, of_x[:, None], 1)
            torch.add(factor[of_z, None], factor, out=cost[:, part])
            cost[:, part].scatter_(1, of_z[:, None], 0)
            used += n
            continue
        own = factor[of_x]
        squared.add_(own[:, None]).add_(factor[of_z])
        for part, code, twice in zip(
            squared.split(size), of_x.split(size), (2 * own).split(size), strict=True
        ):
            part.sub_((code[:, None] == of_z) * twice[:, None])
    if used:
        squared.addmm_(hot[:, :used], cost[:, :used].T)
    return squared.clamp_min_(0).sqrt_()


def _with_codes(rows: Tensor, sizes: Sequence[int]) -> tuple[Tensor, tuple[Tensor, ...]]:
    numbers, codes = rows.tensor_split([rows.shape[1] - len(sizes)], dim=1)
    return numbers, codes.long().unbind(1)


def kernel(distance: Tensor, bandwidth: float, exponent: float) -> Tensor:
    """``exp(-(distance / bandwidth) ** exponent)``, written over ``distance``."""
    distance.div_(bandwidth)
    if exponent != 1:
        distance.pow_(exponent)
    return distance.neg_().exp_()


def evaluate(
    x: Tensor, z: Tensor, coef: Tensor, metric: Tensor, bandwidth: float, exponent: float,
    sizes: Sequence[int] = (),
) -> Tensor:
    """``kernel(x, z) @ coef``, in blocks of rows."""
    return torch.cat([
        kernel(distances(rows.double(), z, metric, sizes), bandwidth, exponent) @ coef
        for rows in x.split(max(1, BLOCK // max(1, len(z))))
    ])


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
    exponent: float, sizes: Sequence[int] = (),
) -> Tensor | None:
    """Weighted sum over the rows ``x`` of the outer products of the gradients of
    ``kernel(x, z) @ coef`` (of their squares for a diagonal metric), divided by its
    largest entry. ``None`` for a constant fit."""
    if not metric.numel():  # only category columns with no observed level
        return None
    total = torch.zeros_like(metric)
    size = max(1, BLOCK // max(len(z), len(metric)))
    numbers_z, codes_z = _with_codes(z, sizes)
    for rows, w in zip(x.split(size), weight.split(size), strict=True):
        distance = distances(rows, z, metric, sizes)
        alike = distance < 1e-6 * bandwidth  # no direction, and its slope may be infinite
        slope = distance.pow(exponent - 2).mul_(kernel(distance, bandwidth, exponent))
        slope[alike] = 0
        numbers, codes = _with_codes(rows, sizes)
        for column in coef.T:
            level = (slope @ column)[:, None]
            gradient = level * numbers - slope @ (column[:, None] * numbers_z)
            if codes:  # of the 0/1 inputs, a row changes only the one of its own code
                limit = min(_DENSE_LEVELS, _DENSE_ENTRIES // len(z))
                each = slope * column if max(sizes) > limit else None
                parts = [gradient]
                for own, of_z, count in zip(codes, codes_z, sizes, strict=True):
                    if count <= limit:
                        change = (slope @ z.new_zeros(len(z), count).scatter_(
                            1, of_z[:, None], column[:, None])).neg_()
                    else:
                        change = z.new_zeros(len(rows), count).index_add_(1, of_z, each, alpha=-1)
                    parts.append(change.scatter_add_(1, own[:, None], level)[:, 1:])
                gradient = torch.cat(parts, dim=1)
                del parts, change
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
    raise NonFiniteError(_NO_SOLUTION)


def solve_kept(matrix: Tensor, target: Tensor) -> Tensor:
    """:func:`solve_spd` for a ``matrix`` that is needed again. What is above its diagonal is
    never read, but overwritten."""
    diagonal = matrix.diagonal().clone()

    def restore() -> Tensor:
        matrix.diagonal().copy_(diagonal)
        return matrix

    solution = solve_spd(restore, target, _factor_below)
    restore()
    return solution


def add_square(matrix: Tensor, gram: Tensor) -> None:
    """Add ``gram.T @ gram`` to a ``matrix`` for :func:`solve_kept`, but hardly anything above
    its diagonal, which saves half of the work."""
    for start in range(0, len(matrix), _COLUMNS):
        part = gram[:, start : start + _COLUMNS]
        matrix[start:, start : start + _COLUMNS].addmm_(gram[:, start:].T, part)


def solve_refined(matrix: Tensor, target: Tensor) -> Tensor | None:
    """Solve a positive definite system with a factor in single precision, which takes half
    the time. It is a guess that conjugate gradients then correct in double precision, in
    two to four steps. ``None`` if the matrix is too close to a singular one for that."""
    lower = matrix.mT.float()
    if not _factor(lower):
        return None

    def rough(rest: Tensor) -> Tensor:
        half = torch.linalg.solve_triangular(lower, rest.float(), upper=False)
        return torch.linalg.solve_triangular(lower.mT, half, upper=True).double()

    size = target.abs().amax(0)  # float32 holds no 1e39
    size[size == 0] = 1
    rest = target / size
    goal = 1e-10 * rest.norm(dim=0)
    solution, step, before = torch.zeros_like(rest), torch.zeros_like(rest), 1.0
    for _ in range(12):
        if (rest.norm(dim=0) <= goal).all():
            return solution * size
        guess = rough(rest)
        now = (rest * guess).sum(0)
        step = guess + now / before * step
        along = matrix @ step
        # A column that has arrived, with zeros, stays where it is.
        length = torch.where(now > 0, now / (step * along).sum(0), 0)
        solution += length * step
        rest -= length * along
        before = torch.where(now > 0, now, 1)
    return None


def solve(system: Callable[[], Tensor], target: Tensor) -> Tensor:
    """Solve the positive semi-definite system that ``system`` builds."""
    solution = solve_refined(system(), target)
    return solve_spd(system, target) if solution is None else solution


def solve_dense(
    z: Tensor, y: Tensor, ridge: Tensor, metric: Tensor, bandwidth: float, exponent: float,
    sizes: Sequence[int] = (),
) -> Tensor:
    """Coefficients of the kernel regression with one ``ridge`` per row."""

    def system() -> Tensor:
        gram = kernel(distances(z, z, metric, sizes), bandwidth, exponent)
        gram.diagonal().add_(ridge)
        return gram

    return solve(system, y)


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


def log_losses(share: Tensor, y: Tensor, theta: Tensor) -> Tensor:
    """The log loss of every row for the classes or class shares ``y``."""
    out = soft_logits(share, theta)
    if out.shape[1] == 1:
        return F.binary_cross_entropy_with_logits(out, y, reduction="none")[:, 0]
    return -(y * out.log_softmax(1)).sum(1)


def calibrate(share: Tensor, y: Tensor, weight: Tensor) -> Tensor:
    """The ``theta`` of :func:`soft_logits` with the least log loss; one row's worth of
    pull towards unchanged shares decides where the rows do not."""
    start = share.new_zeros(2 + max(2, share.shape[1]))
    start[1] = math.log(0.05)
    theta = nn.Parameter(start.clone())
    optimizer = torch.optim.LBFGS([theta], max_iter=200, line_search_fn="strong_wolfe")

    def loss() -> Tensor:
        optimizer.zero_grad()
        rows = log_losses(share, y, theta)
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


def _or_inf(errors: Tensor) -> Tensor:
    """An error that is no number never wins; a minimum over it would be no number."""
    return errors.nan_to_num(nan=math.inf, posinf=math.inf)


def _thin(rows: Tensor, size: int) -> Tensor:
    """``size`` of the rows, evenly spaced."""
    return rows if len(rows) <= size else rows[torch.arange(size) * len(rows) // size]


class TabularXRFM(nn.Module):
    """``f(x) = offset + sum_i coef_i exp(-(|x - z_i|_M / L)^p)``, one-hot categories.

    One path of up to ``n_rounds`` metric updates is followed per bandwidth on at most
    ``selection_rows`` rows, or two, with a full and with a diagonal metric. Held-out
    training rows choose the path, the round and the ridge, and the path up to there is
    then repeated on all rows. Classes are fitted
    as 0/1 targets, and the same held-out rows fit the map from there to logits, as
    predicted by a solution of the final size if that has more rows.

    With more than 1.5 times ``screen_rows`` to select on, first choose the scaler and
    bandwidth on ``screen_rows`` of them, then search again for that pair on all.

    To skip the search, give ``settings`` with a ``bandwidth`` factor, a ``metric``
    ("full" or "diag"), a ``path`` of ridges for the updates and a final ``ridge``.
    These replace ``bandwidths``, ``metric``, ``n_rounds`` and ``ridges``. Use one scaler.
    """

    embedding_kind = "tokens"  # the raw codes; no trainable embedding is built
    solved = True
    verbose = False
    scalers: tuple[str, ...] = ()  # only while training on several blocks
    settings: dict | None = None
    screen_rows: int | None = None  # also for older pickles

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
        screen_rows: int | None = 2000,
        max_centers: int = 10_000,
        settings: dict | None = None,
    ) -> None:
        super().__init__()
        self.start = metric
        n_num, self.sizes = embedding_config["n_num"], embedding_config["cat_cardinalities"]
        unused = sorted(key for key, value in embedding_config.items()
                        if value is not None and key not in ("n_num", "cat_cardinalities"))
        if unused:
            raise ValueError(f"model='xrfm' embeds no columns; {unused} do not apply")
        if settings is not None:
            if (not isinstance(settings, dict)
                    or settings.keys() != {"bandwidth", "metric", "path", "ridge"}
                    or not isinstance(settings["metric"], str)
                    or settings["metric"] not in ("full", "diag")
                    or not isinstance(settings["path"], (list, tuple))
                    or not np.isscalar(settings["bandwidth"])
                    or not np.isscalar(settings["ridge"])):
                raise ValueError("settings needs a bandwidth, metric ('full' or 'diag'), "
                                 "path (a list of ridges) and ridge")
            metric = settings["metric"]
            self.bandwidths = _numbers("settings bandwidth", settings["bandwidth"], "positive")
            path = settings["path"]
            updates = _numbers("settings path", path, "non-negative") if path else ()
            self.ridges = updates + _numbers("settings ridge", settings["ridge"], "non-negative")
            n_rounds = len(updates)
            self.settings = dict(bandwidth=self.bandwidths[0], metric=metric,
                                 path=list(updates), ridge=self.ridges[-1])
            if metric == "diag" and n_rounds and self.start != "diag":
                metric = "auto"  # there the first update starts from a full identity
        else:
            if metric not in ("auto", "full", "diag"):
                raise ValueError(f"metric must be 'auto', 'full' or 'diag', got {metric!r}")
            self.bandwidths = _numbers("bandwidths", bandwidths, "positive")
            self.ridges = _numbers("ridges", ridges, "non-negative")
        if not 0 < exponent <= 2:
            raise ValueError(f"exponent must be in (0, 2], got {exponent!r}")
        for name, value, least in (("n_rounds", n_rounds, 0), ("max_centers", max_centers, 1),
                                   ("selection_rows", selection_rows, 10),
                                   ("screen_rows", screen_rows, 10)):
            if name == "screen_rows" and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < least:
                raise ValueError(f"{name} must be an int of at least {least}, got {value!r}")
        self.out_dim, self.transform_name = out_dim, transform_name
        self.n_rounds, self.exponent = n_rounds, float(exponent)
        self.selection_rows, self.max_centers = selection_rows, max_centers
        self.screen_rows = screen_rows
        # Code 0 stands for unknown and missing categories: zeros in every column.
        width = n_num + sum(size - 1 for size in self.sizes)
        self.both = metric == "auto" and width <= FULL_METRIC_WIDTH
        full = metric == "full" or self.both
        self.codes = () if full or width <= FULL_METRIC_WIDTH else tuple(self.sizes)
        self.register_buffer("metric", torch.eye(width) if full else torch.ones(width))
        self.register_buffer("bandwidth", torch.ones(()))
        self.register_buffer("centers", torch.zeros(0, width - sum(self.codes)
                                                    + 2 * len(self.codes)))
        # A float64 as the sum of two float32: MPS cannot hold the former, and with a
        # tiny ridge the coefficients of similar rows are huge and cancel.
        self.register_buffer("coefficients", torch.zeros(2, 0, out_dim))
        self.register_buffer("offset", torch.zeros(out_dim))
        # See soft_logits.
        self.register_buffer("calibration", torch.zeros(2 + max(2, out_dim)))
        # What was tried: bandwidth factor, whether the metric is a full one, round, ridge,
        # held-out squared error or log loss.
        self.register_buffer("search", torch.zeros(0, 5))
        # What was chosen: whether the metric is a full one, then the positions of the
        # bandwidth, of the ridge of each update and of the final ridge. The errors in
        # ``search`` are rounded and can tie.
        self.register_buffer("choice", torch.zeros(0, dtype=torch.int64))

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:
        state_dict.setdefault(prefix + "choice", self.choice[:0])  # saved before 0.22
        for name, buffer in self._buffers.items():  # their sizes depend on the training rows
            if prefix + name in state_dict:
                self._buffers[name] = buffer.new_empty(state_dict[prefix + name].shape)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _inputs(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        """float32 inputs, on the device that computes with them in float64."""
        if x_num.device.type not in ("cpu", "cuda"):
            x_num, x_cat = x_num.cpu(), x_cat.cpu()
        if self.codes:
            return torch.cat([x_num.float(), x_cat.float()], dim=1)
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

    def _scale(self, z: Tensor, weight: Tensor, metric: Tensor, some: Tensor) -> float:
        """The typical distance between the rows ``some`` of ``z``."""
        z = z[some]
        origin = z.new_zeros(1, z.shape[1])
        length = float(distances(z, origin, metric, self.codes).square().mean().sqrt())
        return typical_distance(distances(z, z, metric, self.codes), weight[some], length)

    def scaler_index(self) -> int:
        """The first block with the lowest recorded error, also after a checkpoint."""
        search = self.search.cpu()
        return int(search[_or_inf(search[:, -1]).argmin(), 0])

    def refit_params(self) -> dict:
        """The arguments that repeat this fit on other rows, without a search."""
        if self._plain():  # with settings, the generator would draw other centers
            return dict(metric="diag", n_rounds=0, bandwidths=self.bandwidths,
                        ridges=self.ridges, settings=None)
        settings = self.settings
        if settings is None:
            choice = getattr(self, "choice", ())  # an old pickle has no such buffer
            if not len(choice):
                raise ValueError(
                    "this xRFM was saved by masamlp before 0.22, which did not keep the "
                    "settings that it chose; fit it again before refit"
                )
            full, factor, *path, ridge = choice.tolist()
            settings = dict(bandwidth=self.bandwidths[factor], metric="full" if full else "diag",
                            path=[self.ridges[i] for i in path], ridge=self.ridges[ridge])
        return dict(metric=self.start, settings=settings)

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        if self.scalers:  # evaluation during fit
            x_num = x_num.chunk(len(self.scalers), dim=1)[self.scaler_index()]
        x = self._inputs(x_num, x_cat)
        # In two steps: torch 2.14 copies MPS float32 to CPU float64 wrongly in one.
        z, metric = self.centers.to(x.device).double(), self.metric.to(x.device).double()
        coef = self.coefficients.to(x.device).double().sum(0)
        out = evaluate(x, z, coef, metric, float(self.bandwidth), self.exponent, self.codes)
        out += self.offset.to(x.device)
        if self.transform_name != "identity":
            out = soft_logits(out, self.calibration.to(x.device).double())
        return out.float().to(x_num.device)

    # ------------------------------------------------------------------ the fit

    def _plain(self) -> bool:
        return self.settings is None and (
            len(self.bandwidths), len(self.ridges), self.n_rounds, self.transform_name
        ) == (1, 1, 0, "identity")

    @torch.no_grad()
    def solve(self, train: TabularData, generator: torch.Generator) -> None:
        """Fit to the encoded targets in ``train.y``; rows without weight do not exist."""
        if self.settings is not None and self.scalers:
            raise ValueError("fixed xRFM settings need one numeric_scaler")
        kept = slice(None) if train.weight is None else train.weight > 0
        blocks = train.x_num.chunk(len(self.scalers) or 1, dim=1)
        cat = train.x_cat[kept]
        x = self._inputs(blocks[0][kept], cat)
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

        plain = self._plain()
        if plain and not self.scalers:
            factor, path, ridge = self.bandwidths[0], [], self.ridges[0]
            clean, held, guess = self._identity(x.device), torch.arange(0), None
        else:
            # Draw the split and distance sample once. A fixed regression fit would
            # skip selection, so leave its generator untouched for the final fit.
            draw = generator.clone_state() if plain else generator
            order = self._spread(truth, draw)
            held_out = torch.arange(len(order)) % 5 == 2
            test = _thin(order[held_out], _SCORED_ROWS).to(x.device)
            rows = _thin(order[~held_out], self.selection_rows).to(x.device)
            indices = [i for i, block in enumerate(blocks)
                       if not i or not torch.equal(block, blocks[0])]
            candidates = ((i, self._inputs(blocks[i][kept], cat) if i else x) for i in indices)
            if self.settings is not None:
                choice = self._replay(x, truth, weight, rows, test, self._some(rows, draw))
            elif (self.screen_rows is not None and 3 * self.screen_rows < 2 * len(rows)
                  and (len(indices) > 1 or len(set(self.bandwidths)) > 1)):
                small = _thin(rows, self.screen_rows)
                sample = self._some(small, draw.clone_state())
                some = self._some(rows, draw)
                i, x, choice = self._choose(candidates, truth, weight, small, test, sample,
                                            stage="stage 1 ")
                first = self.search
                try:
                    _, _, choice = self._choose([(i, x)], truth, weight, rows, test, some,
                                                bandwidths=(choice[0],), stage="stage 2 ")
                except NonFiniteError:
                    self.search = first
                    if self.verbose:
                        print("stage 2: no finite solution, using stage 1", flush=True)
            else:
                _, x, choice = self._choose(candidates, truth, weight, rows, test,
                                            self._some(rows, draw))
            factor, path, ridge, clean, held, guess = choice
            if self.scalers and self.verbose:
                print(f"numeric_scaler: {self.scalers[self.scaler_index()]}", flush=True)
            self.metric = clean.to(self.metric)  # full or diagonal
            self.choice = self.choice.new_tensor([
                len(path) > 0 and clean.ndim == 2,  # without an update both are the same
                self.bandwidths.index(factor), *map(self.ridges.index, [*path, ridge]),
            ])

        # More rows shrink the predictions less. Where the selection left some out, the
        # held-out rows are predicted again, by coefficients of the final size without them.
        again = self.transform_name != "identity" and len(x) - len(held) > self.selection_rows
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
        some = self._some(z, generator)
        metric = self._identity(x.device)
        for path_ridge in path:
            bandwidth = factor * self._scale(z, w_z, metric, some)
            now = (metric, bandwidth, self.exponent, self.codes)
            found = gradient_metric(z, z, solve_dense(z, y_z, path_ridge / w_z, *now), w_z, *now)
            if found is None:
                break
            metric = found
        # Rounded to what a prediction will read, before the coefficients depend on them.
        self.metric = metric.to(self.metric)
        metric = self.metric.to(x.device).double()
        bandwidth = factor * self._scale(z, w_z, metric, some)
        self.bandwidth = torch.full_like(self.bandwidth, bandwidth)
        setting = (metric, float(self.bandwidth), self.exponent, self.codes)

        if len(z) == len(x):
            if again:  # the final metric has seen the held-out rows, the selected one has not
                near, w_near = z[rest], weight[rest]
                width = factor * self._scale(near, w_near, clean, self._some(near, generator))
                unseen = (clean, width, self.exponent, self.codes)
                coef = solve_dense(near, y[rest], ridge / w_near, *unseen)
                guess = evaluate(x[held], near, coef, *unseen) + level
            coef = solve_dense(z, y_z, ridge / weight, *setting)
        else:  # least squares over all rows with the landmarks as centers
            shape = setting[1:3]
            normal = kernel(distances(z, z, metric, self.codes), *shape).mul_(ridge)
            size = max(1, BLOCK // len(z))
            target, ones = torch.zeros_like(y_z), torch.zeros_like(y_z[:, 0])

            def add(rows: Tensor) -> None:
                for part in rows.split(size):
                    gram = kernel(distances(x[part].double(), z, metric, self.codes), *shape)
                    target.add_(gram.T @ (weight[part, None] * y[part]))
                    ones.add_(gram.T @ weight[part])
                    add_square(normal, gram.mul_(weight[part, None].sqrt()))

            add(rest.nonzero()[:, 0])
            if again:
                guess = evaluate(x[held], z, solve_kept(normal, target), *setting) + level
                add(held)
                target -= ones[:, None] * shift
            coef = solve_kept(normal, target)
        if self.transform_name != "identity":
            theta = calibrate(guess, truth[held], weight[held])
            self.calibration = theta.to(self.calibration)
        self.centers = z.to(self.centers)
        high = coef.float()
        self.coefficients = torch.stack([high, (coef - high).float()]).to(self.coefficients)

    def _some(self, z: Tensor, generator: torch.Generator) -> Tensor:
        return torch.randperm(len(z), generator=generator)[:_DISTANCE_ROWS].to(z.device)

    def _spread(self, y: Tensor, generator: torch.Generator) -> Tensor:
        """Random row order that roughly follows the target: every k-th row is a balanced
        sample, and another one for another seed."""
        order = torch.randperm(len(y), generator=generator)
        key = y.argmax(1) if self.transform_name == "softmax" else y[:, 0]
        order = order[key.cpu()[order].argsort(stable=True)]
        jitter = 10 * torch.rand(len(y), generator=generator)
        return order[(torch.arange(len(y)) + jitter).argsort()]

    def _replay(
        self, x: Tensor, y: Tensor, weight: Tensor, rows: Tensor, test: Tensor, some: Tensor
    ) -> tuple[float, list[float], float, Tensor, Tensor, Tensor]:
        """Only the winning path, on the same split, for calibration."""
        factor, path, ridge = self.bandwidths[0], list(self.ridges[:-1]), self.ridges[-1]
        z, w_z = x[rows].double(), weight[rows]
        level = w_z @ y[rows] / w_z.sum()
        y_z = y[rows] - level
        metric = self._identity(x.device)
        for i, reg in enumerate(self.ridges):
            width = factor * self._scale(z, w_z, metric, some)
            now = (metric, width, self.exponent, self.codes)
            coef = solve_dense(z, y_z, reg / w_z, *now)
            if i == len(path):
                break
            found = gradient_metric(z, z, coef, w_z, *now)
            if found is not None:  # a constant fit has no direction to learn
                metric = found
            if self.both and i == 0:
                metric = metric.diagonal().clone()
        guess = kernel(distances(x[test].double(), z, metric, self.codes), width,
                       self.exponent) @ coef
        error = squared_error(guess, y[test] - level, weight[test])
        self.search = self.search.new_tensor([[factor, metric.ndim == 2, len(path), ridge, error]])
        return factor, path, ridge, metric, test, guess + level

    def _choose(
        self, candidates: Iterable[tuple[int, Tensor]], y: Tensor, weight: Tensor,
        rows: Tensor, test: Tensor, some: Tensor, **options,
    ) -> tuple[int, Tensor, tuple[float, list[float], float, Tensor, Tensor, Tensor]]:
        """Compare scalers by the recorded errors, as scaler_index does after a checkpoint."""
        searches, best, failure = [], None, None
        for i, x in candidates:
            try:
                choice = self._select(x, y, weight, rows, test, some, **options)
            except NonFiniteError as error:  # another scaler may have a solution
                failure = error
                continue
            if self.scalers:
                index = self.search.new_full((len(self.search), 1), i)
                searches.append(torch.cat([index, self.search], dim=1))
            error = float(_or_inf(self.search[:, -1]).min())
            if best is None or error < best:
                best, chosen = error, (i, x, choice)
        if best is None:
            raise failure
        if self.scalers:
            self.search = torch.cat(searches)
        return chosen

    def _select(
        self, x: Tensor, y: Tensor, weight: Tensor, rows: Tensor, test: Tensor, some: Tensor,
        *, bandwidths: Sequence[float] | None = None, stage: str = "",
    ) -> tuple[float, list[float], float, Tensor, Tensor, Tensor]:
        """Bandwidth factor, the ridge of each metric update and the final ridge with the
        least squared error on held-out rows (for classes and enough of these rows, the least
        log loss after :func:`calibrate`), the metric that was reached there, these rows, and
        what was predicted for them."""
        z, w_z = x[rows].double(), weight[rows]
        level = w_z @ y[rows] / w_z.sum()
        x_test, y_test, w_test = x[test].double(), y[test] - level, weight[test]
        y_z = y[rows] - level
        by_log_loss = self.transform_name != "identity" and len(test) >= _LOG_LOSS_ROWS

        tried, best, best_guess = [], (math.inf,), None
        for factor in self.bandwidths if bandwidths is None else bandwidths:
            todo: list[tuple[Tensor, list[float], float]] = [
                (self._identity(x.device), [], math.inf)
            ]
            while todo:
                metric, path, previous = todo.pop()
                bandwidth = factor * self._scale(z, w_z, metric, some)
                gram, cross = (
                    kernel(distances(rows, z, metric, self.codes), bandwidth, self.exponent)
                    for rows in (z, x_test)
                )
                least = math.inf
                for ridge in self.ridges:
                    coef = solve(lambda k=gram, r=ridge / w_z: _with_ridge(k, r), y_z)
                    guess = cross @ coef
                    if by_log_loss:
                        share, truth = guess + level, y[test]
                        losses = log_losses(share, truth, calibrate(share, truth, w_test))
                        error = float(w_test @ losses / w_test.sum())
                    else:
                        error = squared_error(guess, y_test, w_test)
                    tried.append([factor, metric.ndim == 2, len(path), ridge, error])
                    if error < least:  # the gradients of this fit make the next metric
                        least, leader, path_ridge = error, coef, ridge
                    if error < best[0]:
                        best, best_guess = (error, factor, path, ridge, metric), guess
                if len(path) == self.n_rounds or least >= previous:
                    continue
                found = gradient_metric(
                    z, z, leader, w_z, metric, bandwidth, self.exponent, self.codes)
                if found is None:  # a constant fit has no direction to learn
                    continue
                if self.both and not path:  # the first diagonal metric is that of the full one
                    todo.append((found.diagonal().clone(), [path_ridge], least))
                todo.append((found, [*path, path_ridge], least))
            if self.verbose:
                least = min(row[-1] for row in tried if row[0] == factor)
                name = "log loss" if by_log_loss else "error"
                print(f"{stage}bandwidth {factor:g}: held-out {name} {least:.5f}", flush=True)
        if best_guess is None:  # every error is NaN or infinite
            raise NonFiniteError(_NO_SOLUTION)
        self.search = torch.tensor(tried).to(self.search)
        return *best[1:], test, best_guess + level
