"""model="xrfm": kernel regression with a learned metric, solved instead of trained."""

from __future__ import annotations

import copy
import math
import pickle
import warnings
from itertools import accumulate
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from sklearn.base import clone
from sklearn.metrics import log_loss

import masamlp.core.trainer as trainer_mod
import masamlp.models.xrfm as xrfm
import masamlp.sklearn as sklearn_mod
from masamlp import MasaClassifier, MasaRegressor, RealPackRegressor
from masamlp.core.device import mps_functional
from masamlp.core.metrics import NonFiniteError, make_metric
from masamlp.data.dataset import TabularData
from masamlp.models import _MODEL_REGISTRY, build_model, register_model
from masamlp.presets import xrfm_params

SCALERS = ("standard", "midrank")
REFERENCE = Path(__file__).parent / "fixtures" / "xrfm_0.4.5.npz"
# One setting and no metric update: plain kernel regression, nothing to select.
PLAIN = {"n_rounds": 0, "bandwidths": [1.0], "ridges": [0.01]}
SMALL = {"n_rounds": 2, "bandwidths": [1.0, 3.0], "ridges": [1e-3, 1e-1]}


def _normal(*shape, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).normal(size=shape))


def _module(x, y, weight=None, *, transform="identity", out_dim=None, seed=0, cat=None,
            sizes=(), **params):
    """A solved module without the estimator around it."""
    cat = torch.zeros(len(x), 0, dtype=torch.int64) if cat is None else cat
    model = build_model("xrfm", {"transform_name": transform, **params}, n_num=x.shape[1],
                        cat_cardinalities=list(sizes), out_dim=out_dim or y.shape[1])
    model.solve(TabularData(x.float(), cat, y, weight), torch.Generator().manual_seed(seed))
    return model


def _raw(model, x):
    return model(x.float(), torch.zeros(len(x), 0, dtype=torch.int64))


def _est(cls=MasaRegressor, params=SMALL, **kwargs):
    return cls(**{**xrfm_params(), "numeric_scaler": "standard",
                  "model_params": params, "device": "cpu", "random_state": 0,
                  **kwargs})


def _factors(model):
    """How much the metric stretches along each input."""
    return model.metric if model.metric.ndim == 1 else model.metric.diagonal()


def _peak_bytes(work):
    """The most that the tensors made by ``work`` held at once."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True) as profile:
        work()
    events = [event for event in profile.profiler.kineto_results.events()
              if event.name() == "[memory]"]
    return max(accumulate(e.nbytes() for e in sorted(events, key=lambda e: e.start_ns())))


@pytest.fixture
def table():
    """Two of 20 columns matter."""
    x = np.random.default_rng(1).normal(size=(700, 20)).astype("float32")
    y = x[:, 0] * x[:, 1]
    return x[:500], y[:500], x[500:], y[500:]


# --------------------------------------------------------------------- the mathematics


def test_the_solution_is_the_closed_form():
    x, y, w = _normal(30, 3), _normal(30, 2, seed=1), torch.linspace(0.5, 2, 30).double()
    distances = torch.cdist(x, x)
    gram = torch.exp(-distances / 1.7)
    expected = torch.linalg.inv(gram + torch.diag(0.1 / w)) @ y

    ours = xrfm.kernel(xrfm.distances(x, x, torch.eye(3).double()), 1.7, 1.0)
    torch.testing.assert_close(ours, gram, atol=1e-7, rtol=0)
    solution = xrfm.solve_spd(lambda: ours + torch.diag(0.1 / w), y)
    torch.testing.assert_close(solution, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("exponent", [0.7, 1.0, 1.6, 2.0])
def test_the_metric_is_the_average_gradient_outer_product(full, exponent):
    z, x, coef = _normal(12, 4), _normal(7, 4, seed=1), _normal(12, 3, seed=2)
    w = torch.arange(1, 8)
    root = _normal(4, 4, seed=3)
    metric = root @ root.T if full else root[0] ** 2
    matrix = metric if full else torch.diag(metric)

    def fit(row):
        difference = row - z
        distance = ((difference @ matrix) * difference).sum(1).sqrt()
        return torch.exp(-((distance / 2.0) ** exponent)) @ coef

    gradients = torch.stack([torch.autograd.functional.jacobian(fit, row) for row in x])
    expected = torch.einsum("n,nlj,nlk->jk", w.double(), gradients, gradients)
    expected = expected if full else expected.diagonal()
    found = xrfm.gradient_metric(x, z, coef, w.double(), metric, 2.0, exponent)
    torch.testing.assert_close(found, expected / expected.max(), atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("name, exponent", [("full", 1.0), ("full_p", 1.3), ("diag", 1.0)])
def test_it_repeats_the_official_package(name, exponent):
    """Two metric updates and the final solve of xrfm 0.4.5 with one dense leaf."""
    ref = {k: torch.from_numpy(v) for k, v in np.load(REFERENCE).items()}
    x, y, bandwidth = ref["x"], ref["y"], float(ref["bandwidth"])
    metric = torch.ones(4).double() if name == "diag" else torch.eye(4).double()

    def solve():
        gram = xrfm.kernel(xrfm.distances(x, x, metric), bandwidth, exponent)
        return xrfm.solve_spd(lambda: gram + float(ref["ridge"]) * torch.eye(len(x)), y)

    for step in (1, 2):
        metric = xrfm.gradient_metric(x, x, solve(), torch.ones(len(x)).double(), metric,
                                      bandwidth, exponent)
        torch.testing.assert_close(metric, ref[f"{name}_metric{step}"], atol=1e-6, rtol=0)
    new = xrfm.kernel(xrfm.distances(ref["new"], x, metric), bandwidth, exponent) @ solve()
    torch.testing.assert_close(new, ref[f"{name}_prediction"], atol=1e-5, rtol=0)


@pytest.mark.parametrize("weighted", [True, False])
def test_the_typical_distance_is_a_weighted_median(weighted):
    x = _normal(41, 2)
    counts = torch.randint(1, 4, (41,)) if weighted else torch.ones(41, dtype=torch.int64)
    copies = x.repeat_interleave(counts, 0)
    expected = torch.cdist(copies, copies).flatten().sort().values[(len(copies) ** 2 - 1) // 2]
    found = xrfm.typical_distance(torch.cdist(x, x), counts.double(), 1.0)
    assert found == pytest.approx(float(expected), abs=1e-6)
    # Most rows alike: the mean distance, not zero.
    alike = torch.cat([torch.zeros(9, 2), torch.ones(1, 2)]).double()
    assert xrfm.typical_distance(torch.cdist(alike, alike), torch.ones(10).double(), 1.0) > 0
    # All alike but for rounding: the length of the rows, or 1 where that is zero too.
    rounding, w = torch.full((3, 3), 1e-7).double(), torch.ones(3).double()
    assert xrfm.typical_distance(5e8 * rounding, w, 5e8) == 5e8
    assert xrfm.typical_distance(0 * rounding, w, 0.0) == 1.0


@pytest.mark.parametrize("scale", [1e-8, 1e8])
@pytest.mark.parametrize("metric", ["full", "diag"])
def test_the_unit_of_the_inputs_does_not_matter(table, metric, scale):
    x, y, x_new, y_new = (torch.from_numpy(part).double() for part in table)
    options = {**SMALL, "metric": metric}
    expected = _raw(_module(x, y[:, None], **options), x_new)
    assert ((expected[:, 0] - y_new) ** 2).mean() < 0.5 * y_new.var()
    scaled = _raw(_module(scale * x, y[:, None], **options), scale * x_new)
    torch.testing.assert_close(scaled, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("value", [1e-8, 1.0, 1e8])
def test_a_constant_table_predicts_the_mean(value):
    x, y = torch.full((40, 3), value), torch.arange(40.0).double()[:, None]
    torch.testing.assert_close(_raw(_module(x, y), x[:3]), torch.full((3, 1), 19.5),
                               atol=1.0, rtol=0)


def test_landmarks_approach_the_dense_solution():
    x = _normal(400, 2)
    y = torch.sin(x[:, :1]) + x[:, 1:]
    dense = _raw(_module(x, y, **PLAIN), x)
    same = _raw(_module(x, y, max_centers=400, **PLAIN), x)
    torch.testing.assert_close(dense, same)
    errors = []
    for count in (40, 200, 399):
        model = _module(x, y, max_centers=count, **PLAIN)
        assert len(model.centers) == count
        errors.append(float((_raw(model, x) - dense).abs().mean()))
    assert errors[0] > errors[1] > errors[2]
    assert errors[1] < 0.03 and errors[2] < 0.003


def test_landmarks_use_the_weights_of_all_rows():
    x, w = _normal(300, 2), torch.rand(300, generator=torch.Generator().manual_seed(0))
    y = torch.sin(x[:, :1])
    dense = _raw(_module(x, y, w, **PLAIN), x)
    weighted, unweighted = (_raw(_module(x, y, weight, max_centers=299, **PLAIN), x)
                            for weight in (w, None))
    assert (weighted - dense).abs().mean() < 1e-4 < 3e-4 < (unweighted - dense).abs().mean()


@pytest.mark.parametrize("cls", [MasaRegressor, MasaClassifier])
def test_a_large_table_learns_its_metric_on_the_landmarks(table, cls):
    x, y, x_new, y_new = table
    params = {**SMALL, "selection_rows": 200, "max_centers": 300}
    if cls is MasaClassifier:
        y, y_new = (y > 0).astype(int), (y_new > 0).astype(int)
    est = _est(cls, params, class_weight="balanced") if cls is MasaClassifier else _est(cls, params)
    est.fit(x, y, sample_weight=np.random.default_rng(0).uniform(0.5, 1.5, len(y)))
    assert est.model_.centers.shape == (300, 20)
    assert set(_factors(est.model_).topk(2).indices.tolist()) == {0, 1}
    error = np.mean((est._predict_transformed(x_new) - y_new) ** 2) / np.var(y_new)
    assert error < (0.4 if cls is MasaRegressor else 0.8)  # the sign says less than the value


@pytest.mark.parametrize("max_centers", [1000, 60])
def test_copies_of_a_row_without_a_ridge(max_centers):
    """A singular kernel; contradicting copies get their average."""
    x = _normal(40, 2).repeat(2, 1)
    y = torch.cat([_normal(40, 1, seed=1), _normal(40, 1, seed=2)])
    model = _module(x, y, max_centers=max_centers, **{**PLAIN, "ridges": [0.0]})
    out = _raw(model, x)
    assert torch.isfinite(out).all()
    if max_centers == 1000:
        average = (y[:40] + y[40:]) / 2
        torch.testing.assert_close(out[:40].double(), average, atol=1e-2, rtol=0)


@pytest.mark.parametrize("ridge", [1e-10, 1e-5, 1e-3, 1.0])
def test_single_precision_and_its_corrections_are_the_double_solution(monkeypatch, ridge):
    x = _normal(300, 2)
    x[-30:] = x[:30]  # copies: without the ridge, the matrix is singular
    y = torch.stack([x[:, 0].sin(), torch.zeros(300), 1e200 * x[:, 1], 1e-200 * x[:, 0]], dim=1)
    gram = xrfm.kernel(xrfm.distances(x, x, torch.ones(2).double()), 5.0, 1.0)
    gram.diagonal().add_(ridge)
    exact = torch.linalg.solve(gram, y)
    calls, spd = [], xrfm.solve_spd
    monkeypatch.setattr(xrfm, "solve_spd", lambda *a: calls.append(1) or spd(*a))
    found = xrfm.solve(gram.clone, y)
    assert len(calls) == (ridge == 1e-10)  # float32 takes that matrix for a singular one
    scale = exact.abs().amax(0).clamp_min(1e-300)
    torch.testing.assert_close(found / scale, exact / scale, atol=1e-5, rtol=0)
    assert (found[:, 1] == 0).all()


def test_a_kept_matrix_can_change_and_be_solved_again():
    root = _normal(300, 300)
    matrix, target = root @ root.T, _normal(300, 2, seed=1)
    kept = matrix.clone()
    for ridge in (1.0, 5.0):
        kept.diagonal().add_(ridge)
        matrix.diagonal().add_(ridge)
        torch.testing.assert_close(xrfm.solve_kept(kept, target),
                                   torch.linalg.solve(matrix, target))
    # Indefinite by rounding: the ridge that helps does not stay either.
    singular = torch.ones(300, 300).double()
    singular.diagonal().sub_(1e-13)
    diagonal = singular.diagonal().clone()
    assert torch.isfinite(xrfm.solve_kept(singular, target)).all()
    torch.testing.assert_close(singular.diagonal(), diagonal, atol=0, rtol=0)


@pytest.mark.parametrize("transform", ["identity", "sigmoid"])
@pytest.mark.parametrize("max_centers", [2000, 1200])
def test_a_fit_holds_one_matrix(monkeypatch, max_centers, transform):
    monkeypatch.setattr(xrfm, "BLOCK", 2**16)
    x = _normal(1300, 3)
    params = {**PLAIN, "max_centers": max_centers, "selection_rows": 50}
    model = build_model("xrfm", {**params, "transform_name": transform}, 3, [], 1)
    data = TabularData(x.float(), torch.zeros(1300, 0, dtype=torch.int64), x[:, :1].sigmoid())
    peak = _peak_bytes(lambda: model.solve(data, torch.Generator().manual_seed(0)))
    # And its factor in single precision, but for the normal equations of the landmarks.
    assert peak < (1.75 if max_centers == 2000 else 1.25) * 8 * len(model.centers) ** 2


def test_categories_become_inputs_without_a_copy():
    model = build_model("xrfm", {"metric": "full"}, 1, [300, 1, 4], 1)
    codes = torch.stack([torch.arange(900) % size for size in (300, 1, 4)], dim=1)
    x_num = _normal(900, 1).float()
    found = []
    peak = _peak_bytes(lambda: found.append(model._inputs(x_num, codes)))
    expected = [F.one_hot(column, size)[:, 1:] for column, size in
                zip(codes.unbind(1), (300, 1, 4), strict=True)]
    torch.testing.assert_close(found[0], torch.cat([x_num, *expected], dim=1), atol=0, rtol=0)
    assert peak < 1.1 * 4 * found[0].numel()


@pytest.mark.parametrize("max_centers", [20_000, 60])
@pytest.mark.parametrize("task", ["identity", "softmax"])
def test_wide_tables_keep_the_codes_of_their_categories(monkeypatch, max_centers, task):
    sizes = [90, 1, 5, 2]
    cat = torch.stack([torch.from_numpy(np.random.default_rng(size).integers(0, size, 200))
                       for size in sizes], dim=1)
    x = _normal(200, 3)
    y = x[:, :2] + cat[:, 2:3] % 3 + _normal(200, 2, seed=1) * 0.1
    if task == "softmax":
        y = F.one_hot(y.argmax(1), 2).double()
    weight = torch.arange(200) % 4 + 1.0
    made = {}
    for limit in (94, 93):  # 3 numbers and 94 levels: 97 inputs
        monkeypatch.setattr(xrfm, "FULL_METRIC_WIDTH", limit + 3)
        made[limit] = _module(x, y, weight, transform=task, cat=cat, sizes=sizes, metric="diag",
                              max_centers=max_centers)
    written, coded = made[94], made[93]
    assert written.centers.shape[1] == 97 and coded.centers.shape[1] == 3 + 4
    torch.testing.assert_close(coded.metric, written.metric, atol=1e-5, rtol=0)
    torch.testing.assert_close(coded.search, written.search, atol=1e-5, rtol=0)
    new = cat.roll(1, 0)
    torch.testing.assert_close(coded(x.float(), new), written(x.float(), new), atol=1e-4, rtol=0)


def test_small_categories_skip_pairwise_comparisons(monkeypatch):
    codes = (torch.arange(500)[:, None] % torch.tensor([5, 1, 10])).double()
    equal = torch.Tensor.__eq__

    def compare(x, z):
        assert x.shape != (len(codes), 1) or z.shape != (len(codes),)
        return equal(x, z)

    monkeypatch.setattr(torch.Tensor, "__eq__", compare)
    xrfm.distances(codes, codes, torch.ones(13).double(), [5, 1, 10])


def test_mixed_codes_match_written_inputs(monkeypatch):
    monkeypatch.setattr(xrfm, "_DENSE_ENTRIES", 11_000)  # two blocks of small columns
    sizes = [5, 300, 1, 10]
    codes = torch.arange(500)[:, None] % torch.tensor(sizes)
    numbers = _normal(500, 2)
    x = torch.cat([numbers, codes], 1)
    dense = torch.cat([numbers, *(F.one_hot(c, n)[:, 1:] for c, n in
                                  zip(codes.T, sizes, strict=True))], 1)
    metric = _normal(dense.shape[1]).abs()
    args = _normal(500, 3), _normal(500).abs(), metric, 2.0, 1.5
    torch.testing.assert_close(xrfm.distances(x, x, metric, sizes),
                               xrfm.distances(dense, dense, metric))
    torch.testing.assert_close(xrfm.gradient_metric(x, x, *args, sizes),
                               xrfm.gradient_metric(dense, dense, *args))


def test_gradients_are_taken_in_blocks_that_suit_wide_tables(monkeypatch):
    """Of 0/1 inputs there is a gradient for each, also where the rows are kept as codes."""
    monkeypatch.setattr(xrfm, "BLOCK", 2**14)
    size = 20_000
    z = torch.cat([_normal(60, 1), torch.arange(60.0).double()[:, None] * 300], dim=1)
    args = z, z, _normal(60, 1), torch.ones(60).double(), torch.ones(size).double(), 1.0, 1.0
    peak = _peak_bytes(lambda: xrfm.gradient_metric(*args, [size]))
    assert peak < 8 * 8 * size


def test_the_square_of_a_block_goes_into_one_half_of_the_matrix(monkeypatch):
    monkeypatch.setattr(xrfm, "_COLUMNS", 7)
    gram = _normal(30, 23)
    normal = torch.eye(23).double()
    xrfm.add_square(normal, gram)
    expected = torch.eye(23).double() + gram.T @ gram
    torch.testing.assert_close(normal.tril(), expected.tril())


def test_a_solution_that_is_not_finite_is_an_error():
    with pytest.raises(NonFiniteError, match="ridges"):
        xrfm.solve_spd(lambda: -torch.eye(3).double(), torch.ones(3, 1).double())


# --------------------------------------------------------------------- the model


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("noise", [False, True])
def test_search_stops_each_path_at_its_first_miss(monkeypatch, table, classes, noise):
    x, y, _, _ = table
    if noise:
        y = np.random.default_rng(2).normal(size=len(x))
    if classes:
        y = np.digitize(y, np.quantile(y, np.arange(1, classes) / classes))
    cls = MasaClassifier if classes else MasaRegressor
    params = {**SMALL, "n_rounds": 4}
    errors, score = [], xrfm.squared_error
    width = len(params["ridges"])

    def improving(*args):
        # Make every round beat all earlier ones without changing the order of its ridges.
        group = len(errors) // width
        errors.append(score(*args))
        return math.atan(errors[-1]) - 2 * group

    with monkeypatch.context() as patch:
        patch.setattr(xrfm, "squared_error", improving)
        full = _est(cls, params).fit(x, y).model_.search
    full[:, -1] = full.new_tensor(errors)
    assert len(full) == len(params["bandwidths"]) * (1 + 2 * params["n_rounds"]) * width

    kept = []
    for factor in params["bandwidths"]:
        rows = full[full[:, 0] == factor]
        plain = rows[rows[:, 2] == 0]
        kept.append(plain)
        for kind in (1, 0):
            best = plain[:, -1].min()
            for step in range(1, params["n_rounds"] + 1):
                update = rows[(rows[:, 1] == kind) & (rows[:, 2] == step)]
                kept.append(update)
                if update[:, -1].min() >= best:
                    break
                best = update[:, -1].min()
    actual = _est(cls, params).fit(x, y).model_.search
    assert torch.equal(actual, torch.cat(kept))


@pytest.mark.parametrize("miss", [math.nan, 1.0])
def test_a_missing_error_or_tie_ends_only_that_path(monkeypatch, table, miss):
    x, y, _, _ = table
    scores = iter([1.0, miss, 0.8, 0.6, 0.4])
    monkeypatch.setattr(xrfm, "squared_error", lambda *args: next(scores))
    est = _est(params={**PLAIN, "n_rounds": 2}).fit(x, y)
    assert est.model_.search[:, 1:3].tolist() == [[1, 0], [1, 1], [0, 1], [0, 2]]
    assert np.isfinite(est.predict(x)).all()


def test_the_learned_metric_finds_the_columns_that_matter(table):
    x, y, x_new, y_new = table
    learned = _est().fit(x, y)
    plain = _est(params={**SMALL, "n_rounds": 0}).fit(x, y)
    factors = _factors(learned.model_)
    assert set(factors.topk(2).indices.tolist()) == {0, 1}
    assert factors[2:].max() < 0.1 * factors[:2].min()

    def error(est):
        return float(np.mean((est.predict(x_new) - y_new) ** 2))

    assert error(learned) < 0.5 * error(plain)
    search = learned.model_.search  # factor, full metric, round, ridge, held-out squared error
    assert search.shape == (2 * (1 + 2 * 2) * 2, 5)  # the first round is the same for both
    best = search[search[:, 4].argmin()]
    assert best[2] > 0
    assert best[4] < 0.5 * search[search[:, 2] == 0][:, 4].min()


def test_the_held_out_rows_choose_between_a_full_and_a_diagonal_metric(monkeypatch, table):
    """Both paths are those of the fits with that metric alone, and the better one is used."""
    x, y, x_new, _ = table
    slanted = (x[:, 0] + x[:, 1]) ** 2 - (x[:, 2] - x[:, 3]) ** 2  # no single column does it
    for target, dims in ((y, 1), (slanted, 2)):
        auto, full, diag = (_est(params={**SMALL, "metric": metric}).fit(x, target)
                            for metric in ("auto", "full", "diag"))
        tried = auto.model_.search
        assert len(tried) == len(full.model_.search) + len(diag.model_.search) - 4
        for alone in (full, diag):
            own = tried[(tried[:, 1] == alone.model_.search[0, 1]) | (tried[:, 2] == 0)]
            torch.testing.assert_close(own[:, [0, 2, 3, 4]], alone.model_.search[:, [0, 2, 3, 4]])
        assert auto.model_.metric.ndim == dims
        chosen = full if dims == 2 else diag
        np.testing.assert_allclose(auto.predict(x_new), chosen.predict(x_new), rtol=1e-4)


def test_the_final_fit_repeats_the_path_that_was_scored(monkeypatch, table):
    """Each metric update takes the ridge that was best in its round, not the final one."""
    x, y, _, _ = table
    noisy = torch.from_numpy(y).double()[:, None] + _normal(500, 1, seed=3)
    used, solve = [], xrfm.solve_dense

    def record(z, y, ridge, *setting):
        used.append(float(ridge[0]))
        return solve(z, y, ridge, *setting)

    monkeypatch.setattr(xrfm, "solve_dense", record)
    model = _module(torch.from_numpy(x), noisy, bandwidths=[3.0], ridges=[1e-2, 1e-1, 1.0, 10.0],
                    n_rounds=3, metric="diag")
    tried = model.search.view(-1, 4, 5)  # round, ridge, column
    best = tried[torch.arange(len(tried)), tried[:, :, 4].argmin(1)]
    chosen = best[best[:, 4].argmin()]
    expected = [*best[:int(chosen[2]), 3].tolist(), float(chosen[3])]
    assert len(set(expected)) > 1  # otherwise the test shows nothing
    assert used == pytest.approx(expected)


@pytest.mark.parametrize("container", [tuple, np.array, pd.Series, torch.tensor])
def test_settings_may_come_in_any_sequence(table, container):
    x, y, x_new, _ = table
    values = {"bandwidths": [1.0, 3.0], "ridges": [1e-3, 1e-1]}
    expected = _est(params={"n_rounds": 1, **values}).fit(x, y).predict(x_new)
    values = {name: container(value) for name, value in values.items()}
    same = _est(params={"n_rounds": 1, **values}).fit(x, y).predict(x_new)
    np.testing.assert_allclose(same, expected, atol=1e-5)  # a tensor holds float32


def test_one_number_is_a_setting_too(table):
    x, y, x_new, _ = table
    expected = _est(params=PLAIN).fit(x, y).predict(x_new)
    one = {"n_rounds": 0, "bandwidths": 1, "ridges": np.float64(0.01)}
    np.testing.assert_array_equal(_est(params=one).fit(x, y).predict(x_new), expected)


def test_a_diagonal_metric_and_the_width_rule(table):
    x, y, x_new, y_new = table
    est = _est(params={**SMALL, "metric": "diag"}).fit(x, y)
    assert est.model_.metric.shape == (20,)
    assert set(est.model_.metric.topk(2).indices.tolist()) == {0, 1}
    assert np.mean((est.predict(x_new) - y_new) ** 2) < 0.5 * np.var(y_new)
    for width, dims in ((xrfm.FULL_METRIC_WIDTH, 2), (xrfm.FULL_METRIC_WIDTH + 1, 1)):
        assert build_model("xrfm", {}, width, [], 1).metric.ndim == dims


def test_several_targets(table):
    x, y, x_new, y_new = table
    both, both_new = np.stack([y, 10 * x[:, 2] + 5], 1), np.stack([y_new, 10 * x_new[:, 2] + 5], 1)
    pred = _est().fit(x, both).predict(x_new)
    assert pred.shape == both_new.shape
    assert (((pred - both_new) ** 2).mean(0) < 0.4 * both_new.var(0)).all()


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classes(table, n_classes):
    x, y, x_new, y_new = table
    edges = np.quantile(y, np.linspace(0, 1, n_classes + 1)[1:-1])
    names = np.array(["a", "b", "c"])
    label, label_new = names[np.digitize(y, edges)], names[np.digitize(y_new, edges)]
    est = _est(MasaClassifier).fit(x, label, eval_set=[(x_new, label_new)])
    p = est.predict_proba(x_new)
    assert p.shape == (200, n_classes)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assert log_loss(label_new, p) < 0.8 * np.log(n_classes)
    assert (est.predict(x_new) == label_new).mean() > 0.7
    (scores,) = est.evals_result_["valid_0"].values()
    assert scores == [pytest.approx(log_loss(label_new, p), rel=1e-5)]


def test_probabilities_follow_the_noise():
    """Least squares outputs leave [0, 1]; the logits still answer with fair probabilities."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(900, 2)).astype("float32")
    truth = 1 / (1 + np.exp(-3 * x[:, 0]))
    y = (rng.random(900) < truth).astype(int)
    p = _est(MasaClassifier).fit(x[:600], y[:600]).predict_proba(x[600:])[:, 1]
    assert log_loss(y[600:], p) < log_loss(y[600:], truth[600:]) + 0.05
    assert 0 < p.min() < 0.1 and 0.9 < p.max() < 1


def _solution(x, y, z, model, ridge):
    """The kernel of the final setting and its coefficients, by the textbook formula."""
    def gram(a, b):
        distances = xrfm.distances(a.float().double(), b, model.metric.double())
        return xrfm.kernel(distances, float(model.bandwidth), 1.0)

    rows = gram(x, z)
    if len(z) == len(x):
        return gram, torch.linalg.solve(rows + ridge * torch.eye(len(x)), y)
    return gram, torch.linalg.solve(rows.T @ rows + ridge * gram(z, z), rows.T @ y)


@pytest.mark.parametrize("max_centers", [1000, 80])
@pytest.mark.parametrize("selection_rows", [50, 1000])
def test_the_final_size_calibrates_the_probabilities(monkeypatch, max_centers, selection_rows):
    """More rows shrink the predictions less, so the map of the selection would not fit."""
    x = _normal(400, 3)
    y = (2 * x[:, :1] + _normal(400, 1, seed=1)).sigmoid()  # every row has its own target
    seen, calibrate = [], xrfm.calibrate
    monkeypatch.setattr(xrfm, "calibrate", lambda *a: seen.append(a) or calibrate(*a))
    # The median distance is that of the rows in each fit: the same one here.
    measured = []
    monkeypatch.setattr(xrfm.TabularXRFM, "_scale",
                        lambda self, z, *_: measured.append(len(z)) or 1.7)
    # Without landmarks a learned metric would be another one here: see the next test.
    rounds = 0 if max_centers == 1000 else 2
    model = _module(x, y, transform="sigmoid", max_centers=max_centers,
                    selection_rows=selection_rows, **{**SMALL, "n_rounds": rounds})
    share, truth, _ = seen[-1]
    ridge = float(model.search[model.search[:, 4].argmin(), 3])
    held = (y - truth.T).abs().argmin(0)
    torch.testing.assert_close(y[held], truth)
    rest = torch.ones(400, dtype=torch.bool).index_fill_(0, held, False)
    assert rest.sum() == 320
    offset, centers = y[rest].mean(), model.centers.double()
    without = centers[rest] if max_centers == 1000 else centers
    gram, coef = _solution(x[rest], y[rest] - offset, without, model, ridge)
    error = float((share - offset - gram(x[held], without) @ coef).abs().max())
    # A selection from all rows without landmarks already was that fit.
    assert (error < 1e-5) == (selection_rows == 50 or max_centers == 1000)

    # Its distance is measured on its own rows.
    assert (320 in measured) == (selection_rows == 1000 or max_centers == 1000)

    # The model itself is fitted to all rows.
    offset = y.mean()
    _, coef = _solution(x, y - offset, centers, model, ridge)
    new = _normal(20, 3, seed=2)
    logits = xrfm.soft_logits(gram(new, centers) @ coef + offset, model.calibration.double())
    torch.testing.assert_close(_raw(model, new).double(), logits, atol=1e-4, rtol=0)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_with_enough_held_out_rows_classes_choose_by_log_loss(monkeypatch, n_classes):
    """Every setting gets its own map to probabilities, and what they say decides."""
    rng = np.random.default_rng(3)
    x = _normal(400, 3, seed=5)
    codes = np.digitize(x[:, 0] * x[:, 1] + 0.7 * _normal(400, seed=105),
                        [0, 0.8][:n_classes - 1])
    y = torch.from_numpy(codes)
    truth = F.one_hot(y).double() if n_classes > 2 else y.double()[:, None]
    seen, calibrate = [], xrfm.calibrate

    def record(*args):
        seen.append((*args, calibrate(*args)))
        return seen[-1][-1]

    monkeypatch.setattr(xrfm, "calibrate", record)
    fit = {"weight": torch.from_numpy(rng.uniform(0.5, 2, 400)), "out_dim": truth.shape[1],
           "transform": "softmax" if n_classes > 2 else "sigmoid", **SMALL}
    monkeypatch.setattr(xrfm, "_LOG_LOSS_ROWS", 80)  # a fifth of the rows
    model = _module(x, truth, **fit)
    errors, squares = model.search[:, 4], []
    assert len(seen) == len(errors) + 1  # and once more for the solution
    for (share, target, weight, theta), error in zip(seen, errors, strict=False):
        logits = xrfm.soft_logits(share, theta)
        p = logits.softmax(1) if n_classes > 2 else torch.cat([-logits, logits], 1).sigmoid()
        labels = target.argmax(1) if n_classes > 2 else target[:, 0]
        expected = log_loss(labels, p, sample_weight=weight)
        assert float(error) == pytest.approx(expected, rel=1e-5)
        squares.append(xrfm.squared_error(share, target, weight))
    best = int(errors.argmin())
    torch.testing.assert_close(seen[-1][0], seen[best][0])
    assert best != int(np.argmin(squares))  # otherwise the test shows nothing

    expected = torch.tensor(squares, dtype=torch.float64)[model.search[:, 2] == 0]
    seen.clear()  # one row less: the map would fit them too closely
    monkeypatch.setattr(xrfm, "_LOG_LOSS_ROWS", 81)
    model = _module(x, truth, **fit)
    assert len(seen) == 1
    first = model.search[:, 2] == 0  # later rounds follow the ridges that were chosen
    torch.testing.assert_close(model.search[first, 4].double(), expected, atol=0, rtol=1e-5)


@pytest.mark.parametrize("change", ["order", "level"])
@pytest.mark.parametrize("max_centers", [1000, 330, 80])
def test_what_calibrates_has_not_seen_the_held_out_rows(monkeypatch, max_centers, change):
    """Their targets reach neither the coefficients nor the metric that predict them."""
    x = _normal(400, 3)
    y = (2 * x[:, :1] * x[:, 1:2] + _normal(400, 1, seed=1)).sigmoid()
    seen, picked, calibrate, select = [], [], xrfm.calibrate, xrfm.TabularXRFM._select

    def first_choice(self, *args):  # and the same random numbers in every fit
        picked.append(select(self, *args))
        return picked[0]

    monkeypatch.setattr(xrfm, "calibrate", lambda *a: seen.append(a) or calibrate(*a))
    monkeypatch.setattr(xrfm.TabularXRFM, "_select", first_choice)
    held = None
    for _ in range(2):
        _module(x, y, transform="sigmoid", max_centers=max_centers, selection_rows=50, n_rounds=2,
                bandwidths=[1.5], ridges=[1e-2])
        if held is None:
            path, held = picked[0][1], picked[0][4]
            assert len(path) > 0 and len(held) == 80
            y = y.index_copy(0, held, y[held.flip(0)] if change == "order" else y[held] + 1)
    (before, truth, _), (after, other, _) = seen
    assert (truth - other).abs().max() > 0.1
    torch.testing.assert_close(before, after, atol=1e-6, rtol=0)  # the metric is float32


def test_the_selection_has_not_seen_the_level_of_the_held_out_rows(monkeypatch):
    monkeypatch.setattr(xrfm.TabularXRFM, "_spread", lambda self, y, _: torch.arange(len(y)))
    x, y = _normal(100, 3), _normal(100, 1, seed=1)
    held, guesses = torch.arange(100) % 5 == 2, []
    select = xrfm.TabularXRFM._select
    monkeypatch.setattr(xrfm.TabularXRFM, "_select",
                        lambda *a: guesses.append(select(*a)) or guesses[-1])
    for target in (y, y + 3.0 * held[:, None]):
        _module(x, target, transform="sigmoid", bandwidths=[1.5], ridges=[0.1], n_rounds=0)
    assert guesses[0][4].equal(held.nonzero()[:, 0]) and len(guesses) == 2
    torch.testing.assert_close(guesses[0][5], guesses[1][5])


def test_calibration_keeps_the_order_and_beats_clipping():
    raw = torch.linspace(-0.3, 1.3, 400)[:, None].double()
    y = (torch.rand(400, 1, generator=torch.Generator().manual_seed(0)) < raw.sigmoid()).double()
    logits = xrfm.soft_logits(raw, xrfm.calibrate(raw, y, torch.ones(400).double()))
    assert (logits.diff(dim=0) > 0).all()  # no ties where clipping would make them
    ours = F.binary_cross_entropy_with_logits(logits, y)
    assert ours < F.binary_cross_entropy(raw.clamp(1e-3, 1 - 1e-3), y)


def test_soft_multiclass_targets(table):
    x, y, x_new, y_new = table
    soft, soft_new = (np.exp(np.column_stack([-t, 0 * t, t])) for t in (y, y_new))
    soft, soft_new = (p / p.sum(1, keepdims=True) for p in (soft, soft_new))
    p = _est(MasaClassifier).fit(x, soft).predict_proba(x_new)
    assert ((p - soft_new) ** 2).mean() < 0.5 * soft_new.var(0).mean()


def test_soft_binary_targets(table):
    x, y, x_new, y_new = table
    soft, soft_new = 1 / (1 + np.exp(-3 * y)), 1 / (1 + np.exp(-3 * y_new))
    p = _est(MasaClassifier).fit(x, soft).predict_proba(x_new)[:, 1]
    assert np.mean((p - soft_new) ** 2) < 0.5 * np.var(soft_new)


def test_a_class_with_very_few_rows():
    x = _normal(60, 2).numpy().astype("float32")
    y = np.array([0] * 40 + [1] * 19 + [2])
    p = _est(MasaClassifier).fit(x, y).predict_proba(x)
    assert p.shape == (60, 3) and np.isfinite(p).all()


# --------------------------------------------------------------------- weights


@pytest.mark.parametrize("seed", [0, 26, 55])  # 26, 55: half of the weight ends on a pair
def test_weights_are_repeated_rows(seed):
    x, y = _normal(50, 3), _normal(50, 1, seed=1)
    counts = torch.randint(1, 4, (50,), generator=torch.Generator().manual_seed(seed))
    mean = float(counts.double().mean())
    # Only the ratios of weights count, so the ridge is relative to the mean weight.
    weighted = _module(x, y, counts.float(), **{**PLAIN, "ridges": [0.1]})
    copies = _module(x.repeat_interleave(counts, 0), y.repeat_interleave(counts, 0),
                     **{**PLAIN, "ridges": [0.1 * mean]})
    new = _normal(20, 3, seed=2)
    torch.testing.assert_close(_raw(weighted, new), _raw(copies, new), atol=1e-5, rtol=1e-5)

    gram = xrfm.distances(x, x, torch.eye(3).double())
    coef = xrfm.solve_spd(lambda: xrfm.kernel(gram.clone(), 1.0, 1.0) + torch.eye(50), y)
    grown = coef.repeat_interleave(counts, 0) / counts.repeat_interleave(counts)[:, None]
    one = torch.ones(int(counts.sum())).double()
    torch.testing.assert_close(
        xrfm.gradient_metric(x, x, coef, counts.double(), torch.eye(3).double(), 1.0, 1.0),
        xrfm.gradient_metric(x.repeat_interleave(counts, 0), x.repeat_interleave(counts, 0),
                             grown, one, torch.eye(3).double(), 1.0, 1.0),
    )


@pytest.mark.parametrize("cls", [MasaRegressor, MasaClassifier])
def test_the_size_of_the_weights_and_rows_without_weight(table, cls):
    x, y, x_new, _ = table
    y = y if cls is MasaRegressor else (y > 0).astype(int)
    w = np.random.default_rng(0).integers(0, 3, len(y)).astype("float64")
    est = _est(cls, numeric_scaler="none")
    first = est.fit(x, y, sample_weight=w)
    reference = first._predict_transformed(x_new)
    scaled = copy.deepcopy(est).fit(x, y, sample_weight=1000 * w)._predict_transformed(x_new)
    np.testing.assert_allclose(scaled, reference, atol=1e-4)
    kept = w > 0
    without = copy.deepcopy(est).fit(x[kept], y[kept], sample_weight=w[kept])
    np.testing.assert_allclose(without._predict_transformed(x_new), reference, atol=1e-4)
    assert len(first.model_.centers) == kept.sum()


# --------------------------------------------------------------------- inputs


@pytest.fixture
def mixed():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300),
                       "c": rng.choice(["x", "y", "z"], 300)})
    y = df["a"].to_numpy() + 2.0 * (df["c"] == "x").to_numpy()
    df.loc[::7, "a"] = np.nan
    df.loc[::11, "c"] = None
    return df, y


def test_missing_values_and_unseen_categories(mixed):
    df, y = mixed
    est = _est().fit(df, y)
    assert est.model_.centers.shape == (300, 2 + 3)  # one input per level
    assert set(est.model_.centers[:, 2:].unique().tolist()) == {0.0, 1.0}
    new = df.head(20).assign(c="never seen")
    unseen = est.predict(new)
    assert np.isfinite(unseen).all()
    np.testing.assert_array_equal(unseen, est.predict(new.assign(c=None)))
    assert np.mean((est.predict(df) - y) ** 2) < 0.3 * np.var(y)


def test_a_full_metric_of_very_many_categories_is_a_warning(monkeypatch):
    monkeypatch.setattr(sklearn_mod, "WIDE_INPUT", 29)
    df = pd.DataFrame({"id": [f"n{i}" for i in range(30)]})
    with pytest.warns(UserWarning, match="matrix of 30 x 30 inputs"):
        _est(params={**PLAIN, "metric": "full"}).fit(df, np.arange(30.0))
    with pytest.warns(UserWarning, match="matrix of 30 x 30 inputs"):
        _est(params=PLAIN, n_ens=2, member_params=[{}, {"model_params": {"metric": "full"}}]).fit(
            df, np.arange(30.0))
    settings = dict(metric="full", bandwidth=1, path=[], ridge=0.1)
    with pytest.warns(UserWarning, match="matrix of 30 x 30 inputs"):
        _est(params={"settings": settings, "metric": "diag"}).fit(df, np.arange(30.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _est(params=PLAIN).fit(df, np.arange(30.0))


def test_the_default_scaler_is_a_warning_for_a_model_of_distances(mixed):
    df, y = mixed
    with pytest.warns(UserWarning, match=r"xrfm_params\(\)") as caught:
        _est(params=PLAIN, numeric_scaler="quantile").fit(df, y)
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _est(params=PLAIN, numeric_scaler="midrank").fit(df, y)
        _est(params=PLAIN, numeric_scaler="quantile").fit(df[["c"]], y)  # no number to scale


def test_only_categories_and_repeated_rows():
    df = pd.DataFrame({"c": list("abcd") * 30, "d": list("xy") * 60})
    y = np.tile([0.0, 1.0, 2.0, 5.0], 30)
    np.testing.assert_allclose(_est().fit(df, y).predict(df), y, atol=0.05)


def test_a_constant_target_and_a_constant_table():
    x = _normal(40, 3).numpy()
    np.testing.assert_allclose(_est().fit(x, np.full(40, 7.0)).predict(x), 7, atol=1e-4)
    y = np.arange(40.0)
    np.testing.assert_allclose(_est().fit(np.ones((40, 2)), y).predict(np.ones((3, 2))),
                               y.mean(), rtol=0.05)


# --------------------------------------------------------------------- an ordinary model


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "ensemble", "mixed"])
def test_save_load_pickle_and_copy(tmp_path, mixed, task):
    df, y = mixed
    cls = MasaClassifier if task in ("binary", "multiclass") else MasaRegressor
    options = {
        "ensemble": {"n_ens": 2, "numeric_scaler": SCALERS},
        "mixed": {"n_ens": 2, "member_params": [
            {"model_params": {"metric": metric}} for metric in ("full", "diag")]},
    }.get(task, {})
    target = {"binary": (y > 1).astype(int), "multiclass": np.digitize(y, [0, 2])}.get(task, y)
    est = _est(cls, **options).fit(df, target)
    expected = est._predict_transformed(df)
    est.save_model(tmp_path / "model")
    for other in (cls.load_model(tmp_path / "model"), pickle.loads(pickle.dumps(est)),
                  copy.deepcopy(est)):
        np.testing.assert_array_equal(other._predict_transformed(df), expected)
        torch.testing.assert_close(other.model_.search, est.model_.search, rtol=0, atol=0)


def test_ensemble_members_draw_their_own_held_out_rows(table):
    x, y, x_new, _ = table
    member_params = [{}, {"model_params": {"exponent": 1.5}}]
    est = _est(n_ens=2, member_params=member_params).fit(x, y)
    single = [_est(random_state=seed, params={**SMALL, "exponent": exponent}).fit(x, y)
              for seed, exponent in ((0, 1.0), (1, 1.5))]
    single = [other.predict(x_new) for other in single]
    assert np.abs(single[0] - single[1]).max() > 1e-3
    np.testing.assert_allclose(est.predict(x_new), np.mean(single, 0), atol=1e-6)

    est = _est(n_ens=2).fit(x, y)
    held_out = [model.search[:, 4] for model in est.models_]
    assert (held_out[0] - held_out[1]).abs().max() > 1e-3
    np.testing.assert_array_equal(est.predict(x_new), _est(n_ens=2).fit(x, y).predict(x_new))


def test_members_on_several_devices(monkeypatch, table):
    x, y, x_new, y_new = table
    fits = []
    for plan in (None, [torch.device("cpu")] * 2):
        monkeypatch.setattr(sklearn_mod, "resolve_device_plan", lambda *_, plan=plan: plan)
        fits.append(_est(n_ens=2).fit(x, y, eval_set=[(x_new, y_new)]))
    np.testing.assert_array_equal(fits[0].predict(x_new), fits[1].predict(x_new))
    assert fits[0].member_evals_results_ == fits[1].member_evals_results_


@pytest.mark.parametrize("device", ["cuda", "mps"])
@pytest.mark.parametrize("scaler", ["standard", ("standard", "midrank")])
def test_every_device_gives_the_fit_of_the_cpu(mixed, device, scaler):
    if not (torch.cuda.is_available() if device == "cuda" else mps_functional()):
        pytest.skip(f"requires {device}")
    df, y = mixed
    for cls, target in ((MasaRegressor, y), (MasaClassifier, np.digitize(y, [0, 2]))):
        weight = np.random.default_rng(0).random(len(y))
        cpu, other = (
            _est(cls, device=name, numeric_scaler=scaler).fit(
                df, target, weight, eval_set=[(df, target)])
            for name in ("cpu", device)
        )
        assert other.model_.centers.device.type == device
        np.testing.assert_allclose(other._predict_transformed(df), cpu._predict_transformed(df),
                                   atol=1e-5)
        np.testing.assert_allclose(other.best_score_ or 0, cpu.best_score_ or 0, atol=1e-5)


def test_no_gradient_step_and_one_evaluation(monkeypatch, table, capsys):
    x, y, x_new, y_new = table

    def fail(*_, **__):
        raise AssertionError("a solved model needs no optimizer")

    monkeypatch.setattr(trainer_mod, "_make_optimizer", fail)
    infos = []
    est = _est(n_epochs=50, early_stopping_rounds=3, verbose=1).fit(
        x, y, eval_set=[(x_new, y_new)], callbacks=[infos.append])
    rmse = float(np.sqrt(np.mean((est.predict(x_new) - y_new) ** 2)))
    assert est.evals_result_ == {"valid_0": {"rmse": [pytest.approx(rmse, rel=1e-5)]}}
    assert (est.best_iteration_, est.best_score_) == (0, pytest.approx(rmse, rel=1e-5))
    assert [info.epoch for info in infos] == [0]
    assert infos[0].train_loss[0] < 0.2  # of the standardized target
    assert set(infos[0].state_dict(0)) == set(est.model_.state_dict())
    assert "valid_0-rmse" in capsys.readouterr().out
    assert _est().fit(x, y).best_iteration_ is None
    assert np.isfinite(est.refit(x, y).predict(x_new)).all()


def test_verbose_reports_the_search_while_it_runs(monkeypatch, table, capsys):
    x, y, *_ = table
    _est(verbose=1).fit(x, y)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == [
        "bandwidth 1", "bandwidth 3", "[0] train_loss"]
    assert "held-out error" in lines[0]
    _est().fit(x, y)
    assert not capsys.readouterr().out
    monkeypatch.setattr(xrfm, "_LOG_LOSS_ROWS", 100)
    _est(verbose=1).fit(x, y)  # numbers have none
    assert "held-out error" in capsys.readouterr().out
    _est(MasaClassifier, verbose=1).fit(x, y > 0)
    assert "held-out log loss" in capsys.readouterr().out


@pytest.mark.parametrize("weighted", [False, True])
def test_the_training_loss_is_estimated_on_a_part_of_the_rows(monkeypatch, table, weighted):
    monkeypatch.setattr(trainer_mod, "SOLVED_LOSS_ROWS", 50, raising=False)
    seen, forward = [], xrfm.TabularXRFM.forward
    monkeypatch.setattr(xrfm.TabularXRFM, "forward",
                        lambda self, *inputs: seen.append(len(inputs[0])) or forward(self, *inputs))
    x, y, _, _ = table
    # Half of the rows without a weight must not end up as the whole estimate.
    w = np.tile([0.0, 1.0, 0.0, 3.0], 125) if weighted else None
    infos = []
    est = _est(target_standardize=False).fit(x, y, w, callbacks=[infos.append])
    assert sum(seen) == 50
    rows = np.flatnonzero(w)[::5] if weighted else np.arange(0, 500, 10)
    expected = np.average((est.predict(x[rows]) - y[rows]) ** 2,
                          weights=None if w is None else w[rows])
    assert infos[0].train_loss[0] == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("options", [{"n_ens": 2}, {"numeric_scaler": ("standard", "midrank")}])
def test_a_checkpoint_holds_the_solution(monkeypatch, tmp_path, table, options):
    x, y, x_new, y_new = table
    fit = {"eval_set": [(x_new, y_new)], "checkpoint_dir": tmp_path}
    first = _est(**options, restore_best=True).fit(x, y, **fit)

    def fail(*_):
        raise AssertionError("solved again")

    monkeypatch.setattr(xrfm.TabularXRFM, "solve", fail)
    again = _est(**options, restore_best=True).fit(x, y, **fit)
    np.testing.assert_array_equal(first.predict(x_new), again.predict(x_new))
    assert first.member_evals_results_ == again.member_evals_results_
    assert first.best_scores_ == again.best_scores_


def test_a_registered_model_can_be_solved_too(tmp_path, table):
    class LeastSquares(torch.nn.Module):
        solved = True

        def __init__(self, embedding, out_dim):
            super().__init__()
            self.linear = torch.nn.Linear(embedding.d_out, out_dim, bias=False)

        def solve(self, train, generator):
            solution = torch.linalg.lstsq(train.x_num, train.y).solution
            self.linear.weight.data = solution.T

        def forward(self, x_num, x_cat):
            return self.linear(x_num)

    x, _, x_new, _ = table
    truth = np.arange(20.0)
    register_model("least_squares")(LeastSquares)
    try:
        options = {"model": "least_squares", "model_params": {}, "n_ens": 2}
        est = _est(**options).fit(x, x @ truth, eval_set=[(x_new, x_new @ truth)])
        np.testing.assert_allclose(est.predict(x_new), x_new @ truth, atol=1e-2)
        assert est.evals_result_["valid_0"]["rmse"] == [pytest.approx(0, abs=1e-2)]
        with pytest.raises(ValueError, match="no epochs"):
            _est(**options).fit(x, x @ truth).refit(x, x @ truth)
        with pytest.raises(ValueError, match="ens_mode='loop'"):
            _est(**options, ens_mode="vectorized").fit(x, x @ truth)
    finally:
        del _MODEL_REGISTRY["least_squares"]


def test_prediction_works_in_blocks(monkeypatch, table):
    x, y, x_new, _ = table
    est = _est().fit(x, y)
    expected = est.predict(x_new)
    monkeypatch.setattr(xrfm, "BLOCK", 7 * 500)
    np.testing.assert_allclose(est.predict(x_new), expected, rtol=1e-6)


def test_half_precision_does_not_reach_the_solution(table):
    x, y, x_new, _ = table
    est = _est().fit(x, y)
    expected = est.predict(x_new)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        np.testing.assert_array_equal(est.predict(x_new), expected)


@pytest.mark.parametrize("cls, options, message", [
    (MasaRegressor, {"objective": "mae"}, "squared_error"),
    (MasaRegressor, {"objective": lambda t, r: ((r - t) ** 2)[:, 0]}, "squared_error"),
    (MasaClassifier, {"label_smoothing": 0.1}, "label_smoothing"),
    (MasaClassifier, {"member_params": [{"label_smoothing": 0.1}]}, "label_smoothing"),
    (MasaRegressor, {"batch_transform": lambda *a: a}, "batch_transform"),
    (MasaRegressor, {"snapshots": [1, 3], "validation_fraction": 0.2}, "snapshots"),
    (MasaRegressor, {"snapshots": "cycle", "validation_fraction": 0.2}, "do not apply"),
    (MasaRegressor, {"restore_best": True, "validation_fraction": 0.2}, "validation_fraction"),
    (MasaRegressor, {"param_factors": {"*": {"lr_factor": 2}}}, "param_factors"),
    (MasaRegressor, {"n_ens": 2, "ens_mode": "vectorized"}, "ens_mode='loop'"),
    (MasaRegressor, {"num_embedding": "plr"}, "num_embedding"),
    (MasaRegressor, {"model_params": {"cat_emb_dim": 4}}, "cat_emb_dim"),
    (MasaRegressor, {"model_params": {"metric": "none"}}, "metric"),
    (MasaRegressor, {"model_params": {"ridges": []}}, "ridges"),
    (MasaRegressor, {"model_params": {"ridges": [-1.0]}}, "ridges"),
    (MasaRegressor, {"model_params": {"ridges": [0.1, float("nan")]}}, "ridges"),
    (MasaRegressor, {"model_params": {"ridges": None}}, "ridges"),
    (MasaRegressor, {"model_params": {"ridges": [[0.1], [0.1, 1.0]]}}, "ridges"),
    (MasaRegressor, {"model_params": {"bandwidths": [0.0]}}, "bandwidths"),
    (MasaRegressor, {"model_params": {"bandwidths": ["wide"]}}, "bandwidths"),
    (MasaRegressor, {"model_params": {"bandwidths": "1"}}, "bandwidths"),
    (MasaRegressor, {"model_params": {"bandwidths": torch.ones(2, requires_grad=True)}},
     "bandwidths"),
    (MasaRegressor, {"model_params": {"exponent": 2.5}}, "exponent"),
    (MasaRegressor, {"model_params": {"n_rounds": -1}}, "n_rounds"),
    (MasaRegressor, {"model_params": {"max_centers": 0}}, "max_centers"),
])
def test_what_does_not_apply_is_an_error(table, cls, options, message):
    x, y, _, _ = table
    y = y if cls is MasaRegressor else (y > 0).astype(int)
    with pytest.raises(ValueError, match=message):
        _est(cls, **options).fit(x, y)


def test_init_model_and_tiny_tables_are_errors(table):
    x, y, _, _ = table
    with pytest.raises(ValueError, match="init_model"):
        _est().fit(x, y, init_model=_est().fit(x, y))
    with pytest.raises(ValueError, match="10 rows"):
        _est().fit(x[:9], y[:9])


@pytest.mark.parametrize("n_ens", [1, 4])
def test_the_preset_is_a_copy_and_fits_by_itself(table, n_ens):
    x, y, x_new, y_new = table
    params = xrfm_params()
    assert (params["model"], params["numeric_scaler"]) == ("xrfm", SCALERS)
    est = MasaRegressor(**params, n_ens=n_ens, device="cpu", random_state=0).fit(x, y)
    assert np.mean((est.predict(x_new) - y_new) ** 2) < 0.3 * np.var(y_new)


def test_two_metrics_of_one_name_keep_their_scores(table):
    x, y, x_new, y_new = table
    metrics = [make_metric(lambda t, p, k=k: k, "m", minimize=False) for k in (1.0, 2.0)]
    est = _est(eval_metric=metrics, restore_best=True).fit(x, y, eval_set=[(x_new, y_new)])
    assert est.evals_result_["valid_0"] == {"m": [1.0], "m_2": [2.0]} and est.best_score_ == 1.0


def test_without_a_seed_the_process_decides(table):
    x, y, x_new, _ = table
    runs = []
    for seed in (0, 0, 1):
        torch.manual_seed(seed)
        runs.append(_est(random_state=None).fit(x, y).model_.search[:, 4].numpy())
    np.testing.assert_array_equal(runs[0], runs[1])
    assert np.abs(runs[0] - runs[2]).max() > 0


def test_a_solution_survives_a_metric_that_fails(table, tmp_path, monkeypatch):
    x, y, x_new, y_new = table
    calls, solve = [], xrfm.TabularXRFM.solve
    monkeypatch.setattr(xrfm.TabularXRFM, "solve", lambda *a: calls.append(0) or solve(*a))
    broken = tmp_path / "broken"
    broken.touch()

    def metric(truth, pred):
        if broken.exists():
            raise RuntimeError("no")
        return 0.0

    epochs, est = [], _est(eval_metric=make_metric(metric, "m", minimize=False))
    settings = {"eval_set": [(x_new, y_new)], "checkpoint_dir": tmp_path / "fit",
                "callbacks": [lambda info: epochs.append(info.epoch)]}
    with pytest.raises(RuntimeError, match="no"):
        est.fit(x, y, **settings)
    broken.unlink()
    est.fit(x, y, **settings)
    est.fit(x, y, **settings)
    assert len(calls) == 1 and len(epochs) <= 1


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_threads_are_limited_wherever_the_cpu_computes(table, monkeypatch, device):
    if device == "mps" and not mps_functional():
        pytest.skip("no Apple GPU")
    x, y, x_new, _ = table
    seen, before = [], torch.get_num_threads()
    n_threads = 2 if before == 1 else 1
    for name in ("solve", "forward"):
        own = getattr(xrfm.TabularXRFM, name)
        monkeypatch.setattr(xrfm.TabularXRFM, name, lambda *a, own=own: seen.append(
            torch.get_num_threads()) or own(*a))
    _est(device=device, n_threads=n_threads).fit(x, y).predict(x_new)
    assert set(seen) == {n_threads} and len(seen) >= 2 and torch.get_num_threads() == before



@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("seed, winner", [(2, 0), (1, 1)])
@pytest.mark.parametrize("mode", ["single", "loop", "parallel", "resume"])
def test_scaler_search_repeats_the_better_fit(classes, seed, winner, mode, monkeypatch, tmp_path):
    x = pd.DataFrame(np.random.default_rng(seed).normal(size=(120, 3)), columns=list("abc"))
    y = x.a * x.b
    if classes:
        y = np.digitize(y, np.arange(1, classes) / classes - 0.5)
    x.loc[::5, "b"] = np.nan
    x["d"] = list("xyz") * 40

    options = {}
    if mode != "single":
        options = dict(n_ens=3, member_params=[{}, {"model_params": {"exponent": 1.5}},
                                               {"random_state": None}])
    if mode == "parallel":
        monkeypatch.setattr(sklearn_mod, "resolve_device_plan",
                            lambda *_: [torch.device("cpu", i) for i in (0, 1, 0)])

    def fit(scaler, **kwargs):
        return _est(MasaClassifier if classes else MasaRegressor,
                    {**SMALL, "n_rounds": 1, "max_centers": 60, "selection_rows": 50},
                    numeric_scaler=scaler, numeric_missing="indicator",
                    cat_encoding="onehot" if seed % 2 else "embedding", **options).fit(
                        x, y, eval_set=[(x, y)], **kwargs)

    singles = [fit(s) for s in SCALERS]
    assert min(range(2), key=lambda i: singles[i].model_.search[:, -1].min()) == winner
    if mode == "resume":
        def interrupt(info):
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            fit(SCALERS, checkpoint_dir=tmp_path, callbacks=[interrupt])
        assert (tmp_path / "member000.pt").exists()
        est = fit(SCALERS, checkpoint_dir=tmp_path)
    else:
        est = fit(SCALERS)
    assert est.member_evals_results_ == singles[winner].member_evals_results_
    for actual, expected in zip(est.models_[1:], singles[winner].models_[1:], strict=True):
        for name, value in expected.named_buffers():
            assert torch.equal(getattr(actual, name), value)
    assert est.preprocessor_.numeric_scaler == SCALERS[winner]
    search = est.model_.search
    for i, single in enumerate(singles):
        assert torch.equal(search[search[:, 0] == i, 1:], single.model_.search)
    for name, value in singles[winner].model_.named_buffers():
        if name != "search":
            assert torch.equal(getattr(est.model_, name), value)
    np.testing.assert_array_equal(est._predict_transformed(x),
                                  singles[winner]._predict_transformed(x))


@pytest.mark.parametrize("options, message", [
    ({"numeric_scaler": ()}, "non-empty"),
    ({"numeric_scaler": ("none", "bad")}, "numeric_scaler"),
    ({"numeric_scaler": ("none", "none")}, "distinct"),
    ({"model": "resnet"}, "xrfm"),
    ({"estimate_cols": ["a", "b"]}, "estimate_cols"),
])
def test_scaler_search_errors(options, message):
    x = pd.DataFrame(_normal(30, 2).numpy(), columns=["a", "b"])
    with pytest.raises(ValueError, match=message):
        _est(**{"numeric_scaler": SCALERS, **options}).fit(x, x.a)


def test_scaler_search_tie_and_singleton(mixed, capsys):
    x, y = mixed
    est = _est(numeric_scaler=SCALERS[::-1], verbose=1).fit(x, np.ones(len(y)))
    assert est.preprocessor_.numeric_scaler == "midrank"
    assert "midrank" in capsys.readouterr().out
    only = _est(numeric_scaler=["standard"]).fit(x, y)
    assert torch.equal(only.model_.search, _est().fit(x, y).model_.search)


@pytest.mark.parametrize("columns, searches", [(["c"], 1), (["c", "flag"], 1), (["a", "c"], 2)])
def test_scaler_search_runs_once_where_the_scalers_agree(monkeypatch, mixed, columns, searches):
    x, y = mixed
    x = x.assign(flag=np.arange(len(x)) % 2 == 0).astype({"flag": object})
    alone = _est().fit(x[columns], y)
    select, calls = xrfm.TabularXRFM._select, []
    monkeypatch.setattr(xrfm.TabularXRFM, "_select",
                        lambda *args: calls.append(1) or select(*args))
    est = _est(numeric_scaler=SCALERS).fit(x[columns], y)
    assert len(calls) == searches
    if searches == 1:
        assert est.preprocessor_.numeric_scaler == SCALERS[0]
        np.testing.assert_array_equal(est.predict(x[columns]), alone.predict(x[columns]))


@pytest.mark.parametrize("call", [3, 14])  # one in the search with each scaler
def test_scaler_search_ignores_an_error_that_is_no_number(monkeypatch, mixed, call):
    x, y = mixed
    error, calls = xrfm.squared_error, []

    def broken(*args):
        calls.append(1)
        return math.nan if len(calls) == call else error(*args)

    monkeypatch.setattr(xrfm, "squared_error", broken)
    est = _est(numeric_scaler=SCALERS).fit(x, y)
    search = est.model_.search
    assert search[:, -1].isnan().sum() == 1
    assert int(search[call - 1, 0]) == (call > len(search) // 2)
    known = search[~search[:, -1].isnan()]
    winner = SCALERS[int(known[known[:, -1].argmin(), 0])]
    assert est.preprocessor_.numeric_scaler == winner
    calls.clear()
    monkeypatch.setattr(xrfm, "squared_error", error)
    np.testing.assert_array_equal(est.predict(x), _est(numeric_scaler=winner).fit(x, y).predict(x))


def test_screen_draws_from_the_selection_and_leaves_its_generator_alone(monkeypatch):
    x, y = _normal(150, 3), _normal(150, 1, seed=1)
    calls, select = [], xrfm.TabularXRFM._select

    def record(self, x, y, weight, rows, test, some, **kwargs):
        calls.append((rows, test, some))
        return select(self, x, y, weight, rows, test, some, **kwargs)

    monkeypatch.setattr(xrfm.TabularXRFM, "_select", record)
    params = dict(**SMALL, selection_rows=79, max_centers=40)
    full = _module(x, y, **params)
    model = _module(x, y, screen_rows=31, **params)
    # Here the screen chooses a different bandwidth from the unrestricted search.
    assert full.choice[1] == 1 and model.choice[1] == 0
    assert (model.search[:, 0] == 1.0).all()
    original, (small, held, sample), second = calls
    for before, after in zip(original, second, strict=True):
        assert torch.equal(before, after)
    assert torch.equal(small, xrfm._thin(original[0], 31))
    assert torch.equal(held, original[1])
    draw = torch.Generator().manual_seed(0)
    model._spread(y, draw)
    assert torch.equal(sample, model._some(small, draw))


def test_the_final_fit_draws_other_rows_than_the_search(monkeypatch):
    states = []
    for name in ("_some", "_spread"):
        draw = getattr(xrfm.TabularXRFM, name)
        monkeypatch.setattr(xrfm.TabularXRFM, name, lambda self, z, g, draw=draw:
                            states.append(bytes(g.get_state().numpy())) or draw(self, z, g))
    _module(_normal(150, 3), _normal(150, 1, seed=1), **SMALL, selection_rows=79, max_centers=40)
    assert len(states) >= 4 and len(set(states)) == len(states)


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("scaler", ["standard", SCALERS])
def test_screen_repeats_the_full_fit_for_the_same_pair(classes, scaler):
    x = _normal(160, 3).numpy()
    y = x[:, 0] * x[:, 1]
    cls = MasaClassifier if classes else MasaRegressor
    if classes:
        y = np.digitize(y, np.arange(1, classes) / classes - 0.5)
    params = {**SMALL, "selection_rows": 96, "max_centers": 70, "bandwidths": [0.1, 3.0]}
    full = _est(cls, params, numeric_scaler=scaler).fit(x, y)
    est = _est(cls, dict(params, screen_rows=48), numeric_scaler=scaler).fit(x, y)
    assert est.preprocessor_.numeric_scaler == full.preprocessor_.numeric_scaler
    search = full.model_.search
    keep = search[:, -5] == 3.0
    if scaler == SCALERS:
        keep &= search[:, 0] == full.model_.scaler_index()
    assert est.model_.choice[1] == 1
    assert torch.equal(est.model_.search, search[keep])
    for name, value in full.model_.named_buffers():
        if name != "search":
            assert torch.equal(getattr(est.model_, name), value)
    predict = cls.predict_proba if classes else cls.predict
    np.testing.assert_array_equal(predict(est, x), predict(full, x))


@pytest.mark.parametrize("screen, params, scaler, columns", [
    (240, SMALL, SCALERS, ["a", "c"]),  # all rows outside the holdout
    (160, SMALL, SCALERS, ["a", "c"]),  # 1.5 times as many: too little to save
    (60, dict(SMALL, selection_rows=60), SCALERS, ["a"]),
    (61, dict(SMALL, selection_rows=60), "standard", ["a"]),
    (10, dict(SMALL, bandwidths=1.0), "standard", ["a"]),
    (10, dict(SMALL, bandwidths=[1.0, 1.0]), "standard", ["a"]),
    (10, dict(SMALL, bandwidths=1.0), SCALERS, ["c"]),  # identical blocks
    (10, dict(settings=dict(metric="diag", bandwidth=1., ridge=0.1, path=[0.1])),
     "standard", ["a"]),
])
def test_screen_skips_a_redundant_search(monkeypatch, mixed, screen, params, scaler, columns):
    x, y = mixed
    calls, some = [], xrfm.TabularXRFM._some
    monkeypatch.setattr(xrfm.TabularXRFM, "_some",
                        lambda self, z, g: calls.append(len(z)) or some(self, z, g))
    full = _est(params=params, numeric_scaler=scaler).fit(x[columns], y)
    expected, calls = calls, []
    est = _est(params=dict(params, screen_rows=screen), numeric_scaler=scaler).fit(x[columns], y)
    assert calls == expected
    for name, value in full.model_.named_buffers():
        assert torch.equal(getattr(est.model_, name), value)


@pytest.mark.parametrize("bad", [(0,), (1,), (0, 1), (2,)])
def test_screen_without_a_finite_solution(monkeypatch, mixed, bad):
    x, y = mixed
    params = dict(SMALL, bandwidths=1.0, selection_rows=120)
    full = _est(params=params, numeric_scaler=SCALERS).fit(x, y)
    calls, select = [], xrfm.TabularXRFM._select

    def broken(self, *args, **kwargs):
        calls.append(len(args[3]))
        if len(calls) - 1 in bad:
            raise NonFiniteError("no finite solution")
        return select(self, *args, **kwargs)

    monkeypatch.setattr(xrfm.TabularXRFM, "_select", broken)
    est = _est(params=dict(params, screen_rows=60), numeric_scaler=SCALERS).fit(x, y)
    if len(bad) == 1 and bad != (2,):
        assert calls == [60, 60, 120]
        assert est.preprocessor_.numeric_scaler == SCALERS[1 - bad[0]]
        assert (est.model_.search[:, 0] == 1 - bad[0]).all()
        return
    # Without a pair that solves both sizes, the search is that without a screen.
    assert calls == [60, 60, 120, 120] if bad == (0, 1) else [60, 60, 120, 120, 120]
    for name, value in full.model_.named_buffers():
        assert torch.equal(getattr(est.model_, name), value)
    np.testing.assert_array_equal(est.predict(x), full.predict(x))


def test_screen_finds_the_scaler_that_solves_the_full_size(monkeypatch, mixed):
    x, y = mixed
    params = dict(SMALL, bandwidths=1.0, selection_rows=120, screen_rows=60)
    winner = _est(params=params, numeric_scaler=SCALERS).fit(x, y).preprocessor_.numeric_scaler
    select = xrfm.TabularXRFM._select
    table = _est(params=params, numeric_scaler=winner).fit(x, y).preprocessor_.transform(x)[0]

    def broken(self, x, y, weight, rows, *args, **kwargs):
        if len(rows) == 120 and np.isin(x[:, 0].cpu(), table[:, 0]).all():
            raise NonFiniteError("no finite solution")
        return select(self, x, y, weight, rows, *args, **kwargs)

    monkeypatch.setattr(xrfm.TabularXRFM, "_select", broken)
    est = _est(params=params, numeric_scaler=SCALERS).fit(x, y)
    assert {winner, est.preprocessor_.numeric_scaler} == set(SCALERS)
    np.testing.assert_array_equal(est.refit(x, y).predict(x), est.predict(x))


@pytest.mark.parametrize("screen", [None, 60])
def test_a_tie_goes_to_the_first_scaler(monkeypatch, mixed, screen):
    x, y = mixed
    monkeypatch.setattr(xrfm, "squared_error", lambda *args, **kwargs: 1.0)
    params = dict(SMALL, selection_rows=120, screen_rows=screen)
    est = _est(params=params, numeric_scaler=SCALERS).fit(x, y)
    first = _est(params=params, numeric_scaler=SCALERS[0]).fit(x, y)
    assert est.preprocessor_.numeric_scaler == SCALERS[0]
    np.testing.assert_array_equal(est.predict(x), first.predict(x))


def test_screen_ensemble_round_trip_and_resume(mixed, tmp_path, capsys, monkeypatch):
    x, y = mixed
    base = _est(params=dict(SMALL, screen_rows=10), numeric_scaler=SCALERS, n_ens=2, verbose=1)
    est = clone(base).fit(x, y, checkpoint_dir=tmp_path / "checkpoint")
    lines = capsys.readouterr().out
    assert lines.count("stage 1 bandwidth") == 6  # two scalers, then only one
    assert lines.count("stage 2 bandwidth") == 2
    assert [m.search.shape[1] for m in est.models_] == [6, 5]
    est.save_model(tmp_path / "saved")
    expected = est.predict(x)

    def fail(*args, **kwargs):
        pytest.fail("searched again")

    monkeypatch.setattr(xrfm.TabularXRFM, "_select", fail)
    resumed = base.fit(x, y, checkpoint_dir=tmp_path / "checkpoint")
    for other in (resumed, MasaRegressor.load_model(tmp_path / "saved"),
                  pickle.loads(pickle.dumps(est))):
        assert other.model_.screen_rows == 10
        np.testing.assert_array_equal(other.predict(x), expected)
        np.testing.assert_array_equal(other.refit(x, y).predict(x), expected)


def test_screen_defaults_for_older_fits(mixed, tmp_path):
    x, y = mixed
    est = _est().fit(x, y)
    est.save_model(tmp_path)
    del est.model_.screen_rows  # as in a pickle of 0.22
    for old, rows in ((pickle.loads(pickle.dumps(est)), None),
                      (MasaRegressor.load_model(tmp_path), 2000)):
        assert old.model_.screen_rows == rows
        np.testing.assert_array_equal(old.predict(x), est.predict(x))
        np.testing.assert_array_equal(old.refit(x, y).predict(x), est.predict(x))


@pytest.mark.parametrize("rows, params, first", [
    (3750, {}, 3000),  # four fifths of the rows choose the settings
    (3755, {}, 2000),
    (6000, {}, 2000),
    (6000, {"screen_rows": None}, 4000),
    (6000, {"selection_rows": 2000}, 2000),
])
def test_the_default_screens_from_3000_selection_rows(monkeypatch, rows, params, first):
    class Found(Exception):
        pass

    def choose(self, candidates, y, weight, rows, test, some, stage=""):
        raise Found(len(rows), stage)

    monkeypatch.setattr(xrfm.TabularXRFM, "_choose", choose)
    x = np.random.default_rng(0).normal(size=(rows, 2))
    with pytest.raises(Found) as found:
        MasaRegressor(**xrfm_params(), model_params=params).fit(x, x[:, 0])
    assert found.value.args == (first, "stage 1 " if rows > 3750 and not params else "")


@pytest.mark.parametrize("bad", [9, True, 10.0, "10"])
def test_screen_rows_needs_an_integer(mixed, bad):
    with pytest.raises(ValueError, match="screen_rows must be an int of at least 10"):
        _est(params=dict(screen_rows=bad)).fit(*mixed)


def test_scaler_search_round_trip(mixed, tmp_path):
    from sklearn.ensemble import BaggingRegressor

    from masamlp import cross_fit

    x, y = mixed
    base = clone(_est(params=PLAIN).set_params(numeric_scaler=SCALERS))
    est = clone(base).set_params(restore_best=True).fit(x, y, eval_set=[(x, y)])
    est.save_model(tmp_path)
    for other in (MasaRegressor.load_model(tmp_path), pickle.loads(pickle.dumps(est))):
        assert other.get_params()["numeric_scaler"] == SCALERS
        np.testing.assert_array_equal(other.predict(x), est.predict(x))
    again = est.refit(x, y)
    assert again.numeric_scaler == est.preprocessor_.numeric_scaler
    np.testing.assert_array_equal(again.predict(x), est.predict(x))
    with pytest.raises(ValueError, match="init_model"):
        clone(base).fit(x, y, init_model=est)
    assert np.isfinite(cross_fit(base, x, y, cv=2).oof_prediction_).all()
    numbers = _normal(60, 3).numpy()
    bag = BaggingRegressor(base, n_estimators=2, random_state=0).fit(numbers, numbers[:, 0])
    assert np.isfinite(bag.predict(numbers)).all()


def test_scaler_search_keeps_the_centers_of_a_fixed_fit(mixed):
    x, y = mixed
    params = {**PLAIN, "max_centers": 40}
    est = _est(params=params, numeric_scaler=SCALERS).fit(x, y)
    winner = _est(params=params, numeric_scaler=est.preprocessor_.numeric_scaler).fit(x, y)
    np.testing.assert_array_equal(est.predict(x), winner.predict(x))


@pytest.mark.parametrize("bad", [0, 1])
def test_scaler_search_goes_on_without_a_scaler_that_has_no_solution(monkeypatch, mixed, bad):
    x, y = mixed
    select, calls = xrfm.TabularXRFM._select, []

    def broken(self, *args):
        calls.append(1)
        if len(calls) - 1 == bad:
            raise NonFiniteError("no finite solution")
        return select(self, *args)

    alone = _est(numeric_scaler=SCALERS[1 - bad]).fit(x, y)
    monkeypatch.setattr(xrfm.TabularXRFM, "_select", broken)
    est = _est(numeric_scaler=SCALERS).fit(x, y)
    assert est.preprocessor_.numeric_scaler == SCALERS[1 - bad]
    np.testing.assert_array_equal(est.predict(x), alone.predict(x))
    np.testing.assert_array_equal(est.refit(x, y).predict(x), alone.predict(x))


def test_scaler_search_without_any_solution_is_an_error(monkeypatch, mixed):
    def never(self, *args):
        raise NonFiniteError("no finite solution")

    monkeypatch.setattr(xrfm.TabularXRFM, "_select", never)
    with pytest.raises(NonFiniteError, match="no finite solution"):
        _est(numeric_scaler=SCALERS).fit(*mixed)


def test_a_search_without_any_number_is_an_error(monkeypatch, mixed):
    monkeypatch.setattr(xrfm, "squared_error", lambda *_: math.nan)
    with pytest.raises(NonFiniteError, match="no finite solution"):
        _est(numeric_scaler=SCALERS).fit(*mixed)


def test_realpack_survives_a_first_member_without_a_solution(monkeypatch, mixed):
    x, y = mixed
    solve, calls = xrfm.TabularXRFM.solve, []

    def broken(self, *args):
        calls.append(1)
        if len(calls) == 1:
            raise NonFiniteError("no finite solution")
        return solve(self, *args)

    monkeypatch.setattr(xrfm.TabularXRFM, "solve", broken)
    members = [{"model_params": {"exponent": e}} for e in (1.0, 1.5)]
    pack = RealPackRegressor(_est(numeric_scaler=SCALERS), n_members=2, top_k=1,
                             member_params=members).fit(x, y, eval_set=(x, y))
    assert [r["diverged"] for r in pack.selection_records_] == [True, False]
    assert np.isfinite(pack.predict(x)).all()


def test_two_scalers_give_a_warning_once():
    days = pd.date_range("2020-01-01", periods=60).strftime("%Y-%m-%d")
    x = pd.DataFrame({"a": np.arange(60.0), "d": days})
    given = []
    for scaler in ("standard", SCALERS):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            _est(numeric_scaler=scaler).fit(x, x.a, eval_set=[(x, x.a), (x, x.a)])
        given.append(sorted(str(w.message) for w in said))
    assert any("dates" in m for m in given[0]) and given[0] == given[1]



def test_only_an_all_missing_category():
    X = pd.DataFrame({"a": pd.Series([None] * 60, dtype=object)})
    model = MasaClassifier(**xrfm_params(), device="cpu", random_state=0)
    model.fit(X, np.arange(len(X)) % 2)
    np.testing.assert_allclose(model.predict_proba(X), 0.5)


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("scaler", ["standard", SCALERS])
def test_refit_repeats_the_winner_without_selection(mixed, tmp_path, monkeypatch, classes, scaler):
    x, y = mixed
    cls = MasaClassifier if classes else MasaRegressor
    predict = cls.predict_proba if classes else cls.predict
    if classes:
        y = np.digitize(y, np.arange(1, classes))
    est = _est(cls, params=None, numeric_scaler=scaler).fit(x, y)
    expected = predict(est, x)
    est.save_model(tmp_path / "first")

    def fail(*args):
        pytest.fail("refit ran the grid search")

    monkeypatch.setattr(xrfm.TabularXRFM, "_select", fail)
    again = est.refit(x, y)
    assert est.numeric_scaler == scaler and len(est.model_.search) > 1
    assert again.numeric_scaler == est.preprocessor_.numeric_scaler
    settings = again.get_params()["model_params"]["settings"]
    assert clone(again).model_params["settings"] == settings
    again.save_model(tmp_path / "again")
    for other in (again, cls.load_model(tmp_path / "first").refit(x, y),
                  cls.load_model(tmp_path / "again").refit(x, y), clone(again).fit(x, y)):
        assert other.model_.search.shape == (1, 5)
        np.testing.assert_array_equal(predict(other, x), expected)


@pytest.mark.parametrize("metric, rounds", [("full", 0), ("full", 2), ("diag", 1), ("diag", 2)])
def test_refit_follows_only_the_winning_branch(mixed, monkeypatch, metric, rounds):
    x, y = mixed
    # Round zero, two full rounds, two diagonal rounds. Each has two ridges.
    full = [4, 5, 3, 2] if metric == "full" else [6, 7, 5, 4]
    diag = [5, 3, 1, 2] if rounds == 2 and metric == "diag" else [5, 3, 4, 6]
    errors = iter([9, 0 if rounds == 0 else 8, *full, *diag])
    params = dict(n_rounds=2, bandwidths=1.1, ridges=[0.01, 0.1])
    with monkeypatch.context() as patch:
        patch.setattr(xrfm, "squared_error", lambda *_: next(errors))
        est = _est(params=params).fit(x, y)
    again = est.refit(x, y)
    assert again.model_params["settings"] == {
        "bandwidth": 1.1, "metric": metric if rounds else "diag",  # the same without an update
        "path": [0.1, 0.01 if metric == "full" else 0.1][:rounds],
        "ridge": 0.01 if metric == "diag" and rounds == 2 else 0.1,
    }
    np.testing.assert_array_equal(again.predict(x), est.predict(x))


def test_refit_keeps_member_settings_and_asks_for_weights(mixed, tmp_path):
    x, y = mixed
    weights = np.linspace(0, 2, len(x))
    members = [{"model_params": {"metric": "full"}},
               {"random_state": 5, "model_params": {"metric": "diag", "exponent": 1.5}}]
    est = _est(MasaClassifier, numeric_scaler=SCALERS, n_ens=2, member_params=members)
    est.fit(x, y > 1, weights)
    with pytest.warns(UserWarning, match="sample_weight"):
        est.refit(x, y > 1)
    again = est.refit(x, y > 1, weights)
    assert [p["model_params"]["metric"] for p in again.member_params] == ["full", "diag"]
    assert "settings" not in members[0]["model_params"]
    again.save_model(tmp_path)
    loaded = MasaClassifier.load_model(tmp_path)
    for other in (again, loaded.refit(x, y > 1, weights)):
        assert all(len(net.search) == 1 for net in other.models_)
        np.testing.assert_array_equal(other.predict_proba(x), est.predict_proba(x))


@pytest.mark.parametrize("scaler", ["standard", SCALERS])
def test_refit_of_plain_regression_keeps_the_draw_of_centers(mixed, scaler):
    x, y = mixed
    est = _est(params={**PLAIN, "max_centers": 40}, numeric_scaler=scaler).fit(x, y)
    again = est.refit(x, y)
    assert len(again.model_.search) == 0  # there was nothing to choose, so nothing was tried
    np.testing.assert_array_equal(again.predict(x), est.predict(x))


def test_refit_of_a_diagonal_metric_by_choice(mixed, monkeypatch):
    x, y = mixed
    errors = iter([3, 2, 1])  # every update of the metric helps
    with monkeypatch.context() as patch:
        patch.setattr(xrfm, "squared_error", lambda *_: next(errors))
        est = _est(params=dict(metric="diag", n_rounds=2, bandwidths=1.1, ridges=0.01)).fit(x, y)
    again = est.refit(x, y)
    assert again.model_params["settings"]["path"] == [0.01, 0.01] and not again.model_.both
    np.testing.assert_array_equal(again.predict(x), est.predict(x))


def test_refit_on_a_constant_target(mixed):
    x, y = mixed
    est = _est(params=dict(n_rounds=2, bandwidths=1.1, metric="full")).fit(x, y)
    settings = {"bandwidth": 1.1, "metric": "full", "path": [0.1, 0.1], "ridge": 0.1}
    est.model_.refit_params = lambda: {"settings": settings}
    again = est.refit(x, np.full(len(x), 3.0))
    np.testing.assert_allclose(again.predict(x), 3, atol=1e-6)


def test_refit_without_a_solution_says_to_search_again(mixed, monkeypatch):
    x, y = mixed
    est = _est().fit(x, y)

    def fail(*args):
        raise NonFiniteError("no solution")

    monkeypatch.setattr(xrfm.TabularXRFM, "_replay", fail)
    with pytest.raises(NonFiniteError, match="no solution. .*fit a new model"):
        est.refit(x, y)


@pytest.mark.parametrize("scale", [1, 1e-60, 1e60])
def test_refit_takes_what_was_chosen_where_float32_sees_no_difference(mixed, monkeypatch, scale):
    x, y = mixed
    errors = iter(np.array([1 + 1e-9, 1.0, 1, 1 - 1e-9]) * scale)
    with monkeypatch.context() as patch:
        patch.setattr(xrfm, "squared_error", lambda *_: next(errors))
        params = dict(n_rounds=1, metric="full", bandwidths=1.1, ridges=[0.1, 1])
        est = _est(params=params).fit(x, y)
    assert len(set(est.model_.search[:, -1].tolist())) == 1
    again = est.refit(x, y)
    assert again.model_params["settings"]["path"] == [1] and again.model_.ridges == (1, 1)
    np.testing.assert_array_equal(again.predict(x), est.predict(x))


def test_a_diagonal_metric_stays_one_where_the_selection_sees_a_constant(mixed):
    x, _ = mixed
    y = np.zeros(len(x))
    y[3] = 1
    settings = {"bandwidth": 1.5, "metric": "diag", "path": [0.01, 0.01], "ridge": 0.01}
    for seed in range(5):
        est = _est(params={"settings": settings, "selection_rows": 20}, random_state=seed)
        assert est.fit(x, y).model_.metric.ndim == 1


def test_refit_with_the_plain_distance_holds_no_matrix(mixed):
    x, y = mixed
    for params in (PLAIN, {**PLAIN, "ridges": [0.01, 0.1]}):
        est = _est(params=params).fit(x, y)
        again = est.refit(x, y)
        assert est.model_.metric.ndim == 2 and again.model_.metric.ndim == 1
        np.testing.assert_array_equal(again.predict(x), est.predict(x))


@pytest.mark.parametrize("params", [PLAIN, {"n_rounds": 1}, {"n_rounds": 1, "metric": "diag"}])
def test_refit_repeats_the_fit_and_not_later_changes(mixed, params):
    x, y = mixed
    est = _est(params=params).fit(x, y)
    before = est.predict(x)
    est.set_params(model_params={"ridges": [5.0], "metric": "full"}, numeric_scaler="midrank")
    np.testing.assert_array_equal(est.refit(x, y).predict(x), before)


def test_refit_of_a_model_that_kept_no_choice(mixed, tmp_path):
    x, y = mixed
    est = _est().fit(x, y)
    est.save_model(tmp_path)
    (file,) = tmp_path.rglob("model_state.pt")
    state = torch.load(file, weights_only=True)
    del state["choice"]  # as saved by 0.21
    torch.save(state, file)
    old = MasaRegressor.load_model(tmp_path)
    del est.model_.choice  # as in a pickle of 0.21
    for model in (old, est):
        np.testing.assert_array_equal(model.predict(x), old.predict(x))
        with pytest.raises(ValueError, match="before 0.22"):
            model.refit(x, y)


def test_refit_after_another_model_or_with_empty_member_params(mixed):
    x, y = mixed
    net = MasaRegressor(n_epochs=1, device="cpu", restore_best=True).fit(x, y, eval_set=[(x, y)])
    net.set_params(model="xrfm", numeric_scaler="standard")
    with pytest.raises(ValueError, match="another model"):
        net.refit(x, y)
    est = _est(params=PLAIN, n_ens=2, member_params=[{"model_params": None}, {}]).fit(x, y)
    np.testing.assert_array_equal(est.refit(x, y).predict(x), est.predict(x))


def test_settings_replace_the_grid(mixed):
    x, y = mixed
    settings = dict(metric="diag", bandwidth=1.1, path=[0.1, 0.01], ridge=0)
    params = dict(settings=settings, n_rounds=-1, bandwidths=[], ridges=-1, metric="ignored")
    est = _est(params=params).fit(x, y)
    assert est.model_.search[0, :4].tolist() == pytest.approx([1.1, 0, 2, 0])
    assert est.refit(x, y).model_params["settings"] == settings
    with pytest.raises(ValueError, match="one numeric_scaler"):
        _est(params=params, numeric_scaler=SCALERS).fit(x, y)


@pytest.mark.parametrize("bad", [
    {"metric": "auto"}, {"bandwidth": 0}, {"bandwidth": [1]}, {"ridge": -1},
    {"ridge": np.inf}, {"path": [np.nan]}, {"path": [-1]}, {"path": 1}, {"extra": 0},
    {"ridge": True}, {"path": [True]}, {}, "full",
])
def test_bad_settings(mixed, bad):
    x, y = mixed
    settings = dict(metric="full", bandwidth=1, path=[], ridge=0)
    if bad and isinstance(bad, dict):
        bad = {**settings, **bad}
    with pytest.raises(ValueError, match="settings (needs|bandwidth|path|ridge)"):
        _est(params={"settings": bad}).fit(x, y)
