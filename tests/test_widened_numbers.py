"""The same numbers and categories in tables of float64, float32 and widened float32."""

import pickle
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.treemix import _joined, _trees
from masamlp.utils.validation import as_table

KINDS = [TabularPreprocessor, FieldTokenizer]


def parts(pre, x):
    return np.concatenate(pre.transform(x), axis=1)


def codes(pre, x):
    return pre.transform(x)[1][:, 0].tolist()


def widen(x):
    return x.astype("float32").astype(float)


def form(x, dtype):
    return widen(x) if dtype == "widened" else x.astype(dtype)


class Table:
    def __init__(self, df):
        self.df, self.shape = df, df.shape

    def to_pandas(self):
        return self.df


TYPES = ["float64", "float32", "widened"]


@pytest.mark.parametrize("scaler", ["quantile", "midrank"])
@pytest.mark.parametrize("fit", TYPES)
@pytest.mark.parametrize("later", TYPES)
@pytest.mark.parametrize("values", [
    [.1, .3, .5, .7, .49637123], [4.99, 19.99, 99.95, 1048576.25],
    [40.712776, 40.812345, 40.912345], [-1e-9, 2.5e-9, 7e-8],
    [3933 / 1024, 7951 / 1024, 15886 / 1024], [1 / 7, 3 / 7, 100 / 7],
])
def test_repeated_ranks(values, fit, later, scaler):
    x = pd.DataFrame({"v": values})
    train, rows = form(x, fit), form(x, later)
    fitted = TabularPreprocessor(scaler).fit(pd.concat([train] * 8))
    pre = TabularPreprocessor.from_state(*fitted.get_state())
    whole = pre.transform(rows)[0]
    np.testing.assert_allclose(whole, fitted.transform(train)[0], atol=1e-4)
    alone = [pre.transform(rows.iloc[[i]])[0] for i in range(len(rows))]
    np.testing.assert_array_equal(whole, np.concatenate(alone))


def amounts():
    r = np.random.default_rng(0)
    often = r.choice([4.99, 9.99, 19.99, 49.99, 99.95], 2000)
    v = np.where(r.random(2000) < .5, often, np.round(r.lognormal(10.5, 1.5, 2000), 2))
    return pd.DataFrame({"v": v})


@pytest.mark.parametrize("filled", ["float32", "double", "long amounts"])
def test_repeated_decimals_beside_long_numbers(filled):
    r = np.random.default_rng(0)
    x = amounts() if filled == "long amounts" else pd.DataFrame({
        "v": r.choice([.1, .2, .3, .4, .6, .7, .8, .9], 2000),
    })
    train = widen(x)
    if filled != "long amounts":
        train.loc[::20, "v"] = np.float32(.49637123) if filled == "float32" else .49637123
    pre = TabularPreprocessor().fit(train)
    rows = np.arange(len(x)) % 20 > 0
    np.testing.assert_allclose(parts(pre, x)[rows], parts(pre, train)[rows], atol=1e-4)


def test_one_large_price_leaves_the_others_alone():
    x = amounts()
    x.loc[0, "v"] = 1048576.25
    pre = TabularPreprocessor().fit(x)
    small = x[x.v < 1e4]
    for later in (small.astype("float32"), widen(small)):
        np.testing.assert_allclose(parts(pre, later), parts(pre, small), atol=1e-4)


def test_a_missing_cell_in_another_row():
    x = pd.DataFrame({"v": np.r_[1048576.25, np.nan, np.tile([4.99, 19.99], 50)], "t": "a"})
    pre, narrow = TabularPreprocessor().fit(x), x.astype({"v": "float32"})
    rows = np.stack([narrow.iloc[i].to_numpy() for i in [3, 1]])
    for table in (rows, pd.DataFrame(rows, columns=x.columns)):
        np.testing.assert_array_equal(parts(pre, table[:1]), parts(pre, table)[:1])


def test_exact_ranks_win_over_a_nearby_jump():
    x = pd.DataFrame({"v": [.5, .50000001, 2097152.2, 2097152.25]})
    pre = TabularPreprocessor().fit(pd.concat([x] * 10))
    assert (np.diff(pre.transform(x)[0][:, 0]) > 0).all()


@pytest.mark.parametrize("fit", TYPES)
@pytest.mark.parametrize("later", TYPES)
def test_the_smallest_and_the_largest_number(fit, later):
    """Their normal scores change fast, even if each fills one row."""
    for v in (5000 + np.arange(120) / 100, np.arange(1, 90) / 7, np.arange(8000, 9000) / 1024):
        x = pd.DataFrame({"v": v})
        pre = TabularPreprocessor().fit(form(x, fit))
        np.testing.assert_allclose(parts(pre, form(x, later)), parts(pre, form(x, fit)), atol=.02)


@pytest.mark.parametrize("scaler", ["quantile", "midrank"])
def test_a_fit_on_doubles_ranks_them_as_before(scaler):
    r, n = np.random.default_rng(0), 2000
    x = pd.DataFrame({
        "prices": amounts().v, "share": np.where(r.random(n) < 0.5, 0.3, r.random(n)),
        "halves": np.where(r.random(n) < 0.5, 0.3, r.integers(0, 9, n)),
        "wide": (r.integers(1, 900, n) / 10).astype("f").astype(float),
        "seconds": 1.7e9 + r.integers(0, 10**6, n), "steps": 1e6 + r.integers(0, 9000, n) / 1024,
        "days": 2459000 + r.integers(0, 24, n) / 24, "near": 5e5 + r.integers(0, 900, n) / 1e3,
    })
    pre = TabularPreprocessor(scaler).fit(x)
    meta, arrays = pre.get_state()
    former = TabularPreprocessor.from_state({**meta, "same_values": False}, arrays)
    between = x + (x.max() - x.min()).to_numpy() * r.random(x.shape)  # no numbers of `fit`
    for rows in (x, between):
        np.testing.assert_array_equal(pre.transform(rows)[0], former.transform(rows)[0])


@pytest.mark.parametrize("scaler", ["quantile", "midrank"])
@pytest.mark.parametrize("seed", [3, 7, 8])
def test_knots_that_interpolation_writes_twice(scaler, seed):
    x = pd.DataFrame({"v": np.random.default_rng(seed).integers(1, 5, 700) / 10})
    pre = TabularPreprocessor(scaler).fit(widen(x))
    np.testing.assert_allclose(parts(pre, x), parts(pre, widen(x)), atol=1e-4)


def test_days_with_fractions_of_a_second():
    """Neighbours are nearly equal, and the whole recording is not."""
    x = pd.DataFrame({"t": 739000.42 + np.arange(500) / 100 / 86400})
    pre = TabularPreprocessor().fit(x)
    assert len(np.unique(pre.transform(x)[0])) == x.t.nunique()


def test_a_pickle_is_as_small_as_a_saved_model():
    x = pd.DataFrame(np.random.default_rng(0).normal(size=(1000, 20)))
    pre = TabularPreprocessor().fit(x)
    size = sum(a.nbytes for a in pre.get_state()[1].values())
    assert len(pickle.dumps(pre)) < 2 * size
    np.testing.assert_array_equal(parts(pickle.loads(pickle.dumps(pre)), x), parts(pre, x))


@pytest.mark.parametrize("kind", KINDS)
def test_a_pickle_of_an_earlier_version(kind):
    x = amounts()
    pre = kind().fit(x)
    want = parts(pre, x)
    pre.same_values_ = False
    for name in ("steps_", "edges_", "held_", "decimal_categories_"):
        vars(pre).pop(name, None)
    np.testing.assert_array_equal(parts(pickle.loads(pickle.dumps(pre)), x), want)


@pytest.mark.parametrize("train_wide", [True, False])
def test_a_token_cell_for_a_repeated_number(train_wide):
    x = pd.DataFrame({"v": np.r_[np.tile([.1, .7], 100), np.arange(50) / 51, 1048576.25]})
    pre = FieldTokenizer().fit(widen(x) if train_wide else x)
    pre = FieldTokenizer.from_state(*pre.get_state())
    np.testing.assert_array_equal(parts(pre, x[:2]), parts(pre, widen(x[:2])))


def test_a_widened_category_of_six_digits():
    x = pd.DataFrame({"c": [70000.2, 70000.3, -70000.7]})
    pre = TabularPreprocessor(categorical_features=[0]).fit(x)
    assert codes(pre, x.astype("float32").astype(float)) == codes(pre, x)
    assert 0 not in codes(pre, x)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_many_narrow_columns_are_read_as_each_alone(dtype):
    x = pd.DataFrame(np.arange(1, 601).reshape(6, 100) / 10)
    pre = TabularPreprocessor().fit(x)
    later = x.astype(dtype)
    alone = [TabularPreprocessor().fit(x[[j]]).transform(later[[j]])[0][:, 0] for j in range(100)]
    np.testing.assert_array_equal(pre.transform(later)[0], np.column_stack(alone))


@pytest.mark.parametrize("kind", KINDS)
def test_a_column_with_missing_cells_in_every_type(kind):
    x = pd.DataFrame({"v": np.tile(np.r_[np.arange(1, 10) / 10, np.nan], 12)})
    wide = x.astype("float32").astype(float)
    forms = [x, x.astype("float32"), x.astype("Float32"), wide, x.astype("Sparse[float32]"),
             wide.astype(object)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for train in forms:
            pre = kind(categorical_features=[]).fit(train)
            for later in forms:
                np.testing.assert_array_equal(parts(pre, later), parts(pre, train))


def test_tiny_numbers_where_numpy_raises():
    x = pd.DataFrame({"p": [0.1, 0.2, 1e-60, 1e300]})
    with np.errstate(all="raise"):
        out = TabularPreprocessor().fit_transform(pd.concat([x] * 3))[0]
    assert len(np.unique(out)) == 4


# --------------------------------------------------------------------------- categories


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("form", [
    np.asarray, pd.DataFrame, lambda a: pd.DataFrame(a, dtype=object),
    lambda a: pd.DataFrame(a).astype("category"),
])
def test_categories_fitted_on_a_widened_column(kind, form):
    x = pd.DataFrame({"c": [0.1, 0.7, 37.4], "n": [1, 2, 3]})
    wide = form(x.astype({"c": "float32"}).to_numpy())
    pre = kind(categorical_features=[0]).fit(wide)
    pre = kind.from_state(*pre.get_state())
    for later in (wide, x.to_numpy(), x.astype("float32").to_numpy(), x.astype("float32")):
        later = pd.DataFrame(np.asarray(later), columns=[0, 1])
        assert codes(pre, later) == [1, 2, 3]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", [object, "category"])
def test_categories_of_decimals_are_found_by_their_text(kind, dtype):
    texts = ["1.50", "2.00", "3.25"]
    x = pd.DataFrame({"c": pd.Series([Decimal(t) for t in texts], dtype=dtype)})
    pre = kind(categorical_features=[0]).fit(x)
    pre = kind.from_state(*pre.get_state())
    for later in (x.c.tolist(), texts, ["1.5", "2", "3.25"], [1.5, 2, 3.25]):
        assert codes(pre, pd.DataFrame({"c": later})) == [1, 2, 3]
    unknown = ["new", "nan", "Infinity", ""]
    assert codes(pre, pd.DataFrame({"c": unknown})) == [0] * 4


@pytest.mark.parametrize("kind", KINDS)
def test_categories_of_text_are_found_by_decimals(kind):
    texts = ["1.50", "2.00", "3.25"]
    pre = kind(categorical_features=[0]).fit(pd.DataFrame({"c": texts}))
    assert codes(pre, pd.DataFrame({"c": list(map(Decimal, texts))})) == [1, 2, 3]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("other", [None, 1.5])
def test_an_integer_category_beside_a_fraction_or_a_gap(kind, other):
    rows = np.array([[1], [other]], dtype=object)
    pre = kind(categorical_features=[0]).fit([["1"], ["1.0"]])
    assert codes(pre, rows)[:1] == codes(pre, rows[:1]) == [1]


def test_a_fraction_in_an_object_array_keeps_large_ids_apart():
    rows = np.array([[2**53], [2**53 + 1], [1.5]], dtype=object)
    pre = TabularPreprocessor(categorical_features=[0]).fit(rows)
    assert codes(pre, rows) == [2, 3, 1] == [codes(pre, [row])[0] for row in rows]


def test_ids_of_decimals_keep_all_their_digits():
    first = 1745012345678901248
    ids = pd.DataFrame({"id": [Decimal(first + i) for i in range(3)], "t": list("abc")})
    gap = pd.DataFrame({"id": [Decimal(first), None, Decimal(2**64 - 1)], "t": list("abc")})
    for train in (ids, ids.to_numpy(), Table(ids)):
        pre = TabularPreprocessor(categorical_features=[0, 1]).fit(train)
        for later in (ids, ids.to_numpy(), Table(ids)):
            assert codes(pre, later) == [1, 2, 3]
        for later in (gap, gap.to_numpy(), Table(gap)):
            assert codes(pre, later) == [1, 0, 0]
    assert as_table(Table(gap)).id.tolist()[2] == 2**64 - 1


@pytest.mark.parametrize("other", [Decimal(10**20), Decimal("0.5"), Decimal(-1)])
def test_ids_alone_and_in_a_table(other):
    for base in (2**63, 10**20):
        ids = [Decimal(base + k) for k in (4096, 4097)]
        rows = np.array([ids + [other]], dtype=object).T
        pre = TabularPreprocessor(categorical_features=[0]).fit(rows[:2])
        assert codes(pre, rows)[:2] == [1, 2] == [codes(pre, [row])[0] for row in rows[:2]]


@pytest.mark.parametrize("kind", KINDS)
def test_texts_beside_decimals_keep_their_category(kind):
    cells = [Decimal("1.50"), Decimal("7"), "007", "0123", "1e3", " 1.5", "n/a"]
    x = pd.DataFrame({"c": pd.Series(cells, dtype=object)})
    pre = kind(categorical_features=[0]).fit(x)
    assert sorted(codes(pre, x)) == list(range(1, 8))


@pytest.mark.parametrize("table", ["array", "polars", "arrow"])
def test_the_text_of_decimals_from_every_table(table):
    texts = ["1.50", "2.00", "3.10"]
    data = {"c": list(map(Decimal, texts)), "k": [1, 2, 3]}
    if table == "array":
        x = pd.DataFrame(data).to_numpy()
    elif table == "polars":
        pytest.importorskip("pyarrow")
        x = pytest.importorskip("polars").DataFrame(data)
    else:
        x = pytest.importorskip("pyarrow").table(data)
    pre = TabularPreprocessor(categorical_features=[0]).fit(x)
    assert codes(pre, pd.DataFrame({**data, "c": texts})) == [1, 2, 3]


@pytest.mark.parametrize("kind", KINDS)
def test_a_category_model_of_0_23_keeps_its_unknown(kind):
    pre = kind(categorical_features=[0]).fit(pd.DataFrame({"c": [70000.2, 70000.3, 1.5]}))
    meta, arrays = pre.get_state()
    meta.pop("same_values")
    assert codes(kind.from_state(meta, arrays), pd.DataFrame({"c": [70000.203125, 1.5]})) == [0, 1]


def test_the_sign_does_not_change_a_match():
    x = pd.DataFrame({"c": [-524288.2, 524288.2]})
    assert codes(TabularPreprocessor(categorical_features=[0]).fit(x), widen(x)) == [1, 2]


def test_a_text_in_another_row():
    x = pd.DataFrame({"c": np.arange(1, 41) / 10}).astype("float16")
    pre = TabularPreprocessor(categorical_features=[0]).fit(x)
    cells = x.c.astype(float).tolist()
    assert codes(pre, pd.DataFrame({"c": [*cells, "new"]})) == [*codes(pre, x), 0]


def test_a_decimal_with_a_huge_exponent():
    x = pd.DataFrame({"c": [Decimal("1E+5000"), Decimal(1)]})
    assert codes(TabularPreprocessor(categorical_features=[0]).fit(x), x) == [2, 1]


# --------------------------------------------------------------------------- TreeMix


@pytest.mark.parametrize("form", ["object", "category", "arrow", "float32 objects", "widened"])
def test_the_trees_find_the_categories_of_the_network(form):
    x = pd.DataFrame({"c": [1.5, 2.0, 3.1]})
    objects = x.assign(c=[Decimal("1.50"), Decimal("2.00"), Decimal("3.10")])
    if form == "arrow":
        pa = pytest.importorskip("pyarrow")
        if not hasattr(pd, "ArrowDtype"):
            pytest.skip("pandas has no Arrow types")
        train = objects.astype({"c": pd.ArrowDtype(pa.decimal128(5, 2))})
    elif form == "float32 objects":
        train = x.assign(c=pd.Series(list(np.float32(x.c)), dtype=object))
    else:
        train = x.astype("float32").astype(float) if form == "widened" else objects.astype(form)
    pre = TabularPreprocessor(categorical_features=[0]).fit(train)
    known = {0: "decimal"} if form in ("object", "category", "arrow") else {}
    levels = [list(_trees(train, [0], known)["0"].cat.categories)]
    laters = [train, x, x.astype("float32"), x.astype("float32").astype(float)]
    if form in ("object", "category", "arrow"):
        laters.append(x.assign(c=["1.50", "2.00", "3.10"]))
    for later in laters:
        assert _trees(later, [0], known, levels)["0"].cat.codes.tolist() == [0, 1, 2]
        assert codes(pre, later) == [1, 2, 3]


def test_ordered_levels_of_the_trees_stay_in_order():
    x = pd.DataFrame({"c": pd.Categorical(["low", "high", "mid"], ["low", "mid", "high"])})
    assert _trees(x, [0], {})["0"].cat.categories.tolist() == ["low", "mid", "high"]


def test_the_refit_finds_the_text_of_decimals():
    texts = ["1.50", "2.00", "3.10"]
    x = pd.DataFrame({"c": list(map(Decimal, texts))})
    again = TabularPreprocessor(categorical_features=[0]).fit(_joined(x, x, [0], {0: "decimal"}))
    assert codes(again, pd.DataFrame({"c": texts})) == [1, 2, 3]


@pytest.mark.parametrize("dtype", ["float32", "widened"])
def test_the_refit_finds_the_categories_of_float32(dtype):
    x = pd.DataFrame({"c": [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.1, 1.2, 1025 / 1024]})
    train = form(x, dtype)
    later = x if dtype == "float32" else train
    pre = TabularPreprocessor(categorical_features=[0]).fit(train)
    again = TabularPreprocessor(categorical_features=[0]).fit(_joined(train, later, [0], {}))
    assert 0 not in codes(pre, later)
    assert codes(again, later) == codes(pre, later)


def test_the_refit_merges_categories_that_are_doubles():
    x = pd.DataFrame({"c": 1 + np.arange(1, 41) / 1024})
    again = TabularPreprocessor(categorical_features=[0]).fit(_joined(x, x.astype("f"), [0], {}))
    assert codes(again, x) == codes(again, x.astype("float32")) == list(range(1, 41))


def test_the_refit_merges_objects():
    x = pd.DataFrame({"c": np.arange(1, 41) / 10})
    wide = x.astype("float32").astype(float).astype(object)
    decimals = pd.DataFrame({"c": [Decimal(str(v)) for v in x.c]})
    for a, b in [(wide, x.astype(object)), (x.astype(object), wide), (decimals, wide)]:
        joined = _joined(a, b, [0], {})
        pre = TabularPreprocessor(categorical_features=[0]).fit(joined)
        assert codes(pre, a) == codes(pre, b) == list(range(1, 41))


def test_the_refit_reads_numbers_in_objects_as_numbers():
    x = pd.DataFrame({"n": np.arange(1, 41) / 10})
    single = pd.DataFrame({"n": pd.Series(list(x.n.astype("float32")), dtype=object)})
    decimals = pd.DataFrame({"n": pd.Series([Decimal(str(v)) for v in x.n], dtype=object)})
    for a, b in [(single, single), (decimals, x.astype(object)), (x.astype(object), decimals)]:
        assert _joined(a, b, [], {}).n.dtype == float
