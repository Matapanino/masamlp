"""Numbers that were ``float32`` once, Decimals, and doubles that only look like them.

``df.to_numpy()`` with an integer column makes 0.10000000149011612 of the ``float32`` 0.1. Only
``fit`` can tell such a column from one of real doubles: a rule that looks at the other rows of
a later table would read the same row in two ways."""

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


def gigabytes(n=6000):
    """MB / 1024: doubles that float32 holds exactly, and some cells filled with the mean."""
    megabytes = [3933, 7862, 7951, 15886, 31984, 32004, 32102, 64219, 128710, 257585]
    x = pd.DataFrame({"v": np.random.default_rng(0).choice(megabytes, n) / 1024})
    x.loc[::50, "v"] = x.v.mean()
    return x, pd.DataFrame({"v": np.array(megabytes) / 1024})


class Table:
    def __init__(self, df):
        self.df, self.shape = df, df.shape

    def to_pandas(self):
        return self.df


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("later", ["float64", "float32"])
def test_a_column_of_doubles_reads_a_row_as_a_table(kind, later):
    x, table = gigabytes()
    pre = kind.from_state(*kind().fit(x).get_state())
    table, given = table.sort_values("v"), table.sort_values("v").astype(later)
    whole = parts(pre, given)
    alone = np.concatenate([parts(pre, given[i:i + 1]) for i in range(len(given))])
    np.testing.assert_array_equal(whole, alone)
    np.testing.assert_array_equal(whole, parts(pre, pd.concat([table, x]))[:len(table)])


def test_a_column_of_doubles_keeps_its_fitted_numbers(monkeypatch):
    x, table = gigabytes()
    x = pd.concat([table] * 10 + [x], ignore_index=True)
    pre = TabularPreprocessor().fit(x)
    np.testing.assert_array_equal(pre._numbers(x), x)
    np.testing.assert_array_equal(pre._numbers(table), table)
    whole = pre.transform(x)[0]
    monkeypatch.setattr("masamlp.data.preprocessing._ROWS_AT_ONCE", 100)
    np.testing.assert_array_equal(pre.transform(x)[0], whole)


def test_decimals_beside_a_few_doubles_are_read_from_float32():
    # 1.0009765625 = 1025 / 1024 is a double of its own; 0.1 has to be found in float32 as well.
    x = pd.DataFrame({"v": np.r_[np.arange(1, 41) / 10, 1.0009765625].repeat(3)})
    pre = TabularPreprocessor().fit(x)
    np.testing.assert_array_equal(pre._numbers(x), x)
    decimals = x[:120]
    np.testing.assert_array_equal(pre._numbers(decimals.astype("float32")), decimals)


@pytest.mark.parametrize("kind", KINDS)
def test_a_widened_row_of_six_digits_is_read_as_the_table(kind):
    x = pd.DataFrame({"v": np.arange(700_000, 700_040) / 10, "n": np.arange(40)})
    pre = kind(categorical_features=[]).fit(x)
    narrow = x.astype({"v": "float32"})
    rows = [parts(pre, narrow.iloc[i].to_frame().T) for i in range(40)]
    np.testing.assert_array_equal(np.concatenate(rows), parts(pre, x))


def test_a_widened_category_of_six_digits():
    x = pd.DataFrame({"c": [70000.2, 70000.3, -70000.7]})
    pre = TabularPreprocessor(categorical_features=[0]).fit(x)
    assert codes(pre, x.astype("float32").astype(float)) == codes(pre, x)
    assert 0 not in codes(pre, x)


def test_the_tokens_of_a_column_of_doubles_stay():
    kb = pd.DataFrame({"x": np.random.default_rng(0).integers(2**20, 2**24, 3000) / 1024})
    assert FieldTokenizer().fit(kb).columns_[0]["kind"] == "cells"  # no decimal digits
    few = pd.DataFrame({"x": np.tile([7.677734375, 15.5146484375, 31.349609375], 100)})
    assert set(FieldTokenizer().fit(few).columns_[0]["values"]) == set(few.x)


def test_one_long_number_leaves_a_column_float32():
    x = pd.DataFrame({"v": np.r_[np.arange(1, 41) / 10, 1.2345678].repeat(3)})
    pre = TabularPreprocessor().fit(x.astype("float32").astype(float))
    assert pre.held_ == {0: "float32"}
    np.testing.assert_array_equal(pre.transform(x)[0], pre.transform(x.astype("float32"))[0])


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_many_narrow_columns_are_read_as_each_alone(dtype):
    x = pd.DataFrame(np.arange(1, 601).reshape(6, 100) / 10)
    pre = TabularPreprocessor().fit(x)
    later = x.astype(dtype)
    alone = [TabularPreprocessor().fit(x[[j]])._numbers(later[[j]])[:, 0] for j in range(100)]
    np.testing.assert_array_equal(pre._numbers(later), np.column_stack(alone))


@pytest.mark.parametrize("kind", KINDS)
def test_a_column_with_missing_cells_in_every_type(kind):
    x = pd.DataFrame({"v": np.tile(np.r_[np.arange(1, 40) / 10, np.nan], 3)})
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
        pre = TabularPreprocessor("none").fit(x)
        np.testing.assert_array_equal(pre._numbers(x), x)
    both = pd.DataFrame({"p": [1e-45, 2.0**-149, 1.0]})
    assert len(np.unique(TabularPreprocessor("none").fit(both)._numbers(both))) == 3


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


def test_large_decimals_that_are_no_ids_are_numbers():
    for large in (Decimal(10) ** 24, Decimal("1e17"), Decimal("Infinity")):
        x = pd.DataFrame({"v": [Decimal("0.5"), None, large]})
        for table in (Table(x), x.to_numpy()):
            pre = TabularPreprocessor("none").fit(table)
            np.testing.assert_array_equal(pre._numbers(pre._as_frame(as_table(table)))[:, 0],
                                          [0.5, np.nan, float(large)])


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
    known = {**pre.held_, **pre.float_categories_}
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


def test_the_refit_merges_widened_validation_rows():
    x = pd.DataFrame({"c": np.arange(1, 41) / 10})
    wide = x.astype("float32").astype(float)
    for categorical in ([0], []):
        joined = _joined(x, wide, categorical, {})
        np.testing.assert_array_equal(joined["c"].astype(float), np.tile(x["c"], 2))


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
        assert len(TabularPreprocessor(categorical_features=[0]).fit(joined).categories_[0]) == 40
