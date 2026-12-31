import numpy as np
import pandas as pd
import pytest

import masamlp as mlp
from masamlp.data.preprocessing import TabularPreprocessor


def test_dataframe_schema_order_and_roundtrip():
    x = pd.DataFrame({"a": [1., 2.], "b": [3., 4.]})
    pre = TabularPreprocessor(numeric_scaler="standard").fit(x)
    for fitted in (pre, TabularPreprocessor.from_state(*pre.get_state())):
        with pytest.raises(ValueError, match="columns"):
            fitted.transform(x[["b", "a"]])
        with pytest.raises(ValueError, match="columns"):
            fitted.transform(x.rename(columns={"b": "c"}))
        np.testing.assert_array_equal(fitted.transform(x)[0], pre.transform(x.to_numpy())[0])


def test_ndarray_fit_remains_positional():
    x = np.arange(8.).reshape(4, 2)
    pre = TabularPreprocessor().fit(x)
    np.testing.assert_array_equal(pre.transform(x)[0],
                                  pre.transform(pd.DataFrame(x, columns=["a", "b"]))[0])


class Table:
    """A table of another library, as polars has it: an array of it has no names."""

    def __init__(self, df):
        self.df, self.shape, self.columns = df, df.shape, list(df.columns)

    def __len__(self):
        return len(self.df)

    def __array__(self, dtype=None, copy=None):
        return self.df.to_numpy(dtype)

    def to_pandas(self):
        return self.df


@pytest.fixture
def rows():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(80, 3)), columns=list("abc"))
    df["t"] = np.tile(["u", "v"], 40)
    df["day"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(80), "D")
    return df, (df.a + (df.t == "u")).to_numpy()


FAST = dict(n_epochs=2, device="cpu", random_state=0)


@pytest.mark.parametrize("make", [
    lambda: mlp.MasaRegressor(**FAST),
    lambda: mlp.MasaRegressor(restore_best=True, validation_fraction=0.25, **FAST),
    lambda: mlp.MasaRegressor(model="xrfm", device="cpu", random_state=0),
])
def test_tables_of_other_libraries_keep_their_names(rows, make):
    df, y = rows
    expected = make().fit(df, y).predict(df)
    other = make().fit(Table(df), y)
    for table in (df, Table(df)):
        np.testing.assert_array_equal(other.predict(table), expected)
    for table in (df[df.columns[::-1]], Table(df[df.columns[::-1]])):
        with pytest.raises(ValueError, match="only the order differs"):
            other.predict(table)
        with pytest.raises(ValueError, match="only the order differs"):
            make().fit(Table(df), y, eval_set=[(table, y)])


def test_other_tables_in_the_other_estimators(rows):
    df, y = rows
    time = np.column_stack([np.arange(1.0, 81), np.arange(80) % 3])
    swapped = Table(df[df.columns[::-1]])

    def same(fit, method):
        left, right = fit(df), fit(Table(df))
        np.testing.assert_array_equal(getattr(left, method)(df), getattr(right, method)(Table(df)))
        with pytest.raises(ValueError, match="only the order differs"):
            getattr(right, method)(swapped)

    same(lambda X: mlp.cross_fit(mlp.MasaRegressor(**FAST), X, y, cv=2), "predict")
    same(lambda X: mlp.MasaSurvival(**FAST).fit(X, time.clip(0, [99, 1])), "predict")
    survival = mlp.MasaSurvival(validation_fraction=0.25, restore_best=True, **FAST)
    risks = mlp.CompetingRisks(survival, [1, 2])
    same(lambda X: risks.fit(X, time), "predict_cumulative_incidence")
    label = np.where(y > 0, "yes", "no")
    model = mlp.MasaClassifier(model="gpt", **FAST)
    same(lambda X: model.fit(X, label), "predict_proba")


def test_an_array_model_takes_other_tables_by_position(rows):
    df, y = rows
    model = mlp.MasaRegressor(**FAST).fit(df[["a", "b"]].to_numpy(), y)
    expected = model.predict(df[["a", "b"]].to_numpy())
    np.testing.assert_array_equal(model.predict(Table(df[["a", "b"]])), expected)
