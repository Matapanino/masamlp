import numpy as np
import pandas as pd
import pytest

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
