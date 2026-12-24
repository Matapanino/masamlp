"""Tokens and column orders of model="gpt" at their edges, and sampling."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from masamlp.data.tokenizer import FieldTokenizer


def _every_code(tok):
    """Every combination of the first column's slot values, possible or not."""
    sizes = [len(observed) for observed in tok.columns_[0]["parts"]]
    return np.stack(np.meshgrid(*[np.arange(1, n + 1) for n in sizes]), -1).reshape(-1, len(sizes))


def test_a_boolean_column_read_as_a_number_comes_back():
    flag = np.arange(200) % 3 == 0
    frame = pd.DataFrame({"flag": flag})
    tok = FieldTokenizer(categorical_features=None).fit(frame)
    back = tok.decode(tok.transform(frame)[1], np.random.default_rng(0))["flag"]
    assert back.dtype == bool
    np.testing.assert_array_equal(back, flag)
