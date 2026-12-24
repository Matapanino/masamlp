import numpy as np
import pytest

from masamlp.core.metrics import LogLoss, MultiLogLoss


@pytest.mark.parametrize("target", [0, 1])
def test_two_columns_score_like_the_probability_of_class_one(target):
    p = np.array([[1e-9, 1.0]], dtype=np.float32)
    if target == 1:
        p = p[:, ::-1]
    y = np.array([target])
    assert LogLoss()(y, p) == MultiLogLoss()(y, p) == pytest.approx(LogLoss()(y, p[:, 1]))
    assert LogLoss()(y, p) == pytest.approx(-np.log(np.finfo(np.float32).eps))
