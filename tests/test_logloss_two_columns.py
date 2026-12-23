import numpy as np
import pytest

from masamlp.core.metrics import LogLoss, MultiLogLoss


@pytest.mark.parametrize("target", [0, 1])
def test_two_column_logloss_keeps_saturated_true_class_probability(target):
    p = np.array([[1e-9, 1.0]], dtype=np.float32)
    if target == 1:
        p = p[:, ::-1]
    y = np.array([target])
    assert LogLoss()(y, p) == MultiLogLoss()(y, p)
    assert LogLoss()(y, p) == pytest.approx(-np.log(float(np.float32(1e-9))))
