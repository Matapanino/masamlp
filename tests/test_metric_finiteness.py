import numpy as np
import pytest

from masamlp.core.metrics import AUC
from masamlp.core.trainer import EarlyStopper


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_auc_rejects_nonfinite_predictions(bad):
    with pytest.raises(ValueError, match="finite"):
        AUC()(np.array([0, 1]), np.array([0.2, bad]))


def test_stopper_rejects_nonfinite_metric():
    with pytest.raises(ValueError, match="finite"):
        EarlyStopper(2, False).update(np.nan, 0)
