import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from masamlp.core.metrics import AUC


@pytest.mark.parametrize("scores", [[.1, .9], [.8, .8, .2, .9]])
def test_auc_accepts_legacy_single_column(scores):
    y = np.arange(len(scores)) % 2
    p = np.array(scores)
    assert AUC()(y, p[:, None]) == roc_auc_score(y, p)
