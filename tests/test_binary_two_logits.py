import numpy as np
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.core.metrics import AUC, LogLoss
from masamlp.core.trainer import weighted_loss
from test_frozen_default_predictions import prediction


def test_two_logit_weighted_smoothed_loss_matches_cross_entropy():
    estimator = MasaClassifier(binary_two_logits=True, label_smoothing=.1)
    y = np.array([0, 1, 1])
    objective, encoded = estimator._setup_target(y)
    raw = torch.tensor([[.2, -.3], [.4, .6], [.8, -.9]], requires_grad=True)
    weights = torch.tensor([1., 2., .5])
    actual = weighted_loss(objective, objective.prepare_target(encoded), raw, weights)
    ref = (torch.nn.functional.cross_entropy(raw, torch.tensor(y), label_smoothing=.1,
                                             reduction="none") * weights).sum() / weights.sum()
    assert objective.out_dim(encoded) == 2 and objective.transform_name == "softmax"
    assert torch.equal(actual, ref)


def test_binary_metrics_accept_two_probability_columns():
    y = np.array([0, 1, 1, 0])
    p = np.array([.1, .8, .3, .4])
    for metric in (AUC(), LogLoss()):
        assert metric(y, p) == metric(y, np.stack([1-p, p], -1))


def test_two_logit_estimator_roundtrip(tmp_path):
    x = np.random.default_rng(5).normal(size=(24, 2))
    y = np.array(["no", "yes"] * 12)
    m = MasaClassifier(model="realm", model_params={"k": 2, "hidden_sizes": [8]},
                       binary_two_logits=True, n_epochs=2, device="cpu", amp=False,
                       eval_metric=["auc", "logloss"]).fit(x, y, eval_set=[(x, y)])
    assert m.predict_proba_members(x).shape == (24, 2, 2)
    m.save_model(tmp_path / "model")
    loaded = MasaClassifier.load_model(tmp_path / "model")
    np.testing.assert_array_equal(m.predict_proba(x), loaded.predict_proba(x))
    assert loaded.binary_two_logits


@pytest.mark.parametrize("kwargs,y", [({"objective": "binary_logistic"}, [0, 1]),
                                     ({}, [.2, .8]), ({}, [0, 1, 2])])
def test_two_logit_mode_rejects_conflicting_targets_or_objective(kwargs, y):
    with pytest.raises(ValueError, match="binary_two_logits"):
        MasaClassifier(binary_two_logits=True, **kwargs)._setup_target(np.array(y))


def test_two_logit_flag_off_is_legacy():
    np.testing.assert_array_equal(prediction("realm"),
                                  prediction("realm", {"binary_two_logits": False}))
