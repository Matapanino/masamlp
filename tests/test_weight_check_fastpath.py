"""Positive weights must not trigger a host decision on every minibatch."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

import masamlp.core.ensemble as ensemble
from masamlp import MasaRegressor


@pytest.mark.parametrize("ens_mode,n_ens", [("loop", 1), ("vectorized", 2)])
@pytest.mark.parametrize("share", [True, False])
def test_positive_weights_avoid_per_batch_any(ens_mode, n_ens, share):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(33, 4)).astype("float32")
    weights = np.linspace(0.1, 2.0, len(x), dtype="float32")
    kwargs = dict(
        model="tabm",
        model_params={"d": 8, "k": 2, "n_blocks": 1},
        n_epochs=2,
        batch_size=8,
        device="cpu",
        amp=False,
        random_state=5,
        ens_mode=ens_mode,
        n_ens=n_ens,
        share_training_batches=share,
    )
    with patch("torch.any", wraps=torch.any) as calls:
        optimized = MasaRegressor(**kwargs).fit(x, x[:, 0], sample_weight=weights)
    assert calls.call_count == 0, "positive weights must not cause minibatch host reads"
    # Force the conservative path: the original any(weight > 0) per batch.
    with (
        patch("masamlp.core.trainer._may_have_zero_weight_batch", return_value=True),
        patch.object(ensemble, "_may_have_zero_weight_batch", return_value=True),
    ):
        baseline = MasaRegressor(**kwargs).fit(x, x[:, 0], sample_weight=weights)
    for a, b in zip(optimized.models_, baseline.models_, strict=True):
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
    np.testing.assert_array_equal(optimized.predict(x), baseline.predict(x))


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("zero", [False, True])
def test_zero_weight_batch_skip_keeps_optimizer_and_ema(share, zero):
    from masamlp.core.objectives import SquaredError
    from masamlp.core.trainer import Trainer, TrainerConfig
    from masamlp.data.dataset import TabularData
    from masamlp.models import build_model

    torch.manual_seed(3)
    model = build_model("tabm", {"d": 8, "k": 2, "n_blocks": 1}, 3, [], 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    data = TabularData(
        torch.randn(16, 3),
        torch.empty(16, 0, dtype=torch.long),
        torch.randn(16, 1),
        torch.zeros(16) if zero else torch.ones(16),
    )
    steps = []
    original = torch.optim.AdamW.step

    def step(opt, *args, **kwargs):
        steps.append(True)
        return original(opt, *args, **kwargs)

    with patch.object(torch.optim.AdamW, "step", step):
        Trainer().fit(
            model,
            SquaredError(),
            data,
            [],
            [],
            TrainerConfig(
                n_epochs=2,
                batch_size=8,
                device="cpu",
                amp=False,
                random_state=4,
                ema_decay=0.9,
                weight_decay=0.1,
                share_training_batches=share,
            ),
        )
    assert len(steps) == (0 if zero else 4)
    if zero:
        for key, value in before.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
