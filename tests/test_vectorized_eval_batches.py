"""Vectorized evaluation shares the isolated, contiguous inference inputs."""

from unittest.mock import patch

import numpy as np
import torch

from masamlp import MasaRegressor
from masamlp.data.dataset import TabularData


def test_vectorized_eval_avoids_label_and_feature_gathers():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(35, 4)).astype("float32")
    kwargs = dict(
        model="tabm",
        model_params={"d": 8, "k": 2, "n_blocks": 1},
        n_epochs=2,
        batch_size=8,
        eval_batch_size=7,
        device="cpu",
        amp=False,
        random_state=5,
        ens_mode="vectorized",
        n_ens=2,
    )
    original = TabularData.slice

    def training_only(data, idx):
        assert not torch.is_inference_mode_enabled(), "evaluation must not gather labels/weights"
        return original(data, idx)

    with patch.object(TabularData, "slice", training_only):
        optimized = MasaRegressor(**kwargs).fit(x, x[:, 0], eval_set=[(x, x[:, 0])])

    def legacy_inputs(data, start, stop):
        batch = original(data, torch.arange(start, stop, device=data.x_num.device))
        return batch.x_num, batch.x_cat

    with patch("masamlp.core.ensemble._prediction_inputs", legacy_inputs):
        baseline = MasaRegressor(**kwargs).fit(x, x[:, 0], eval_set=[(x, x[:, 0])])
    assert optimized.evals_result_ == baseline.evals_result_
    np.testing.assert_array_equal(optimized.predict(x), baseline.predict(x))
