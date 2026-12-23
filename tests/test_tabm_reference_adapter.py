import numpy as np
import pytest
import torch

from masamlp.models import build_model
from test_frozen_default_predictions import prediction


@pytest.mark.parametrize("embedding", [None, "plr"])
def test_mini_adapter_reference_distribution_shared_per_feature(embedding):
    params = dict(k=4, d=8, n_blocks=2, _num_input_chunks=[1, 3], cat_emb_dim=3)
    torch.manual_seed(72)
    legacy = build_model("tabm", params, 4, [3], 1, embedding)
    # Original feature widths, including the three-coordinate one-hot feature.
    chunks = [1, 3, 3] if embedding is None else [16, 48, 3]
    expected = []
    for size in chunks:
        draw = torch.empty(4, 1)
        if embedding is None:
            draw.bernoulli_(.5).mul_(2).add_(-1)
        else:
            draw.normal_()
        expected.append(draw.expand(4, size))
    torch.manual_seed(72)
    model = build_model("tabm", {**params, "official_adapter_init": True}, 4, [3], 1, embedding)
    assert torch.equal(model.adapter, torch.cat(expected, -1))
    # Only the adapter changes; depth, backbone, head and embedding draws stay fixed.
    for key, value in legacy.state_dict().items():
        if key != "adapter":
            assert torch.equal(value, model.state_dict()[key]), key


def test_mini_adapter_flag_off_is_legacy():
    np.testing.assert_array_equal(prediction("tabm"), prediction("tabm",
                                  {"model_params": {"official_adapter_init": False}}))
