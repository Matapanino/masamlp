import pytest
import torch

from masamlp.models import build_model


@pytest.mark.parametrize("name,params", [("modernnca", {"dim": 4, "sample_rate": .5}),
                                        ("tabr", {"d_main": 4, "context_size": 2})])
def test_duplicate_training_row_ids_are_rejected(name, params):
    model = build_model(name, params, 2, [], 1)
    x = torch.randn(3, 2)
    cat = torch.empty(3, 0, dtype=torch.long)
    model.set_candidates(x, cat, torch.arange(3.).unsqueeze(1))
    model.current_batch_indices = torch.tensor([0, 0])
    with pytest.raises(ValueError, match="unique|duplicate"):
        model(x[[0, 0]], cat[[0, 0]])
