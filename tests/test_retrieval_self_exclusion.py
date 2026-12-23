import pytest
import torch

from masamlp.models import build_model


@pytest.mark.parametrize("name,params", [("modernnca", {"dim": 4}),
                                        ("tabr", {"d_main": 4, "context_size": 2})])
def test_training_requires_self_exclusion_indices(name, params):
    model = build_model(name, params, 2, [], 1)
    x = torch.randn(8, 2)
    cat = torch.empty(8, 0, dtype=torch.long)
    model.set_candidates(x, cat, torch.arange(8.).unsqueeze(1))
    with pytest.raises(ValueError, match="current_batch_indices"):
        model(x[:4], cat[:4])
    model.current_batch_indices = torch.arange(4)
    assert torch.isfinite(model(x[:4], cat[:4])).all()
    model.current_batch_indices = None
    model.eval()
    assert torch.isfinite(model(x[:4], cat[:4])).all()
