import pytest
import torch

from masamlp.core.trainer import _make_optimizer


def test_sgd_rejects_silently_ignored_decoupling():
    p = torch.nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match="decoupled"):
        _make_optimizer("sgd", [{"params": [p]}], .01, .1, None, "decoupled")


@pytest.mark.parametrize("mode", ["auto", "coupled"])
def test_sgd_supported_modes_match_torch(mode):
    p = torch.nn.Parameter(torch.ones(2))
    ref = torch.nn.Parameter(p.detach().clone())
    opt = _make_optimizer("sgd", [{"params": [p]}], .01, .1, None, mode)
    expected = torch.optim.SGD([ref], lr=.01, weight_decay=.1, momentum=.9)
    for _ in range(2):
        p.grad = ref.grad = torch.tensor([.1, -.2])
        opt.step()
        expected.step()
    assert torch.equal(p, ref)
