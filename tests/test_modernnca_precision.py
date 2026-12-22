import torch

from masamlp.models import modernnca


def test_small_neighbor_mass_survives_fp16_autocast():
    n = 2**17
    weights = torch.full((1, n + 1), 2**-26, requires_grad=True)
    labels = torch.ones(n + 1, 1)
    labels[0] = 0
    with torch.no_grad():
        weights[0, 0] = 1 - n * 2**-26
    with torch.autocast("cpu", dtype=torch.float16):
        agg = modernnca._aggregate_labels(weights, labels)
    assert agg.dtype == torch.float32
    assert agg.item() == 0.001953125
    agg.sum().backward()
    assert torch.equal(weights.grad, labels.T)
