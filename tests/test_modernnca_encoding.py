import pytest
import torch

from masamlp.models import build_model


@pytest.mark.parametrize("batch_size", [4, 8])
def test_batch_candidates_reuse_query_encoding(monkeypatch, batch_size):
    model = build_model("modernnca", dict(dim=4, d_block=8, n_blocks=1,
                                         dropout=.5, sample_rate=1.), 2, [], 1)
    x = torch.randn(8, 2)
    cat = torch.empty(8, 0, dtype=torch.long)
    model.set_candidates(x, cat, torch.arange(8.).unsqueeze(1))
    model.current_batch_indices = torch.arange(batch_size)
    cdist = torch.cdist
    seen = []

    def check(query, candidates, **kwargs):
        seen.append(torch.equal(query, candidates[:batch_size]))
        return cdist(query, candidates, **kwargs)

    monkeypatch.setattr(torch, "cdist", check)
    model(x[:batch_size], cat[:batch_size]).sum().backward()
    assert seen == [True]
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
