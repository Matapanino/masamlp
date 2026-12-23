import pytest
import torch

from masamlp.models import build_model


@pytest.mark.parametrize("n_blocks", [1, 2])
def test_one_nonbatch_candidate_trains_and_reuses_query(monkeypatch, n_blocks):
    torch.manual_seed(31)
    model = build_model("modernnca", dict(dim=4, d_block=8, n_blocks=n_blocks,
                                         dropout=.5, sample_rate=.5), 2, [], 1)
    x = torch.randn(6, 2)
    cat = torch.empty(6, 0, dtype=torch.long)
    model.set_candidates(x, cat, torch.arange(6.).unsqueeze(1))
    model.current_batch_indices = torch.arange(4)
    bn_rows = []
    first_bn = model.post_encoder[0].block[0]
    first_bn.register_forward_pre_hook(lambda module, args: bn_rows.append(len(args[0])))
    cdist = torch.cdist
    seen = []

    def check(query, candidates, **kwargs):
        assert candidates.shape == (5, 4)
        assert torch.equal(query, candidates[:4])
        seen.append(True)
        return cdist(query, candidates, **kwargs)

    monkeypatch.setattr(torch, "cdist", check)
    output = model(x[:4], cat[:4])
    output.sum().backward()
    assert seen == [True] and torch.isfinite(output).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert all(module.training for module in model.modules())
    assert bn_rows == [4, 5]  # Singleton BN uses only query + sampled training rows.
