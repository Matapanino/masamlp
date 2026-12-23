"""ModernNCA reuses its distance matrix, bit for bit the plain formula."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from masamlp.models import build_model


def _model(weighted, **params):
    torch.manual_seed(0)
    model = build_model("modernnca", {"dim": 8, "temperature": 0.7, "candidate_chunk_size": 50,
                                      **params},
                        n_num=4, cat_cardinalities=[], out_dim=1)  # fmt: skip
    x = torch.randn(130, 4)
    weight = torch.rand(130).where(torch.arange(130) % 7 != 0, 0.0) if weighted else None
    model.set_candidates(x, torch.zeros(130, 0, dtype=torch.int64), x[:, :1].sin(), weight)
    return model


class _LargeResults(TorchDispatchMode):
    """Counts the new tensors of at least ``size`` elements."""

    def __init__(self, size):
        super().__init__()
        self.size, self.storages = size, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        known = {s.data_ptr() for s in self.storages}
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.numel() >= self.size:
                if t.untyped_storage().data_ptr() not in known:
                    self.storages.append(t.untyped_storage())
        return out


@pytest.mark.parametrize("weighted", [False, True])
def test_streamed_aggregation_is_the_plain_formula_in_one_matrix(weighted):
    model = _model(weighted).eval()
    z = torch.randn(40, 8)
    with torch.no_grad():
        cand_z, labels = model._encoded_candidates()
        with _LargeResults(40 * 30) as large:
            got = model._aggregate_streamed(z)
        assert len(large.storages) == 3  # one matrix per chunk of the corpus
        top = torch.full((40,), -torch.inf)
        num, den = torch.zeros(40, 1), torch.zeros(40)
        for start in range(0, 130, 50):
            block = slice(start, start + 50)
            scores = -torch.cdist(z, cand_z[block]) / 0.7
            if weighted:
                scores = scores + model._log_weight()[block]
            new = torch.maximum(top, scores.max(dim=1).values)
            weights, rescale = torch.exp(scores - new[:, None]), torch.exp(top - new)
            num = num * rescale[:, None] + weights @ labels[block]
            den = den * rescale + weights.sum(dim=1)
            top = new
    assert torch.equal(got, num / den[:, None])


@pytest.mark.parametrize("weighted", [False, True])
def test_training_scores_are_the_plain_formula(weighted):
    model = _model(weighted, sample_rate=1.0).train()
    rows = torch.arange(20, 60)
    model.current_batch_indices = rows
    x, cat = model.cand_x_num[rows], model.cand_x_cat[rows]
    torch.manual_seed(1)
    got = model(x, cat)
    got.square().sum().backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()

    torch.manual_seed(1)
    z, idx = model._encode(x, cat), model._candidate_indices(x.device)
    distances = torch.cdist(z, model._encode(model.cand_x_num[idx], model.cand_x_cat[idx])) / 0.7
    if weighted:
        distances = distances - model._log_weight()[idx]
    distances[torch.arange(40), torch.arange(40)] = torch.inf
    plain = torch.softmax(-distances, dim=-1) @ model.cand_y[idx]
    plain.square().sum().backward()
    assert torch.equal(got, plain)
    for grad, p in zip(grads, model.parameters(), strict=True):
        assert torch.equal(grad, p.grad)
