"""CPU fast paths."""

import pytest
import torch

from masamlp.core import trainer


# ------------------------------------------------------------------ #
# Adam
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("mode", ["decoupled", "coupled"])
def test_adam_on_cpu_updates_like_the_plain_loop(mode):
    def parameters():
        torch.manual_seed(0)
        return [torch.nn.Parameter(torch.randn(*s)) for s in ((7, 5), (5,), (1,), (3, 4, 2))]

    fast, plain = parameters(), parameters()
    groups = [{"params": fast[:2], "weight_decay": 0.1}, {"params": fast[2:], "lr": 0.05}]
    optimizer = trainer._make_optimizer("adamw", groups, 0.01, 0.02, None, mode)
    assert all(group["fused"] for group in optimizer.param_groups)
    cls = torch.optim.AdamW if mode == "decoupled" else torch.optim.Adam
    reference = cls(
        [{"params": plain[:2], "weight_decay": 0.1}, {"params": plain[2:], "lr": 0.05}],
        lr=0.01, weight_decay=0.02,
    )
    for step in range(20):
        for a, b in zip(fast, plain, strict=True):
            a.grad = torch.randn(a.shape, generator=torch.Generator().manual_seed(step))
            b.grad = a.grad.clone()
        fast[1].grad = plain[1].grad = None if step == 3 else fast[1].grad
        optimizer.step()
        reference.step()
    for a, b in zip(fast, plain, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
