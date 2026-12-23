import numpy as np
import torch

from masamlp import MasaClassifier
from masamlp.core import trainer


def test_found_inf_does_not_advance_ema(monkeypatch):
    base = torch.amp.GradScaler
    calls = []

    class InjectInf(base):
        def __init__(self, *args, **kwargs):
            super().__init__("cpu", enabled=True)
            self.steps = 0

        def step(self, optimizer, *args, **kwargs):
            self.steps += 1
            if self.steps == 2:
                optimizer.param_groups[0]["params"][0].grad.fill_(float("inf"))
            return super().step(optimizer, *args, **kwargs)

    update = trainer._update_ema

    def record(*args):
        calls.append(1)
        update(*args)

    monkeypatch.setattr(torch.amp, "GradScaler", InjectInf)
    monkeypatch.setattr(trainer, "_update_ema", record)
    x = np.random.default_rng(2).normal(size=(16, 2))
    MasaClassifier(model="realmlp", model_params={"hidden_sizes": [4]},
                   amp=False, device="cpu", n_epochs=3, ema_decay=.9,
                   n_threads=1).fit(x, np.arange(16) % 2)
    assert len(calls) == 2
