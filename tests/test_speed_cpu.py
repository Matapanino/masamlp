"""CPU fast paths: one Adam kernel per step and evaluation in chunks that fit the cache."""

import numpy as np
import pytest
import torch

from masamlp import MasaRegressor
from masamlp.core import ensemble, trainer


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


# ------------------------------------------------------------------ #
# Evaluation chunks
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("ens", [{}, {"n_ens": 2, "ens_mode": "vectorized"}])
def test_cpu_evaluation_reads_small_chunks(monkeypatch, ens):
    monkeypatch.setattr(trainer, "CPU_EVAL_ROWS", 16)
    seen = []
    real = trainer._prediction_inputs

    def inputs(data, start, stop):
        seen.append(stop - start)
        return real(data, start, stop)

    monkeypatch.setattr(trainer, "_prediction_inputs", inputs)
    monkeypatch.setattr(ensemble, "_prediction_inputs", inputs)
    x = np.random.default_rng(0).normal(size=(40, 3)).astype("float32")
    params = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=2, batch_size=16,
                  device="cpu", random_state=0, **ens)

    def fitted(**extra):
        seen.clear()
        est = MasaRegressor(**params, **extra).fit(x, x[:, 0], eval_set=[(x, x[:, 0])])
        return est, est.predict(x), list(seen)

    small, prediction, chunks = fitted()
    assert set(chunks) == {16, 8}
    assert set(fitted(eval_batch_size=5)[2]) == {5}  # the user's limit still holds
    monkeypatch.setattr(trainer, "CPU_EVAL_ROWS", 10_000)
    whole, reference, chunks = fitted()
    assert set(chunks) == {40}
    np.testing.assert_allclose(prediction, reference, rtol=0, atol=1e-6)
    a, b = (e.evals_result_["valid_0"]["rmse"] for e in (small, whole))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("ens", [{}, {"n_ens": 2, "ens_mode": "vectorized"}])
def test_a_model_that_compares_rows_keeps_the_chunks_it_was_given(ens):
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Centered(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding = embedding
            self.output_layer = torch.nn.Linear(embedding.d_out, out_dim)

        def forward(self, x_num, x_cat):
            h = self.embedding(x_num, x_cat)
            return self.output_layer(h - h.mean(0))

    x = np.random.default_rng(0).normal(size=(1500, 3)).astype("float32")
    register_model("centered")(Centered)
    try:
        est = MasaRegressor(model="centered", n_epochs=1, batch_size=500, device="cpu",
                            random_state=0, **ens).fit(x, x[:, 0], eval_set=[(x, x[:, 0])])
    finally:
        del _MODEL_REGISTRY["centered"]
    data = [torch.from_numpy(a) for a in est.preprocessor_.transform(x)]
    with torch.no_grad():
        whole = np.mean([m(*data).numpy() for m in est.models_], axis=0)[:, 0]
    np.testing.assert_allclose(est.predict(x), est.target_mean_ + est.target_std_ * whole,
                               rtol=0, atol=1e-5)
    if not ens:
        score = np.sqrt(np.mean((est.predict(x) - x[:, 0]) ** 2))
        assert est.evals_result_["valid_0"]["rmse"][0] == pytest.approx(score, abs=1e-6)
