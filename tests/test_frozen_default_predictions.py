"""Predictions of the default settings, frozen before the opt-in options existed.

Regenerate only with the baseline source, never with the implementation under test.
The baseline is the commit in the fixture; for gpt it is 43f3874.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier

CASES = {
    "realm": dict(model_params=dict(hidden_sizes=[12, 12], k=2, init_mode="std+he5",
                                   zero_init_output=False), num_embedding="pbld",
                  cat_encoding="hybrid", onehot_max_categories=2, numeric_scaler="rssc",
                  ema_decay=0.9),
    "realmlp": dict(model_params=dict(hidden_sizes=[12, 12], init_mode="std+he5",
                                     zero_init_output=False), num_embedding="pbld",
                    numeric_scaler="rssc"),
    "tabm": dict(model_params=dict(k=2, d=12, n_blocks=2)),
    "ft_transformer": dict(model_params=dict(n_blocks=2, d_block=16, attention_n_heads=2)),
    "modernnca": dict(model_params=dict(dim=12, n_blocks=0)),
    "tabr": dict(model_params=dict(d_main=12, context_size=4)),
    "vectorized": dict(model="realmlp", model_params=dict(hidden_sizes=[12]),
                       ens_mode="vectorized", n_ens=2),
    "gpt": dict(model_params=dict(d_model=16, n_layers=2, n_heads=2)),
}


def prediction(case, overrides=None):
    rng = np.random.default_rng(314)
    x = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
    x["low"] = np.resize(["a", "b"], 40)
    x["high"] = np.resize(["a", "b", "c", "d", "e"], 40)
    y = (x.a.to_numpy() + x.b.to_numpy() > 0).astype(int)
    kw = dict(model=case, numeric_scaler="standard", device="cpu", amp=False,
              n_epochs=3, batch_size=16, n_threads=1, random_state=73, weight_decay=0.001)
    kw.update(CASES[case])
    if overrides:
        for key, value in overrides.items():
            kw[key] = {**kw.get(key, {}), **value} if key == "model_params" else value
    m = MasaClassifier(**kw).fit(x[:32], y[:32], eval_set=[(x[32:], y[32:])])
    return m.predict_proba(x[32:])


DRAWS = {
    "normal": lambda: torch.randn(40),
    "uniform": lambda: torch.rand(40),
    "permutation": lambda: torch.randperm(40),
    "integers": lambda: torch.randint(0, 50, (40,)),
    "exponential": lambda: torch.empty(40).exponential_(),
    "dirichlet": lambda: torch.distributions.Dirichlet(torch.ones(4)).sample((10,)),
    "dropout": lambda: torch.nn.functional.dropout(torch.ones(40), 0.5),
}


def random_numbers():
    """What this torch build draws from one seed, for every kind the models use."""
    numbers = {}
    for name, draw in DRAWS.items():
        torch.manual_seed(0)
        numbers[name] = draw().double().flatten().tolist()
    return numbers


@pytest.mark.parametrize("case", CASES)
def test_defaults_reproduce_the_frozen_predictions(case):
    fixture = json.loads((Path(__file__).parent / "fixtures/default_predictions.json").read_text())
    others = [name for name, numbers in random_numbers().items()
              if not np.allclose(numbers, fixture["random_numbers"][name], rtol=0, atol=1e-5)]
    if others:
        pytest.skip(f"this torch build draws other random numbers: {', '.join(others)}")
    # BLAS and torch versions move the last bits; a changed default moves far more.
    np.testing.assert_allclose(
        prediction(case), np.array(fixture["predictions"][case]), rtol=0, atol=1e-5
    )


if __name__ == "__main__":
    data = dict(commit="<baseline commit>", torch=torch.__version__,
                random_numbers=random_numbers(),
                predictions={case: prediction(case).tolist() for case in CASES})
    (Path(__file__).parent / "fixtures/default_predictions.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )
