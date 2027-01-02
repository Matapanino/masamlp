"""The examples of a guide run from top to bottom, in one session as a reader would type them."""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import masamlp
from masamlp import MasaClassifier, MasaRegressor, MasaSurvival

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("guide", ["README.md", "docs/survival.md", "docs/validation.md"])
def test_the_examples_of_a_guide_run(guide, monkeypatch, tmp_path):
    for kind in (MasaClassifier, MasaRegressor, MasaSurvival):  # also with the epochs of a preset
        monkeypatch.setitem(kind.__init__.__kwdefaults__, "stop_epoch", 2)
    monkeypatch.chdir(tmp_path)  # for the models and checkpoints that they save
    text = (ROOT / guide).read_text(encoding="utf-8")
    blocks = [(text[: m.start(1)].count("\n"), m[1])
              for m in re.finditer(r"```python\n(.*?)```", text, re.S)]
    assert blocks
    names = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", message=".*scored without weights")
        for line, block in blocks:  # an error names the line of the guide
            exec(compile("\n" * line + block, guide, "exec"), names)


def _names(kind, dates):
    """What the examples of the parameters take for granted, with made-up rows."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 2)), columns=["a", "b"])
    X["c"] = pd.Categorical(rng.choice(["u", "v", "w"], 600))
    if dates:
        X["date"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 99, 600), "D")
    score = X["a"] + (X["c"] == "u") + 0.5 * rng.normal(size=600)
    y = {"numbers": score,
         "two": pd.Series(np.where(score > 0.3, "yes", "no")),
         "three": pd.cut(score, 3, labels=["bad", "fair", "good"]).astype(str)}[kind]
    parts = dict(train=slice(0, 300), valid=slice(300, 420), calib=slice(420, 500),
                 test=slice(500, 600), new=slice(500, 600), more=slice(500, 600),
                 all=slice(0, 420))
    names = dict(X=X, y=y, np=np, pd=pd, n=300) | {k: getattr(masamlp, k) for k in masamlp.__all__}
    for name, rows in parts.items():
        names |= {f"X_{name}": X[rows], f"y_{name}": y[rows], f"w_{name}": np.ones(600)[rows]}
    estimator = MasaRegressor if kind == "numbers" else MasaClassifier
    names["model"] = estimator(model="realmlp", n_epochs=2, device="cpu").fit(X[:300], y[:300])
    return names | {"final": names["model"], "params": masamlp.realmlp_td_params("classification")}


def test_the_examples_of_the_parameters_run(monkeypatch, tmp_path):
    """Each with the kind of target that it is for, and with the names of its section."""
    for kind in (MasaClassifier, MasaRegressor, MasaSurvival):
        monkeypatch.setitem(kind.__init__.__kwdefaults__, "stop_epoch", 2)
    monkeypatch.chdir(tmp_path)
    warnings.simplefilter("ignore")
    text = (ROOT / "docs/parameters.md").read_text(encoding="utf-8")
    failed = []
    for section in re.split(r"(?m)^(?=#{2,4} )", text):
        blocks = re.findall(r"```python\n(.*?)```", section, re.S)
        kinds = ("numbers", "two", "three") if blocks else ()
        sessions = [_names(kind, 'X["date"]' in section) for kind in kinds]
        for block in blocks:
            errors = []
            for names in sessions:
                try:
                    exec(compile(block, section.split("\n")[0], "exec"), names)
                except ModuleNotFoundError:  # CatBoost, or a part of scikit-learn that is new
                    sessions = [other for other in sessions if other is not names]
                except Exception as err:
                    errors.append(f"{section[:50].splitlines()[0]}: {type(err).__name__}: {err}")
            if errors and len(errors) == len(sessions):
                failed += errors
    assert not failed, "\n".join(failed)
