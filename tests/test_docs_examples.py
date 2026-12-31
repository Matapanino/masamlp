"""The examples of a guide run from top to bottom, in one session as a reader would type them."""

import re
import warnings
from pathlib import Path

import pytest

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
