"""The examples of a guide run from top to bottom, in one session as a reader would type them."""

import re
import warnings
from pathlib import Path

import pytest

from masamlp import MasaSurvival

DOCS = Path(__file__).parents[1] / "docs"


@pytest.mark.parametrize("guide", ["survival.md"])
def test_the_examples_of_a_guide_run(guide, monkeypatch):
    monkeypatch.setitem(MasaSurvival.__init__.__kwdefaults__, "n_epochs", 2)
    text = (DOCS / guide).read_text(encoding="utf-8")
    blocks = [(text[: m.start(1)].count("\n"), m[1])
              for m in re.finditer(r"```python\n(.*?)```", text, re.S)]
    assert blocks
    names = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for line, block in blocks:  # an error names the line of the guide
            exec(compile("\n" * line + block, guide, "exec"), names)
