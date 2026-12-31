"""Warnings name the line of the caller, however deep in the package they are given."""

import warnings

import numpy as np
import pytest

from masamlp import CompetingRisks, MasaRegressor, MasaSurvival, cross_fit

RNG = np.random.default_rng(0)
X = RNG.normal(size=(120, 3)).astype(np.float32)
SMALL = dict(n_epochs=2, model_params={"d": 8, "n_blocks": 1}, random_state=0)


def lines(call):
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        call()
    own = [w for w in given if w.category is UserWarning]
    assert own
    return {w.filename for w in own}


def test_warnings_of_a_fit_and_of_what_calls_it():
    y = X[:, 0] * 2.0
    # The training loop, far below fit, warns that it does not compile the members, and
    # MasaRegressor.fit that six rows choose the epoch.
    several = {**SMALL, "model": "realmlp", "model_params": {"hidden_sizes": [8]}, "device": "cpu",
               "n_ens": 2, "ens_mode": "vectorized", "compile": True}
    assert lines(lambda: MasaRegressor(**several).fit(X, y)) == {__file__}
    assert lines(lambda: cross_fit(MasaRegressor(**several), X, y, cv=2)) == {__file__}
    best = MasaRegressor(**SMALL, restore_best=True)
    few = [(X[:6], y[:6])]
    assert lines(lambda: best.fit(X[6:], y[6:], np.ones(114), eval_set=few)) == {__file__}
    assert lines(lambda: best.refit(X, y)) == {__file__}


def test_warnings_about_times():
    time, event = np.arange(1.0, 121), np.tile([0, 1, 2, 1], 30)
    model = MasaSurvival(**SMALL).fit(X, (time, event > 0))
    late = [1e3]
    for method in (model.predict_survival_function, model.predict_cumulative_hazard):
        assert lines(lambda method=method: method(X, late)) == {__file__}
    both = CompetingRisks(MasaSurvival(**SMALL), [1, 2]).fit(X, (time, event))
    assert lines(lambda: both.predict_cumulative_incidence(X, late)) == {__file__}


def test_warnings_of_a_thread_name_the_line_that_started_it():
    """The members of several GPUs are trained in one thread for each."""
    import torch

    from masamlp.core.parallel import _run_per_device
    from masamlp.utils.notices import once, warn

    def train(*_):
        warn("the same for all")
        warn("one of them", each=True)

    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        with once(set(), "fold 1"):
            _run_per_device([torch.device("cpu"), torch.device("meta")], train, "test")
    assert {w.filename for w in given} == {__file__}
    assert sorted(str(w.message) for w in given) == ["fold 1: one of them", "the same for all"]


def test_nothing_in_the_package_counts_frames_by_hand():
    import pathlib

    import masamlp

    for path in pathlib.Path(masamlp.__file__).parent.rglob("*.py"):
        if path.name != "notices.py":
            assert "warnings.warn(" not in path.read_text(), path


if __name__ == "__main__":
    pytest.main([__file__])
