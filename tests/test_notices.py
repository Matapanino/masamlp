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


def half_missing(weight=None):
    """A fit that warns in ``fit`` itself and in the training loop, which is far below it."""
    y = X[:, 0] * 2.0
    return MasaRegressor(**SMALL, validation_fraction=0.2, amp=True, compile=True), y


def test_warnings_of_a_fit_and_of_what_calls_it():
    model, y = half_missing()
    assert lines(lambda: model.fit(X, y)) == {__file__}
    assert lines(lambda: cross_fit(model, X, y, cv=2)) == {__file__}
    best = MasaRegressor(**SMALL, restore_best=True).fit(X, y, np.ones(120), eval_set=[(X, y)])
    assert lines(lambda: best.refit(X, y)) == {__file__}


def test_warnings_about_times():
    time, event = np.arange(1.0, 121), np.tile([0, 1, 2, 1], 30)
    model = MasaSurvival(**SMALL).fit(X, (time, event > 0))
    late = [1e3]
    for method in (model.predict_survival_function, model.predict_cumulative_hazard):
        assert lines(lambda method=method: method(X, late)) == {__file__}
    both = CompetingRisks(MasaSurvival(**SMALL), [1, 2]).fit(X, (time, event))
    assert lines(lambda: both.predict_cumulative_incidence(X, late)) == {__file__}


def test_nothing_in_the_package_counts_frames_by_hand():
    import pathlib

    import masamlp

    for path in pathlib.Path(masamlp.__file__).parent.rglob("*.py"):
        if path.name != "notices.py":
            assert "warnings.warn(" not in path.read_text(), path


if __name__ == "__main__":
    pytest.main([__file__])
