"""early_stopping_rounds="cycle" stops after a cycle without a better epoch."""

from __future__ import annotations

import numpy as np
import pytest

from masamlp import MasaClassifier, RealPackClassifier, make_metric
from masamlp.core.schedules import cycle_ends

# The rate of coslog4 is lowest after epochs 2, 5 and 11 of 24.
_KW = dict(model="realmlp", model_params={"hidden_sizes": [16]}, n_epochs=24, batch_size=32,
           learning_rate=0.1, lr_scheduler="coslog4", device="cpu", amp=False, n_threads=1)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(240, 4)).astype("float32")
    x[:, 3] = np.round(2 * x[:, 3])  # repeated values, which connect the rows of a gnn
    y = (x[:, 0] - x[:, 1] + 1.5 * rng.normal(size=240) > 0).astype(int)
    return x[:120], y[:120], x[120:], y[120:]


def test_the_ends_of_the_cycles():
    assert cycle_ends("coslog4", 48) == [3, 10, 22]
    assert cycle_ends("cos_log_15", 24) == [2, 5, 11]
    assert cycle_ends("sqrt_cos", 20) == [4, 8, 12, 16]


@pytest.mark.parametrize("schedule", ["none", "cosine", "flat_cos", "flat_anneal", "onecycle",
                                      "invsqrtp1e-3"])
def test_a_schedule_without_cycles_names_the_alternative(data, schedule):
    x, y, xv, yv = data
    est = MasaClassifier(**{**_KW, "lr_scheduler": schedule}, early_stopping_rounds="cycle")
    with pytest.raises(ValueError, match=r"no cycle.*early_stopping_rounds=10"):
        est.fit(x, y, eval_set=[(xv, yv)])


def _expected_stop(history, ends, n_epochs):
    """Finished epochs, by the definition of the option."""
    for previous, end in zip(ends, ends[1:], strict=False):
        if min(history[previous:end]) >= min(history[:previous]):
            return end
    return n_epochs


@pytest.mark.parametrize("extra", [
    {}, dict(n_ens=3), dict(n_ens=3, ens_mode="vectorized"),
    dict(n_ens=3, ens_mode="vectorized", ema_decay=0.5),
])
def test_stops_after_the_first_cycle_without_a_better_epoch(data, extra):
    x, y, xv, yv = data
    kw = {**_KW, "lr_scheduler": "sqrt_cos", "n_epochs": 40, **extra}
    ends = [8, 16, 24, 32]
    assert cycle_ends("sqrt_cos", 40) == ends
    whole = MasaClassifier(**kw, restore_best=True).fit(x, y, eval_set=[(xv, yv)])
    est = MasaClassifier(**kw, early_stopping_rounds="cycle").fit(x, y, eval_set=[(xv, yv)])
    stops = []
    for member, history in enumerate(whole.member_evals_results_):
        scores = history["valid_0"]["logloss"]
        stops.append(_expected_stop(scores, ends, 40))
        assert est.member_evals_results_[member]["valid_0"]["logloss"] == scores[: stops[-1]]
        assert est.best_iterations_[member] == int(np.argmin(scores[: stops[-1]]))
    assert min(stops) < 40


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_the_ends_of_cycles_are_always_scored(data, mode):
    x, y, xv, yv = data
    calls = []

    def later_and_later(y_true, pred):  # the best epoch is the first; then only epoch 10
        calls.append(1)
        return {1: 0.5, 5: 0.1}.get(len(calls), 1.0)

    est = MasaClassifier(
        **{**_KW, "lr_scheduler": "sqrt_cos", "n_epochs": 20}, ens_mode=mode, eval_every=3,
        member_params=[{}], early_stopping_rounds="cycle",
        eval_metric=make_metric(later_and_later, minimize=True),
    ).fit(x, y, eval_set=[(xv, yv)])
    # Scored: epochs 0, 3, 6, 7, 9, 11, ... The cycles end with 3, 7, 11 and 15: that up to 7
    # brought nothing, although its last scored epoch on the grid of eval_every was 6.
    assert len(est.evals_result_["valid_0"]["later_and_later"]) == 4
    assert est.best_iteration_ == 0


def test_a_common_epoch_and_realpack_stop_after_a_cycle_too(data):
    x, y, xv, yv = data
    kw = {**_KW, "lr_scheduler": "sqrt_cos", "n_epochs": 40, "early_stopping_rounds": "cycle"}

    shared = MasaClassifier(**kw, n_ens=2, ens_mode="vectorized", epoch_selection="ensemble")
    shared.fit(x, y, eval_set=[(xv, yv)])
    assert len(set(shared.best_iterations_)) == 1
    epochs = {len(history["valid_0"]["logloss"]) for history in shared.member_evals_results_}
    assert len(epochs) == 1 and epochs <= {16, 24, 32}
    pack = RealPackClassifier(MasaClassifier(**kw), n_members=2, top_k=1,
                              search_space={"learning_rate": [0.05, 0.1]})
    pack.fit(x, y, eval_set=[(xv, yv)])
    scores = [h["valid_0"]["logloss"] for h in pack.candidates_.member_evals_results_]
    assert [len(s) for s in scores] == [_expected_stop(s, [8, 16, 24, 32], 40) for s in scores]
    assert min(map(len, scores)) < 40
    assert pack.refit(x, y).predict_proba(xv).shape == (120, 2)


def test_a_score_that_is_never_finite_stops_too(data):
    x, y, xv, yv = data
    metric = make_metric(lambda y, pred: np.nan, name="none", minimize=True)
    epochs = []
    with pytest.raises(ValueError, match="never finite"):
        MasaClassifier(**_KW, early_stopping_rounds="cycle", eval_metric=metric).fit(
            x, y, eval_set=[(xv, yv)], callbacks=[lambda info: epochs.append(info.epoch)])
    assert len(epochs) == 5


def test_another_word_is_refused(data):
    x, y, xv, yv = data
    with pytest.raises(ValueError, match="'cycle' or None, got 'cycles'"):
        MasaClassifier(**_KW, early_stopping_rounds="cycles").fit(x, y, eval_set=[(xv, yv)])
