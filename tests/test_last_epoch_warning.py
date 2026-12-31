"""A fit that keeps its last epoch says so where valid_0 shows that an earlier one was better."""

import warnings

import numpy as np
import pytest

from masamlp import MasaClassifier, MasaRegressor, MasaSurvival, cross_fit, make_metric

SMALL = dict(model_params={"d": 32, "n_blocks": 1}, device="cpu", random_state=0)


@pytest.fixture(scope="module")
def noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 6))
    y = rng.integers(0, 2, 160)  # nothing to learn: the loss on other rows only rises
    return X[:80], y[:80], X[80:], y[80:]


def said(fit):
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        fit()
    return [str(w.message) for w in given if "restore_best=True" in str(w.message)]


def test_an_overfitted_last_epoch_is_named_with_both_scores(noise):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=60, learning_rate=0.03, **SMALL)
    (text,) = said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))
    history = model.evals_result_["valid_0"]["logloss"]
    assert history[-1] > 1.05 * min(history)
    assert f"{min(history):.4g}" in text and f"{history[-1]:.4g}" in text and "logloss" in text


@pytest.mark.parametrize("option", [{"restore_best": True}, {"early_stopping_rounds": 60}])
def test_nothing_is_said_if_the_best_epoch_is_kept(noise, option):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=60, learning_rate=0.03, **option, **SMALL)
    assert not said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))


@pytest.mark.parametrize("scores, warned", [
    ([0.5, 0.9, 0.80], True), ([0.5, 0.9, 0.88], False), ([0.9, 0.5, 0.95], False),
    ([np.nan, 0.9, 0.80], True), ([np.nan] * 3, False), ([-0.9, -0.5, -0.55], True),
])
def test_the_direction_of_the_metric_counts_and_five_percent_are_allowed(noise, scores, warned):
    X, y, Xv, yv = noise
    left = iter(scores)
    metric = make_metric(lambda y, p: next(left), minimize=False, name="mine")
    model = MasaClassifier(n_epochs=3, eval_metric=metric, **SMALL)
    assert len(said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))) == warned


def test_only_the_first_metric_and_the_first_eval_set_count(noise):
    X, y, Xv, yv = noise
    good, bad = iter([3.0, 2.0, 1.0] * 2), iter([1.0, 2.0, 3.0] * 2)
    metrics = [make_metric(lambda y, p: next(good), minimize=True, name="good"),
               make_metric(lambda y, p: next(bad), minimize=True, name="bad")]
    model = MasaClassifier(n_epochs=3, eval_metric=metrics, **SMALL)
    assert not said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))


def test_once_for_an_ensemble_and_once_for_all_folds(noise):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=60, learning_rate=0.03, n_ens=2, **SMALL)
    assert len(said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))) == 1
    assert len(said(lambda: cross_fit(model, X, y, cv=3))) == 1


def test_a_refit_and_a_fit_without_eval_set_say_nothing(noise):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=20, learning_rate=0.03, restore_best=True, **SMALL)
    model.fit(X, y, eval_set=[(Xv, yv)])
    assert not said(lambda: model.refit(X, y))
    assert not said(lambda: MasaClassifier(n_epochs=20, **SMALL).fit(X, y))


def test_a_regression_and_a_perfect_best_score(noise):
    X, y, Xv, yv = noise
    left = iter([0.0, 0.0])
    metric = make_metric(lambda y, p: next(left), minimize=True, name="zero")
    model = MasaRegressor(n_epochs=2, eval_metric=metric, **SMALL)
    assert not said(lambda: model.fit(X, y.astype(float), eval_set=[(Xv, yv.astype(float))]))


@pytest.mark.parametrize("kind", [MasaClassifier, MasaRegressor, MasaSurvival])
def test_zero_epochs_with_eval_set(noise, kind):
    X, y, Xv, yv = noise
    if kind is MasaSurvival:
        y = np.column_stack([np.arange(len(y)) + 1, y])
        yv = np.column_stack([np.arange(len(yv)) + 1, yv])
    model = kind(n_epochs=0, **SMALL)
    assert not said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))
    assert np.isfinite(model.predict(Xv)).all()


@pytest.mark.parametrize("kind", [MasaClassifier, MasaRegressor, MasaSurvival])
def test_few_validation_rows_ask_for_more_and_not_for_the_last_epoch(noise, kind):
    X, y, Xv, yv = noise
    if kind is MasaSurvival:
        y = np.column_stack([np.arange(len(y)) + 1, y])
        yv = np.column_stack([np.arange(len(yv)) + 1, yv])
    model = kind(n_epochs=2, snapshots=[1, 2], **SMALL)
    with pytest.warns(UserWarning, match="too few to be sure of the best epoch") as given:
        model.fit(X, y, eval_set=[(Xv[:5], yv[:5])])
    assert "Hold out more rows" in str(given[0].message)
    assert "eave out" not in str(given[0].message)  # the last one is no safer


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_memorized_without_validation_once_per_fit(noise, mode):
    X, y, _, _ = noise
    model = MasaClassifier(model="realmlp", model_params={"hidden_sizes": [64, 64]},
                           learning_rate=0.05, n_epochs=80, random_state=0, device="cpu",
                           n_ens=2, ens_mode=mode, class_weight={1: 2})
    losses = {}
    w = np.linspace(1, 2, len(y))
    messages = said(lambda: model.fit(X, y, sample_weight=w,
                                      callbacks=[lambda info: losses.update(info.train_loss)]))
    p = np.average(y, weights=w * (1 + y))
    assert max(losses.values()) < -0.1 * (p * np.log(p) + (1 - p) * np.log(1 - p))
    (text,) = messages
    assert "easy to tell apart, or" in text and "by heart" in text
    assert "validation_fraction=0.2, restore_best=True, and then refit(X, y)" in text
    # Who stops the fit has looked at rows that fit knows nothing of.
    stop = lambda info: info.stop() if info.epoch == 78 else None  # noqa: E731
    assert not said(lambda: model.fit(X, y, sample_weight=w, callbacks=[stop]))


def test_no_memorization_notice_for_chosen_epochs_or_regression(noise):
    from masamlp import RealPackClassifier

    X, y, Xv, yv = noise
    kw = dict(**SMALL, learning_rate=0.03, n_epochs=80)
    fit = MasaClassifier(**kw, stop_epoch=80)
    assert not said(lambda: fit.fit(X, y))
    assert not said(lambda: fit.refit(X, y))
    assert not said(lambda: MasaRegressor(**kw).fit(X, y.astype(float)))
    model = MasaClassifier(**kw)
    assert not any("by heart" in s for s in said(lambda: cross_fit(model, X, y, cv=2)))
    base = MasaClassifier(model="realmlp", n_epochs=80, learning_rate=0.05, device="cpu",
                          model_params={"hidden_sizes": [64, 64]}, random_state=0)
    assert said(lambda: base.fit(X, y))
    pack = RealPackClassifier(base, n_members=2, top_k=1, member_params=[{}, {}])
    assert not said(lambda: pack.fit(X, y, eval_set=(Xv, yv)).refit(X, y))


@pytest.mark.parametrize("kind", [MasaClassifier, MasaSurvival])
def test_training_rows_as_eval_set_do_not_count_as_other_rows(noise, kind):
    X, y, Xv, yv = noise
    if kind is MasaSurvival:
        rng = np.random.default_rng(1)
        y, yv = ((rng.exponential(5, 80), np.ones(80)) for _ in range(2))
    model = kind(model="realmlp", n_epochs=150, learning_rate=0.05, device="cpu",
                 model_params={"hidden_sizes": [64, 64]}, random_state=0)
    half = y[:40] if kind is MasaClassifier else tuple(part[:40] for part in y)
    for pairs in (None, [(X, y)], [(X[:40], half)]):
        (text,) = said(lambda pairs=pairs: model.fit(X, y, eval_set=pairs))
        assert "by heart" in text
    (text,) = said(lambda: model.fit(X, y, eval_set=[(X, y), (Xv, yv)]))
    assert "an earlier one was better on valid_1" in text  # and the first pair chooses
    assert "restore_best=True keeps the best one, if the pair of valid_1 comes first" in text
    (text,) = said(lambda: model.fit(X, y, eval_set=[(Xv, yv), (X, y)]))
    assert "an earlier one was better on valid_0" in text and "comes first" not in text


def test_the_loss_of_each_member_counts(noise):
    X, y, _, _ = noise
    for mode in ("loop", "vectorized"):
        model = MasaClassifier(model="realmlp", model_params={"hidden_sizes": [64, 64]},
                               learning_rate=0.05, n_epochs=80, random_state=0, device="cpu",
                               n_ens=2, ens_mode=mode, member_params=[{"learning_rate": 1e-6}, {}])
        assert len(said(lambda model=model: model.fit(X, y))) == 1
        slow, fast = (result.last_loss for result in model._member_results)
        assert fast < 0.07 < 0.5 < slow


def test_soft_targets_are_not_sent_to_cross_fit(noise):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=2, restore_best=True, **SMALL)
    for target, named in [(np.eye(2)[y], False), (0.1 + 0.8 * np.eye(2)[y], False), (y, True)]:
        with pytest.warns(UserWarning, match="Hold out more rows") as given:
            model.fit(X, target, eval_set=[(Xv[:5], yv[:5])])
        assert ("cross_fit" in str(given[0].message)) == named


def test_the_cutoff_is_a_tenth_of_the_weighted_class_entropy(noise, monkeypatch):
    import torch

    from masamlp.core.objectives import MulticlassSoftmax

    X = noise[0][:60]
    y = np.arange(len(X)) % 3
    w = np.where(y == 0, 100, 1)
    # Loss 0.05 is below a tenth of the balanced entropy, above it with one dominant class.
    def fixed(self, target, raw):
        return raw[:, 0] * 0 + 0.05

    monkeypatch.setattr(MulticlassSoftmax, "per_sample_loss", fixed)
    model = MasaClassifier(n_epochs=2, **SMALL)
    assert not said(lambda: model.fit(X, y, sample_weight=w))
    model.set_params(class_weight={0: 0.01})
    assert len(said(lambda: model.fit(X, y, sample_weight=w))) == 1
    model.set_params(objective=lambda target, raw: torch.square(raw[:, 0]) * 0)
    assert not said(lambda: model.fit(X, y, sample_weight=w))
