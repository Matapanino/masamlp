"""What ``fit`` leaves behind: nothing of a failed fit, and nothing outside the estimator."""

import random

import numpy as np
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor

KW = dict(n_epochs=1, device="cpu", random_state=0)


def test_a_failed_regression_fit_keeps_the_fitted_model(reg_data):
    X, y, X_test, _ = reg_data
    model = MasaRegressor(clip_predictions=True, **KW).fit(X, y)
    before, attributes = model.predict(X_test), dict(vars(model))
    model.set_params(early_stopping_rounds=5)
    with pytest.raises(ValueError, match="eval_set"):
        model.fit(X, 1000 * y)
    np.testing.assert_array_equal(model.predict(X_test), before)
    assert vars(model) == {**attributes, "early_stopping_rounds": 5}


def test_a_failed_classification_fit_keeps_the_fitted_model(multiclass_data):
    X, y, X_test, _ = multiclass_data
    model = MasaClassifier(**KW).fit(X, y)
    before = model.predict(X_test)

    def interrupt(info):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        model.fit(X, np.array(["x", "y", "z"])[y], callbacks=[interrupt])
    np.testing.assert_array_equal(model.predict(X_test), before)


def test_a_failed_first_fit_leaves_no_fitted_attributes(clf_data):
    X, y, _, _ = clf_data
    model = MasaClassifier(restore_best=True, **KW)
    with pytest.raises(ValueError, match="eval_set"):
        model.fit(X, y)
    assert vars(model) == model.get_params(deep=False)


def draws():
    return random.random(), np.random.rand(), float(torch.rand(()))


@pytest.mark.parametrize("params", [
    {}, {"n_ens": 2}, {"model": "realmlp", "n_ens": 2, "ens_mode": "vectorized"},
    {"early_stopping_rounds": 5},  # raises: there is no eval_set
])  # fmt: skip
def test_a_seeded_fit_leaves_the_global_generators_alone(params, reg_data):
    X, y, _, _ = reg_data
    random.seed(5), np.random.seed(5), torch.manual_seed(5)
    expected = draws()
    random.seed(5), np.random.seed(5), torch.manual_seed(5)
    try:
        MasaRegressor(**{**KW, **params}).fit(X, y)
    except ValueError:
        assert "early_stopping_rounds" in params
    assert draws() == expected


def test_seeded_members_do_not_seed_the_global_generators(reg_data):
    X, y, _, _ = reg_data
    members = [{"random_state": 1}, {"random_state": 2}]
    est = MasaRegressor(**{**KW, "n_ens": 2, "member_params": members, "random_state": None})
    random.seed(5), np.random.seed(5), torch.manual_seed(5)
    seen = [draws()]
    for _ in range(3):  # what such a fit draws itself is not drawn again either
        est.fit(X, y)
        seen.append(draws())
    for generator in zip(*seen, strict=True):
        assert len(set(generator)) == 4


def test_a_seeded_fit_leaves_the_generator_of_mps_alone(reg_data):
    if not torch.backends.mps.is_available():
        pytest.skip("needs MPS")
    X, y, _, _ = reg_data
    torch.manual_seed(5)
    before = torch.mps.get_rng_state()
    MasaRegressor(**KW).fit(X, y)
    assert torch.equal(torch.mps.get_rng_state(), before)


def test_unseeded_fits_keep_differing(reg_data):
    X, y, X_test, _ = reg_data
    a, b = (
        MasaRegressor(**{**KW, "random_state": None}).fit(X, y).predict(X_test) for _ in range(2)
    )
    assert not np.array_equal(a, b)


def test_a_member_without_a_seed_differs_next_to_a_seeded_one(reg_data):
    """Seeding one member used to fix the random numbers of all that follow it."""
    X, y, *_ = reg_data
    kw = {**KW, "random_state": None, "n_ens": 4}
    kw["member_params"] = [{"random_state": 0}, {}, {"random_state": 0}, {}]
    first, second = (
        [next(model.parameters()) for model in MasaRegressor(**kw).fit(X, y).models_]
        for _ in range(2)
    )
    assert first[0].equal(second[0]) and first[0].equal(first[2])
    assert not first[1].equal(second[1]) and not first[1].equal(first[3])


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_seeds_of_all_members_repeat_a_fit(reg_data, mode):
    X, y, *_ = reg_data
    kw = {**KW, "random_state": None, "n_ens": 2, "ens_mode": mode, "model": "realmlp"}
    kw.update(model_params={"dropout": 0.5}, batch_size=16, n_epochs=2)
    kw["member_params"] = [{"random_state": 3}, {"random_state": 5}]
    first, second = (MasaRegressor(**kw).fit(X, y).predict(X) for _ in range(2))
    np.testing.assert_array_equal(first, second)


def test_a_seeded_last_member_does_not_fix_the_batches_of_a_vectorized_pack(reg_data, monkeypatch):
    X, y, *_ = reg_data
    from masamlp.core import ensemble

    seen, fit = [], ensemble.fit_vectorized

    def spy(*args, **kw):
        seen.append((kw["batch_seed"], int(torch.randint(2**31, ()))))
        return fit(*args, **kw)

    monkeypatch.setattr(ensemble, "fit_vectorized", spy)
    kw = {**KW, "random_state": None, "n_ens": 2, "ens_mode": "vectorized", "model": "realmlp"}
    for _ in range(2):
        MasaRegressor(**kw, member_params=[{}, {"random_state": 5}]).fit(X, y)
    (order, masks), (other_order, other_masks) = seen
    assert order != other_order and masks != other_masks


@pytest.mark.parametrize("params", [
    {}, {"n_ens": 2}, {"model": "realmlp", "n_ens": 2, "ens_mode": "vectorized"},
    {"restore_best": True, "validation_fraction": 0.25},
])
def test_a_seed_may_be_an_integer_of_numpy(params, reg_data):
    X, y, X_test, _ = reg_data
    model = MasaRegressor(**{**KW, **params})
    expected = model.fit(X, y).predict(X_test)
    seeded = model.set_params(random_state=np.int64(0)).fit(X, y)
    np.testing.assert_array_equal(seeded.predict(X_test), expected)
    if "n_ens" in params:
        seeds = [{"random_state": seed} for seed in np.arange(2)]
        np.testing.assert_array_equal(
            model.set_params(random_state=0, member_params=seeds).fit(X, y).predict(X_test),
            expected,
        )
