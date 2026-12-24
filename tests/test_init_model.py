"""fit(init_model=...) starts from the weights of a fitted model: pretrain, then fine-tune."""

from __future__ import annotations

import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from conftest import TINY_PARAMS, TRAIN_KWARGS
from masamlp import MasaClassifier, MasaRegressor
from masamlp.generative import sample

SETTINGS = dict(n_epochs=3, batch_size=32, device="cpu", amp=False, n_threads=1)
STILL = dict(learning_rate=0.0, weight_decay=0.0)  # fine-tuning that changes nothing


def table(seed, rows=120, shift=0.0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(shift, 1 + shift, rows), "b": rng.normal(size=rows),
                      "c": rng.choice(["p", "q", "r"], rows)})
    return x, x["a"].to_numpy() + (x["c"] == "p") + 0.3 * rng.normal(size=rows)


def settings(model):
    if model == "gpt":
        return {**SETTINGS, "model": "gpt", "learning_rate": 1e-2,
                "model_params": {"d_model": 16, "n_layers": 1, "n_heads": 2}}
    return {**SETTINGS, "model": model, "model_params": TINY_PARAMS[model],
            **TRAIN_KWARGS.get(model, {})}


@pytest.mark.parametrize("model", [m for m in sorted(TINY_PARAMS)
                                   if m not in ("resnet", "danet", "tabr", "modernnca")])
def test_without_learning_the_model_stays_what_it_was(model):
    x, y = table(0)
    first = MasaRegressor(**settings(model)).fit(x, y)
    new_x, new_y = table(1, shift=2.0)  # another scale of the inputs and the target
    kept = MasaRegressor(**{**settings(model), **STILL}).fit(new_x, new_y, init_model=first)
    np.testing.assert_allclose(kept.predict(new_x), first.predict(new_x), atol=1e-5)


@pytest.mark.parametrize("model", ["tabr", "modernnca"])
def test_retrieval_models_look_up_the_new_rows(model):
    x, y = table(0)
    first = MasaRegressor(**settings(model)).fit(x, y)
    new_x, new_y = table(1, rows=70)
    tuned = MasaRegressor(**{**settings(model), **STILL}).fit(new_x, new_y, init_model=first)
    assert len(tuned.model_.cand_y) == 70
    for name, weight in first.model_.named_parameters():
        np.testing.assert_array_equal(tuned.model_.get_parameter(name).detach(), weight.detach())


def test_gpt_takes_the_class_shares_of_the_new_rows():
    x, y = table(0)
    first = MasaClassifier(**settings("gpt")).fit(x, y > 0)
    new_x, new_y = table(1)
    label = new_y > np.quantile(new_y, 0.9)
    tuned = MasaClassifier(**{**settings("gpt"), **STILL}).fit(new_x, label, init_model=first)
    np.testing.assert_allclose(tuned.model_.log_prior.exp(), [0.9, 0.1], atol=1e-6)
    np.testing.assert_array_equal(tuned.model_.head_bias.detach(), first.model_.head_bias.detach())


def test_gpt_generates_the_classes_that_have_weight_in_the_new_rows():
    X, y = pd.DataFrame({"a": np.arange(90) % 4}), np.arange(90) % 3
    settings = {"model": "gpt", "model_params": {"d_model": 8, "n_layers": 1, "n_heads": 1},
                "n_epochs": 1, "device": "cpu", "random_state": 0}  # fmt: skip
    all_but_one = {"sample_weight": np.where(y == 2, 0.0, 1.0)}
    for before, now, classes in ((all_but_one, {}, {0, 1, 2}), ({}, all_but_one, {0, 1})):
        first = MasaClassifier(**settings).fit(X, y, **before)
        model = MasaClassifier(**settings).fit(X, y, init_model=first, **now)
        assert set(sample(model, 3000, return_labels=True, random_state=0)[1]) == classes


def test_fine_tuning_beats_the_same_training_from_scratch():
    x, y = table(0, rows=2000)
    base = {**settings("realmlp"), "n_epochs": 15}
    first = MasaRegressor(**base).fit(x, y)
    new_x, new_y = table(1, rows=40)
    test_x, test_y = table(2, rows=500)
    short = MasaRegressor(**{**base, "n_epochs": 3, "learning_rate": 0.003})
    error = [np.mean((est.predict(test_x) - test_y) ** 2) for est in (
        clone(short).fit(new_x, new_y, init_model=first), clone(short).fit(new_x, new_y))]
    assert error[0] < 0.5 * error[1]


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
@pytest.mark.parametrize("n_first", [1, 3])
def test_ensembles_start_from_one_model_or_member_by_member(ens_mode, n_first):
    x, y = table(0)
    base = {**settings("realmlp"), "ens_mode": ens_mode}
    first = MasaClassifier(**base, n_ens=n_first).fit(x, y > 0)
    kept = MasaClassifier(**{**base, **STILL}, n_ens=3).fit(x, y > 0, init_model=first)
    for i, model in enumerate(kept.models_):
        want = first.models_[i % n_first].state_dict()
        for name, value in model.state_dict().items():
            np.testing.assert_allclose(value, want[name], atol=1e-7)
    with pytest.raises(ValueError, match="n_ens"):
        MasaClassifier(**base, n_ens=2).fit(
            x, y > 0, init_model=MasaClassifier(**base, n_ens=3).fit(x, y > 0))


@pytest.mark.parametrize(("extra", "same"), [
    ({"ens_mode": "vectorized"}, "1, 2"),
    ({"ens_mode": "loop", "batch_size": None}, "1, 2"),
    ({"ens_mode": "vectorized", "member_params": [{}, {"learning_rate": 0.02}, {}]}, "2"),
    ({"ens_mode": "vectorized", "member_params": [{"learning_rate": 0.02}, {}, {}]}, "2"),
    ({"ens_mode": "loop"}, None),
    ({"ens_mode": "vectorized", "model_params": {"hidden_sizes": [8], "dropout": 0.2}}, None),
])
def test_members_that_cannot_differ_are_reported(extra, same):
    x, y = table(0)
    base = {**settings("realmlp"), "model_params": {"hidden_sizes": [8]}, "learning_rate": 0.01}
    first = MasaRegressor(**{**base, "model_params": extra.get("model_params", {
        "hidden_sizes": [8]})}).fit(x, y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MasaRegressor(**{**base, **extra}, n_ens=3).fit(x, y, init_model=first)
    messages = [str(w.message) for w in caught if "init_model" in str(w.message)]
    assert len(messages) == (same is not None)
    if same:
        assert f"members [{same}]" in messages[0]


def test_ple_bins_come_with_the_weights():
    x, y = table(0)
    base = {**settings("tabm"), "num_embedding": "ple"}
    first = MasaRegressor(**base).fit(x, y)
    new_x, new_y = table(1, rows=30, shift=2.0)  # its own quantiles would give other bins
    kept = MasaRegressor(**{**base, **STILL}).fit(new_x, new_y, init_model=first)
    np.testing.assert_allclose(kept.predict(new_x), first.predict(new_x), atol=1e-5)
    with pytest.raises(ValueError, match="ple_bins"):
        MasaRegressor(**base).fit(x, y, init_model=first, ple_bins={"a": [0, 1], "b": [0, 1]})


def test_classes_keep_their_order_and_may_be_missing():
    x, y = table(0)
    label = np.array(["low", "mid", "top"])[np.digitize(y, [0, 1])]
    base = settings("realmlp")
    first = MasaClassifier(**base).fit(x, label)
    rows = label != "low"
    kept = MasaClassifier(**{**base, **STILL}).fit(x[rows], label[rows], init_model=first)
    assert list(kept.classes_) == ["low", "mid", "top"]
    np.testing.assert_allclose(kept.predict_proba(x), first.predict_proba(x), atol=1e-6)
    with pytest.raises(ValueError, match="classes.*new"):
        MasaClassifier(**base).fit(x, np.where(rows, label, "new"), init_model=first)


@pytest.mark.parametrize("cls", [MasaRegressor, MasaClassifier])
def test_a_model_continues_from_itself_as_from_a_copy(cls):
    x, y = table(0)
    y = y if cls is MasaRegressor else np.where(y > 0, "yes", "no")
    model = cls(**settings("realmlp"), random_state=0).fit(x, y)
    copy = deepcopy(model)
    new_x, rows = table(1)[0], slice(10, 90)
    expected = clone(model).fit(x[rows], y[rows], init_model=copy).predict(new_x)
    np.testing.assert_array_equal(
        model.fit(x[rows], y[rows], init_model=model).predict(new_x), expected
    )
    if cls is MasaClassifier:
        with pytest.raises(ValueError, match="classes.*other"):
            model.fit(x, np.where(y == "no", "other", y), init_model=model)


def test_what_does_not_fit_together_is_an_error():
    x, y = table(0)
    base = settings("realmlp")
    first = MasaRegressor(**base).fit(x, y)
    with pytest.raises(ValueError, match="numeric_scaler"):
        MasaRegressor(**base, numeric_scaler="robust").fit(x, y, init_model=first)
    with pytest.raises(ValueError, match="another network"):
        MasaRegressor(**{**base, "model_params": {"hidden_sizes": [8]}}).fit(
            x, y, init_model=first)
    with pytest.raises(ValueError, match="scale"):
        MasaRegressor(**base, objective="poisson").fit(x, np.exp(y), init_model=first)
    with pytest.raises(TypeError, match="init_model"):
        MasaClassifier(**base).fit(x, y > 0, init_model=first)
    with pytest.raises(ValueError, match="fitted"):
        MasaRegressor(**base).fit(x, y, init_model=MasaRegressor())


GROUPS = {"hidden_sizes": [16], "tower_hidden_sizes": [16]}


@pytest.mark.parametrize(("name", "ours", "theirs"), [
    ("linear_skip_cols", {"linear_skip_cols": ["a"]}, {"linear_skip_cols": ["b"]}),
    ("num_embedding_cols", {"num_embedding": "ple", "num_embedding_cols": ["a"]},
     {"num_embedding": "ple", "num_embedding_cols": ["b"]}),
    ("num_embedding_cols", {"num_embedding": "ple", "num_embedding_cols": ["a", "b"]},
     {"num_embedding": "ple", "num_embedding_cols": ["b"]}),
    ("reliability_cols", {"estimate_cols": ["a", "b"], "reliability_cols": ["d"]},
     {"estimate_cols": ["a", "b"], "reliability_cols": ["e"]}),
    ("tower_groups", {"model_params": {**GROUPS, "tower_groups": [["a"], ["b", "c", "d", "e"]]}},
     {"model_params": {**GROUPS, "tower_groups": [["b"], ["a", "c", "d", "e"]]}}),
    ("activation", {"model_params": {"activation": "relu"}}, {}),
    ("trunk_params", {"model": "gnn", "model_params": {"trunk_params": {"activation": "relu"}}},
     {"model": "gnn"}),
    ("n_keys", {"model": "gnn"}, {"model": "gnn", "model_params": {"n_keys": 0}}),
    ("pair_keys", {"model": "gnn"}, {"model": "gnn", "model_params": {"pair_keys": False}}),
    ("key_columns", {"model": "gnn"},
     {"model": "gnn", "model_params": {"key_columns": {"forbid": ["c"]}}}),
])
def test_weights_of_the_same_shape_that_mean_something_else(name, ours, theirs):
    x, y = table(0)
    x["d"], x["e"] = -x["b"], x["a"] * x["b"]
    base = {**settings("realmlp"), "model_params": None, "n_epochs": 1}
    first = MasaRegressor(**{**base, **ours}).fit(x, y)
    with pytest.raises(ValueError, match=f"init_model has another network.*{name}"):
        MasaRegressor(**{**base, **theirs}).fit(x, y, init_model=first)


def test_an_output_is_not_read_as_its_logarithm():
    x, y = table(0)
    first = MasaRegressor(**settings("realmlp"), target_standardize=False).fit(x, np.exp(y))
    with pytest.raises(ValueError, match="output transform"):
        MasaRegressor(**settings("realmlp"), objective="poisson").fit(
            x, np.exp(y), init_model=first
        )


def test_what_only_steers_the_training_may_change(tmp_path):
    x, y = table(0)
    base = {**settings("realmlp"), "num_embedding": "ple", "linear_skip_cols": ["a"]}
    own = {"hidden_sizes": (16,), "dropout": 0.2, "n_bins": 8}
    first = MasaRegressor(**{**base, "model_params": own}).fit(x, y)
    first.save_model(str(tmp_path / "m"))
    other = {"hidden_sizes": [16], "dropout": 0.1, "dropout_schedule": "flat_cos", "n_bins": 9,
             "scale_lr_factor": 1, "init_mode": "std+he5", "zero_init_output": False,
             "tower_groups": None}
    still = MasaRegressor(**{**base, **STILL, "model_params": other}, linear_skip_lr_factor=0.5)
    for start in (first, MasaRegressor.load_model(str(tmp_path / "m"))):
        kept = clone(still).fit(x, y, init_model=start)
        np.testing.assert_allclose(kept.predict(x), first.predict(x), atol=1e-5)


@pytest.mark.parametrize(("model", "extra"), [
    ("realmlp", {}),
    ("realmlp", {"tower_groups": [["a"], ["b", "c"]], "tower_remainder": True}),
    ("realm", {"k": 2}),
    ("gnn", {}),
])
def test_dropout_may_be_switched_on_and_off(tmp_path, model, extra):
    x, y = table(0)

    def with_rate(rate, **more):
        own = {"hidden_sizes": [16, 16, 8], "dropout": rate, **extra}
        own = {"trunk_params": own} if model == "gnn" else own
        return MasaRegressor(**{**SETTINGS, "model": model, "model_params": own, **more})

    for before, after in ((0.0, 0.2), (0.2, 0.0)):
        first = with_rate(before).fit(x, y)
        first.save_model(str(tmp_path / "m"))
        for start in (first, MasaRegressor.load_model(str(tmp_path / "m"))):
            kept = with_rate(after, **STILL).fit(x, y, init_model=start)
            np.testing.assert_allclose(kept.predict(x), first.predict(x), atol=1e-5)


def test_refit_and_checkpoints_need_the_same_start(tmp_path):
    x, y = table(0)
    new_x, new_y = table(1)
    base = settings("realmlp")
    first, other = (MasaRegressor(**base, random_state=s).fit(x, y) for s in (0, 1))
    tuned = MasaRegressor(**base, restore_best=True)
    tuned.fit(new_x, new_y, eval_set=[(x, y)], init_model=first, checkpoint_dir=tmp_path / "c")
    with pytest.raises(ValueError, match="Different: init_model"):
        clone(tuned).fit(new_x, new_y, eval_set=[(x, y)], init_model=other,
                         checkpoint_dir=tmp_path / "c")
    tuned.save_model(str(tmp_path / "m"))
    for est in (tuned, MasaRegressor.load_model(str(tmp_path / "m"))):
        with pytest.raises(ValueError, match="init_model"):
            est.refit(x, y)
        again = est.refit(new_x, new_y, init_model=first)
        np.testing.assert_allclose(again.predict(x), tuned.predict(x), atol=1e-5)


def test_a_loaded_model_is_a_start_too(tmp_path):
    x, y = table(0)
    for name in ("realmlp", "tabm"):
        base = {**settings(name), "num_embedding": "ple", "categorical_features": ("c",)}
        first = MasaClassifier(**base).fit(x, y > 0)
        first.save_model(str(tmp_path / name))
        loaded = MasaClassifier.load_model(str(tmp_path / name))
        a, b = (MasaClassifier(**base).fit(x, y > 0, init_model=m) for m in (first, loaded))
        np.testing.assert_array_equal(a.predict_proba(x), b.predict_proba(x))
