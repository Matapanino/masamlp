"""What worked with masamlp 0.16.1 around the estimators: models it saved, subclasses,
registered models, metrics called by hand and hand-made embeddings."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from torch import nn

import masamlp
from masamlp import MasaClassifier, MasaRegressor
from masamlp.core.checkpoint import FitCheckpoint, fingerprint
from masamlp.core.metrics import AUC, get_metric, make_metric
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.models import _MODEL_REGISTRY, ScalingLayer, register_model
from masamlp.models.realmlp import RealMLPNet

KW = {"n_epochs": 1, "device": "cpu", "random_state": 0}
X = np.random.default_rng(0).normal(size=(60, 3)).astype("float32")
Y = X[:, 0]
NAN = float("nan")


@pytest.mark.parametrize("rows", [
    [[NAN, "a"], [1.0, "b"], [2.0, "a"], [NAN, "b"]],
    np.array([[2**60 + i % 3 if i else None, "ab"[i % 2]] for i in range(9)], dtype=object),
])
def test_a_saved_model_reads_rows_as_the_version_that_fitted_it(rows):
    then = TabularPreprocessor().fit(pd.DataFrame(np.asarray(rows)))
    meta, arrays = then.get_state()
    del meta["times_in_seconds"]  # no release before 0.17 wrote it
    old = TabularPreprocessor.from_state(meta, arrays)
    for ours, theirs in zip(old.transform(rows), then.transform(pd.DataFrame(np.asarray(rows))),
                            strict=True):
        np.testing.assert_array_equal(ours, theirs)
    est = MasaRegressor(**KW).fit(pd.DataFrame(np.asarray(rows)), np.arange(len(rows)))
    est.preprocessor_ = old  # going on from it with rows held out reads them the same way
    held = MasaRegressor(**KW, restore_best=True, validation_fraction=0.3)._hold_out(
        rows, np.arange(len(rows)), None, est)
    kept = np.argsort([*held[1], *held[3][0][1]])
    codes = np.concatenate([old.transform(held[0])[1], old.transform(held[3][0][0])[1]])[kept]
    np.testing.assert_array_equal(codes, old.transform(rows)[1])
    now = TabularPreprocessor().fit(rows)
    assert now.numeric_idx_ == [0] and now.categorical_idx_ == [1]


class Fixed(MasaRegressor):
    def __init__(self, *, n_epochs=1):
        super().__init__(n_epochs=n_epochs, device="cpu")


def test_a_subclass_with_few_arguments_can_be_saved(tmp_path):
    est = Fixed().fit(X, Y)
    est.save_model(tmp_path)
    np.testing.assert_array_equal(Fixed.load_model(tmp_path).predict(X), est.predict(X))


def test_a_subclass_that_lists_the_arguments_of_0_16_can_be_refit():
    class Listed(MasaRegressor):
        def __init__(self, *, restore_best=True, early_stopping_rounds=None, batch_size="auto",
                     stop_epoch=None):
            super().__init__(**KW, restore_best=restore_best, batch_size=batch_size,
                             early_stopping_rounds=early_stopping_rounds, stop_epoch=stop_epoch)
            self.validation_fraction = 0.2  # refit trains on all rows, wherever this comes from

        def fit(self, X, y, sample_weight=None, eval_set=None, *, ple_bins=None,
                checkpoint_dir=None, checkpoint_ignore=(), callbacks=None):
            return super().fit(X, y, sample_weight, eval_set, ple_bins=ple_bins,
                               checkpoint_dir=checkpoint_dir, callbacks=callbacks)

        def _fit(self):
            raise AssertionError("a method of its own, which masamlp does not know")

        _after_fit = _fit

    again = Listed().fit(X, Y).refit(X, Y)
    assert again.stop_epoch == 1 and not again.evals_result_


def test_hooks_with_their_former_signatures():
    seen = []

    class Hooked(MasaClassifier):
        def _model_param_defaults(self):
            return {"d": 8}

        def _setup_target(self, y, weight=None):
            seen.append(weight)
            return super()._setup_target(y, weight)

        def _default_metric_name(self):
            return "accuracy"

    weight = np.arange(60.0)
    est = Hooked(**KW).fit(X, Y > 0, sample_weight=weight, eval_set=[(X, Y > 0)])
    np.testing.assert_allclose(seen[0], weight)
    assert est.resolved_model_params_["d"] == 8 and list(est.evals_result_["valid_0"]) == [
        "accuracy"]


def test_the_metric_hook_of_a_regressor_wins_over_the_loss():
    class Scored(MasaRegressor):
        def _default_metric_name(self):
            return "mae"

    est = Scored(**KW, objective="quantile").fit(X, Y, eval_set=[(X, Y)])
    assert list(est.evals_result_["valid_0"]) == ["mae"]


class Plain(nn.Module):
    """A registered model with the arguments and hooks that 0.16.1 asked for."""

    def __init__(self, embedding, out_dim, linear_skip_idx=None):
        super().__init__()
        self.embedding, self.output_layer = embedding, nn.Linear(embedding.d_out, out_dim)
        self.rows = 0

    def fit_init(self, train):
        self.rows = len(train)

    def forward(self, x_num, x_cat):
        return self.output_layer(self.embedding(x_num, x_cat))


def test_a_registered_model_gets_no_new_arguments(monkeypatch):
    register_model("plain")(Plain)
    try:
        est = MasaRegressor(**KW, model="plain", n_ens=2, model_params={"linear_skip_idx": [0]})
        assert [net.rows for net in est.fit(X, Y).models_] == [60, 60]
        inner = {"trunk": "plain", "trunk_params": {"linear_skip_idx": [0]}}
        around = MasaRegressor(**KW, model="gnn", model_params=inner)
        with pytest.raises(ValueError, match="fit_init"):
            around.fit(X, Y)
        monkeypatch.delattr(Plain, "fit_init")
        around.fit(X, Y)
    finally:
        del _MODEL_REGISTRY["plain"]


def test_a_registered_model_keeps_its_own_arguments(tmp_path):
    class Widths(Plain):
        def __init__(self, embedding, out_dim, trunk_params=(), backbone_params=None, **more):
            super().__init__(embedding, out_dim)
            self.given = trunk_params, backbone_params, more

    register_model("widths")(Widths)
    try:
        own = {"trunk_params": [16, 16], "backbone_params": {"linear_skip_idx": [0]}}
        est = MasaRegressor(**KW, model="widths", model_params={**own, "linear_skip_idx": [1]})
        est.fit(X, Y).save_model(tmp_path)
        assert est.model_.given == ([16, 16], own["backbone_params"], {"linear_skip_idx": [1]})
        for listed in ({"backbone_params": [4]}, {"trunk_params": [16, 16]}):
            est.set_params(model_params=listed).fit(X, Y).save_model(tmp_path)
            loaded = MasaRegressor.load_model(tmp_path)
            clone(est).fit(X, Y, init_model=loaded)
            other = clone(est).set_params(model_params={name: [5] for name in listed})
            with pytest.raises(ValueError, match="other values of"):
                other.fit(X, Y, init_model=loaded)
        free = [{"backbone_params": {"dropout": rate}} for rate in (0.1, 0.2)]
        est.set_params(model_params=free[0]).fit(X, Y)
        clone(est).set_params(model_params=free[1]).fit(X, Y, init_model=est)
    finally:
        del _MODEL_REGISTRY["widths"]


@pytest.mark.parametrize("params", [
    {"num_scaling": True, "scale_position": "first_layer"},
    {"tower_groups": [[0, 1, 2]], "hidden_sizes": [8, 7]},
])
def test_going_on_from_a_network_whose_arguments_meant_something_else(params):
    est = MasaRegressor(**KW, model="realmlp", model_params=params).fit(X, Y)
    then = {"num_scaling": False} if "num_scaling" in params else {"tower_hidden_sizes": [4]}
    old = copy.deepcopy(est)  # as 0.16.1 pickled it
    for own in (old.model_params, old.resolved_model_params_, *old.resolved_member_model_params_):
        own.update(then)
    now = est.resolved_model_params_ if "num_scaling" in params else {
        **params, "tower_hidden_sizes": [8, 7]}
    clone(est).set_params(model_params=now).fit(X, Y, init_model=old)
    assert old.resolved_model_params_.items() >= then.items()  # untouched
    with pytest.raises(ValueError, match="other values of"):
        clone(est).set_params(model_params={**now, "hidden_sizes": [5]}).fit(X, Y, init_model=old)


def test_a_registered_model_is_loaded_with_the_arguments_it_was_saved_with(tmp_path, monkeypatch):
    class Side(Plain):  # argument and layer share their names with those of realmlp
        def __init__(self, embedding, out_dim, tower_hidden_sizes):
            super().__init__(embedding, out_dim)
            self.front_scale = ScalingLayer(embedding.d_out)
            self.side = nn.Linear(embedding.d_out, tower_hidden_sizes[0])

    monkeypatch.setitem(_MODEL_REGISTRY, "side", Side)
    own = {"tower_hidden_sizes": [8], "num_scaling": False}
    est = MasaRegressor(**KW, model="side", model_params=own).fit(X, Y)
    est.save_model(tmp_path)
    loaded = MasaRegressor.load_model(tmp_path)
    assert loaded.resolved_model_params_ == own
    np.testing.assert_array_equal(loaded.predict(X), est.predict(X))


def test_linear_skip_cols_of_a_model_without_a_skip_rate(monkeypatch):
    class Open(Plain):
        def __init__(self, embedding, out_dim, **given):
            super().__init__(embedding, out_dim)
            self.given = given

    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    for model in (Plain, Open):
        monkeypatch.setitem(_MODEL_REGISTRY, "mine", model)
        est = MasaRegressor(**KW, model="mine", linear_skip_cols=["b"]).fit(frame, Y)
    assert est.model_.given == {"linear_skip_idx": [1], "linear_skip_lr_factor": 1.0}  # as ever


def test_a_skip_rate_that_the_model_cannot_take_is_an_error():
    register_model("plain")(Plain)
    try:
        for skip in ({"linear_skip_cols": ["0"]}, {"model_params": {"linear_skip_idx": [0]}}):
            with pytest.raises(ValueError, match="linear_skip_lr_factor"):
                MasaRegressor(**KW, model="plain", linear_skip_lr_factor=0.0, **skip).fit(
                    pd.DataFrame(X, columns=["0", "1", "2"]), Y)
    finally:
        del _MODEL_REGISTRY["plain"]


def test_an_auc_that_scores_one_class_selects_epochs():
    class Half(AUC):
        def __call__(self, y_true, y_pred):
            return super().__call__(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.5

    est = MasaClassifier(**KW, eval_metric=Half(), restore_best=True)
    est.fit(X, Y > 0, eval_set=[(X[Y > 0], Y[Y > 0] > 0)])
    assert est.best_score_ == 0.5
    with pytest.warns(UserWarning, match="undefined"):  # {0, 2} has no positive class
        MasaRegressor(**KW, eval_metric="auc").fit(X, Y, eval_set=[(X, 2.0 * (Y > 0))])


def test_a_subclass_of_auc_gets_only_predictions():
    class Column(AUC):
        def __call__(self, y_true, y_pred):
            y_pred = y_pred[:, 1] if y_pred.ndim == 2 else y_pred
            if len(np.unique(y_true)) == 1:
                return 0.5
            return super().__call__(y_true, np.log(y_pred / (1 - y_pred)))

    labels, one = (Y > 0).astype(int), Y > 0
    for two_logits in (False, True):
        est = MasaClassifier(**KW, eval_metric=Column(), binary_two_logits=two_logits)
        est.fit(X, labels, eval_set=[(X, labels), (X[one], labels[one])])
        assert est.evals_result_["valid_1"]["auc"] == [0.5]

    class First(AUC):  # of several targets
        def __call__(self, y_true, y_pred):
            return super().__call__(y_true[:, 0], y_pred[:, 0])

    targets = np.stack([labels, Y], axis=1)
    MasaRegressor(**KW, eval_metric=First()).fit(X, targets, eval_set=[(X, targets)])
    single = np.stack([np.ones(len(X)), labels], axis=1)  # two classes, but not in the first
    with pytest.warns(UserWarning, match="undefined"):
        MasaRegressor(**KW, eval_metric=First()).fit(X, single, eval_set=[(X, single)])
    with pytest.raises(ValueError, match="cannot select the best epoch"):
        MasaRegressor(**KW, eval_metric=First(), restore_best=True).fit(
            X, single, eval_set=[(X, single)])


def test_labels_are_looked_at_only_for_an_auc():
    class Gaps(MasaClassifier):
        def _encode_eval_target(self, y):
            return np.where(np.arange(len(y)) % 2, super()._encode_eval_target(y), None)

    labels = np.digitize(Y, [-0.4, 0.4])
    known = make_metric(lambda y_true, y_pred: float(sum(y is not None for y in y_true)),
                        name="known", minimize=False)
    est = Gaps(**KW, eval_metric=known).fit(X, labels, eval_set=[(X, labels)])
    assert est.evals_result_["valid_0"]["known"] == [30.0]


def test_an_auc_that_cannot_score_even_predictions_is_left_to_the_training():
    class Spread(AUC):
        def __call__(self, y_true, y_pred):
            if np.ptp(y_pred) == 0:
                raise ZeroDivisionError
            return super().__call__(y_true, y_pred / np.ptp(y_pred))

    est = MasaClassifier(**KW, eval_metric=Spread()).fit(X, Y > 0, eval_set=[(X, Y > 0)])
    assert 0 <= est.evals_result_["valid_0"]["auc"][0] <= 1


@pytest.mark.parametrize("predicted", [np.ones(3), np.full((3, 3), 1 / 3)])
def test_auc_of_one_class_called_by_hand_is_an_error(predicted):
    with pytest.raises(ValueError, match="AUC is undefined"):
        get_metric("auc")(np.zeros(3), predicted)


def test_an_embedding_made_by_hand():
    class Numbers(nn.Module):
        n_num, d_out, scaling, num_embedding = 3, 3, None, None

        def forward(self, x_num, x_cat):
            return x_num

    for place in ("input", "first_layer"):
        net = RealMLPNet(Numbers(), 1, hidden_sizes=(4,), scale_position=place)
        assert net(torch.zeros(2, 3), torch.zeros(2, 0, dtype=torch.long)).shape == (2, 1)


def test_the_version_is_the_one_that_the_changelog_describes():
    """A checkpoint compares versions: with that of the last release, those of a branch would
    pass for its own."""
    root = Path(__file__).parents[1]
    heading = re.search(r"^## (.*)$", (root / "CHANGELOG.md").read_text(), re.M)[1]
    version, state = heading.split(" ", 1)
    project = re.search(r'^version = "(.*)"$', (root / "pyproject.toml").read_text(), re.M)[1]
    unreleased = state == "(unreleased)"
    assert masamlp.__version__ == project == (f"{version}.0.dev0" if unreleased else version)


def test_a_checkpoint_of_another_version_names_the_version(tmp_path):
    path = tmp_path / "member000.pt"
    old = fingerprint({"masamlp version": "0.16.1", "n_epochs": 3}, [])
    torch.save({"fingerprint": old}, path)
    new = fingerprint({"masamlp version": "0.17.0", "n_epochs": 3, "eval_every": 1}, [])
    with pytest.raises(ValueError, match="0.16.1.*0.17.0.*finish that with the old") as error:
        FitCheckpoint(path, new, ()).load()
    assert "eval_every" not in str(error.value) and "delete" not in str(error.value)
