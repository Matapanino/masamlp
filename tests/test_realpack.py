"""RealPack: selection on validation data only, and faithful refits."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import log_loss, roc_auc_score

from masamlp import MasaClassifier, MasaRegressor, RealPackClassifier, RealPackRegressor

_MEMBERS = [
    dict(learning_rate=0.02, weight_decay=0.0, label_smoothing=0.0),
    dict(learning_rate=0.05, weight_decay=0.03, label_smoothing=0.1),
    dict(learning_rate=0.01, model_params={"hidden_sizes": [8]}),
    dict(learning_rate=0.03, random_state=99),
]


@pytest.fixture
def data():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(120, 5)).astype("float32")
    y = (x[:, 0] + 0.4 * x[:, 1] + 0.5 * rng.normal(size=120) > 0).astype(int)
    return x[:80], y[:80], x[80:], y[80:]


def _estimator(cls=MasaClassifier, **kwargs):
    params = dict(
        model="realmlp",
        model_params={"hidden_sizes": [12, 12]},
        numeric_scaler="standard",
        ens_mode="vectorized",
        lr_scheduler="coslog4",
        n_epochs=8,
        batch_size=None,
        device="cpu",
        amp=False,
        n_threads=1,
    )
    return cls(**{**params, **kwargs})


def _pack(estimator=None, cls=RealPackClassifier, **kwargs):
    params = dict(n_members=4, top_k=2, member_params=_MEMBERS, random_state=7)
    return cls(estimator or _estimator(), **{**params, **kwargs})


def test_selects_by_validation_score_at_each_members_best_epoch(data):
    x, y, xv, yv = data
    pack = _pack().fit(x, y, eval_set=(xv, yv))
    every = pack.candidates_.predict_proba_members(xv)
    scores = [log_loss(yv, every[:, j].astype("float64")) for j in range(4)]
    for j, record in enumerate(pack.selection_records_):
        history = pack.candidates_.member_evals_results_[j]["valid_0"]["logloss"]
        assert len(history) == 8  # no patience: the whole schedule runs
        assert record["epochs"] == int(np.argmin(history)) + 1
        assert record["score"] == pytest.approx(min(history))
        assert record["score"] == pytest.approx(scores[j], abs=1e-6)
    assert pack.selected_indices_ == sorted(range(4), key=lambda j: scores[j])[:2]
    assert [pack.selection_records_[j]["rank"] for j in pack.selected_indices_] == [1, 2]
    np.testing.assert_allclose(
        pack.predict_proba(xv), every[:, pack.selected_indices_].mean(axis=1), atol=1e-7
    )
    assert "eval_set" not in inspect.signature(pack.refit).parameters


def test_metric_direction_and_greedy_selection(data):
    x, y, xv, yv = data
    pack = _pack(_estimator(eval_metric="auc"), selection="greedy", top_k=3)
    pack.fit(x, y, eval_set=[(xv, yv)])
    p = pack.candidates_.predict_proba_members(xv)[:, :, 1]
    chosen = []
    for _ in range(3):
        rest = [j for j in range(4) if j not in chosen]
        chosen.append(max(rest, key=lambda j: roc_auc_score(yv, p[:, chosen + [j]].mean(axis=1))))
    assert pack.selected_indices_ == chosen


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
@pytest.mark.parametrize("selection", ["top-k", "greedy"])
def test_selected_mixtures_and_their_refit(data, tmp_path, mode, selection):
    x, _, xv, _ = data
    y, yv = 10 + 3 * x[:, 0], 10 + 3 * xv[:, 0]
    small = {"hidden_sizes": [8]}
    members = [
        dict(learning_rate=0.08, weight_decay=0.0),
        dict(learning_rate=0.2, weight_decay=0.03, model_params=small),
        dict(learning_rate=0.04, model_params=small),
        dict(learning_rate=0.12, random_state=99),
    ]
    template = _estimator(MasaRegressor, ens_mode=mode, n_epochs=16, snapshots="cycle")
    pack = _pack(template, RealPackRegressor, selection=selection, member_params=members)
    pack.fit(x, y, eval_set=(xv, yv))
    all_four = clone(template).set_params(
        n_ens=4, member_params=members, random_state=7, restore_best=True
    ).fit(x, y, eval_set=[(xv, yv)])
    preds = all_four.predict_members(xv)
    assert pack.candidates_.snapshot_weights_ == all_four.snapshot_weights_
    np.testing.assert_array_equal(pack.candidates_.predict_members(xv), preds)
    assert [r["score"] for r in pack.selection_records_] == all_four.best_scores_

    # Here the best single epoch and the best mixture belong to different members.
    best = np.argsort(all_four.best_scores_)[:2].tolist()
    first = int(np.argmin(np.mean((yv[:, None] - preds) ** 2, axis=0)))
    rest = [j for j in range(4) if j != first]
    second = min(rest, key=lambda j: np.mean((yv - preds[:, [first, j]].mean(axis=1)) ** 2))
    assert best == [3, 1] and [first, second] == [1, 0]
    chosen = best if selection == "top-k" else [first, second]
    assert pack.selected_indices_ == chosen
    weights = [all_four.snapshot_weights_[j] for j in chosen]
    assert all(len(w) > 1 for w in weights)
    kept = pack.estimator_
    assert kept.best_scores_ == [all_four.best_scores_[j] for j in chosen]
    assert kept.evals_result_ == all_four.member_evals_results_[chosen[0]]
    kept.save_model(str(tmp_path / "model"))
    loaded = MasaRegressor.load_model(str(tmp_path / "model"))
    for est in (kept, loaded):
        assert est.snapshot_weights_ == weights
        np.testing.assert_array_equal(est.predict_members(xv), preds[:, chosen])
    np.testing.assert_allclose(pack.predict(xv), preds[:, chosen].mean(axis=1), atol=1e-6)
    assert pack.score(xv, yv) == loaded.score(xv, yv)

    # Train the selected configurations from scratch and mix their predictions by hand.
    full = np.concatenate([x, xv]), np.concatenate([y, yv])
    params = [{"random_state": 7 + j, **members[j]} for j in chosen]
    plain = clone(template).set_params(n_ens=2, member_params=params, random_state=7,
                                       snapshots=None)
    stops = {e: clone(plain).set_params(stop_epoch=e).fit(*full).predict_members(xv)
             for e in set().union(*weights)}
    refit = pack.refit(*full)
    assert refit.snapshot_weights_ == weights
    got = refit.predict_members(xv)
    for i, mix in enumerate(weights):
        want = sum(w * stops[e][:, i] for e, w in mix.items())
        np.testing.assert_allclose(got[:, i], want, atol=2e-5)
    np.testing.assert_array_equal(loaded.refit(*full).predict_members(xv), got)
    np.testing.assert_array_equal(pack.candidates_.predict_members(xv), preds)


def test_resumed_pack_keeps_the_best_epoch_alone_or_in_a_mixture(data, tmp_path, monkeypatch):
    monkeypatch.setattr("masamlp.core.checkpoint.MAX_SAVE_SHARE", float("inf"))
    x, y, xv, yv = data
    pack = _pack(_estimator(n_epochs=16, snapshots=[2, 4, 8, 16]))
    whole = clone(pack).fit(x, y, eval_set=(xv, yv))
    seen = []

    def pause(info):
        if info.epoch == 8:
            info.stop()

    pack.fit(x, y, eval_set=(xv, yv), checkpoint_dir=tmp_path, callbacks=[pause])
    pack.fit(x, y, eval_set=(xv, yv), checkpoint_dir=tmp_path,
             callbacks=[lambda info: seen.append(info.epoch)])
    assert min(seen) == 9
    assert pack.selection_records_ == whole.selection_records_
    assert pack.selected_indices_ == [3, 1]
    first, second = pack.estimator_.snapshot_weights_
    assert first == {pack.estimator_.best_iteration_ + 1: 1.0} and len(second) > 1
    assert [first, second] == whole.estimator_.snapshot_weights_
    want = whole.candidates_.predict_proba_members(xv)[:, [3, 1]]
    np.testing.assert_array_equal(pack.predict_proba_members(xv), want)
    np.testing.assert_allclose(pack.predict_proba(xv), want.mean(axis=1), atol=1e-7)


@pytest.mark.parametrize("mode", ["vectorized", "loop"])
def test_refit_trains_the_selected_configurations_for_their_epochs(data, mode):
    x, y, xv, yv = data
    pack = _pack(_estimator(ens_mode=mode)).fit(x, y, eval_set=(xv, yv))
    before = pack.predict_proba(xv)
    full_x, full_y = np.concatenate([x, xv]), np.concatenate([y, yv])
    refit = pack.refit(full_x, full_y)
    assert type(refit) is MasaClassifier and len(refit.models_) == 2
    got = refit.predict_proba_members(xv)
    for i, j in enumerate(pack.selected_indices_):
        member = dict(_MEMBERS[j])
        member.setdefault("random_state", 7 + j)
        member["model_params"] = {"hidden_sizes": [12, 12], **member.get("model_params", {})}
        # The schedule keeps its 8-epoch horizon and is cut at the best epoch.
        member["stop_epoch"] = pack.selection_records_[j]["epochs"]
        alone = _estimator(**member).fit(full_x, full_y)
        np.testing.assert_allclose(got[:, i], alone.predict_proba(xv), atol=2e-5)
    np.testing.assert_array_equal(pack.predict_proba(xv), before)


def test_preprocessing_never_sees_validation_rows(data):
    x, y, xv, yv = data
    pack = _pack().fit(x, y, eval_set=(xv + 1000, yv))
    np.testing.assert_allclose(pack.candidates_.preprocessor_.center_, x.mean(axis=0), atol=1e-6)


def test_diverging_members_are_dropped_not_fatal(data):
    x, y, xv, yv = data
    blow_up = dict(learning_rate=1e30)
    alone = dict(blow_up, model_params={"hidden_sizes": [6]})  # its own group
    for mode, last in (("vectorized", blow_up), ("vectorized", alone), ("loop", blow_up)):
        members = [*_MEMBERS[:3], last]
        est = _estimator(optimizer="sgd", ens_mode=mode, lr_scheduler="none")
        pack = _pack(est, member_params=members)
        pack.fit(x, y, eval_set=(xv, yv))
        assert 3 not in pack.selected_indices_
        assert [r["diverged"] for r in pack.selection_records_] == [False] * 3 + [True]
        assert np.isfinite(pack.candidates_.predict_proba_members(xv)).all()
        for selection in ("top-k", "greedy"):  # what was trained is not lost
            most = clone(pack).set_params(top_k=4, selection=selection)
            with pytest.warns(UserWarning, match="only 3 of 4 members .* fewer than top_k=4"):
                most.fit(x, y, eval_set=(xv, yv))
            assert sorted(most.selected_indices_) == [0, 1, 2]


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
@pytest.mark.parametrize("snapshots", [None, [1, 4, 8]])
def test_what_is_known_of_a_diverged_member(data, mode, snapshots):
    x, y, xv, yv = data
    members = [dict(learning_rate=1e30), *_MEMBERS[:3]]
    est = _estimator(optimizer="sgd", ens_mode=mode, lr_scheduler="none", batch_size="auto")
    pack = _pack(est.set_params(snapshots=snapshots), member_params=members,
                 selection="greedy" if snapshots else "top-k").fit(x, y, eval_set=(xv, yv))
    if snapshots:
        assert 0 not in pack.selected_indices_
        if mode == "loop":
            assert pack.candidates_.snapshot_weights_[0] == {}
        assert all(pack.estimator_.snapshot_weights_)
        assert np.isfinite(pack.refit(x, y).predict_proba(xv)).all()
    ended = pack.candidates_.diverged_at_
    assert isinstance(ended[0], int) and ended[1:] == [None] * 3
    # All rows were one batch, so they are in the refit as well, also if member 0 diverged.
    assert pack.candidates_.batch_size_ is None and pack.estimator_.batch_size_ is None
    # Dropping a member without a word is for the search only.
    again = pack.estimator_.set_params(
        member_params=[dict(learning_rate=1e30), dict(learning_rate=0.01)]
    )
    with pytest.warns(UserWarning, match=r"members \[0\] diverged at epoch 1: "):
        again.fit(x, y, eval_set=[(xv, yv)])


def test_sampling_is_seeded_and_covers_training_and_model_settings(data):
    x, y, xv, yv = data
    space = dict(learning_rate=[0.01, 0.03], dropout=[0.1, 0.2], label_smoothing=[0.0, 0.1])
    est = _estimator(model_params={"hidden_sizes": [12], "dropout_schedule": "flat_cos"})
    pack = _pack(est, member_params=None, search_space=space)
    other = clone(pack)
    pack.fit(x, y, eval_set=(xv, yv))
    other.fit(x, y, eval_set=(xv, yv))
    drawn = [r["params"] for r in pack.selection_records_]
    assert drawn == [r["params"] for r in other.selection_records_]
    assert all(set(d) == {"learning_rate", "label_smoothing", "model_params"} for d in drawn)
    assert pack.candidates_.ens_groups_ == [[0, 1, 2, 3]]
    np.testing.assert_array_equal(pack.predict_proba(xv), other.predict_proba(xv))


def test_default_recipe_and_regression(data):
    x, _, xv, _ = data
    pack = RealPackRegressor(n_members=3, top_k=2)
    template = pack._template()
    assert template.snapshots is None
    assert template.model == "realmlp" and template.ens_mode == "vectorized"
    assert len(pack._sample(template)) == 3
    small = _estimator(MasaRegressor, clip_predictions=True)
    pack = RealPackRegressor(
        small, n_members=2, top_k=2, selection="greedy",
        member_params=[dict(learning_rate=0.02), dict(learning_rate=0.05)],
    ).fit(x, x[:, 0] * 3 + 10, eval_set=(xv, xv[:, 0] * 3 + 10))
    assert abs(pack.predict(xv).mean() - 10) < 3
    assert pack.refit(x, x[:, 0]).predict(xv).shape == (40,)


def test_other_architectures_and_saving(tmp_path, data):
    x, y, xv, yv = data
    est = _estimator(model="resnet", model_params={"d": 8, "n_blocks": 1}, ens_mode="loop")
    with pytest.raises(ValueError, match="search space"):
        _pack(est, member_params=None).fit(x, y, eval_set=(xv, yv))
    pack = _pack(est, member_params=None, search_space=dict(d=[8, 12], learning_rate=[1e-3, 1e-2]))
    pack.fit(x, y, eval_set=(xv, yv))
    pack.estimator_.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_allclose(loaded.predict_proba(xv), pack.predict_proba(xv), atol=1e-7)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"top_k": 5}, "top_k"),
        ({"n_members": 0}, "n_members"),
        ({"selection": "best"}, "selection"),
        ({"search_space": {"dropout": [0.1]}}, "not both"),
        ({"member_params": [{}]}, "member_params"),
        ({"member_params": None, "search_space": {"dropout": [0.1]}}, "combinations"),
    ],
)
@pytest.mark.filterwarnings("ignore:The total space of parameters")
def test_invalid_settings(data, kwargs, match):
    x, y, xv, yv = data
    with pytest.raises(ValueError, match=match):
        _pack(**kwargs).fit(x, y, eval_set=(xv, yv))


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_a_diverged_member_leaves_the_smoothing_of_the_others_alone(data, mode):
    x, y, xv, yv = data
    est = _estimator(ens_mode=mode, label_smoothing=0.1, label_smoothing_schedule="coslog4")

    def scores(first_lr):
        members = [{"learning_rate": lr} for lr in (first_lr, 0.02, 0.03)]
        pack = RealPackClassifier(est, n_members=3, top_k=1, member_params=members)
        pack.fit(x, y, eval_set=(xv, yv))
        return [(r["score"], r["diverged"]) for r in pack.selection_records_]

    good, bad = scores(0.02), scores(1e20)
    assert bad[0][1] and not good[0][1]
    assert bad[1:] == good[1:]


def test_refit_of_a_single_member_repeats_the_search(data):
    x, y, xv, yv = data
    pack = RealPackClassifier(_estimator(batch_size=16), n_members=4, top_k=1,
                              member_params=_MEMBERS).fit(x, y, eval_set=(xv, yv))
    np.testing.assert_allclose(
        pack.refit(x, y).predict_proba(xv), pack.predict_proba(xv), atol=1e-5
    )


def test_random_state_none_and_settings_checked_before_training(data):
    x, y, xv, yv = data
    pack = RealPackClassifier(_estimator(), n_members=2, top_k=1, random_state=None,
                              member_params=[{}, {"random_state": 3}])
    pack.fit(x, y, eval_set=(xv, yv))
    assert [r["random_state"] for r in pack.selection_records_] == [None, 3]
    with pytest.raises(ValueError, match="n_epochs"):
        RealPackClassifier(_estimator(n_epochs=0), n_members=2, top_k=1,
                           member_params=[{}, {}]).fit(x, y, eval_set=(xv, yv))


@pytest.mark.parametrize("cls,metric", [
    (RealPackRegressor, "rmse"), (RealPackClassifier, "logloss"), (RealPackClassifier, "auc"),
])
def test_greedy_selection_reads_a_target_column_like_a_vector(data, cls, metric):
    x, y, xv, yv = data
    kind = MasaClassifier
    if cls is RealPackRegressor:
        y, yv, kind = x[:, 0] - x[:, 1], xv[:, 0] - xv[:, 1], MasaRegressor
    members = [dict(learning_rate=r, weight_decay=0.1) for r in (3e-4, 0.05, 1e-3, 0.02, 3e-3, 0.1)]
    chosen = []
    for valid in (yv, yv[:, None], pd.DataFrame({"target": yv})):
        pack = _pack(_estimator(kind, eval_metric=metric), cls=cls, selection="greedy",
                     n_members=6, top_k=3, member_params=members)
        chosen.append(pack.fit(x, y, eval_set=(xv, valid)).selected_indices_)
    assert chosen[1] == chosen[0] and chosen[2] == chosen[0]


def test_a_member_without_anything_to_retrieve_is_dropped():
    x = np.random.default_rng(0).normal(size=(43, 3))
    base = MasaRegressor(model="modernnca", n_epochs=1, batch_size=14, device="cpu",
                         random_state=0)  # 43 rows: the last batch has one
    pack = RealPackRegressor(base, search_space={"sample_rate": [0.01, 0.5]}, n_members=2,
                             top_k=1)
    valid = np.random.default_rng(1).normal(size=(9, 3))
    records = pack.fit(x, x[:, 0], eval_set=(valid, valid[:, 0])).selection_records_
    assert sorted(record["diverged"] for record in records) == [False, True]


@pytest.mark.parametrize("pack, other", [(RealPackClassifier, MasaRegressor),
                                         (RealPackRegressor, MasaClassifier)])
def test_the_estimator_has_the_kind_of_the_pack(data, pack, other):
    x, y, xv, yv = data
    with pytest.raises(TypeError, match=f"{pack.__name__} has no kind for {other.__name__}"):
        pack(other(), member_params=_MEMBERS).fit(x, y, eval_set=[(xv, yv)])


@pytest.mark.parametrize("selection", ["top-k", "greedy"])
def test_weights_choose_members(data, selection):
    x, y, xv, yv = data
    w = np.ones(len(yv))
    w[3] = 1000
    pack = _pack(selection=selection).fit(x, y, eval_set=(xv, yv, w))
    plain = _pack(selection=selection).fit(x, y, eval_set=(xv, yv))
    assert pack.selected_indices_ != plain.selected_indices_
    p = pack.candidates_.predict_proba_members(xv)
    chosen = []
    for _ in range(2):
        rest = [j for j in range(4) if j not in chosen]

        def loss(j):
            group = chosen + [j] if selection == "greedy" else [j]
            return log_loss(yv, p[:, group].mean(axis=1), sample_weight=w)

        chosen.append(min(rest, key=loss))
    assert pack.selected_indices_ == chosen
