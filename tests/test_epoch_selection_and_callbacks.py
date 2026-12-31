"""One best epoch for a whole ensemble, and per-epoch callbacks."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import log_loss

from masamlp import MasaClassifier, MasaRegressor, MasaSurvival, RealPackClassifier
from masamlp.sklearn import _training_rows
from masamlp.utils.validation import check_pairs

_KW = dict(
    model="realmlp", model_params={"hidden_sizes": [16]}, n_epochs=12, batch_size=32,
    learning_rate=0.1, device="cpu", n_threads=1, random_state=3, eval_metric="logloss",
)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(160, 4)).astype("float32")
    y = (x[:, 0] + rng.normal(size=160) > 0).astype(int)
    return x[:100], y[:100], x[100:], y[100:]


@pytest.mark.parametrize("ema", [None, 0.9])
def test_the_ensemble_epoch_minimizes_the_loss_of_the_averaged_prediction(data, ema):
    x, y, xv, yv = data
    kw = {**_KW, "n_ens": 4, "ens_mode": "vectorized", "ema_decay": ema}
    est = MasaClassifier(**kw, restore_best=True, epoch_selection="ensemble")
    est.fit(x, y, eval_set=[(xv, yv)])
    losses = [
        log_loss(yv, MasaClassifier(**kw, stop_epoch=e + 1).fit(x, y).predict_proba(xv))
        for e in range(12)
    ]
    best = int(np.argmin(losses))
    assert est.best_iterations_ == [best] * 4
    assert est.best_scores_ == pytest.approx([losses[best]] * 4, abs=1e-6)
    assert log_loss(yv, est.predict_proba(xv)) == pytest.approx(losses[best], abs=1e-6)
    each = MasaClassifier(**kw, restore_best=True).fit(x, y, eval_set=[(xv, yv)])
    assert len(set(each.best_iterations_)) > 1  # the setting matters on this data
    assert est.refit(x, y).best_iterations_ == [best] * 4


def test_early_stopping_waits_for_the_ensemble(data):
    x, y, xv, yv = data
    est = MasaRegressor(**{**_KW, "eval_metric": "rmse"}, n_ens=3, ens_mode="vectorized",
                        early_stopping_rounds=2, epoch_selection="ensemble")
    est.fit(x, y.astype(float), eval_set=[(xv, yv.astype(float))])
    lengths = {len(r["valid_0"]["rmse"]) for r in est.member_evals_results_}
    assert lengths == {min(12, est.best_iteration_ + 3)}


@pytest.mark.parametrize("change,match", [
    (dict(epoch_selection="both"), "epoch_selection"),
    (dict(ens_mode="loop"), "vectorized"),
    (dict(member_params=[{"model_params": {"hidden_sizes": [8]}}, {}]), "same network graph"),
    (dict(ens_chunk_size=1), "same network graph"),
    (dict(member_params=[{"stop_epoch": 2}, {}]), "stop_epoch"),
])
def test_impossible_requests_are_explained(data, change, match):
    x, y, xv, yv = data
    kw = {**_KW, "n_ens": 2, "ens_mode": "vectorized", "restore_best": True,
          "epoch_selection": "ensemble", **change}
    with pytest.raises(ValueError, match=match):
        MasaClassifier(**kw).fit(x, y, eval_set=[(xv, yv)])


def test_one_member_needs_no_vectorized_mode_and_realpack_ranks_members(data):
    x, y, xv, yv = data
    one = [
        MasaClassifier(**_KW, restore_best=True, epoch_selection=s).fit(x, y, eval_set=[(xv, yv)])
        for s in ("member", "ensemble")
    ]
    assert one[0].best_iteration_ == one[1].best_iteration_
    with pytest.raises(ValueError, match="epoch_selection"):
        RealPackClassifier(MasaClassifier(**_KW, epoch_selection="ensemble"), n_members=2,
                           top_k=1, member_params=[{}, {}]).fit(x, y, eval_set=(xv, yv))


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_callbacks_see_every_epoch_and_the_weights(data, mode):
    x, y, xv, yv = data
    seen, last = [], {}

    def watch(info):
        seen.append((info.members, info.epoch))
        for j in info.members:
            assert np.isfinite(info.train_loss[j])
            assert len(info.evals_result[j]["valid_0"]["logloss"]) == info.epoch + 1
            last[j] = info.state_dict(j)

    est = MasaClassifier(**{**_KW, "n_epochs": 3}, n_ens=2, ens_mode=mode, ema_decay=0.9)
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[watch])
    if mode == "loop":
        assert seen == [((j,), e) for j in range(2) for e in range(3)]
    else:
        assert seen == [((0, 1), e) for e in range(3)]
    for j, model in enumerate(est.models_):
        for name, value in model.state_dict().items():
            torch.testing.assert_close(last[j][name], value)
    plain = MasaClassifier(**{**_KW, "n_epochs": 3}, n_ens=2, ens_mode=mode, ema_decay=0.9)
    np.testing.assert_array_equal(plain.fit(x, y).predict_proba(xv), est.predict_proba(xv))


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
@pytest.mark.parametrize("skipped", ["short batch", "batch without weight"])
def test_the_training_loss_is_the_mean_over_the_rows_that_trained(data, mode, skipped):
    x, y, *_ = data
    losses = []
    weight = None
    if skipped == "batch without weight":
        weight = np.zeros(100)
        weight[:5] = 1  # most of the batches of 8 have none of these rows
    est = MasaRegressor(
        **{**_KW, "batch_size": 8, "n_epochs": 2, "eval_metric": "rmse"}, n_ens=2, ens_mode=mode,
        objective=lambda y_true, raw: raw[:, 0] * 0 + 1, drop_last=True,
    )
    est.fit(x, y.astype(float), sample_weight=weight,
            callbacks=[lambda info: losses.extend(info.train_loss.values())])
    assert losses == pytest.approx([1.0] * 4)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
@pytest.mark.parametrize("tracking", [False, True])
def test_stop_ends_the_training_and_the_same_call_continues(tmp_path, data, mode, tracking):
    x, y, xv, yv = data
    est = MasaClassifier(**{**_KW, "n_epochs": 6}, n_ens=2, ens_mode=mode, restore_best=tracking)
    kw = dict(eval_set=[(xv, yv)], checkpoint_dir=tmp_path)
    full = MasaClassifier(**est.get_params()).fit(x, y, eval_set=[(xv, yv)])
    est.fit(x, y, **kw, callbacks=[lambda i: i.stop() if i.epoch == 1 else None])
    assert [len(r["valid_0"]["logloss"]) for r in est.member_evals_results_] == [2, 2]
    short = MasaClassifier(**{**est.get_params(), "stop_epoch": 2}).fit(x, y, eval_set=[(xv, yv)])
    np.testing.assert_array_equal(short.predict_proba(xv), est.predict_proba(xv))
    est.fit(x, y, **kw)
    np.testing.assert_array_equal(full.predict_proba(xv), est.predict_proba(xv))


def test_realpack_passes_callbacks_on(data):
    x, y, xv, yv = data
    epochs = []

    def watch(info):
        epochs.append(info.epoch)
        if info.epoch == 2:
            info.stop()

    pack = RealPackClassifier(MasaClassifier(**_KW, ens_mode="vectorized"), n_members=2, top_k=1,
                              member_params=[{}, {"learning_rate": 0.01}])
    pack.fit(x, y, eval_set=(xv, yv), callbacks=[watch])
    assert epochs == [0, 1, 2]


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_what_a_callback_returns_does_not_matter(data, mode):
    x, y, *_ = data
    seen = []

    def like_a_progress_bar(info):
        seen.append(info.epoch)
        return True  # tqdm's update() does this whenever it redraws

    est = MasaClassifier(**{**_KW, "n_epochs": 4}, n_ens=2, ens_mode=mode)
    est.fit(x, y, callbacks=[like_a_progress_bar])
    assert seen == ([0, 1, 2, 3] * 2 if mode == "loop" else [0, 1, 2, 3])


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_refit_after_a_stop_trains_the_epochs_that_ran(data, mode):
    x, y, xv, _ = data
    kw = {**_KW, "n_epochs": 8}
    est = MasaClassifier(**kw, stop_epoch=6, n_ens=2, ens_mode=mode)
    est.fit(x, y, callbacks=[lambda info: info.stop() if info.epoch == 2 else None])
    assert est.best_iterations_ == [2, 2]
    np.testing.assert_allclose(est.refit(x, y).predict_proba(xv), est.predict_proba(xv), atol=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_clipped_ensemble_is_scored_like_predict(data, seed):
    x, y, xv, yv = data
    target, valid = 3.0 * x[:, 0] + y, 3.0 * xv[:, 0] + yv
    est = MasaRegressor(**{**_KW, "eval_metric": "rmse"}, n_ens=3, ens_mode="vectorized",
                        restore_best=True, epoch_selection="ensemble", clip_predictions=True)
    est.set_params(random_state=seed).fit(x[:30], target[:30], eval_set=[(xv, valid)])
    rmse = np.sqrt(np.mean((est.predict(xv) - valid) ** 2))
    assert est.best_score_ == pytest.approx(rmse, rel=1e-6)


def _table(rows=48):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.choice(["u", "v", None], rows)})
    X.loc[3, "a"] = np.nan
    return X, X.a.fillna(0).to_numpy() + rng.normal(size=rows)


def _notices(X, y, eval_set, cls=MasaRegressor, **params):
    params = {"n_epochs": 2, "restore_best": True, "random_state": 0, "device": "cpu", **params}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        cls(**params).fit(X, y, eval_set=eval_set)
    return [w for w in seen if "training rows themselves" in str(w.message)]


@pytest.mark.parametrize("chooses", [
    {}, {"restore_best": False, "early_stopping_rounds": 2},
    {"restore_best": False, "snapshots": [1, 2]},
])
def test_training_rows_that_choose_the_epoch_are_noticed(chooses):
    X, y = _table()
    both = [(X[:32], y[:32]), (X[32:], y[32:])]  # the order of other libraries
    (notice,) = _notices(X[:32], y[:32], both, **chooses)
    assert notice.filename == __file__
    assert not _notices(X[:32], y[:32], both[::-1], **chooses)


def test_training_rows_are_noticed_for_classes_and_survival():
    X, y = _table()
    labels = np.where(y > 0, "yes", "no")
    assert _notices(X, labels, [(X, labels)], MasaClassifier)
    assert not _notices(X[:32], labels[:32], [(X[32:], labels[32:])], MasaClassifier)
    seen = np.exp(y), np.arange(len(y)) % 3 > 0
    assert _notices(X, seen, [(X, seen)], MasaSurvival)


def test_other_rows_are_not_taken_for_training_rows():
    X, y = _table()
    assert not _notices(X, y, [(X, y)], restore_best=False)  # chooses nothing
    assert not _notices(X, y, [(X, y + 1)])  # the same design, measured again
    assert _notices(X, y, [(X[::-1], y[::-1])])
    assert not _notices(X, y, None, validation_fraction=0.25)


def test_half_of_the_validation_rows_are_training_rows():
    X, y = _table(150)
    for known, warned in [(100, True), (80, True), (50, True), (49, False)]:
        valid = y[:100].copy()
        valid[known:] += 1
        notices = _notices(X, y, [(X[:100], valid)])
        assert [str(w.message)[:4].strip() for w in notices] == [f"{known}%"] * warned
        assert not _notices(X, y, [(X[:100], valid)], restore_best=False)


def test_rows_without_weight_are_no_training_rows():
    X, y = _table(100)
    weight = np.ones(100)
    weight[80:] = 0
    kw = dict(n_epochs=2, restore_best=True, random_state=0, device="cpu")
    for start, warned in [(80, False), (70, False), (50, True), (0, True)]:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            MasaRegressor(**kw).fit(X, y, sample_weight=weight, eval_set=[(X[start:], y[start:])])
        assert any("training rows themselves" in str(w.message) for w in seen) == warned


def test_overlap_counts_rows_with_no_twin():
    X, y = _table(100)
    for n, warned in [(5, True), (6, False), (50, False)]:
        rows = np.arange(100)
        rows[-n:] = rows[:n]
        train, target = X.iloc[rows], y[rows]
        assert bool(_notices(train, target, [(X[:40], y[:40])])) == warned
        assert _notices(train, target, [(train, target)])
    rows = np.arange(100) % 3
    assert not _notices(X.iloc[rows], y[rows], [(X[:3], y[:3])])
    assert not _notices(X[:3], y[:3], [(X.iloc[rows], y[rows])])  # train grouped, valid not


def test_targets_beyond_float32_are_compared_without_a_warning():
    X, y = _table()
    y = np.where(np.arange(len(y)) % 2, 1e39, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _training_rows((X.to_numpy(), y), (X[:50].to_numpy(), y[:50]), None)


@pytest.mark.parametrize("size", [2, 32])
def test_bare_validation_pair_needs_a_list(data, size):
    x, y, xv, yv = data
    model = MasaClassifier(**_KW, restore_best=True)
    ask = r"eval_set=\[\(X_valid, y_valid\)\]"
    for pair in [(xv[:size], yv[:size]), (xv[:size].tolist(), yv[:size].tolist())]:
        with pytest.raises(ValueError, match=ask):
            model.fit(x, y, eval_set=pair)
    rows, table = xv.tolist(), np.eye(2)[np.asarray(yv, dtype=int)]
    for target in (table, table.tolist(), (yv, yv), [[label] for label in yv]):
        with pytest.raises(ValueError, match=ask):
            check_pairs((rows, target))
    pairs = [(xv, yv), (xv[20:], yv[20:])]
    packed = []
    for pair in pairs:
        packed.append(np.empty(2, dtype=object))
        packed[-1][:] = pair
    for valid in (pairs, tuple(pairs), packed, [(a.tolist(), b.tolist()) for a, b in pairs]):
        assert len(model.fit(x, y, eval_set=valid).evals_result_) == 2


def test_overlap_compares_target_values_across_numeric_dtypes():
    X, _ = _table(60)
    y = np.arange(60)
    assert _notices(X, y, [(X[:30], y[:30].astype(float))])
    y = np.random.default_rng(0).normal(size=60)
    assert _notices(X, y, [(X[:30], y[:30].astype("float32"))])


def test_two_weighted_pairs_keep_both_histories(data):
    x, y, xv, yv = data
    est = MasaClassifier(**_KW).fit(x, y, eval_set=[(xv, yv, np.ones(len(yv)))] * 2)
    assert est.evals_result_["valid_0"] == est.evals_result_["valid_1"]


def test_overlap_only_counts_positive_validation_rows():
    x, y = _table(100)
    w = np.arange(len(y)) >= 60
    assert not _notices(x[:60], y[:60], [(x, y, w)])
