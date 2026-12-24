"""Ensembles whose members differ in their training settings.

Every vectorized result is compared with the same member trained alone, so a
leak between members (shared moments, averaged gradients, a shared clip norm)
cannot pass. Full batches keep loop and vectorized shuffling identical.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
from masamlp.models import graph_key

_BASE = dict(
    model="realmlp",
    model_params={"hidden_sizes": [12, 12]},
    numeric_scaler="standard",
    n_epochs=6,
    batch_size=None,
    device="cpu",
    amp=False,
    n_threads=1,
    random_state=7,
)
_MEMBERS = [
    dict(learning_rate=0.02, weight_decay=0.0, label_smoothing=0.0),
    dict(learning_rate=0.04, weight_decay=0.05, label_smoothing=0.1),
    dict(learning_rate=0.01, weight_decay=0.01, label_smoothing=0.2),
]


@pytest.fixture
def data():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(96, 5)).astype("float32")
    y = (x[:, 0] + 0.4 * x[:, 1] + 0.3 * rng.normal(size=96) > 0).astype(int)
    return x[:64], y[:64], x[64:], y[64:]


def _alone(j, member, cls=MasaClassifier, **kwargs):
    """Member ``j`` as an ordinary single estimator."""
    member = dict(member)
    params = {**_BASE, **kwargs}
    params["model_params"] = {**params["model_params"], **member.pop("model_params", {})}
    return cls(**{**params, **member, "random_state": _BASE["random_state"] + j})


def _pack(members, cls=MasaClassifier, mode="vectorized", **kwargs):
    params = {**_BASE, **kwargs}
    return cls(**params, n_ens=len(members), ens_mode=mode, member_params=members)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"optimizer": "adam"},
        {"optimizer": "sgd"},
        {"optimizer": "muon"},
        {"optimizer": "schedulefree_adamw"},
        {"ema_decay": 0.8},
        {"grad_clip": 0.05},
        {"grad_clip": 0.05, "ema_decay": 0.8, "early_stopping_rounds": 2},
        {"lr_scheduler": "coslog4", "weight_decay_schedule": "flat_cos"},
        {"lr_scheduler": "cosine"},
        {"label_smoothing_schedule": "coslog4"},
    ],
    ids=lambda e: "-".join(map(str, e.values())) or "adamw",
)
@pytest.mark.parametrize("mode", ["vectorized", "loop"])
def test_each_member_matches_training_it_alone(data, extra, mode):
    if extra.get("optimizer") == "schedulefree_adamw":
        pytest.importorskip("schedulefree")
    if extra.get("optimizer") == "muon" and not hasattr(torch.optim, "Muon"):
        pytest.skip("needs torch.optim.Muon")
    x, y, xv, yv = data
    fit = dict(eval_set=[(xv, yv)])
    got = _pack(_MEMBERS, mode=mode, **extra).fit(x, y, **fit)
    members = got.predict_proba_members(xv)
    for j, member in enumerate(_MEMBERS):
        alone = _alone(j, member, **extra).fit(x, y, **fit)
        np.testing.assert_allclose(members[:, j], alone.predict_proba(xv), atol=2e-5)
        assert got.best_iterations_[j] == alone.best_iteration_
        np.testing.assert_allclose(
            got.member_evals_results_[j]["valid_0"]["logloss"],
            alone.evals_result_["valid_0"]["logloss"],
            atol=2e-5,
        )


def test_minibatch_members_match_single_member_chunks(data):
    """Batches are shared, so splitting the pack must not change any member."""
    x, y, xv, yv = data
    kw = dict(batch_size=16, optimizer_betas=(0.9, 0.95))
    whole = _pack(_MEMBERS, **kw).fit(x, y)
    split = _pack(_MEMBERS, **kw, ens_chunk_size=1).fit(x, y)
    assert whole.ens_groups_ == [[0, 1, 2]] and split.ens_groups_ == [[0], [1], [2]]
    np.testing.assert_allclose(
        whole.predict_proba_members(xv), split.predict_proba_members(xv), atol=2e-5
    )


@pytest.mark.parametrize("seed", [0, None])
def test_chunks_share_their_batches_but_not_their_dropout_masks(data, seed):
    x, y, xv, _ = data
    rows = []

    def record(batch):
        rows.append(batch.x_num[:, 0].tolist())
        return batch

    kw = dict(batch_size=16, random_state=seed, batch_transform=record,
              model_params={"hidden_sizes": [12], "dropout": 0.5})
    members = [dict(random_state=0)] * 3  # they start alike
    split = _pack(members, **kw, ens_chunk_size=1).fit(x, y).predict_proba_members(xv)
    assert not np.allclose(split[:, 0], split[:, 1], atol=1e-3)
    assert not np.allclose(split[:, 1], split[:, 2], atol=1e-3)
    assert rows[:24] == rows[24:48] == rows[48:]
    if seed is not None:  # the first chunk trains as if it were the only one
        alone = _pack(members[:1], **kw).fit(x, y).predict_proba_members(xv)
        np.testing.assert_array_equal(split[:, 0], alone[:, 0])


def test_members_with_other_shapes_train_in_their_own_group(data):
    x, y, xv, _ = data
    members = [
        dict(learning_rate=0.02),
        dict(learning_rate=0.02, model_params={"hidden_sizes": [8]}),
        dict(learning_rate=0.03),
    ]
    est = _pack(members).fit(x, y)
    assert est.ens_groups_ == [[0, 2], [1]]
    got = est.predict_proba_members(xv)
    for j, member in enumerate(members):
        np.testing.assert_allclose(
            got[:, j], _alone(j, member).fit(x, y).predict_proba(xv), atol=2e-5
        )


def test_scheduled_dropout_rates_share_a_group_but_keep_their_own_rate(data, monkeypatch):
    from masamlp.core.schedules import flat_cos
    from masamlp.models import realmlp

    x, y, xv, _ = data
    # A constant draw makes dropout deterministic: which layers survive then
    # depends only on each member's own (scheduled) keep probability.
    monkeypatch.setattr(realmlp.torch, "rand_like", lambda h: torch.full_like(h, 0.75))
    rates = [0.1, 0.3, 0.2]
    members = [
        dict(model_params={"dropout": p, "dropout_schedule": "flat_cos"}) for p in rates
    ]
    est = _pack(members, learning_rate=0.02).fit(x, y)
    assert est.ens_groups_ == [[0, 1, 2]]
    got = est.predict_proba_members(xv)
    for j, member in enumerate(members):
        alone = _alone(j, member, learning_rate=0.02).fit(x, y)
        np.testing.assert_allclose(got[:, j], alone.predict_proba(xv), atol=2e-5)
    for model, p in zip(est.models_, rates, strict=True):
        keeps = [
            m._keep.item() for m in model.modules() if isinstance(m, realmlp.ScheduledDropout)
        ]
        assert keeps == pytest.approx([1 - p * flat_cos(5 / 6)] * 2, abs=1e-6)


def test_members_stop_at_their_own_epoch(data):
    x, y, xv, _ = data
    members = [dict(stop_epoch=2), dict(stop_epoch=5), dict()]
    for mode in ("vectorized", "loop"):
        est = _pack(members, mode=mode, learning_rate=0.03, lr_scheduler="coslog4").fit(x, y)
        got = est.predict_proba_members(xv)
        for j, member in enumerate(members):
            alone = _alone(j, member, learning_rate=0.03, lr_scheduler="coslog4").fit(x, y)
            np.testing.assert_allclose(got[:, j], alone.predict_proba(xv), atol=2e-5)
        assert est.best_iterations_ == [1, 4, None]


def test_optimizer_only_model_params_keep_one_group(data):
    x, y, xv, _ = data
    members = [
        dict(model_params={"first_layer_lr_factor": 0.5}),
        dict(model_params={"first_layer_lr_factor": 1.0, "bias_lr_factor": 0.3}),
    ]
    kw = dict(learning_rate=0.03, weight_decay=0.02)
    est = _pack(members, **kw).fit(x, y)
    assert est.ens_groups_ == [[0, 1]]
    got = est.predict_proba_members(xv)
    for j, member in enumerate(members):
        np.testing.assert_allclose(
            got[:, j], _alone(j, member, **kw).fit(x, y).predict_proba(xv), atol=2e-5
        )


def test_member_seed_override(data):
    x, y, xv, _ = data
    est = _pack([dict(random_state=11), dict(random_state=11), dict()]).fit(x, y)
    got = est.predict_proba_members(xv)
    np.testing.assert_allclose(got[:, 0], got[:, 1], atol=1e-6)
    assert not np.allclose(got[:, 0], got[:, 2], atol=1e-4)


def test_regression_and_multiclass(data):
    x, _, xv, _ = data
    target = x[:, 0] * 2 + 5
    members = [dict(learning_rate=0.02), dict(learning_rate=0.05, weight_decay=0.1)]
    reg = _pack(members, cls=MasaRegressor).fit(x, target)
    alone = [_alone(j, m, cls=MasaRegressor).fit(x, target).predict(xv)
             for j, m in enumerate(members)]
    np.testing.assert_allclose(reg.predict(xv), np.mean(alone, axis=0), atol=1e-4)
    classes = np.digitize(x[:, 0], [-0.4, 0.4])
    members = [dict(label_smoothing=0.1), dict(label_smoothing=0.3)]
    clf = _pack(members, learning_rate=0.02).fit(x, classes)
    got = clf.predict_proba_members(xv)
    for j, member in enumerate(members):
        want = _alone(j, member, learning_rate=0.02).fit(x, classes).predict_proba(xv)
        np.testing.assert_allclose(got[:, j], want, atol=2e-5)


def test_mixed_members_survive_a_save_and_load(tmp_path, data):
    x, y, xv, yv = data
    members = [dict(learning_rate=0.02), dict(model_params={"hidden_sizes": [8]})]
    est = _pack(members, early_stopping_rounds=3).fit(x, y, eval_set=[(xv, yv)])
    est.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(xv), est.predict_proba(xv))
    assert loaded.best_iterations_ == est.best_iterations_
    assert loaded.best_scores_ == est.best_scores_


@pytest.mark.parametrize(
    "members,match",
    [
        ([{}], "n_ens"),
        ([{}, {"dropout": 0.1}], "dropout"),
        ([{}, {"stop_epoch": 99}], "stop_epoch"),
        ([{}, "lr"], "dict"),
    ],
)
def test_invalid_member_params(data, members, match):
    x, y, _, _ = data
    with pytest.raises(ValueError, match=match):
        MasaClassifier(**_BASE, n_ens=2, member_params=members).fit(x, y)


@pytest.mark.parametrize("rates", [(0.01, 0.01), (0.01, 0.02)])
@pytest.mark.parametrize("change,match", [
    (dict(weight_decay_mode="couple"), "weight_decay_mode"),
    (dict(optimizer_betas=(0.9, 1.5)), "beta"),
    (dict(weight_decay=-0.1), "weight_decay"),
])
def test_optimizer_settings_are_checked_for_any_mix_of_members(data, rates, change, match):
    x, y, _, _ = data
    est = _pack([dict(learning_rate=rate) for rate in rates], **change)
    with pytest.raises(ValueError, match=match):
        est.fit(x, y)


@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_every_members_learning_rate_is_checked(data, optimizer):
    x, y, _, _ = data
    est = _pack([dict(learning_rate=0.01), dict(learning_rate=-0.01)], optimizer=optimizer)
    with pytest.raises(ValueError, match="learning rate"):
        est.fit(x, y)


def test_members_with_other_rates_say_that_they_do_not_use_the_fused_kernel(data):
    x, y, xv, _ = data
    plain = _pack(_MEMBERS).fit(x, y).predict_proba(xv)
    with pytest.warns(UserWarning, match="optimizer_fused"):
        fused = _pack(_MEMBERS, optimizer_fused=True).fit(x, y).predict_proba(xv)
    np.testing.assert_array_equal(fused, plain)


def test_label_smoothing_is_classification_only(data):
    x, y, _, _ = data
    with pytest.raises(ValueError, match="label_smoothing"):
        _pack([{"label_smoothing": 0.1}] * 2, cls=MasaRegressor).fit(x, y)


def test_diverging_member_still_raises_by_default(data):
    x, y, _, _ = data
    members = [dict(learning_rate=0.01), dict(learning_rate=1e30)]
    with pytest.raises(ValueError, match="non-finite"):
        _pack(members, optimizer="sgd").fit(x, y)


def test_amp_auto_stays_float32_and_explicit_amp_runs(data):
    x, y, xv, _ = data
    plain = _pack(_MEMBERS, amp=False).fit(x, y).predict_proba(xv)
    np.testing.assert_array_equal(_pack(_MEMBERS, amp="auto").fit(x, y).predict_proba(xv), plain)
    mixed = _pack(_MEMBERS, amp=True).fit(x, y).predict_proba(xv)
    assert np.isfinite(mixed).all()
    np.testing.assert_allclose(mixed, plain, atol=0.05)
    assert not np.array_equal(mixed, plain)


def test_numpy_scalars_in_member_params_can_be_saved(tmp_path, data):
    x, y, xv, _ = data
    members = [
        {"learning_rate": np.float32(0.01), "model_params": {"use_parametric_act": np.bool_(True)}},
        {"weight_decay": np.float64(0.01), "model_params": {"dropout": np.float32(0.25)}},
    ]
    est = MasaClassifier(**_BASE, n_ens=2, member_params=members).fit(x, y)
    est.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    assert loaded.member_params == [
        {"learning_rate": float(np.float32(0.01)), "model_params": {"use_parametric_act": True}},
        {"weight_decay": 0.01, "model_params": {"dropout": 0.25}},
    ]
    np.testing.assert_array_equal(loaded.predict_proba(xv), est.predict_proba(xv))


def test_frozen_parameters_stay_frozen_in_vectorized_mode(data):
    x, y, _, _ = data
    kw = {**_BASE, "model": "gandalf", "model_params": {"learnable_sparsity": False},
          "weight_decay": 0.1, "learning_rate": 0.05}
    start = MasaClassifier(**{**kw, "n_epochs": 0}).fit(x, y).model_
    frozen = {n: p for n, p in start.named_parameters() if not p.requires_grad}
    assert frozen
    for members in (None, [{"learning_rate": 0.05}, {"learning_rate": 0.01}]):
        est = MasaClassifier(**kw, n_ens=2, ens_mode="vectorized", member_params=members)
        state = dict(est.fit(x, y).model_.named_parameters())
        for name, p in frozen.items():
            assert torch.equal(state[name], p), name


def test_graph_key_reads_whole_arrays():
    a, b = np.zeros(2000), np.zeros(2000)
    b[1000] = 1e-6
    for wrap in (np.asarray, torch.from_numpy, list):
        assert graph_key("custom", {"v": wrap(a)}) != graph_key("custom", {"v": wrap(b)})
        assert graph_key("custom", {"v": wrap(a)}) == graph_key("custom", {"v": wrap(a.copy())})


def test_members_of_a_wrapping_model_keep_the_shared_settings_of_the_trunk(data):
    x, y, *_ = data
    shared = {"neighbor_heads": 0, "trunk_params": {"hidden_sizes": [12]}}
    members = [
        {},
        {"model_params": {"trunk_params": {"dropout": 0.1}}},
        {"model_params": {"trunk_params": {"hidden_sizes": [6]}}},
        {"model_params": {"trunk": "tabm", "trunk_params": {"k": 2, "d": 8}}},  # another network
    ]
    est = _pack(members, model="gnn", model_params=shared, mode="loop", n_epochs=1).fit(x, y)
    first, dropped, small, other = (p["trunk_params"] for p in est.resolved_member_model_params_)
    assert dropped == {**first, "dropout": 0.1}
    assert small == {**first, "hidden_sizes": [6]}
    assert other == {"k": 2, "d": 8}
