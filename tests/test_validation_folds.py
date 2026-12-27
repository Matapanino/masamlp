"""Each outer member chooses its epochs on the rows it never trains on."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from masamlp import MasaClassifier, MasaRegressor, RealPackClassifier, cross_fit
from masamlp.core.objectives import SquaredError
from masamlp.models import _MODEL_REGISTRY, register_model

KW = dict(model="realmlp", model_params={"hidden_sizes": [12], "dropout": 0.0},
          n_epochs=3, n_ens=3, validation_folds=3, restore_best=True, numeric_scaler="none",
          device="cpu", random_state=7, n_threads=1, amp=False)
MODES = ["loop", "vectorized"]


@pytest.fixture
def table():
    x = np.random.default_rng(1).normal(size=(120, 4))
    return x, (x[:, 0] > 0).astype(int)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n,k", [(2, 5), (5, 3)])
def test_partial_split(table, mode, n, k):
    from masamlp.sklearn import _validation_folds

    x, _ = table
    x[:, 0] = np.arange(len(x))
    batches = []

    def record(batch):
        batches.append(np.sort(batch.x_num[:, 0].numpy()))
        return batch

    kw = dict(KW, n_ens=n, validation_folds=k, ens_mode=mode, ens_chunk_size=2,
              n_epochs=1, batch_transform=record)
    w = np.ones(len(x))
    w[-15:] = 0  # 105 eligible rows divide evenly into both three and five folds.
    est = MasaRegressor(**kw).fit(x, x[:, 1], w)
    # Draw complete splits with the same seed, then keep only the assigned folds.
    full = _validation_folds(np.zeros(len(x)), w > 0, k, n + k - n % k, 7)
    pred = est.predict_members(x)
    total = np.zeros(len(x))
    count = np.zeros(len(x))
    assert len(batches) == n
    for i, rows in enumerate(batches):
        held = full[i // k] == i % k
        np.testing.assert_array_equal(rows, np.flatnonzero((w > 0) & ~held))
        total[held] += pred[held, i]
        count[held] += 1
    full[-1, full[-1] >= n % k] = -1
    np.testing.assert_array_equal(est.validation_folds_, full)
    seen = (est.validation_folds_ >= 0).any(axis=0)
    np.testing.assert_array_equal(seen, count > 0)
    assert np.isnan(est.oof_prediction_[~seen]).all()
    np.testing.assert_allclose(est.oof_prediction_[seen], total[seen] / count[seen], atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("inner", [False, True])
def test_batches_and_step_counts(table, mode, inner):
    x, _ = table
    x[:, 0] = y = np.arange(len(x))
    batches = []

    def record(batch):
        np.testing.assert_array_equal(batch.x_num[..., 0], batch.y[..., 0])
        batches.append(batch.x_num[..., 0].numpy())
        return batch

    kw = dict(KW, ens_mode=mode, batch_size=32, batch_transform=record, target_standardize=False)
    if inner:
        kw.update(model="tabm", model_params={"k": 2, "d": 8, "n_blocks": 1},
                  share_training_batches=False)
    est = MasaRegressor(**kw).fit(x, y)
    assert len(batches) == 3 * 3 * 3
    for j in range(3):
        own = batches[j::3] if mode == "vectorized" else batches[j * 9:j * 9 + 9]
        for start in range(0, 9, 3):
            epoch = own[start:start + 3]
            assert list(map(len, epoch)) == [32, 32, 16]
            rows = np.concatenate(epoch).reshape(80, -1)
            for column in rows.T:
                np.testing.assert_array_equal(np.sort(column), np.flatnonzero(
                    est.validation_folds_[0] != j))


@pytest.mark.parametrize("mode,model", [("loop", "realmlp"), ("vectorized", "realmlp"),
                                        ("loop", "gpt")])
def test_changed_held_targets_cannot_change_training(table, mode, model):
    x, _ = table
    y = x[:, 1].copy()
    kw = dict(KW, ens_mode=mode, target_standardize=False, n_epochs=1)
    if model == "gpt":
        kw.update(model=model, model_params={"d_model": 16, "n_layers": 1, "n_heads": 2,
                                             "label_position": "any"})
    first = MasaRegressor(**kw).fit(x, y)
    y[first.validation_folds_[0] == 1] += 5
    second = MasaRegressor(**kw).fit(x, y)
    np.testing.assert_array_equal(first.validation_folds_, second.validation_folds_)
    for j, (a, b) in enumerate(zip(first.models_, second.models_, strict=True)):
        pairs = zip(a.parameters(), b.parameters(), strict=True)
        assert all(torch.equal(p, q) for p, q in pairs) == (j == 1)


@pytest.mark.parametrize("snapshots", [None, [1, 2]])
@pytest.mark.parametrize("k", [3, 5])
def test_loop_equals_separate_fits(table, snapshots, k):
    x, y = table
    w = np.linspace(1, 3, len(y))
    est = MasaClassifier(**dict(KW, validation_folds=k), snapshots=snapshots, batch_size=23)
    est.fit(x, y, w)
    for j, history in enumerate(est.member_evals_results_):
        held = est.validation_folds_[0] == j
        alone = clone(est).set_params(n_ens=1, validation_folds=None, random_state=7 + j)
        alone.fit(x[~held], y[~held], w[~held], eval_set=[(x[held], y[held])])
        assert history == alone.evals_result_
        assert est.best_scores_[j] == alone.best_score_
        assert est.best_iterations_[j] == alone.best_iteration_
        if snapshots:
            assert est.snapshot_weights_[j] == alone.snapshot_weights_[0]
        np.testing.assert_allclose(est.oof_prediction_[held], alone.predict_proba(x[held]))
    assert est.evals_result_ == est.member_evals_results_[0]
    assert est.best_score_ == est.best_scores_[0]


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_vectorized_matches_loop_and_sharded(table, monkeypatch, smoothing):
    x, y = table
    kw = dict(KW, batch_size=None, eval_batch_size=13, lr_scheduler="coslog4",
              member_params=[{}, {"label_smoothing": smoothing}, {"learning_rate": 0.01}])
    w = np.linspace(1, 3, len(y))
    loop = MasaClassifier(**kw).fit(x, y, w)
    vector = MasaClassifier(**kw, ens_mode="vectorized").fit(x, y, w)
    monkeypatch.setattr("masamlp.sklearn.resolve_device_plan",
                        lambda *args: [torch.device("cpu")] * 3)
    sharded = MasaClassifier(**kw).fit(x, y, w)
    for est in (sharded, vector):
        np.testing.assert_allclose(est.predict_proba_members(x), loop.predict_proba_members(x),
                                   atol=1e-5)
        np.testing.assert_allclose(est.best_scores_, loop.best_scores_, atol=1e-5)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("classes", [0, 2, 3])
def test_oof_and_repeated_splits(table, mode, classes, tmp_path):
    x, y = table
    x = pd.DataFrame(x, index=np.random.default_rng(4).permutation(len(x)))
    if classes == 3:
        y[0] = 2
    if not classes:
        y = x.to_numpy()[:, :2]
    w = np.ones(len(y))
    w[-2:] = 0
    kind = MasaClassifier if classes else MasaRegressor
    est = kind(**dict(KW, n_ens=6, ens_mode=mode, ens_chunk_size=2, snapshots=[1, 2]))
    est.fit(x, y, w)
    p = est.predict_proba_members(x) if classes else est.predict_members(x)
    assert est.validation_folds_.shape == (2, len(y))
    assert not np.array_equal(*est.validation_folds_)
    expected = []
    for i, fold in enumerate(est.validation_folds_):
        missing = (w == 0) | (y == 2) if classes else w == 0
        np.testing.assert_array_equal(fold == -1, missing)
        assert np.ptp(np.bincount(fold[~missing], minlength=3)) <= 1
        if classes:
            assert np.ptp(np.bincount(fold[(y == 1) & ~missing], minlength=3)) <= 1
        part = p[np.arange(len(y)), i * 3 + fold]
        part[missing] = np.nan
        expected.append(part)
    np.testing.assert_allclose(est.oof_prediction_, np.mean(expected, axis=0), atol=1e-6)
    est.save_model(tmp_path / "saved")
    loaded = kind.load_model(tmp_path / "saved")
    assert not hasattr(loaded, "validation_folds_") and not hasattr(loaded, "oof_prediction_")


@pytest.mark.parametrize("mode", MODES)
def test_continue_and_refit(table, mode, tmp_path):
    x, y = table
    base = MasaClassifier(**dict(KW, validation_folds=None, n_ens=1, restore_best=False))
    base.fit(x[:31], y[:31])
    x, y = x[31:], y[31:]
    kw = dict(KW, ens_mode=mode, snapshots=[1, 2], batch_size=17,
              model_params={"hidden_sizes": [12], "dropout": 0.2})
    full = MasaClassifier(**kw).fit(x, y, init_model=base)
    fit = dict(init_model=base, checkpoint_dir=tmp_path)
    est = MasaClassifier(**kw).fit(x, y, **fit, callbacks=[lambda info: info.stop()])
    assert len(est.evals_result_["valid_0"]["logloss"]) == 1
    est.fit(x, y, **fit)
    np.testing.assert_array_equal(est.oof_prediction_, full.oof_prediction_)
    assert est.snapshot_weights_ == full.snapshot_weights_
    refitted = est.set_params(snapshots=None).refit(x, y, init_model=base)
    assert refitted.validation_folds is None
    again = clone(refitted).fit(x, y, init_model=base)
    np.testing.assert_array_equal(refitted.predict_proba(x), again.predict_proba(x))


def test_eval_set_wins_and_unused_folds_warn(table):
    x, y = table
    est = MasaClassifier(**KW).fit(x, y)
    est.fit(x, y, eval_set=[table])
    assert not hasattr(est, "validation_folds_") and not hasattr(est, "oof_prediction_")
    with pytest.warns(UserWarning, match="validation_folds"):
        est.set_params(restore_best=False).fit(x, y)
    same = clone(est).set_params(validation_folds=None).fit(x, y)
    np.testing.assert_array_equal(est.predict_proba(x), same.predict_proba(x))


@pytest.mark.parametrize("settings, match", [
    ({"validation_folds": k}, "validation_folds") for k in (1, True, 2.5, "3")
] + [
    ({"validation_fraction": 0.2}, "validation_fraction"),
    ({"epoch_selection": "ensemble"}, "epoch_selection"),
    ({"random_state": None}, "random_state"),
] + [
    ({"model": name, "model_params": {}}, "cross_fit")
    for name in ("tabr", "modernnca", "gnn", "xrfm")
])
def test_invalid(settings, match, table, tmp_path):
    est = MasaClassifier(**{**KW, **settings})
    with pytest.raises(ValueError, match=match):
        est.fit(*table, checkpoint_dir=tmp_path)


def test_invalid_targets_and_wrappers(table):
    x, y = table
    est = MasaClassifier(**KW)
    with pytest.raises(ValueError, match="hard class"):
        est.fit(x, y * 0.8)
    with pytest.raises(ValueError, match="validation_folds"):
        est.fit(x, np.arange(len(y)))
    with pytest.raises(ValueError, match="validation_folds"):
        RealPackClassifier(est).fit(x, y, eval_set=table)
    with pytest.raises(ValueError, match="validation_folds"):
        cross_fit(est, x, y)
    with pytest.raises(ValueError, match="auc"):
        est.set_params(eval_metric="auc").fit(x, (np.arange(len(y)) < 2).astype(int))


def test_objective_module_would_share_training_state(table):
    class Shared(SquaredError):
        def torch_modules(self):
            return [torch.nn.Linear(1, 1)]

    with pytest.raises(ValueError, match="cross_fit"):
        MasaRegressor(**KW, objective=Shared()).fit(*table)


def test_builtin_loss_still_runs_once_per_vectorized_step(table, monkeypatch):
    from masamlp.core.objectives import BinaryLogistic

    calls = []
    score = BinaryLogistic.per_sample_loss

    def record(self, y, raw):
        calls.append(len(y))
        return score(self, y, raw)

    monkeypatch.setattr(BinaryLogistic, "per_sample_loss", record)
    MasaClassifier(**KW, ens_mode="vectorized", batch_size=32).fit(*table)
    assert calls == [96, 96, 48] * 3


def test_checkpoint_checks_fold_numbers_even_when_every_row_is_identical(monkeypatch, tmp_path):
    x, y = np.ones((60, 2)), np.ones(60)
    est = MasaRegressor(**KW).fit(x, y, checkpoint_dir=tmp_path)
    monkeypatch.setattr("masamlp.sklearn.check_random_state", lambda seed: np.random.RandomState(8))
    with pytest.raises(ValueError, match="another fit"):
        est.fit(x, y, checkpoint_dir=tmp_path)


def test_gpt_priors_count_only_training_labels(table):
    x, y = table
    w = np.arange(1, len(y) + 1, dtype=float)
    kw = dict(KW, model="gpt", model_params={"d_model": 16, "n_layers": 1, "n_heads": 2})
    est = MasaClassifier(**kw, class_weight={1: 2}).fit(x, y, w)
    for i, model in enumerate(est.models_):
        train = est.validation_folds_[0] != i
        counts = np.bincount(y[train], w[train])
        np.testing.assert_allclose(model.log_share.exp(), counts / counts.sum(), atol=1e-6)
        counts[1] *= 2
        np.testing.assert_allclose(model.log_prior.exp(), counts / counts.sum(), atol=1e-6)


def test_a_custom_loss_sees_only_its_members_rows(table):
    x, _ = table
    y = np.arange(len(x), dtype=float)
    seen = []

    def loss(y, raw):
        seen.append(y[:, 0].numpy())
        return (raw[:, 0] - y[:, 0] + y.mean()).square()

    est = MasaRegressor(**KW, ens_mode="vectorized", objective=loss,
                        target_standardize=False).fit(x, y)
    assert len(seen) == 9
    for i, batch in enumerate(seen):
        np.testing.assert_array_equal(batch, y[est.validation_folds_[0] != i % 3])


def test_vectorized_uses_the_shorter_training_size_and_rotates_the_omission(table):
    x, _ = table
    x = x[:-1]
    x[:, 0] = np.arange(len(x))
    batches = []

    def record(batch):
        batches.append(set(batch.x_num[:, 0].tolist()))
        return batch

    est = MasaRegressor(**KW, ens_mode="vectorized", batch_transform=record).fit(x, x[:, 1])
    assert est.batch_size_ is None
    for j in range(3):
        rows = set(np.flatnonzero(est.validation_folds_[0] != j))
        own = batches[j::3]
        assert all(len(batch) == 79 and batch <= rows for batch in own)
        assert set.union(*own) == rows


def test_vectorized_transforms_must_produce_stackable_batches(table):
    lengths = iter([5, 6, 7])

    def change(batch):
        return batch.slice(slice(next(lengths)))

    with pytest.raises(ValueError, match="batch_transform.*loop"):
        MasaClassifier(**KW, ens_mode="vectorized", batch_transform=change).fit(*table)


def test_a_registered_model_may_view_its_inputs(table):
    class Views(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding = embedding
            self.output_layer = torch.nn.Linear(embedding.d_out, out_dim)

        def forward(self, x_num, x_cat):
            x_num = x_num.view(-1).view(len(x_num), -1)
            return self.output_layer(self.embedding(x_num, x_cat))

    register_model("views")(Views)
    try:
        est = MasaClassifier(**{**KW, "model": "views", "model_params": {}}, ens_mode="vectorized")
        assert np.isfinite(est.fit(*table).oof_prediction_).all()
    finally:
        del _MODEL_REGISTRY["views"]


@pytest.mark.parametrize("mode", MODES)
def test_all_members_take_batches_of_the_same_size(mode):
    """With 6,145 rows two members train on 4,097 and one on 4,096, the most for a full batch."""
    rows = []

    def record(batch):
        rows.append(len(batch))
        return batch

    x = np.zeros((6145, 1), dtype=np.float32)
    est = MasaRegressor(**{**KW, "n_epochs": 1}, ens_mode=mode, batch_transform=record)
    est.fit(x, np.arange(6145.0))
    assert len(rows) == 3 and min(rows) == 4096 and est.batch_size_ is None


def test_few_rows_in_the_folds_warn_once():
    x = np.random.default_rng(0).normal(size=(26, 2))
    with pytest.warns(UserWarning) as said:
        MasaRegressor(**KW).fit(x, x[:, 0])
    few = [str(w.message) for w in said if "too few" in str(w.message)]
    assert len(few) == 1 and "member 0 has only 9 rows" in few[0]
    assert "fewer validation_folds" in few[0]


def test_a_class_without_weight_in_the_loss_is_still_predicted(table):
    est = MasaClassifier(**KW, class_weight={0: 1.0, 1: 0.0}).fit(*table)
    assert (est.validation_folds_ >= 0).all() and np.isfinite(est.oof_prediction_).all()
    assert min(est.best_scores_) > 0.1


def test_the_error_without_validation_rows_names_the_folds(table):
    with pytest.raises(ValueError, match="requires eval_set.*fraction.*validation_folds"):
        MasaClassifier(**{**KW, "validation_folds": None}).fit(*table)
