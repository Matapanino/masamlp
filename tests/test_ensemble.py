import numpy as np
import pytest
import torch

from masamlp.classifier import MasaClassifier
from masamlp.regressor import MasaRegressor

_KW = dict(model="lnn",
           model_params={"d_hidden": 16, "n_steps": 2, "d_backbone": 32, "dropout": 0.0},
           n_epochs=15, device="cpu", random_state=0)


def _member_predictions(est, X):
    """Predict with each member alone through the public path."""
    members = est.models_
    preds = []
    for model in members:
        est.models_ = [model]
        preds.append(est.predict(X))
    est.models_ = members
    return preds


def test_prediction_is_member_average(reg_data):
    X, y, X_test, _ = reg_data
    m = MasaRegressor(n_ens=3, **_KW).fit(X, y)
    assert len(m.models_) == 3 and m.model_ is m.models_[0]
    member_preds = _member_predictions(m, X_test)
    np.testing.assert_allclose(m.predict(X_test), np.mean(member_preds, axis=0), atol=1e-6)


def test_members_are_diverse_and_deterministic(reg_data):
    X, y, X_test, _ = reg_data
    m = MasaRegressor(n_ens=2, **_KW).fit(X, y)
    p0, p1 = _member_predictions(m, X_test)
    assert not np.allclose(p0, p1), "members with different seeds must differ"
    m2 = MasaRegressor(n_ens=2, **_KW).fit(X, y)
    np.testing.assert_array_equal(m.predict(X_test), m2.predict(X_test))


def test_ensemble_mse_beats_member_average_mse(reg_data):
    # Jensen: MSE(mean prediction) <= mean member MSE, always.
    X, y, X_test, y_test = reg_data
    m = MasaRegressor(n_ens=3, **_KW).fit(X, y)
    member_mses = [np.mean((p - y_test) ** 2) for p in _member_predictions(m, X_test)]
    ensemble_mse = np.mean((m.predict(X_test) - y_test) ** 2)
    assert ensemble_mse <= np.mean(member_mses) + 1e-9


def test_classifier_probability_averaging(clf_data):
    X, y, X_test, y_test = clf_data
    m = MasaClassifier(n_ens=3, model_params={"d": 32, "n_blocks": 1},
                       n_epochs=20, device="cpu", random_state=0).fit(X, y)
    proba = m.predict_proba(X_test)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert float((m.predict(X_test) == y_test).mean()) > 0.8


def test_ensemble_roundtrip(tmp_path, clf_data):
    X, y, X_test, _ = clf_data
    m = MasaClassifier(n_ens=3, model_params={"d": 32, "n_blocks": 1},
                       n_epochs=5, device="cpu", random_state=0).fit(X, y)
    m.save_model(tmp_path / "m")
    loaded = MasaClassifier.load_model(tmp_path / "m")
    assert len(loaded.models_) == 3
    np.testing.assert_array_equal(m.predict_proba(X_test), loaded.predict_proba(X_test))


def test_ensemble_with_early_stopping_and_retrieval(reg_data):
    X, y, X_val, y_val = reg_data
    m = MasaRegressor(model="tabr", model_params={"d_main": 16, "context_size": 8},
                      n_ens=2, n_epochs=15, early_stopping_rounds=5,
                      device="cpu", random_state=0)
    m.fit(X, y, eval_set=[(X_val, y_val)])
    assert len(m.models_) == 2
    assert m.best_iteration_ is not None  # first member's
    assert np.isfinite(m.predict(X_val)).all()


def test_invalid_n_ens_rejected(reg_data):
    X, y, _, _ = reg_data
    with pytest.raises(ValueError, match="n_ens"):
        MasaRegressor(n_ens=0, **_KW).fit(X, y)
    with pytest.raises(ValueError, match="ens_mode"):
        MasaRegressor(n_ens=2, ens_mode="parallel", **_KW).fit(X, y)


# ------------------------------------------------------------------ #
# Vectorized (torch.func) ensembles
# ------------------------------------------------------------------ #
def test_vectorized_matches_loop_quality_and_averages(reg_data):
    X, y, X_test, y_test = reg_data
    m = MasaRegressor(n_ens=3, ens_mode="vectorized", **_KW).fit(X, y)
    assert len(m.models_) == 3
    member_preds = _member_predictions(m, X_test)
    np.testing.assert_allclose(m.predict(X_test), np.mean(member_preds, axis=0), atol=1e-6)
    assert not np.allclose(member_preds[0], member_preds[1]), "members must differ"
    rmse = float(np.sqrt(np.mean((m.predict(X_test) - y_test) ** 2)))
    baseline = float(np.sqrt(np.mean((y_test - y.mean()) ** 2)))
    assert rmse < 0.8 * baseline


def test_vectorized_is_deterministic(reg_data):
    X, y, X_test, _ = reg_data
    p1 = MasaRegressor(n_ens=2, ens_mode="vectorized", **_KW).fit(X, y).predict(X_test)
    p2 = MasaRegressor(n_ens=2, ens_mode="vectorized", **_KW).fit(X, y).predict(X_test)
    np.testing.assert_array_equal(p1, p2)


def test_vectorized_per_member_early_stopping(reg_data):
    X, y, X_val, y_val = reg_data
    m = MasaRegressor(n_ens=2, ens_mode="vectorized", model="lnn",
                      model_params={"d_hidden": 16, "n_steps": 2, "d_backbone": 32},
                      n_epochs=60, early_stopping_rounds=8, device="cpu", random_state=0)
    m.fit(X, y, eval_set=[(X_val, y_val)])
    assert m.best_iteration_ is not None
    history = m.evals_result_["valid_0"]["rmse"]
    # Other members can train on after member 0 stops; its history ends there.
    assert m.best_iteration_ == int(np.argmin(history))
    assert len(history) <= m.best_iteration_ + m.early_stopping_rounds + 1
    # first member's restored weights reproduce its best validation score
    member_pred = _member_predictions(m, X_val)[0]
    rmse_now = float(np.sqrt(np.mean((member_pred - y_val) ** 2)))
    assert rmse_now == pytest.approx(min(history), abs=1e-5)


def test_vectorized_roundtrip(tmp_path, reg_data):
    X, y, X_test, _ = reg_data
    m = MasaRegressor(n_ens=2, ens_mode="vectorized", **_KW).fit(X, y)
    m.save_model(tmp_path / "m")
    loaded = MasaRegressor.load_model(tmp_path / "m")
    np.testing.assert_array_equal(m.predict(X_test), loaded.predict(X_test))


def test_vectorized_rejects_ineligible_models(reg_data):
    X, y, _, _ = reg_data
    with pytest.raises(ValueError, match="BatchNorm"):
        MasaRegressor(model="resnet", n_ens=2, ens_mode="vectorized",
                      n_epochs=2, device="cpu").fit(X, y)
    with pytest.raises(ValueError, match="retrieval"):
        MasaRegressor(model="tabr", model_params={"d_main": 16, "context_size": 8},
                      n_ens=2, ens_mode="vectorized", n_epochs=2, device="cpu").fit(X, y)


def test_vectorized_bn_error_names_model_and_is_early(reg_data):
    # n_epochs is large but the raise must happen before any training, with a
    # message that names the offending model.
    X, y, _, _ = reg_data
    with pytest.raises(ValueError, match="resnet"):
        MasaRegressor(model="resnet", model_params={"d": 32, "n_blocks": 1},
                      n_ens=2, ens_mode="vectorized", n_epochs=5000,
                      device="cpu", random_state=0).fit(X, y)


# ------------------------------------------------------------------ #
# Vectorized parity with the loop path: the per-step schedules
# ------------------------------------------------------------------ #
def test_vectorized_dropout_schedule_follows_the_loop(reg_data):
    """RealMLP-TD's flat_cos dropout schedule must anneal in vectorized mode
    too. The keep probability the members apply is the *stacked* ``_keep``
    buffer, which is also what the unstack step writes back into each member —
    so the value left on a member is the one its last training step used."""
    from masamlp.core.trainer import flat_cos
    from masamlp.models.realmlp import ScheduledDropout

    X, y, _, _ = reg_data
    p, n_epochs = 0.4, 4
    kw = dict(
        model="realmlp",
        model_params={"hidden_sizes": [16], "dropout": p, "dropout_schedule": "flat_cos"},
        n_epochs=n_epochs, device="cpu", random_state=0,
        learning_rate=0.05, optimizer="adam", optimizer_betas=(0.9, 0.95),
        lr_scheduler="coslog4",
    )

    def keeps(est):
        return [float(m._keep) for model in est.models_
                for m in model.modules() if isinstance(m, ScheduledDropout)]

    loop = keeps(MasaRegressor(n_ens=2, ens_mode="loop", **kw).fit(X, y))
    vectorized = keeps(MasaRegressor(n_ens=2, ens_mode="vectorized", **kw).fit(X, y))
    # 300 rows train full-batch, so the last of the n_epochs steps sits at
    # t = (n_epochs - 1) / n_epochs — well past the frozen 1 - p.
    expected = 1.0 - p * flat_cos((n_epochs - 1) / n_epochs)
    assert loop == pytest.approx([expected] * 2)
    assert vectorized == pytest.approx(loop)


def test_vectorized_honours_weight_decay_mode(monkeypatch, reg_data):
    """``weight_decay_mode`` picks the optimizer class that implements the
    decay convention (AdamW decouples, Adam couples). The vectorized path must
    build the same one the loop path builds — and must actually train with it."""
    import masamlp.core.ensemble as ens_mod
    import masamlp.core.trainer as trainer_mod

    X, y, X_test, _ = reg_data
    base = dict(_KW, n_epochs=1, weight_decay=0.1)

    def spy(module) -> list[type]:
        seen: list[type] = []
        real = module._make_optimizer

        def wrapper(*args, **kwargs):
            optimizer = real(*args, **kwargs)
            seen.append(type(optimizer))
            return optimizer

        monkeypatch.setattr(module, "_make_optimizer", wrapper)
        return seen

    loop_seen, vectorized_seen = spy(trainer_mod), spy(ens_mod)
    for optimizer, mode in [("adam", "auto"), ("adamw", "coupled")]:
        kw = dict(base, optimizer=optimizer, weight_decay_mode=mode)
        MasaRegressor(n_ens=1, ens_mode="loop", **kw).fit(X, y)
        MasaRegressor(n_ens=2, ens_mode="vectorized", **kw).fit(X, y)
    assert vectorized_seen == loop_seen == [torch.optim.Adam, torch.optim.Adam]

    # ... and the choice reaches the weights: coupling the decay into the
    # gradient is not the same update as decoupling it.
    fit = dict(_KW, n_epochs=8, weight_decay=0.5, learning_rate=0.01, optimizer="adam")
    coupled = MasaRegressor(n_ens=2, ens_mode="vectorized",
                            weight_decay_mode="auto", **fit).fit(X, y).predict(X_test)
    decoupled = MasaRegressor(n_ens=2, ens_mode="vectorized",
                              weight_decay_mode="decoupled", **fit).fit(X, y).predict(X_test)
    assert not np.allclose(coupled, decoupled)


def test_vectorized_label_smoothing_schedule_scales_and_restores(clf_data):
    """``label_smoothing_schedule`` scales the objective's epsilon per step in
    vectorized mode too, and hands the objective back at its original value."""
    from masamlp.core.objectives import BinaryLogistic
    from masamlp.core.trainer import _coslog4

    X, y, _, _ = clf_data
    seen: list[float] = []

    class Recording(BinaryLogistic):
        def per_sample_loss(self, y_true, raw_pred):
            seen.append(self.label_smoothing)
            return super().per_sample_loss(y_true, raw_pred)

    objective = Recording(0.2)
    MasaClassifier(
        n_ens=2, ens_mode="vectorized", model="realmlp",
        model_params={"hidden_sizes": [16]}, objective=objective,
        n_epochs=3, batch_size=64, device="cpu", random_state=0,
        label_smoothing_schedule="coslog4",
    ).fit(X, y)
    assert seen[0] == pytest.approx(0.2 * _coslog4(0.0))      # first step at t=0
    assert 0.0 < max(seen) <= 0.2 + 1e-12
    assert objective.label_smoothing == 0.2                   # restored

    with pytest.raises(ValueError, match="label_smoothing_schedule"):
        MasaClassifier(
            n_ens=2, ens_mode="vectorized", model="realmlp",
            model_params={"hidden_sizes": [8]}, n_epochs=1, device="cpu",
            label_smoothing_schedule="nope",
        ).fit(X, y)


def test_vectorized_drop_last_drops_the_short_batch(clf_data):
    """With ``drop_last`` a vectorized epoch runs ``floor(n / batch_size)``
    steps, exactly as the loop path does."""
    from masamlp.core.objectives import BinaryLogistic

    X, y, _, _ = clf_data                      # 300 rows

    def steps(drop_last: bool) -> int:
        count = [0]

        class Counting(BinaryLogistic):
            def per_sample_loss(self, y_true, raw_pred):
                count[0] += 1
                return super().per_sample_loss(y_true, raw_pred)

        MasaClassifier(
            n_ens=2, ens_mode="vectorized", model="realmlp",
            model_params={"hidden_sizes": [8]}, objective=Counting(),
            n_epochs=2, batch_size=125, device="cpu", random_state=0,
            drop_last=drop_last,
        ).fit(X, y)
        return count[0]

    # 125 + 125 + a 50-row tail, 2 epochs, and one loss per member per step.
    assert steps(False) == 3 * 2 * 2
    assert steps(True) == 2 * 2 * 2


def test_a_schedule_value_in_a_new_tensor_reaches_the_training(clf_data):
    """Also of a model that puts another tensor into its buffer instead of writing into it."""
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Cooling(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding, self.out = embedding, torch.nn.Linear(embedding.d_out, out_dim)
            self.register_buffer("scale", torch.ones(()), persistent=False)

        def set_schedule_t(self, t):
            self.scale = torch.full_like(self.scale, 1.0 + 3.0 * t)

        def forward(self, x_num, x_cat):
            return self.out(self.embedding(x_num, x_cat)) * self.scale

    X, y, Xv, yv = clf_data
    register_model("cooling")(Cooling)
    try:
        loop, together = (
            MasaClassifier(model="cooling", n_ens=2, ens_mode=mode, n_epochs=6, batch_size=None,
                           learning_rate=0.05, device="cpu", random_state=0)
            .fit(X, y, eval_set=[(Xv, yv)])
            for mode in ("loop", "vectorized")
        )  # fmt: skip
    finally:
        del _MODEL_REGISTRY["cooling"]
    np.testing.assert_allclose(together.predict_proba(Xv), loop.predict_proba(Xv), atol=1e-5)
    for one, other in zip(
        loop.member_evals_results_, together.member_evals_results_, strict=True
    ):
        np.testing.assert_allclose(one["valid_0"]["logloss"], other["valid_0"]["logloss"], 1e-4)


@pytest.mark.parametrize("kind", ["none", "shared", "later", "emptied"])
def test_a_schedule_that_members_together_cannot_follow_is_an_error(clf_data, kind):
    """They would train without the value, or with that of the start."""
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Late(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding, self.out = embedding, torch.nn.Linear(embedding.d_out, out_dim)
            one = torch.ones(())
            self.register_buffer("scale", one if kind == "shared" else None, False)
            self.register_buffer("again", one if kind in ("shared", "emptied") else None, False)

        def set_schedule_t(self, t):
            if kind != "later" or t >= 0.5:  # of the second epoch
                self.again = None if kind == "emptied" else torch.tensor(1.0 + t)

        def forward(self, x_num, x_cat):
            return self.out(self.embedding(x_num, x_cat)) * (1.0 if self.again is None
                                                             else self.again)

    X, y, _, _ = clf_data
    register_model("late")(Late)
    est = MasaClassifier(model="late", n_ens=2, ens_mode="vectorized", n_epochs=2,
                         batch_size=None, device="cpu", random_state=0)
    try:
        with pytest.raises(ValueError, match='set_schedule_t .*again.* ens_mode="loop"'):
            est.fit(X, y)
        est.set_params(ens_mode="loop").fit(X, y)
    finally:
        del _MODEL_REGISTRY["late"]


def test_a_schedule_may_put_one_tensor_in_the_place_of_several(clf_data):
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Joined(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding, self.out = embedding, torch.nn.Linear(embedding.d_out, out_dim)
            self.register_buffer("a", torch.ones(()), False)
            self.register_buffer("b", torch.ones(()), False)

        def set_schedule_t(self, t):
            self.a = self.b = torch.tensor(1.0 + t)

        def forward(self, x_num, x_cat):
            return self.out(self.embedding(x_num, x_cat) * self.a) * self.b

    X, y, _, _ = clf_data
    register_model("joined")(Joined)
    kw = dict(model="joined", n_ens=2, n_epochs=3, batch_size=None, device="cpu", random_state=0)
    try:
        together, alone = (MasaClassifier(**kw, ens_mode=mode).fit(X, y).predict_proba(X)
                           for mode in ("vectorized", "loop"))
    finally:
        del _MODEL_REGISTRY["joined"]
    np.testing.assert_allclose(together, alone, atol=1e-5)


def test_a_member_that_ends_early_where_two_buffers_are_one_tensor(clf_data):
    """The other member follows a later value of ``t``, at which they are apart again."""
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Joined(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding, self.out = embedding, torch.nn.Linear(embedding.d_out, out_dim)
            self.register_buffer("a", torch.zeros(()), False)
            self.register_buffer("b", torch.zeros(()), False)

        def set_schedule_t(self, t):
            if t < 0.5:
                self.a = self.b = torch.tensor(1.0)
            else:
                self.a.fill_(2.0)
                self.b.fill_(2.0)

        def forward(self, x_num, x_cat):
            return self.out(self.embedding(x_num, x_cat) * self.a) * self.b

    X, y, _, _ = clf_data
    register_model("joined")(Joined)
    kw = dict(model="joined", n_ens=2, n_epochs=3, batch_size=None, device="cpu", random_state=0)
    try:
        together, alone = (MasaClassifier(**kw, ens_mode=mode).fit(X, y).predict_proba(X)
                           for mode in ("vectorized", "loop"))
    finally:
        del _MODEL_REGISTRY["joined"]
    np.testing.assert_allclose(together, alone, atol=1e-5)


def test_every_member_keeps_what_the_training_wrote_into_a_buffer(clf_data):
    """Of a buffer outside the state, members that train together have one for all."""
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Counting(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding, self.out = embedding, torch.nn.Linear(embedding.d_out, out_dim)
            self.register_buffer("steps", torch.zeros(()), persistent=False)
            self.register_buffer("cooled", torch.ones(()), persistent=False)
            self.register_buffer("ones", torch.ones(1).expand(8), persistent=False)
            self.register_buffer("replaced", torch.zeros(()), persistent=False)

        def set_schedule_t(self, t):
            self.cooled.mul_(0.5)
            self.replaced = torch.tensor(float(t))

        def forward(self, x_num, x_cat):
            if self.training:
                self.steps.add_(1)
            return self.out(self.embedding(x_num, x_cat)) * (1 + self.steps) * self.ones.mean()

    X, y, _, _ = clf_data
    register_model("counting")(Counting)
    try:
        est = MasaClassifier(model="counting", n_ens=2, ens_mode="vectorized", n_epochs=3,
                             batch_size=None, device="cpu", random_state=0)
        nets = est.fit(X, y).models_
        assert [int(net.steps) for net in nets] == [3, 3]
        assert [float(net.cooled) for net in nets] == [0.125, 0.125]
        assert [round(float(net.replaced), 6) for net in nets] == [0.666667, 0.666667]
    finally:
        del _MODEL_REGISTRY["counting"]


def test_a_model_with_shared_weights_trains_the_same_in_both_modes(clf_data):
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Shared(torch.nn.Module):
        def __init__(self, embedding, out_dim, d=8):
            super().__init__()
            self.embedding = embedding
            self.first, self.a, self.b = (
                torch.nn.Linear(n, d) for n in (embedding.d_out, d, d))
            self.b.weight = self.a.weight
            self.out = torch.nn.Linear(d, out_dim)

        def forward(self, x_num, x_cat):
            h = torch.relu(self.first(self.embedding(x_num, x_cat)))
            return self.out(torch.relu(self.b(torch.relu(self.a(h)))))

    X, y, X_test, _ = clf_data
    register_model("shared-weights")(Shared)
    try:
        last = {}
        loop, together = (
            MasaClassifier(model="shared-weights", n_ens=2, ens_mode=mode, n_epochs=4,
                           batch_size=None, device="cpu", random_state=0).fit(
                X, y, callbacks=[lambda info: last.update(info.state_dict(info.members[-1]))])
            for mode in ("loop", "vectorized")
        )
        together.models_[1].load_state_dict(last)  # every name of the shared weight
        assert all(m.b.weight is m.a.weight for m in together.models_)
        np.testing.assert_allclose(
            together.predict_proba(X_test), loop.predict_proba(X_test), atol=1e-5)
    finally:
        del _MODEL_REGISTRY["shared-weights"]
