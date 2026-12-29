"""Soft binary targets and exact same-run compatibility.

The former v0.9.4 local reproducibility fixture produced state SHA-256
``6e045f6191e0c90dfda8ed7584bcff85288809b12a237403075b8c86d2ea9dd9`` and
prediction SHA-256
``f84a8df249b0c285a54e8660799de8c1f2dd15e9183a1b55c2c7aeebb64d68d3`` on
Apple silicon, macOS 26.5.1, CPython 3.13.14, and torch 2.14.0. Those hashes
are documentation only: fitted floating-point tensors are not byte-stable
across platforms, BLAS implementations, or torch versions. The compatibility
tests below therefore compare equivalent fits made in the same process.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from masamlp import MasaClassifier
from masamlp.core.objectives import BinaryLogistic, make_objective
from masamlp.core.trainer import weighted_loss

_FAMILY_PARAMS = {
    "realmlp": {"hidden_sizes": [16], "dropout": 0.0},
    "tabm": {"k": 2, "d": 16, "n_blocks": 1, "dropout": 0.0},
    "ft_transformer": {
        "n_blocks": 1,
        "d_block": 16,
        "attention_n_heads": 4,
        "attention_dropout": 0.0,
        "ffn_dropout": 0.0,
        "k": 2,
    },
    "resnet": {"d": 8, "n_blocks": 1, "dropout1": 0.0, "dropout2": 0.0},
}


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(20260904)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    hard = (X[:, 0] - 0.4 * X[:, 1] > 0).astype(np.int64)
    soft = hard.astype(np.float32) * 0.8 + 0.1
    return X[:48], hard[:48], soft[:48], X[48:], hard[48:]


def _estimator(model: str, *, n_epochs: int = 2, early_stopping_rounds=None):
    return MasaClassifier(
        model=model,
        model_params=dict(_FAMILY_PARAMS[model]),
        numeric_scaler="none",
        n_epochs=n_epochs,
        batch_size=16,
        n_ens=2 if model == "realmlp" else 1,
        early_stopping_rounds=early_stopping_rounds,
        device="cpu",
        n_threads=1,
        random_state=7,
    )


def _assert_same_fit(left: MasaClassifier, right: MasaClassifier, X: np.ndarray) -> None:
    assert len(left.models_) == len(right.models_)
    for member, (left_model, right_model) in enumerate(
        zip(left.models_, right.models_, strict=True)
    ):
        left_state = left_model.state_dict()
        right_state = right_model.state_dict()
        assert left_state.keys() == right_state.keys()
        for name in left_state:
            assert torch.equal(left_state[name], right_state[name]), f"member {member}: {name}"
    np.testing.assert_array_equal(left.predict_proba(X), right.predict_proba(X))


def test_soft_binary_target_and_weight_reach_bce_unchanged():
    target = np.array([0.05, 0.25, 0.7, 0.95], dtype=np.float32)
    objective, encoded = MasaClassifier()._setup_target(target)
    np.testing.assert_array_equal(encoded, target)

    raw = torch.tensor([[-1.2], [0.4], [1.1], [-0.3]])
    weight = torch.tensor([0.5, 1.0, 3.0, 2.0])
    got = weighted_loss(objective, objective.prepare_target(encoded), raw, weight)
    per_row = F.binary_cross_entropy_with_logits(
        raw[:, 0], torch.from_numpy(target), reduction="none"
    )
    expected = (per_row * weight).sum() / weight.sum()

    torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("model", _FAMILY_PARAMS)
def test_model_family_fits_soft_binary_targets(model, binary_data):
    X, _, y_soft, X_valid, _ = binary_data
    weight = np.linspace(0.5, 2.0, len(y_soft), dtype=np.float32)
    fitted = _estimator(model).fit(X, y_soft, sample_weight=weight)

    assert isinstance(fitted.objective_, BinaryLogistic)
    np.testing.assert_array_equal(fitted.classes_, np.array([0, 1]))
    assert np.issubdtype(fitted.classes_.dtype, np.integer)
    assert np.issubdtype(fitted.predict(X_valid).dtype, np.integer)
    proba = fitted.predict_proba(X_valid)
    assert proba.shape == (len(X_valid), 2)
    assert np.isfinite(proba).all()


@pytest.mark.parametrize("model", _FAMILY_PARAMS)
def test_model_family_hard_float_labels_are_byte_identical(model, binary_data):
    X, y_hard, _, X_valid, _ = binary_data
    integer_fit = _estimator(model).fit(X, y_hard)
    float_fit = _estimator(model).fit(X, y_hard.astype(np.float32))

    _assert_same_fit(integer_fit, float_fit, X_valid)


@pytest.mark.parametrize("model", _FAMILY_PARAMS)
def test_model_family_constant_sample_weight_is_byte_identical(model, binary_data):
    X, y_hard, _, X_valid, _ = binary_data
    unweighted = _estimator(model).fit(X, y_hard)
    weighted = _estimator(model).fit(
        X, y_hard, sample_weight=np.full(len(y_hard), 7.0, dtype=np.float32)
    )

    _assert_same_fit(unweighted, weighted, X_valid)


@pytest.mark.parametrize("model", _FAMILY_PARAMS)
def test_model_family_rejects_out_of_range_soft_targets(model, binary_data):
    X, _, y_soft, _, _ = binary_data
    y_bad = y_soft.copy()
    y_bad[0] = 1.01

    with pytest.raises(ValueError, match=r"soft binary targets.*\[0, 1\]"):
        _estimator(model).fit(X, y_bad)


def test_soft_target_early_stopping_uses_hard_eval_labels(binary_data):
    X, _, y_soft, X_valid, y_valid = binary_data
    fitted = (
        _estimator("realmlp", n_epochs=8, early_stopping_rounds=3)
        .set_params(eval_metric="auc")
        .fit(X, y_soft, eval_set=[(X_valid, y_valid)])
    )

    history = fitted.evals_result_["valid_0"]["auc"]
    assert fitted.best_iteration_ == int(np.argmax(history))
    assert fitted.best_score_ == pytest.approx(max(history))

    with pytest.raises(ValueError, match="eval_set labels must be hard"):
        _estimator("realmlp", n_epochs=1).fit(
            X, y_soft, eval_set=[(X_valid, y_valid.astype(np.float32) * 0.8 + 0.1)]
        )


@pytest.fixture
def class_probabilities(binary_data):
    """Three hard classes and a softened matrix of them."""
    X = binary_data[0]
    hard = np.digitize(X[:, 0], [-0.4, 0.4])
    return hard, 0.7 * np.eye(3)[hard] + 0.1


@pytest.mark.parametrize("model", _FAMILY_PARAMS)
@pytest.mark.parametrize("params", [{}, {"label_smoothing": 0.1, "class_weight": {2: 3.0}}])
def test_a_one_hot_matrix_equals_hard_labels(model, params, binary_data, class_probabilities):
    X, _, _, X_valid, _ = binary_data
    hard, _ = class_probabilities
    a, b = (_estimator(model).set_params(**params).fit(X, y) for y in (hard, np.eye(3)[hard]))
    _assert_same_fit(a, b, X_valid)
    np.testing.assert_array_equal(a.classes_, b.classes_)


@pytest.mark.parametrize("model", _FAMILY_PARAMS)
def test_model_family_fits_class_probabilities(model, binary_data, class_probabilities):
    X, _, _, X_valid, _ = binary_data
    hard, soft = class_probabilities
    weight = np.linspace(0.5, 2.0, len(X))
    weight[::5] = 0.0
    hidden = np.where(weight[:, None] == 0, -999.0, soft)  # those rows are not read
    fitted = [_estimator(model).fit(X, y, sample_weight=weight) for y in (soft, hidden)]
    _assert_same_fit(*fitted, X_valid)
    assert fitted[0].classes_.tolist() == [0, 1, 2]
    proba = fitted[0].predict_proba(X_valid)
    assert proba.shape == (len(X_valid), 3) and np.isfinite(proba).all()


def test_class_probabilities_reach_cross_entropy_unchanged(class_probabilities):
    _, soft = class_probabilities
    objective, encoded = MasaClassifier()._setup_target(soft)
    raw = torch.randn(len(soft), 3, generator=torch.Generator().manual_seed(0))
    got = objective.per_sample_loss(objective.prepare_target(encoded), raw)
    want = -(torch.tensor(soft).float() * torch.log_softmax(raw, dim=1)).sum(dim=1)
    torch.testing.assert_close(got, want)
    np.testing.assert_allclose(objective.init_bias(encoded), np.log(soft.mean(axis=0)), rtol=1e-6)


def test_two_columns_equal_the_probability_of_the_second_class(binary_data):
    X, _, y_soft, X_valid, _ = binary_data
    matrix = np.stack([1 - y_soft, y_soft], axis=1)
    _assert_same_fit(*(_estimator("resnet").fit(X, y) for y in (y_soft, matrix)), X_valid)


def test_a_class_without_rows_keeps_its_column(binary_data):
    X, y_hard, _, _, _ = binary_data
    fitted = _estimator("resnet").fit(X, np.eye(3)[y_hard])
    assert fitted.classes_.tolist() == [0, 1, 2]
    assert fitted.predict_proba(X).shape == (len(X), 3)


@pytest.mark.parametrize("soft", [False, True])
def test_eval_output_count_for_class_probabilities(soft):
    X, y = np.arange(12)[:, None], np.arange(12) % 3
    target = np.eye(3)[y]
    if soft:
        target = 0.7 * target + 0.1
    pairs = [(X, y[:, None]), (X[:2], np.eye(2))]
    with pytest.raises(ValueError, match="eval_set.*2 output.*3"):
        _estimator("resnet").fit(X, target, eval_set=pairs)


@pytest.mark.parametrize("rows", [3, 30])
def test_a_matrix_of_eval_labels_is_an_error(rows):
    X, y = np.random.default_rng(0).normal(size=(30, 2)), np.arange(30) % 3
    with pytest.raises(ValueError, match="eval_set labels must be hard labels.* a vector"):
        _estimator("resnet").fit(X, np.eye(3)[y], eval_set=[(X[:rows], np.eye(3)[y[:rows]])])


def test_vectorized_members_and_early_stopping_on_class_probabilities(
    binary_data, class_probabilities
):
    X, _, _, _, _ = binary_data
    hard, soft = class_probabilities
    est = _estimator("realmlp", n_epochs=4, early_stopping_rounds=4)
    loop, vectorized = (
        est.set_params(ens_mode=mode, batch_size=None).fit(X, soft, eval_set=[(X, hard)])
        .predict_proba(X)
        for mode in ("loop", "vectorized")
    )
    np.testing.assert_allclose(loop, vectorized, atol=1e-4)
    with pytest.raises(ValueError, match="eval_set labels must be hard"):
        est.fit(X, soft, eval_set=[(X, hard + 1)])


def test_a_custom_objective_reads_class_probabilities(binary_data, class_probabilities):
    X, _, _, X_valid, _ = binary_data
    _, soft = class_probabilities

    def loss(target, raw):
        assert target.dtype == torch.float32 and target.shape == raw.shape
        return F.cross_entropy(raw, target, reduction="none")

    proba = _estimator("resnet").set_params(objective=loss).fit(X, soft).predict_proba(X_valid)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("change", [
    lambda p: 2 * p, lambda p: p - [0.2, 0.0, -0.2], lambda p: p.round(1) * [1, 1, 0],
])  # fmt: skip
def test_a_matrix_that_holds_no_probabilities_raises(change, binary_data, class_probabilities):
    with pytest.raises(ValueError, match="rows sum to 1"):
        _estimator("resnet").fit(binary_data[0], change(class_probabilities[1]))


@pytest.mark.parametrize("params, match", [
    ({"class_weight": "balanced"}, "class_weight is not supported with soft"),
    ({"model": "tabr", "model_params": None}, "soft targets are not supported for retrieval"),
    ({"objective": "binary_logistic"}, "does not fit 3 classes"),
])  # fmt: skip
def test_options_that_need_hard_labels(params, match, binary_data, class_probabilities):
    with pytest.raises(ValueError, match=match):
        _estimator("resnet").set_params(**params).fit(binary_data[0], class_probabilities[1])


def test_two_dimensional_hard_targets_raise_hard_label_shape_error(binary_data):
    X, y_hard, _, _, _ = binary_data
    y_2d = np.column_stack([y_hard, y_hard])

    with pytest.raises(ValueError, match="hard class labels must be a 1-D vector"):
        _estimator("realmlp").fit(X, y_2d)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_constant_float_boundary_targets_explain_hard_label_interpretation(value, binary_data):
    X, y_hard, _, _, _ = binary_data
    y_constant = np.full(y_hard.shape, value, dtype=np.float32)

    with pytest.raises(
        ValueError,
        match=r"constant floating targets.*0\.0 or 1\.0.*hard labels",
    ):
        _estimator("realmlp").fit(X, y_constant)


def test_int64_custom_objective_rejects_fractional_targets():
    objective = make_objective(
        lambda y, raw: (raw[:, 0] - y.float()).abs(),
        target_dtype="int64",
    )

    with pytest.raises(ValueError, match="target_dtype='int64'.*fractional targets"):
        objective.prepare_target(np.array([0.1, 0.9], dtype=np.float32))
