import numpy as np
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.core.metrics import get_metric, make_metric


def test_rmse_mae():
    y = np.array([0.0, 2.0])
    p = np.array([1.0, 0.0])
    assert get_metric("rmse")(y, p) == pytest.approx(np.sqrt(2.5))
    assert get_metric("mae")(y, p) == pytest.approx(1.5)


def test_logloss():
    y = np.array([1, 0])
    p = np.array([0.9, 0.1])
    assert get_metric("logloss")(y, p) == pytest.approx(-np.log(0.9))


def test_logloss_scores_any_number_of_classes():
    y, p = np.array([0, 2]), np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert get_metric("logloss")(y, p) == get_metric("multi_logloss")(y, p)
    with pytest.raises(ValueError, match="one probability per class"):
        get_metric("logloss")(np.array([0, 1]), np.array([[0.2], [0.9]]))


def test_logloss_float32_saturation():
    # float32 predictions equal to exactly 1.0 must not produce log(0).
    y = np.array([1, 0])
    p = np.array([1.0, 0.0], dtype=np.float32)
    assert np.isfinite(get_metric("logloss")(y, p))
    y_pred = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert np.isfinite(get_metric("multi_logloss")(np.array([0, 0]), y_pred))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_logloss_clips_like_scikit_learn(dtype):
    from sklearn.metrics import log_loss

    eps = np.finfo(dtype).eps
    sure = np.array([0.0, eps / 8, eps, 0.3, 1 - eps, 1.0], dtype=dtype)
    y, p = np.repeat([0, 1], len(sure)), np.tile(sure, 2)
    logloss, multi_logloss = get_metric("logloss"), get_metric("multi_logloss")
    for i in range(len(y)):  # row by row, so that no large term hides a small one
        rows = np.array([0, 1, y[i]]), np.array([0.5, 0.5, p[i]], dtype=dtype)
        assert logloss(*rows) == pytest.approx(log_loss(*rows), rel=1e-6)
        columns = np.stack([1 - rows[1], rows[1]], axis=1)
        assert multi_logloss(rows[0], columns) == pytest.approx(logloss(*rows), rel=1e-6)
    # Exchanging the classes does not change the score.
    assert logloss(y, p) == pytest.approx(logloss(1 - y, 1 - p), rel=1e-6)
    y3 = np.array([0, 1, 2, 2])
    p3 = np.array([[0, 0, 1], [0, 1, 0], [0.2, 0.3, 0.5], [1, 0, 0]], dtype=dtype)
    assert logloss(y3, p3) == multi_logloss(y3, p3) == pytest.approx(log_loss(y3, p3), rel=1e-6)


def test_multi_logloss_scores_two_classes():
    y, p = np.array([0, 1, 1]), np.array([0.2, 0.7, 1.0], dtype=np.float32)
    assert get_metric("multi_logloss")(y, p) == get_metric("logloss")(y, p)


def test_logloss_of_hard_predictions():
    assert get_metric("logloss")(np.array([0, 1]), np.array([1, 1])) == pytest.approx(
        -np.log(np.finfo(np.float64).eps) / 2
    )


def test_multi_logloss_and_accuracy():
    y = np.array([0, 2])
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    expected = -(np.log(0.7) + np.log(0.8)) / 2
    assert get_metric("multi_logloss")(y, p) == pytest.approx(expected)
    assert get_metric("accuracy")(y, p) == 1.0


def test_auc_with_ties():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.5, 0.5, 0.1])
    # One clear win + one tie (0.5 credit) per positive-negative pair.
    assert get_metric("auc")(y, p) == pytest.approx((1.0 + 1.0 + 0.5 + 1.0) / 4)


def test_auc_single_class_raises():
    with pytest.raises(ValueError):
        get_metric("auc")(np.ones(3), np.array([0.1, 0.2, 0.3]))


def test_balanced_accuracy():
    y = np.array([0, 0, 0, 1])
    p = np.array([0.1, 0.1, 0.9, 0.9])
    assert get_metric("balanced_accuracy")(y, p) == pytest.approx((2 / 3 + 1.0) / 2)


def test_binary_accuracy_reads_one_half_as_predict_does(clf_data):
    X, y, X_test, _ = clf_data
    m = MasaClassifier(model="grn", n_epochs=0, device="cpu").fit(X, y)
    with torch.no_grad():
        for p in m.model_.output_layer.parameters():
            p.zero_()  # the logit of every row is 0
    p = m.predict_proba(X_test)[:, 1]
    assert np.all(p == 0.5)
    for label in (0, 1):
        true = np.full(len(X_test), label)
        want = float(np.mean(m.predict(X_test) == true))
        assert get_metric("accuracy")(true, p) == want
        assert get_metric("balanced_accuracy")(true, p) == want
        assert get_metric("accuracy")(true, np.stack([1 - p, p], axis=1)) == want


def test_rmse_of_several_targets_pools_them():
    y, p = np.zeros((2, 2)), np.array([[3.0, 4.0], [3.0, 4.0]])
    assert get_metric("rmse")(y, p) == pytest.approx(np.sqrt((9 + 16) / 2))


def test_make_metric_name_and_direction():
    metric = make_metric(lambda t, p: float(np.mean(p)), name="mean_pred", minimize=False)
    assert metric.name == "mean_pred"
    assert metric.minimize is False
    assert metric(np.zeros(2), np.array([1.0, 3.0])) == 2.0


def test_unknown_metric_raises():
    with pytest.raises(ValueError, match="Unknown metric"):
        get_metric("nope")


def test_auc_of_several_classes_is_the_mean_over_one_against_the_rest():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 300)
    p = rng.random((300, 4)).round(1) + np.eye(4)[y] * 0.3 + 0.01  # with ties
    p /= p.sum(axis=1, keepdims=True)
    want = roc_auc_score(y, p, multi_class="ovr")
    assert get_metric("auc")(y, p) == pytest.approx(want, abs=1e-12)
    seen = y != 2  # a class without validation rows has no AUC of its own
    parts = [roc_auc_score(y[seen] == c, p[seen, c]) for c in (0, 1, 3)]
    assert get_metric("auc")(y[seen], p[seen]) == pytest.approx(np.mean(parts), abs=1e-12)
    with pytest.raises(ValueError, match="single class"):
        get_metric("auc")(np.zeros(5), np.full((5, 3), 1 / 3))
