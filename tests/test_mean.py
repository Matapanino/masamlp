"""A mean of fitted estimators, including the one before and after refit."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from masamlp import (
    CompetingRisks,
    FittedMean,
    MasaClassifier,
    MasaRegressor,
    MasaSurvival,
    RealPackClassifier,
    cross_fit,
)

_KW = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=3, device="cpu")
_X = np.random.default_rng(4).normal(size=(90, 4)).astype("float32")
_Y = _X[:, 0] > 0


@pytest.fixture(scope="module")
def binary():
    return MasaClassifier(**_KW).fit(_X, _Y)


def _same(a, b):
    np.testing.assert_array_equal(a, b)
    assert a.dtype == b.dtype


@pytest.mark.parametrize("labels", [
    _Y, _Y.astype("int16"), np.array(["red", "green", "blue"] * 30, dtype="U12"),
    np.array(["yes", "no"] * 45, dtype=object),
])
def test_first_fit_and_refit(labels, tmp_path, monkeypatch):
    # On a small table the selector can give all the weight to one epoch.
    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", lambda *_: {1: 0.4, 3: 0.6})
    first = MasaClassifier(**_KW, snapshots=[1, 2, 3]).fit(
        _X[:60], labels[:60], eval_set=[(_X[60:], labels[60:])]
    )
    second = first.refit(_X, labels)
    assert first.snapshot_weights_ == second.snapshot_weights_ == [{1: 0.4, 3: 0.6}]
    a, b = first.predict_proba(_X), second.predict_proba(_X)
    mean = FittedMean([first, second])
    _same(mean.predict_proba(_X), (a + b) / 2)
    mean.save_model(tmp_path)

    final = FittedMean([first, second], weights=[1, 3])
    _same(final.weights_, np.array([0.25, 0.75]))
    expected = ((a.astype("float64") + 3 * b.astype("float64")) / 4).astype(a.dtype)
    _same(final.predict_proba(_X), expected)
    _same(final.predict(_X), first.classes_[expected.argmax(axis=1)])
    final.save_model(tmp_path)
    loaded = FittedMean.load_model(tmp_path)
    _same(loaded.weights_, final.weights_)
    _same(loaded.classes_, first.classes_)
    _same(loaded.predict_proba(_X), expected)
    _same(loaded.predict(_X), final.predict(_X))
    for model, expected_proba in zip(loaded.models_, (a, b), strict=True):
        _same(model.classes_, first.classes_)
        _same(model.predict_proba(_X), expected_proba)
        assert model.snapshot_weights_ == first.snapshot_weights_


@pytest.mark.parametrize("y", [_X[:, 0], _X[:, :2]])
def test_regression(y, tmp_path):
    models = [MasaRegressor(**_KW, random_state=i).fit(_X, y) for i in range(2)]
    a, b = [m.predict(_X) for m in models]
    np.testing.assert_allclose(FittedMean(models).predict(_X), (a + b) / 2, rtol=1e-5, atol=1e-6)
    mean = FittedMean(models, [2, 1])
    np.testing.assert_allclose(mean.predict(_X), (2 * a + b) / 3, rtol=1e-5, atol=1e-6)
    assert not hasattr(mean, "classes_") and not hasattr(mean, "predict_proba")
    mean.save_model(tmp_path)
    _same(FittedMean.load_model(tmp_path).predict(_X), mean.predict(_X))


def test_cross_fit(tmp_path):
    fitted = cross_fit(MasaClassifier(**_KW), _X, _Y, cv=3)
    mean = FittedMean(fitted.estimators_)
    np.testing.assert_allclose(mean.predict_proba(_X), fitted.predict_proba(_X), atol=1e-7)
    mean.save_model(tmp_path)
    _same(FittedMean.load_model(tmp_path).predict_proba(_X), mean.predict_proba(_X))


def test_realpack(tmp_path):
    pack = RealPackClassifier(
        MasaClassifier(**_KW), n_members=3, top_k=2, member_params=[{}, {}, {}]
    ).fit(_X[:60], _Y[:60], eval_set=(_X[60:], _Y[60:]))
    refit = pack.refit(_X, _Y)
    mean = FittedMean([pack.estimator_, refit])
    mean.save_model(tmp_path)
    expected = (pack.predict_proba(_X) + refit.predict_proba(_X)) / 2
    _same(FittedMean.load_model(tmp_path).predict_proba(_X), expected)


def test_label_dtypes(binary, tmp_path):
    other = MasaClassifier(**_KW).fit(_X, _Y.astype("int32"))
    mean = FittedMean([other, binary], weights=[0, 1])
    _same(mean.predict_proba(_X), binary.predict_proba(_X))
    mean.save_model(tmp_path)
    loaded = FittedMean.load_model(tmp_path)
    _same(loaded.classes_, other.classes_)
    _same(loaded.models_[1].classes_, binary.classes_)


def test_a_model_fitted_again_does_not_change_the_mean(tmp_path):
    models = [MasaClassifier(**_KW, random_state=i).fit(_X, _Y) for i in range(2)]
    mean = FittedMean(models)
    before = mean.predict_proba(_X)
    for model in models:
        model.fit(_X, np.where(_Y, "cat", "dog"))
    _same(mean.predict_proba(_X), before)
    mean.save_model(tmp_path)
    loaded = FittedMean.load_model(tmp_path)
    _same(loaded.classes_, np.array([False, True]))
    _same(loaded.predict_proba(_X), before)


def test_a_model_without_weight_is_not_asked(binary, monkeypatch):
    other = MasaClassifier(**_KW, random_state=1).fit(_X, _Y)
    mean = FittedMean([binary, other], [1, 0])
    monkeypatch.setattr(mean.models_[1], "predict_proba", None)
    _same(mean.predict_proba(_X), binary.predict_proba(_X))


def test_wrong_model_folder(binary, tmp_path):
    binary.save_model(tmp_path)
    with pytest.raises(ValueError, match="MasaClassifier"):
        FittedMean.load_model(tmp_path)
    FittedMean([binary]).save_model(tmp_path)
    with pytest.raises(ValueError, match="FittedMean"):
        MasaClassifier.load_model(tmp_path)


def test_invalid_members(binary):
    class Derived(MasaClassifier):
        pass

    reg = MasaRegressor(**_KW).fit(_X, _X[:, 0])
    with pytest.raises(TypeError, match="MasaClassifier"):
        FittedMean([Derived(**_KW).fit(_X, _Y)])
    risks = CompetingRisks(MasaSurvival(), [1, 2])
    for other in (reg, MasaSurvival(), risks, FittedMean([binary])):
        with pytest.raises(TypeError, match="MasaClassifier"):
            FittedMean([binary, other])
    with pytest.raises(ValueError, match="at least one"):
        FittedMean([])
    for model in (MasaClassifier(), MasaRegressor()):
        with pytest.raises(NotFittedError, match="fit"):
            FittedMean([model])
    with pytest.raises(ValueError, match="classes_"):
        FittedMean([binary, MasaClassifier(**_KW).fit(_X, _Y + 1)])
    with pytest.raises(ValueError, match="outputs"):
        FittedMean([reg, MasaRegressor(**_KW).fit(_X, _X[:, :2])])


@pytest.mark.parametrize("weights", [
    [-1, 2], [0, 0], [1, np.inf], [np.nan, 1], [1], [1, 2, 3], [[1], [2]], 1,
])
def test_invalid_weights(binary, weights):
    with pytest.raises(ValueError, match="weights"):
        FittedMean([binary, binary], weights)


def test_reload_keeps_weights_exactly(tmp_path):
    models = [MasaRegressor(**_KW, random_state=i).fit(_X, _X[:, 0]) for i in range(3)]
    mean = FittedMean(models, [1, 4, 1])
    mean.save_model(tmp_path)
    loaded = FittedMean.load_model(tmp_path)
    _same(loaded.weights_, mean.weights_)
    _same(loaded.predict(_X), mean.predict(_X))


@pytest.mark.parametrize("folds", [False, True])
def test_sklearn_recognizes_the_fitted_task(folds):
    from sklearn.base import is_classifier, is_regressor

    def wrap(est, y):
        if folds:
            return cross_fit(est, _X, y, cv=2)
        return FittedMean([est.fit(_X, y)])

    clf = wrap(MasaClassifier(**_KW), _Y)
    reg = wrap(MasaRegressor(**_KW), _X[:, 0])
    assert is_classifier(clf) and not is_regressor(clf)
    assert is_regressor(reg) and not is_classifier(reg)
    assert not hasattr(clf, "get_params")
    with pytest.raises(TypeError, match="already fitted"):
        clf.fit(_X, _Y)
    if folds:
        survival = wrap(MasaSurvival(**_KW), (np.arange(1, 91), _Y))
        assert not is_classifier(survival) and not is_regressor(survival)
        assert not hasattr(survival, "fit")


@pytest.mark.parametrize("folds", [False, True])
def test_temperature_calibration_of_frozen_predictions(folds):
    import sklearn
    from sklearn.calibration import CalibratedClassifierCV

    if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):
        pytest.skip("temperature calibration needs scikit-learn 1.8")
    from sklearn.frozen import FrozenEstimator

    model = MasaClassifier(**_KW)
    if folds:
        fitted = cross_fit(model, _X[:60], _Y[:60], cv=2)
    else:
        fitted = FittedMean([model.fit(_X[:60], _Y[:60]),
                             MasaClassifier(**_KW).fit(_X[:60], _Y[:60])])
    before = fitted.predict_proba(_X)
    calibrated = CalibratedClassifierCV(FrozenEstimator(fitted), method="temperature")
    calibrated.fit(_X[60:], _Y[60:])
    np.testing.assert_allclose(calibrated.predict_proba(_X).sum(axis=1), 1, atol=1e-6)
    _same(before, fitted.predict_proba(_X))
