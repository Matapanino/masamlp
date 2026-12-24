"""What ``fit`` leaves behind: nothing of a failed fit, and nothing outside the estimator."""

import numpy as np
import pytest

from masamlp import MasaClassifier, MasaRegressor

KW = dict(n_epochs=1, device="cpu", random_state=0)


def test_a_failed_regression_fit_keeps_the_fitted_model(reg_data):
    X, y, X_test, _ = reg_data
    model = MasaRegressor(clip_predictions=True, **KW).fit(X, y)
    before, attributes = model.predict(X_test), dict(vars(model))
    model.set_params(early_stopping_rounds=5)
    with pytest.raises(ValueError, match="eval_set"):
        model.fit(X, 1000 * y)
    np.testing.assert_array_equal(model.predict(X_test), before)
    assert vars(model) == {**attributes, "early_stopping_rounds": 5}


def test_a_failed_classification_fit_keeps_the_fitted_model(multiclass_data):
    X, y, X_test, _ = multiclass_data
    model = MasaClassifier(**KW).fit(X, y)
    before = model.predict(X_test)

    def interrupt(info):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        model.fit(X, np.array(["x", "y", "z"])[y], callbacks=[interrupt])
    np.testing.assert_array_equal(model.predict(X_test), before)


def test_a_failed_first_fit_leaves_no_fitted_attributes(clf_data):
    X, y, _, _ = clf_data
    model = MasaClassifier(restore_best=True, **KW)
    with pytest.raises(ValueError, match="eval_set"):
        model.fit(X, y)
    assert vars(model) == model.get_params(deep=False)
