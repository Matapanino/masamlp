import json
import warnings

import numpy as np
import pytest
import torch

from masamlp import CompetingRisks, MasaSurvival
from masamlp.classifier import MasaClassifier
from masamlp.regressor import MasaRegressor

_KW = dict(n_epochs=8, device="cpu", random_state=0, model_params={"d": 32, "n_blocks": 1})


def test_regressor_roundtrip(tmp_path, mixed_df):
    df, y = mixed_df
    m = MasaRegressor(**_KW).fit(df, y)
    m.save_model(tmp_path / "model")
    loaded = MasaRegressor.load_model(tmp_path / "model")
    np.testing.assert_array_equal(m.predict(df), loaded.predict(df))
    assert loaded.get_params()["model_params"] == {"d": 32, "n_blocks": 1}


def test_classifier_roundtrip_with_string_labels(tmp_path, clf_data):
    X, y, X_test, _ = clf_data
    labels = np.array(["neg", "pos"])[y]
    m = MasaClassifier(**_KW).fit(X, labels)
    m.save_model(tmp_path / "model")
    loaded = MasaClassifier.load_model(tmp_path / "model")
    np.testing.assert_array_equal(m.predict_proba(X_test), loaded.predict_proba(X_test))
    np.testing.assert_array_equal(loaded.classes_, np.array(["neg", "pos"]))


def test_multiclass_roundtrip(tmp_path, multiclass_data):
    X, y, X_test, _ = multiclass_data
    m = MasaClassifier(**_KW).fit(X, y)
    m.save_model(tmp_path / "model")
    loaded = MasaClassifier.load_model(tmp_path / "model")
    np.testing.assert_array_equal(m.predict_proba(X_test), loaded.predict_proba(X_test))


def test_custom_objective_warns_but_predicts(tmp_path, reg_data):
    X, y, X_test, _ = reg_data
    m = MasaRegressor(objective=lambda t, r: ((r - t) ** 2).mean(dim=1), **_KW).fit(X, y)
    with pytest.warns(UserWarning, match="not serialized"):
        m.save_model(tmp_path / "model")
    loaded = MasaRegressor.load_model(tmp_path / "model")
    np.testing.assert_array_equal(m.predict(X_test), loaded.predict(X_test))


def test_wrong_class_raises(tmp_path, reg_data):
    X, y, _, _ = reg_data
    MasaRegressor(**_KW).fit(X, y).save_model(tmp_path / "model")
    with pytest.raises(ValueError, match="MasaRegressor"):
        MasaClassifier.load_model(tmp_path / "model")


def test_evals_result_survives(tmp_path, reg_data):
    X, y, X_val, y_val = reg_data
    m = MasaRegressor(early_stopping_rounds=5, n_epochs=50, device="cpu", random_state=0,
                      model_params={"d": 32, "n_blocks": 1})
    m.fit(X, y, eval_set=[(X_val, y_val)])
    m.save_model(tmp_path / "model")
    loaded = MasaRegressor.load_model(tmp_path / "model")
    assert loaded.best_iteration_ == m.best_iteration_
    assert loaded.evals_result_ == m.evals_result_


@pytest.mark.parametrize("labels", [
    np.array([0, 1, 7]), np.array([1.0, 2.0, 3.0]), np.array([False, True]), np.array(["a", "b"]),
])  # fmt: skip
def test_class_weights_keep_their_labels(tmp_path, labels, clf_data):
    X, _, X_test, _ = clf_data
    y = labels[np.arange(len(X)) % len(labels)]
    for keys in (labels, labels.tolist()):  # NumPy and plain Python labels
        weight = {label: i + 1.0 for i, label in enumerate(keys)}
        m = MasaClassifier(class_weight=weight, n_epochs=1, device="cpu").fit(X, y)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # nothing is dropped
            m.save_model(tmp_path / "m")
        loaded = MasaClassifier.load_model(tmp_path / "m")
        assert loaded.class_weight == weight
        np.testing.assert_array_equal(
            loaded.fit(X, y).predict_proba(X_test), m.predict_proba(X_test)
        )


def test_a_model_saved_with_a_class_weight_dict_still_loads(tmp_path, clf_data):
    X, y, X_test, _ = clf_data
    m = MasaClassifier(class_weight="balanced", n_epochs=1, device="cpu").fit(X, y)
    m.save_model(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["params"]["class_weight"] = {"0": 1.0, "1": 5.0}  # as before 0.17
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    loaded = MasaClassifier.load_model(tmp_path)
    assert loaded.class_weight == {"0": 1.0, "1": 5.0}
    np.testing.assert_array_equal(loaded.predict_proba(X_test), m.predict_proba(X_test))


@pytest.mark.parametrize("kind", [MasaRegressor, MasaSurvival, CompetingRisks])
def test_a_save_that_is_interrupted_leaves_the_old_model(tmp_path, monkeypatch, reg_data, kind):
    X, y, *_ = reg_data
    target = y if kind is MasaRegressor else (np.exp(y), np.arange(len(y)) % 3 % (
        2 if kind is MasaSurvival else 3))
    base = {"model": "resnet", "model_params": {"d": 8, "n_blocks": 1}, "device": "cpu"}
    old, new = (
        CompetingRisks(MasaSurvival(**base, n_epochs=n), [1, 2]) if kind is CompetingRisks
        else kind(**base, n_epochs=n) for n in (1, 3)
    )
    old.fit(X, target).save_model(tmp_path / "m")
    files = {p: p.read_bytes() for p in (tmp_path / "m").rglob("*") if p.is_file()}
    new.fit(X, target)

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(torch, "save", killed)
        with pytest.raises(KeyboardInterrupt):
            new.save_model(tmp_path / "m")
    assert {p: p.read_bytes() for p in (tmp_path / "m").rglob("*") if p.is_file()} == files
    new.save_model(tmp_path / "m")
    assert {p for p in (tmp_path / "m").rglob("*") if p.is_file()} == set(files)
    loaded = kind.load_model(tmp_path / "m")
    if kind is MasaRegressor:
        np.testing.assert_array_equal(loaded.predict(X), new.predict(X))
