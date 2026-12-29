import json
import os
import pickle
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.base import clone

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
    place = tmp_path / "m"
    old.fit(X, target).save_model(place)
    new.fit(X, target)

    def files():
        return {p: p.read_bytes() for p in place.rglob("*") if p.is_file()}

    def answers(model):
        if kind is MasaRegressor:
            return model.predict(X)
        curves = {MasaSurvival: "predict_survival_function",
                  CompetingRisks: "predict_cumulative_incidence"}
        return getattr(model, curves[kind])(X, times=[1.0])

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    before, replace = files(), os.replace
    for module, name in ((torch, "save"), (np, "savez"), (os, "replace"), (os, "fsync")):
        with monkeypatch.context() as patched:
            patched.setattr(module, name, killed)
            with pytest.raises(KeyboardInterrupt):
                new.save_model(place)
        assert files() == before

    def replaced_then_killed(*args):
        replace(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:  # the last moment: the new model is complete
        patched.setattr(os, "replace", replaced_then_killed)
        with pytest.raises(KeyboardInterrupt):
            new.save_model(place)
    np.testing.assert_array_equal(answers(kind.load_model(place)), answers(new))
    old.save_model(place)
    assert len(files()) == len(before)  # nothing of the others stays behind
    np.testing.assert_array_equal(answers(kind.load_model(place)), answers(old))


def test_a_manifest_that_cannot_be_read_for_a_moment_costs_no_model(
    tmp_path, monkeypatch, reg_data
):
    # A virus scanner or a network drive can refuse a file that is there.
    X, y, *_ = reg_data
    base = {"model": "resnet", "model_params": {"d": 8, "n_blocks": 1}, "device": "cpu"}
    old, new = (MasaRegressor(**base, n_epochs=n).fit(X, y) for n in (1, 3))
    place, read, replace = tmp_path / "m", Path.read_text, os.replace
    old.save_model(place)

    def refused(self, *args, **kwargs):
        if self == place / "manifest.json":
            raise PermissionError(self)
        return read(self, *args, **kwargs)

    def fails(*args):
        raise PermissionError

    with monkeypatch.context() as patched:
        patched.setattr(Path, "read_text", refused)
        patched.setattr(os, "replace", fails)
        with pytest.raises(PermissionError):
            new.save_model(place)
    np.testing.assert_array_equal(MasaRegressor.load_model(place).predict(X), old.predict(X))

    def replaces_then_refused(*args):
        replace(*args)
        monkeypatch.setattr(Path, "read_text", refused)

    monkeypatch.setattr(os, "replace", replaces_then_refused)
    new.save_model(place)
    monkeypatch.undo()
    np.testing.assert_array_equal(MasaRegressor.load_model(place).predict(X), new.predict(X))


@pytest.mark.parametrize("moved,error", [
    (False, FileNotFoundError), (False, KeyboardInterrupt), (True, OSError),
])
def test_a_replacement_that_fails_costs_no_model(tmp_path, monkeypatch, reg_data, moved, error):
    # The error does not tell which model counts. The new files can be gone, or a network drive can
    # report an error after it moved the manifest, and still show it at its old place.
    X, y, *_ = reg_data
    base = {"model": "resnet", "model_params": {"d": 8, "n_blocks": 1}, "device": "cpu"}
    old, new = (MasaRegressor(**base, n_epochs=n).fit(X, y) for n in (1, 3))
    old.save_model(tmp_path / "m")

    def fails(source, target):
        if moved:
            shutil.copy(source, target)
            raise OSError("timed out")
        shutil.rmtree(Path(source).parent)
        raise error(source)

    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", fails)
        with pytest.raises(error):
            new.save_model(tmp_path / "m")
    np.testing.assert_array_equal(
        MasaRegressor.load_model(tmp_path / "m").predict(X), (new if moved else old).predict(X))


@pytest.mark.parametrize("error", [None, PermissionError])  # Windows may refuse deleted files
@pytest.mark.parametrize("kind", [MasaRegressor, CompetingRisks])
def test_a_model_that_is_replaced_while_it_is_read_is_read_again(
    tmp_path, monkeypatch, reg_data, kind, error
):
    X, y, *_ = reg_data
    base = {"model": "resnet", "model_params": {"d": 8, "n_blocks": 1}, "device": "cpu"}
    if kind is MasaRegressor:
        old, new = (kind(**base, n_epochs=n).fit(X, y) for n in (1, 3))
    else:
        target = np.exp(y), np.arange(len(y)) % 3
        old, new = (kind(MasaSurvival(**base, n_epochs=n), [1, 2]).fit(X, target) for n in (1, 3))
    old.save_model(tmp_path / "m")
    load, calls = torch.load, []

    def slow(file, **kwargs):
        calls.append(file)
        if len(calls) == (1 if kind is MasaRegressor else 2):  # between the causes
            new.save_model(tmp_path / "m")
            if error:
                raise error(file)
        return load(file, **kwargs)

    monkeypatch.setattr(torch, "load", slow)
    got = kind.load_model(tmp_path / "m")
    pairs = [(got, new)] if kind is MasaRegressor else zip(
        got.estimators_, new.estimators_, strict=True)
    for one, wanted in pairs:
        np.testing.assert_array_equal(one.predict(X), wanted.predict(X))
    for file in (tmp_path / "m").rglob("*.npz"):
        file.unlink()
    with pytest.raises(FileNotFoundError):  # missing for good: it does not try for ever
        kind.load_model(tmp_path / "m")


def test_a_folder_of_version_0_16_loads_and_is_replaced(tmp_path, reg_data):
    X, y, *_ = reg_data
    model = MasaRegressor(n_epochs=1, device="cpu", model_params={"d": 8, "n_blocks": 1}).fit(X, y)
    model.save_model(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    folder = tmp_path / manifest.pop("files")
    for file in list(folder.iterdir()):  # all files were next to the manifest
        file.rename(tmp_path / file.name)
    folder.rmdir()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "notes.txt").write_text("mine")
    loaded = MasaRegressor.load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    loaded.save_model(tmp_path)
    left = {p.name for p in tmp_path.iterdir()}
    assert len(left) == 3 and {"manifest.json", "notes.txt"} < left
    np.testing.assert_array_equal(MasaRegressor.load_model(tmp_path).predict(X), model.predict(X))


def test_a_manifest_of_something_else_names_no_folder_to_delete(tmp_path, reg_data):
    X, y, *_ = reg_data
    model = MasaRegressor(n_epochs=1, device="cpu", model_params={"d": 8, "n_blocks": 1}).fit(X, y)
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep/a.txt").write_text("a")
    for text in ('{"files": "keep"}', '{"files": ["keep"]}', '{"files": ".."}', "[]", "no JSON"):
        (tmp_path / "m").mkdir(exist_ok=True)
        (tmp_path / "m/manifest.json").write_text(text)
        (tmp_path / "manifest.json").write_text(text)
        model.save_model(tmp_path / "m")
        model.save_model(tmp_path)
        assert (tmp_path / "keep/a.txt").read_text() == "a"


def test_competing_risks_of_another_class_say_so_before_they_are_saved(tmp_path, reg_data):
    class Mine(MasaSurvival):
        pass

    X, y, *_ = reg_data
    target = (np.exp(y), np.arange(len(y)) % 3)
    small = {"n_epochs": 1, "device": "cpu", "model_params": {"d": 8, "n_blocks": 1}}
    model = CompetingRisks(Mine(**small), [1, 2])
    model.fit(X, target)
    with pytest.raises(TypeError, match="Mine.*estimators_"):
        model.save_model(tmp_path / "m")
    assert not (tmp_path / "m").exists()


@pytest.mark.parametrize("name", ["resnet", "tab_transformer"])
def test_a_program_with_another_default_dtype(tmp_path, name):
    X = np.random.default_rng(0).normal(size=(40, 3))
    X[:, 2] = np.arange(40) % 3
    y = np.arange(40) % 2
    new = MasaClassifier(model=name, n_epochs=2, device="cpu", categorical_features=[2])
    est = clone(new).fit(X, y)
    est.save_model(tmp_path)
    torch.set_default_dtype(torch.float64)
    try:
        loaded = MasaClassifier.load_model(tmp_path)
        again = clone(new).fit(X, y)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(torch.float32)
    for other in (loaded, again):
        np.testing.assert_array_equal(other.predict_proba(X), est.predict_proba(X))


def test_loading_leaves_the_random_numbers_alone(tmp_path):
    X = np.arange(40.0)[:, None]
    MasaRegressor(n_epochs=1, device="cpu").fit(X, X[:, 0]).save_model(tmp_path)
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    MasaRegressor.load_model(tmp_path)
    assert torch.equal(torch.rand(3), want)


@pytest.mark.parametrize("name", ["modernnca", "tabr"])
def test_a_pickle_does_not_hold_the_encoded_training_rows(name):
    X = np.random.default_rng(0).normal(size=(200, 4))
    est = MasaClassifier(model=name, n_epochs=1, device="cpu").fit(X, np.arange(200) % 2)
    before, p = len(pickle.dumps(est)), est.predict_proba(X)
    assert len(pickle.dumps(est)) == before
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).predict_proba(X), p)


@pytest.mark.parametrize("dtype", ["int16", "uint64", "U5", "object"])
def test_a_loaded_classifier_keeps_the_type_of_its_labels(dtype, tmp_path):
    X = np.random.default_rng(0).normal(size=(60, 3)).astype("float32")
    labels = {"int16": [3, 7], "uint64": [0, 2**63 + 1]}.get(dtype, ["no", "yes"])
    y = np.array(labels, dtype=dtype)[(X[:, 0] > 0).astype(int)]
    est = MasaClassifier(
        model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=1, device="cpu"
    ).fit(X, y)
    est.save_model(tmp_path)
    loaded = MasaClassifier.load_model(tmp_path)
    assert loaded.classes_.dtype == est.classes_.dtype
    assert loaded.classes_.tolist() == labels


@pytest.mark.skipif(not hasattr(np, "dtypes") or not hasattr(np.dtypes, "StringDType"),
                    reason="needs NumPy 2")
def test_a_classifier_with_variable_width_labels_can_be_loaded(tmp_path):
    X = np.random.default_rng(0).normal(size=(60, 3)).astype("float32")
    y = np.array(["no", "yes"], dtype=np.dtypes.StringDType())[(X[:, 0] > 0).astype(int)]
    est = MasaClassifier(
        model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=1, device="cpu"
    ).fit(X, y)
    est.save_model(tmp_path)
    assert MasaClassifier.load_model(tmp_path).predict(X).tolist() == est.predict(X).tolist()
