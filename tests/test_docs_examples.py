"""The examples of a guide run from top to bottom, in one session as a reader would type them."""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import masamlp
from masamlp import MasaClassifier, MasaRegressor, MasaSurvival

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("guide", ["README.md", "docs/survival.md", "docs/validation.md"])
def test_the_examples_of_a_guide_run(guide, monkeypatch, tmp_path):
    for kind in (MasaClassifier, MasaRegressor, MasaSurvival):  # also with the epochs of a preset
        monkeypatch.setitem(kind.__init__.__kwdefaults__, "stop_epoch", 2)
    monkeypatch.chdir(tmp_path)  # for the models and checkpoints that they save
    text = (ROOT / guide).read_text(encoding="utf-8")
    blocks = [(text[: m.start(1)].count("\n"), m[1])
              for m in re.finditer(r"```python\n(.*?)```", text, re.S)]
    assert blocks
    names = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", message=".*scored without weights")
        for line, block in blocks:  # an error names the line of the guide
            exec(compile("\n" * line + block, guide, "exec"), names)


PARAMETERS = {  # the examples of each section that has some
    part.split("\n")[0].strip("# "): re.findall(r"```python\n(.*?)```", part, re.S)
    for part in re.split(r"(?m)^(?=#{2,4} )", (ROOT / "docs/parameters.md").read_text("utf-8"))
    if "```python" in part
}
TAUGHT = "One network that learned from trees"
ORDER = "Labels when the classes have an order"
LISTS = "A list of labels that holds the true one"
CATBOOST = "With CatBoost, for categories with many levels"
# The targets that an example is for, if not two classes as well as three.
KINDS = {
    ("Weights of validation rows", 1): ["two"],
    ("Labels when one error costs more than another", 0): ["two"],
    (ORDER, 0): ["three"],
    ("A range for each prediction", 0): ["numbers"],
    ("A range for each prediction", 1): ["numbers"],
    ("`xrfm` — kernel regression with a learned metric", 0): ["numbers"],
    ("`xrfm` — kernel regression with a learned metric", 1): ["numbers"],
    (TAUGHT, 0): ["numbers", "two", "three"],
    (TAUGHT, 2): ["numbers"],
}


def _names(kind, section):
    """What the examples of a section take for granted, with made-up rows."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 2)), columns=["a", "b"])
    X["c"] = pd.Categorical(rng.choice([7, 12, 30], 600))  # codes
    if 'X["date"]' in section:
        X["date"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 99, 600), "D")
    score = X["a"] + (X["c"] == 12) + 0.5 * rng.normal(size=600)
    y = {"numbers": score,
         "two": pd.Series(np.where(score > 0.3, "yes", "no")),
         "three": pd.cut(score, 3, labels=["bad", "fair", "good"]).astype(str)}[kind]
    X.index = y.index = rng.permutation(600)  # as after a shuffle
    parts = dict(train=slice(0, 300), valid=slice(300, 420), calib=slice(420, 500),
                 test=slice(500, 600), new=slice(500, 600), more=slice(500, 600),
                 all=slice(0, 420))
    names = dict(X=X, y=y, n=300)
    if "import " not in section:
        names |= dict(np=np, pd=pd) | {name: getattr(masamlp, name) for name in masamlp.__all__}
    for name, rows in parts.items():
        names |= {f"X_{name}": X[rows], f"y_{name}": y[rows], f"w_{name}": np.ones(600)[rows]}
    others = names["X_more"]["c"].cat.set_categories([99, 30, 12, 7])  # from a file of its own
    names["X_more"] = names["X_more"].assign(c=others)
    estimator = MasaRegressor if kind == "numbers" else MasaClassifier
    names["model"] = estimator(model="realmlp", n_epochs=2, stop_epoch=2, device="cpu")
    names["model"].fit(X[:300], y[:300])
    return names | {"final": names["model"],
                    "params": masamlp.realmlp_td_params("classification")}


def _run(section, kind, monkeypatch, tmp_path, epochs=2):
    """The names after all examples of the section that are for this kind of target."""
    for estimator in (MasaClassifier, MasaRegressor, MasaSurvival):
        monkeypatch.setitem(estimator.__init__.__kwdefaults__, "stop_epoch", epochs)
    monkeypatch.chdir(tmp_path)
    warnings.simplefilter("ignore")
    blocks = PARAMETERS[section]
    for module in ("catboost", "sklearn.frozen"):  # not in every job of the CI
        if module in "".join(blocks):
            pytest.importorskip(module)
    names = _names(kind, "".join(blocks))
    for at, block in enumerate(blocks):
        if kind in KINDS.get((section, at), ["two", "three"]):
            exec(compile(block, f"{section}, example {at + 1}", "exec"), names)
    return names


@pytest.mark.parametrize("kind", ["numbers", "two", "three"])
@pytest.mark.parametrize("section", PARAMETERS)
def test_the_examples_of_the_parameters_run(section, kind, monkeypatch, tmp_path):
    for_it = [kind in KINDS.get((section, at), ["two", "three"])
              for at in range(len(PARAMETERS[section]))]
    if any(for_it):
        _run(section, kind, monkeypatch, tmp_path)


def test_examples_of_the_parameters_are_listed():
    assert all(at < len(PARAMETERS[section]) for section, at in KINDS)


def _knows(names, classes):
    """Probabilities and labels for X_test that are better than the shares of the classes."""
    y = np.asarray(names["y_test"])
    shares = np.array([np.mean(np.asarray(names["y_train"]) == c) for c in classes])
    at = np.searchsorted(classes, y)
    assert -np.log(names["proba"][np.arange(len(y)), at]).mean() < -0.9 * np.log(shares[at]).mean()
    assert np.mean(names["labels"] == y) > shares.max() + 0.05


def test_the_guide_teaches_with_rows_that_a_teacher_did_not_see(monkeypatch, tmp_path):
    fits = []
    fit = MasaClassifier.fit
    monkeypatch.setattr(MasaClassifier, "fit", lambda self, X, y, *args, **given: (
        fits.append((X, y, given)), fit(self, X, y, *args, **given))[1])
    names = _run(TAUGHT, "three", monkeypatch, tmp_path)
    plain, rows, numbers = names["plain"], np.arange(300), names["numbers"]
    for teacher in names["teachers"]:
        says = teacher.predict_proba(plain(names["X_train"]))
        its = np.isclose(says, names["taught"], rtol=1e-12).all(axis=1)
        assert its.sum() == 75
        right = says[rows, numbers]
        assert right[its].mean() < right[~its].mean() - 0.01
    for _, _, given in fits[-2:]:
        [(X, y)] = given["eval_set"]
        assert X is names["X_valid"] and (names["classes"][y] == names["y_valid"]).all()
    X, y, _ = fits[-1]
    np.testing.assert_allclose(y[rows, numbers], (1 + names["taught"][rows, numbers]) / 2)
    says = [teacher.predict_proba(plain(X)) for teacher in names["teachers"]]
    np.testing.assert_allclose(y[300:], np.mean(says, axis=0)[300:])
    assert X["c"].dtype == "category"
    assert X["c"].tolist() == [*names["X_train"]["c"], *names["X_more"]["c"]]


@pytest.mark.parametrize("kind", ["two", "three"])
def test_the_made_up_rows_of_the_guide(kind, monkeypatch, tmp_path):
    names = _run(TAUGHT, kind, monkeypatch, tmp_path)
    X, made = names["X_train"], names["made"]
    assert len(made) == 600 and made.dtypes.equals(X.dtypes)
    own = {row: i for i, row in enumerate(X["a"])}  # a and b have no value twice
    others = np.mean(made["b"].map({b: i for i, b in enumerate(X["b"])}) != made["a"].map(own))
    assert 0.3 < others < 0.42 and made["a"].isin(X["a"]).all()  # 1 - 0.8**2 = 0.36
    exec(PARAMETERS[TAUGHT][3], names | dict(X_more=made))


def test_the_guide_teaches_numbers_with_rows_that_a_teacher_did_not_see(monkeypatch, tmp_path):
    fits = []
    fit = MasaRegressor.fit
    monkeypatch.setattr(MasaRegressor, "fit", lambda self, X, y, *args, **given: (
        fits.append(y), fit(self, X, y, *args, **given))[1])
    names = _run(TAUGHT, "numbers", monkeypatch, tmp_path)
    y = names["y_train"].to_numpy()
    for teacher in names["teachers"]:
        says = teacher.predict(names["plain"](names["X_train"]))
        its = np.isclose(says, names["taught"], rtol=1e-12)
        assert its.sum() == 75
        assert np.abs(says - y)[its].mean() > 1.03 * np.abs(says - y)[~its].mean()
    np.testing.assert_allclose(fits[-1], (y + names["taught"]) / 2)


@pytest.mark.parametrize("kind", ["numbers", "two", "three"])
@pytest.mark.parametrize("more", [False, True])
def test_the_taught_network_has_learned(kind, more, monkeypatch, tmp_path):
    if not more:  # the last example has the same names as the one before
        monkeypatch.setitem(PARAMETERS, TAUGHT, PARAMETERS[TAUGHT][:3])
    elif kind == "numbers":
        pytest.skip("the example is for classes")
    names = _run(TAUGHT, kind, monkeypatch, tmp_path, epochs=32)
    if kind == "numbers":
        assert np.corrcoef(names["values"], names["y_test"])[0, 1] > 0.5
    else:
        _knows(names, names["classes"])


@pytest.mark.parametrize("kind", ["two", "three"])
def test_the_mean_with_catboost_has_learned(kind, monkeypatch, tmp_path):
    names = _run(CATBOOST, kind, monkeypatch, tmp_path, epochs=32)
    _knows(names, names["mix"].classes_)
    for proba in (names["mix"].predict_proba(names["X_test"]),
                  names["cat"].predict_proba(names["plain"](names["X_test"]))):
        _knows(names | dict(proba=proba), names["mix"].classes_)


def test_the_words_of_the_guide_for_catboost():
    """A missing value makes 12.0 of 12 in a table, and a flag may come as True or as 1."""
    texts = [block for blocks in PARAMETERS.values() for block in blocks if "def word" in block]
    assert len(texts) == 2
    table = {"shop": pd.Categorical([12, 7]), "flag": [True, False], "name": ["a", None]}
    other = {"shop": [12.0, np.nan], "flag": [1, 0], "name": ["a", "1.5"]}
    for block in texts:
        code = block[block.index("text = list("):]
        names = dict(np=np, pd=pd, X_train=pd.DataFrame(table))
        exec(code[: re.search(r"(?m)^plain = .*\n", code).end()], names)
        assert names["text"] == ["shop", "flag", "name"]
        said = [names["plain"](pd.DataFrame(x)).to_numpy().tolist() for x in (table, other)]
        assert said[0] == [["12", "1", "a"], ["7", "0", "<NA>"]]
        assert said[1] == [["12", "1", "a"], ["<NA>", "0", "1.5"]]


def test_labels_of_classes_with_an_order():
    """The first grade up to which at least half of the probability lies."""
    class Model:
        classes_ = np.array(["fair", "good", "bad"])

        def predict_proba(self, X):
            return np.array([[0.1, 0.5, 0.4], [0.3, 0.4, 0.3], [0.2, 0.1, 0.7]])

    names = dict(np=np, model=Model(), X_test=None)
    exec(PARAMETERS[ORDER][0], names)
    assert list(names["labels"]) == ["fair", "fair", "bad"]


def test_lists_hold_the_true_label(monkeypatch, tmp_path):
    names = _run(LISTS, "three", monkeypatch, tmp_path)
    for j, c in enumerate(names["model"].classes_):  # the limits of the rows that were kept away
        own = names["proba"][np.asarray(names["y_keep"]) == c, j]
        assert np.sum(own < names["limits"][j]) == int((len(own) + 1) * 0.1) - 1
    holds = [label in some for label, some in zip(names["y_test"], names["labels"], strict=True)]
    assert np.mean(holds) > 0.8
    assert np.mean([len(some) for some in names["labels"]]) < 2.5


def test_the_visits_of_the_guide():
    """From a list with a line per visit, the last one without the event and the first with it."""
    text = (ROOT / "docs/survival.md").read_text(encoding="utf-8")
    [block] = [b for b in re.findall(r"```python\n(.*?)```", text, re.S) if "log = log[" in b]
    code = block[block.index("log = log["): block.index("model = ")]
    visits = [
        (0, 0.5, False), (0, 1.0, True), (0, 1.4, True),  # found at the second visit
        (1, 1.4, False), (1, 0.7, False),  # not found, and not in order
        (2, 0.3, True),  # found at the first visit
        (3, 1.2, False), (3, 1.6, True),  # found after the end of the study
        (4, 0.4, False), (4, 0.8, None), (4, 1.1, True),  # one visit without a result
        (5, 2.0, False), (2000, 1.0, True),  # no visit in time, and a row that is not in X
    ]
    names = dict(np=np, pd=pd, interval_times=masamlp.interval_times,
                 log=pd.DataFrame(visits, columns=["row", "day", "found"]))
    exec(code, names)
    expected = [(0.5, 1.0), (1.4, np.inf), (0, 0.3), (1.2, np.inf), (0.4, 1.1), (0, np.inf)]
    assert names["y"][:6].tolist() == expected
    assert len(names["y"]) == 1000
