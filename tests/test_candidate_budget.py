"""``candidate_budget`` bounds the retrieval corpus (and the aligned training
rows) of tabr/modernnca with a seeded, class-stratified subsample — the S6E7
field report P2 fix for modernnca OOM / tabr superlinearity at scale."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.model_selection import train_test_split

from masamlp.classifier import MasaClassifier
from masamlp.regressor import MasaRegressor

RETRIEVAL = {
    "tabr": {"d_main": 16, "context_size": 8},
    "modernnca": {"dim": 32, "d_block": 64},
    "gnn": {"neighbor_rows": 64},
}


@pytest.mark.parametrize("model", sorted(RETRIEVAL))
@pytest.mark.parametrize("candidate_budget", [None, 20])
def test_retrieval_classifier_rejects_soft_targets(model, candidate_budget, clf_data):
    X, y, _, _ = clf_data
    y_soft = y.astype(np.float32) * 0.8 + 0.1

    with pytest.raises(
        ValueError,
        match=(
            "soft binary targets are not supported for retrieval models "
            r"\(tabr, modernnca, gnn\)"
        ),
    ):
        MasaClassifier(
            model=model,
            model_params=RETRIEVAL[model],
            candidate_budget=candidate_budget,
            n_epochs=1,
            device="cpu",
            random_state=0,
        ).fit(X, y_soft)


@pytest.mark.parametrize("model", sorted(RETRIEVAL))
def test_retrieval_classifier_keeps_hard_candidate_labels(model, clf_data):
    X, y, _, _ = clf_data
    fitted = MasaClassifier(
        model=model,
        model_params=RETRIEVAL[model],
        n_epochs=1,
        device="cpu",
        random_state=0,
    ).fit(X, y.astype(np.float32))

    assert fitted.model_.cand_y.dtype == torch.int64
    np.testing.assert_array_equal(fitted.model_.cand_y.numpy(), y)


@pytest.mark.parametrize("model", sorted(RETRIEVAL))
def test_candidate_budget_bounds_corpus(model, clf_data):
    X, y, X_test, _ = clf_data  # 300 train rows
    m = MasaClassifier(
        model=model,
        model_params=RETRIEVAL[model],
        candidate_budget=100,
        n_epochs=3,
        device="cpu",
        random_state=0,
    ).fit(X, y)
    assert m.model_.cand_y.shape[0] == 100
    assert np.isfinite(m.predict_proba(X_test)).all()


@pytest.mark.parametrize("model", sorted(RETRIEVAL))
def test_candidate_budget_noop_when_not_smaller(model, clf_data):
    X, y, _, _ = clf_data
    m = MasaClassifier(
        model=model,
        model_params=RETRIEVAL[model],
        candidate_budget=10_000,  # >= n_rows -> full corpus
        n_epochs=2,
        device="cpu",
        random_state=0,
    ).fit(X, y)
    assert m.model_.cand_y.shape[0] == len(y)


def test_candidate_budget_stratified_keeps_all_classes(multiclass_data):
    X, y, _, _ = multiclass_data  # 350 train rows, 3 classes
    m = MasaClassifier(
        model="tabr",
        model_params=RETRIEVAL["tabr"],
        candidate_budget=30,
        n_epochs=2,
        device="cpu",
        random_state=0,
    ).fit(X, y)
    assert set(np.unique(m.model_.cand_y.numpy())) == set(range(len(m.classes_)))


def test_candidate_budget_seeded_reproducible(clf_data):
    X, y, X_test, _ = clf_data
    kw = dict(
        model="tabr",
        model_params=RETRIEVAL["tabr"],
        candidate_budget=80,
        n_epochs=3,
        device="cpu",
        random_state=0,
    )
    m1 = MasaClassifier(**kw).fit(X, y)
    m2 = MasaClassifier(**kw).fit(X, y)
    np.testing.assert_array_equal(m1.model_.cand_y.numpy(), m2.model_.cand_y.numpy())
    np.testing.assert_array_equal(m1.predict_proba(X_test), m2.predict_proba(X_test))


def test_candidate_budget_regression_bounds_corpus(reg_data):
    X, y, X_test, _ = reg_data  # 300 train rows
    m = MasaRegressor(
        model="tabr",
        model_params=RETRIEVAL["tabr"],
        candidate_budget=120,
        n_epochs=3,
        device="cpu",
        random_state=0,
    ).fit(X, y)
    assert m.model_.cand_y.shape[0] == 120
    assert np.isfinite(m.predict(X_test)).all()


def test_candidate_budget_ignored_for_non_retrieval(clf_data):
    # resnet has no candidate corpus; the budget is a documented no-op.
    X, y, X_test, _ = clf_data
    m = MasaClassifier(
        model="resnet",
        model_params={"d": 32, "n_blocks": 1},
        candidate_budget=10,
        n_epochs=2,
        device="cpu",
        random_state=0,
    ).fit(X, y)
    assert not hasattr(m.model_, "cand_y")
    assert np.isfinite(m.predict_proba(X_test)).all()


def corpus_rows(y, budget, **kw):
    """The training rows that ``candidate_budget`` keeps; every row's input is its number."""
    X = np.arange(len(y), dtype=float)[:, None]
    m = MasaClassifier(
        model="tabr", model_params=RETRIEVAL["tabr"], candidate_budget=budget,
        numeric_scaler="none", n_epochs=1, device="cpu", random_state=0, **kw,
    ).fit(X, y)
    rows = m.model_.cand_x_num[:, 0].numpy().astype(int)
    np.testing.assert_array_equal(m.model_.cand_y.numpy(), np.searchsorted(m.classes_, y[rows]))
    return rows


@pytest.mark.parametrize("budget, singles", [(299, 0), (298, 0), (100, 1), (299, 1), (3, 1)])
def test_candidate_budget_with_rare_classes_or_almost_the_whole_table(budget, singles):
    y = np.r_[np.zeros(200), np.ones(100 - singles), np.full(singles, 2)].astype(int)
    rows = corpus_rows(y, budget)
    assert len(np.unique(rows)) == budget
    counts = np.bincount(y[rows], minlength=2 + singles)
    assert counts.min() >= 1
    assert abs(counts - budget * np.bincount(y) / 300).max() <= 1 + singles
    np.testing.assert_array_equal(rows, corpus_rows(y, budget))


@pytest.mark.parametrize("budget", [3, 100, 297])
def test_candidate_budget_keeps_drawing_the_same_rows(budget):
    y = np.arange(300) % 3
    expected, _ = train_test_split(np.arange(300), train_size=budget, random_state=0, stratify=y)
    np.testing.assert_array_equal(corpus_rows(y, budget), np.sort(expected))
