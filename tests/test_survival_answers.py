"""Columns filled in when watching ended."""

import warnings
from decimal import Decimal

import numpy as np
import pandas as pd

from masamlp import CompetingRisks, MasaSurvival, cross_fit, interval_times
from masamlp.utils import validation

SMALL = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=1, device="cpu")


def said(call, *args, **given):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args, **given)
    return [str(w.message) for w in caught if str(w.message).startswith("Possible answer in X")]


def test_once_for_all_causes_members_and_folds():
    t = np.random.default_rng(0).permutation(120) + 1
    cause = t % 3 - 1
    X = pd.DataFrame(dict(reason=np.where(cause, cause, np.nan), status=cause != 0, last=t))
    X["first"] = cause == -1
    risks = CompetingRisks(MasaSurvival(**SMALL, restore_best=True), causes=[-1, 1])
    y = t, cause
    for found in (
        said(risks.fit, X, y, eval_set=[(X, y)]),
        said(risks.refit, X, y),
        said(cross_fit, MasaSurvival(**SMALL, n_ens=2), X, (t, cause != 0), cv=3),
    ):
        event, time = found
        assert "'reason' is blank in exactly the rows without an event" in event
        assert "Others of this kind: 'status'." in event and "'first'" not in event
        assert "'last' never falls" in time


def test_original_rows_only():
    t = np.arange(1, 41)
    e = t > 10
    X = np.c_[e, t, -t]
    model = MasaSurvival(**SMALL)
    y = interval_times(t, np.where(e, t + 1, np.inf))
    assert not said(model.fit, X.tolist(), y, (t > 1).astype(float))
    (event,) = said(model.fit, X.tolist(), y, (t < 40).astype(float))
    assert "X[:, 0]" in event and "an event. Rows of weight 0 or without" in event
    other = X.copy()
    other[:, 1] = t[::-1]
    other[:, 0] = t % 2
    assert not said(model.fit, other, (t, e), eval_set=[(X, (t, e))])
    assert len(said(model.fit, X, (t * 0.1, t, e))) == 1
    event, time = said(model.fit, X, (t % 2 * 0.1, t, e))
    assert "X[:, 1]" in time and "X[:, 2]" not in time
    start = t // 3 * 3 - 1  # three rows per stretch: its start is known, its end is not
    for kind in (int, "uint32"):  # the latter has no opposite
        (time,) = said(model.fit, np.c_[start.clip(0), t].astype(kind), (start.clip(0), t, t % 2))
        assert "X[:, 1]" in time and "X[:, 0]" not in time


def test_kinds_and_limit():
    t = np.arange(40)
    e = t >= 10
    X = pd.DataFrame(
        dict(
            bad=[[1]] * 40,
            paid=np.where(e, 1.0, np.nan),
            cause=pd.Categorical(np.where(e, t, -1)),
            amount=[Decimal(int(i)) for i in e],
            same=1,
        )
    )
    X["date"] = pd.to_datetime(t, unit="D", utc=True)
    X["local"] = X.date.dt.tz_localize(None)
    for i in range(5):
        X[str(i)] = pd.array(t, dtype="Int64")
    X.columns = [*X.columns[:-1], "4"]
    X = X.rename(columns={"date": 7})
    event, time = said(validation.check_survival_answers, X, np.c_[t, e])
    assert "'paid' is blank in exactly the rows without" in event and "'cause', 'amount'" in event
    assert " 7 never falls" in time and "'local'" in time and "'2' and 2 more" in time
    numbered = pd.DataFrame(np.c_[t, e], columns=[5, 3])
    event, time = said(validation.check_survival_answers, numbered, np.c_[t, e])
    assert event.startswith("Possible answer in X: 3 is") and "X: 5 never" in time


def test_against_whole_columns():
    rng = np.random.default_rng(3)
    for n in (19, 20, 29, 30, 45, 100):
        for _ in range(12):
            t = rng.integers(0, rng.choice([8, 20]), n)
            e = t < rng.integers(5, 16)
            v = t.astype(float)
            v[rng.random(n) < 0.1] = rng.choice([np.nan, np.inf])
            X = pd.DataFrame(dict(a=v, b=-t, c=np.where(e, -1, t), d=e.astype(int), f=t // 2))
            X["g"] = t * 10 + rng.integers(0, 10, n)  # differs among equal times
            if rng.random() < 0.3:  # only whole numbers, which have no common type
                X = X[["b", "c", "d", "f", "g"]].astype({"f": "uint64"})
            X.iloc[-1, rng.integers(5)] = 0
            found = said(validation.check_survival_answers, X, np.c_[t, e])
            for name, col in X.items():
                codes = pd.factorize(col)[0]
                event = min(e.sum(), (~e).sum()) >= 10 and any(
                    np.array_equal(codes == codes[side.argmax()], side) for side in (e, ~e)
                )
                keep = np.isfinite(col)
                x, y = col.to_numpy()[keep], t[keep]
                ordered = x[np.lexsort((x, y))]
                time = (
                    len(x) >= 30
                    and min(len(np.unique(z)) for z in (x, y)) >= 10
                    and np.all(ordered[1:] >= ordered[:-1])
                )
                hits = [s for s in found if repr(name) in s]
                assert len(hits) == int(event or time)
                if hits:
                    assert ("never falls" in hits[0]) == (not event)


def test_time_types_and_boundaries():
    check = validation.check_survival_answers
    t = np.arange(40)
    x = pd.DataFrame(dict(days=pd.to_timedelta(t, unit="D"), value=list(map(Decimal, t.tolist()))))
    for table in (x, x.assign(text="a").to_numpy(), t[:, None].astype(object)):
        message, = said(check, table, np.c_[t, t % 2])
        assert "never falls" in message
        if table is x:
            assert "Others of this kind: 'value'" in message
    for n in (9, 10):
        assert len(said(check, t[:, None], np.c_[t * n // 40, t % 2])) == (n == 10)
    flag = np.where(t[:20] % 2, pd.Timestamp("1900-01-01"), pd.Timestamp("2024-01-01"))
    message, = said(check, pd.DataFrame(np.tile(flag[:, None], (1, 6))), np.c_[t[:20], t[:20] % 2])
    assert "1900-01-01 00:00:00" in message and "and 1 more" in message
    t = np.arange(600)
    sampled = np.linspace(0, len(t) - 1, 200, dtype=int)
    rows = [[None if i in sampled else i] for i in t]
    assert said(check, rows, np.c_[t, np.ones(len(t))])
