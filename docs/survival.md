# Survival times (`MasaSurvival`)

`MasaSurvival` learns the time until an event from rows of which some are right-censored:
for those it is only known that nothing had happened until the end of their observation.

```python
import numpy as np
from masamlp import MasaSurvival

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 4))
failure = rng.exponential(np.exp(-X[:, 0]))
end = rng.exponential(2.0, 1000)                     # of the observation
time, event = np.minimum(failure, end), failure <= end

model = MasaSurvival(model="realmlp", early_stopping_rounds=20, validation_fraction=0.2)
model.fit(X[:800], (time[:800], event[:800]))

model.predict(X[800:])                               # risk: the larger, the earlier the event
model.predict_survival_function(X[800:], [0.5, 1])   # P(no event until 0.5 and until 1)
model.predict_cumulative_hazard(X[800:])             # at model.times_
model.predict_quantile(X[800:], 0.5)                 # median time, inf if it is not reached
model.score(X[800:], (time[800:], event[800:]))      # Harrell's concordance index
```

The target is a pair `(time, event)`, an array or DataFrame with these two columns, or a
structured array with one boolean and one numeric field, as in scikit-survival. Times are
positive, and the event is 1 if it happened at that time, 0 if the row was censored then.
`cross_val_score` and `GridSearchCV` cannot split a pair, so give them another form.

`sample_weight`, `eval_set`, early stopping, `n_ens`, `init_model`, `refit` and saving work
as for the other estimators. Weights also count in the curves of the training rows.
`validation_fraction` keeps the share of events. An `init_model` needs the same `objective`
and `n_intervals`; except with `"cox"`, its `times_` and curve are kept.

## Objectives

**`"hazard"`** (default) starts from the cumulative hazard `H0(t)` of all training rows
together (the Nelson-Aalen estimate). Event times cut the time axis into intervals. For row
`i` and interval `k`, `e_ik` is how much `H0` grew while the row was observed: the number of
events to expect of an average row. `d_ik` is 1 if its event fell into the interval. The
network gives `r_ik`, the log of the factor on that expectation, and the loss is

    loss_i = sum_k (e_ik * exp(r_ik) - d_ik * r_ik)

This is the likelihood of a hazard that is `exp(r_ik)` times that of all rows throughout the
interval. An output of 0 is the curve of all training rows. The factors may differ between
intervals, so the curves of two rows may cross.

**`"proportional_hazards"`** has the same loss with one factor per row for all intervals.

**`"cox"`** has one output per row too. Its loss is the Cox partial likelihood, with
Breslow's handling of ties, among the rows of each batch; small batches make it noisy. After
the training, each member gets Breslow's baseline, computed on all training rows.

The predictions are

    H(t | x) = sum over the intervals up to t of h_k * exp(r_k(x)),    S = exp(-H)

where `h_k` is the growth of `H0`, or of the baseline, in the interval. `H` is a straight line
inside an interval. Several members, also the inner ones of `tabm`, average `S`.

`predict` is `H` averaged over `times_`. With proportional hazards it orders the rows like
their hazard ratio.

## Intervals

`n_intervals=None` takes a tenth of the number of events, at least 5 and at most 30. The
intervals end at event times, at equal steps of the Kaplan-Meier curve. Ends on the same time
are merged, so with few distinct times there are fewer intervals, and each contains an event.
`times_` holds the ends.

Only the order of the times counts in the training. Any other unit or increasing
transformation of the time gives the same network, unless `"ibs"` selects the epoch.

## Metrics

| `eval_metric` | |
|---|---|
| `"survival_nll"` | Default. The training loss of `"hazard"`. With `"cox"`, the partial likelihood of the rows of the `eval_set`: there is no baseline before the training has ended, and unlike the concordance index it also sees whether the hazard ratios have the right size. |
| `"c_index"` | Harrell's concordance index of `predict`; larger is better. |
| `"ibs"` | Integrated Brier score from 0 to the last of `times_`, weighted by the censoring distribution of the training rows. With `"cox"`, the baseline is that of the scored rows. |

A metric of your own gets the two columns time and event as `y_true`. `y_pred` is the
cumulative hazard at `times_`, one column for each; with `"cox"` it is the log hazard ratio.

Without an event in the `eval_set`, `"c_index"` is undefined and becomes `nan`, and so does
`"survival_nll"` with `"cox"`. Such a metric cannot select the epoch.

## Limits

- After the last event of the training rows nothing is known. The curves stay flat from
  there: read them as "not known", not as "no more events".
- Censoring must not tell anything about the event beyond what the columns do.
- Weights of `"ibs"` assume that censoring does not depend on the columns.
- One kind of event, right-censored. No rows that enter late, no competing events, no
  columns that change over time.
- `tabr`, `modernnca`, `gnn` and `gpt` are not supported.
