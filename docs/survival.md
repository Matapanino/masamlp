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

The target is a tuple `(time, event)`, an array or DataFrame with these two columns, or a
structured array with one boolean and one numeric field, as in scikit-survival. The time comes
first, whatever the columns are called. Times are positive, and the event is 1 if it happened
at that time, 0 if the row was censored then. `cross_val_score` and `GridSearchCV` cannot
split a tuple, so give them another form.

`sample_weight`, `eval_set`, early stopping, `n_ens`, `init_model`, `refit` and saving work
as for the other estimators. Weights also count in the curves of the training rows.
`validation_fraction` keeps the share of events. An `init_model` needs the same `objective`
and `n_intervals`; except with `"cox"`, its `times_` and curve are kept.

`realmlp_params("survival")` and `realmlp_td_params("survival")` are the RealMLP recipes for
classification without label smoothing. They are a starting point, not a tuned setting.

## Objectives

**`"hazard"`** (default) starts from the Kaplan-Meier curve `S0` of all training rows. Its
cumulative hazard `H0 = -log S0` rises by a step `h_j` at each event time. Some of the event
times cut the time axis into intervals. The network gives `r_ik`, the log of the factor on the
steps of interval `k` for row `i`:

    H(t | x_i) = sum of h_j * exp(r_ik) over the event times j up to t,    S = exp(-H)

The loss is the negative log-likelihood of what was seen of the row. A row censored at `t`
adds `H(t | x_i)`. One with its event at step `j` adds the `H` before that step, less the log
of the probability `1 - exp(-h_j * exp(r_ik))` of the event there. Many rows may have their
event at the same time, so times in whole days, months or years need no other treatment.

An output of 0 is the curve of all training rows. The factors may differ between intervals,
so the curves of two rows may cross.

**`"cox"`** has one output per row, a factor for all times. Its loss is the Cox partial
likelihood, with Breslow's handling of ties, among the rows of each batch; small batches make
it noisy. After the training, each member gets Breslow's baseline, computed on all training
rows. A network that fits these much better than new rows makes its curves too steep; compare
`"ibs"` with that of `"hazard"` if you need the curves and not only the order.

Several members, also the inner ones of `tabm`, average `S`.

`predict` is `H` averaged over `times_`. With `"cox"` and a single member it orders the rows
like their hazard ratio.

## Intervals

`n_intervals=None` takes a tenth of the number of events, at least 1 and at most 30. The
intervals end at event times and hold the same share of the events, because the events of an
interval decide how well its factor can be learned. Ends on the same time are merged, so with
few distinct times there are fewer intervals. `times_` holds the ends.

Curves rise only at the event times of the training rows, and `predict_quantile` returns one
of these.

Only the order of the times counts in the training. Another unit, or any increasing
transformation to positive times, gives the same network, unless `"ibs"` selects the epoch.

## Metrics

| `eval_metric` | |
|---|---|
| `"survival_nll"` | Default. The training loss of `"hazard"`. With `"cox"`, the partial likelihood of the rows of the `eval_set`: there is no baseline before the training has ended, and unlike the concordance index it also sees whether the hazard ratios have the right size. |
| `"c_index"` | Harrell's concordance index of `predict`; larger is better. Only risks that are exactly equal count as ties. |
| `"ibs"` | Integrated Brier score, weighted by the censoring distribution of the training rows, from 0 to the last of `times_` before the last time in the `eval_set`. With `"cox"`, the baseline is that of the scored rows. |

`"ibs"` differs from `integrated_brier_score` of scikit-survival in two ways: the time from 0
to the first of `times_` counts, and a row with an event is weighted by the chance of being
observed until just before it.

A metric of your own gets the two columns time and event as `y_true`. `y_pred` is the
cumulative hazard at `times_`, one column for each; with `"cox"` it is the log hazard ratio.
With `"cox"` and several members that share an epoch (`tabm`, or
`epoch_selection="ensemble"`), metrics see the mean of their log ratios, while predictions
average their curves.

Without an event in the `eval_set`, `"c_index"` is undefined and becomes `nan`, and so do the
other two with `"cox"`. Such a metric cannot select the epoch: `fit` raises before it trains.

## Limits

- After the last event of the training rows nothing is known. The curves stay flat from
  there: read them as "not known", not as "no more events".
- Censoring must not tell anything about the event beyond what the columns do.
- Weights of `"ibs"` assume that censoring does not depend on the columns.
- One kind of event, right-censored. No rows that enter late, no competing events, no
  columns that change over time.
- `tabr`, `modernnca`, `gnn` and `gpt` are not supported, nor are the `RealPack` estimators.
