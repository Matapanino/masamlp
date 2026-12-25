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
model.predict_mean_time(X[800:], until=2)            # mean time without the event, 2 if later
model.score(X[800:], (time[800:], event[800:]))      # Harrell's concordance index
model.evaluate(X[800:], (time[800:], event[800:]), "ibs", times=[0.5, 1, 2])
```

The target is a tuple `(time, event)`, an array or DataFrame with these two columns, or a
structured array with one boolean and one numeric field, as in scikit-survival. The time comes
first, whatever the columns are called. Times are not negative, and the event is 1 if it happened
at that time, 0 if the row was censored then. `cross_val_score` and `GridSearchCV` cannot
split a tuple, so give them another form.

`sample_weight`, `eval_set`, early stopping, `n_ens`, `init_model`, `refit` and saving work
as for the other estimators. Weights also count in the curves of the training rows.
`validation_fraction` keeps the share of events. A row of weight 0 still needs a valid time and
event. An `init_model` needs the same `objective`. With `"hazard"` the new model keeps its
intervals, `times_` and curve: leave `n_intervals` at `None` and give the times in the same
unit. Events after its last one count as censored there, with a warning. Another warning tells
that the new rows have their events at a very different pace, as they do in another unit.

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

An output of 0 is the curve of all training rows. If no row outlives the last event, that curve
would end at 0; half a row is then taken to outlive it. The factors may differ between
intervals, so the curves of two rows may cross.

**`"cox"`** has one output per row, a factor for all times. Its loss is the Cox partial
likelihood, with Breslow's handling of ties, among the rows of each batch; small batches make
it noisy, and a batch without an event teaches nothing. If events are rare, take a `batch_size`
that holds several, or `"hazard"`, which learns from every row. Where many rows have their event at the same time it finds too small differences
between rows: use `"hazard"` there. After the training, each member gets the baseline under
which its hazard ratios make all training rows most likely. A network that fits these much
better than new rows makes its curves too steep; compare `"ibs"` with that of `"hazard"` if
you need the curves and not only the order.

Several members, also the inner ones of `tabm`, average `S`.

`predict` is the probability `1 - S` that the event has happened by then, averaged over
`times_`. With `"cox"` and a single member it orders the rows like their hazard ratio.

## Intervals

`n_intervals=None` takes a tenth of the number of events, at least 2 and at most 30. The
intervals end at event times and hold the same share of the events, because the events of an
interval decide how well its factor can be learned. Ends on the same time are merged, so with
few distinct times there are fewer intervals. `times_` holds the ends. With one
interval the hazards of the rows are proportional, but the baseline is the curve of all rows,
which is not that of a row with factor 1: rows at high risk have their events early, when the
common steps are small, so the factors make the rows look more alike than they are.

`"cox"` learns nothing per interval. There `n_intervals` (at least 5 by default) only sets
`times_`, over which `predict` averages and `"ibs"` integrates.

Curves rise only at the event times of the training rows, and `predict_quantile` returns one
of these. `predict_mean_time` is the area under the survival curve up to `until`, by default
the longest time of the training rows (the restricted mean survival time). A mean without such
an end would need the times that censoring hides. To compare models, or to put the means of
several folds together, give all the same `until`: the default differs with the rows.

After a `"hazard"` fit with `init_model`, the event times are those of the curve that came with
that model, and the longest time is that of its rows or the new ones. If new rows had events
after the last one of this curve, `until` ends at the first of them.

Only the order of the times counts in the training. Another unit, or any increasing
transformation to times that are not negative, gives the same network, unless `"ibs"` selects
the epoch or `init_model` brings a curve in the old unit.

## Metrics

| `eval_metric` | |
|---|---|
| `"survival_nll"` | Default. The training loss of `"hazard"`. With `"cox"`, the partial likelihood of the rows of the `eval_set`: there is no baseline before the training has ended, and unlike the concordance index it also sees whether the hazard ratios have the right size. |
| `"c_index"` | Harrell's concordance index of `predict`; larger is better. Only risks that are exactly equal count as ties. It sees the order of the rows and nothing else, and where the true curves cross and many rows are censored, a wrong order can score higher than the right one. So look at it, but select epochs by one of the other two. |
| `"ibs"` | Integrated Brier score, weighted by the censoring distribution of the scored rows, from 0 to the last of `times_` at which ten of them could have been seen (a tenth of them, if they are less than 100). With `"cox"`, the baseline is that of the scored rows; if these are few, that favors hazard ratios that are too large. |

`"ibs"` differs from `integrated_brier_score` of scikit-survival. The time from 0 to the first
of `times_` counts. The censoring distribution is that of the scored rows, so they may have
been observed for a shorter time than the training rows. And a row counts as observed until
its own time: one censored at `t` is known to be alive there.

After the training, `evaluate(X, y, metric)` returns these metrics by the curves that the model
predicts. A `"cox"` model then has its own baseline, from the training rows, so its
`"survival_nll"` and `"ibs"` can be compared with those of a `"hazard"` model of the same rows.

- `"survival_nll"` counts an event in steps of the curve that a model starts from, and compares
  models with the same one only: that of the same training rows and weights without
  `init_model`, or, for `"hazard"`, that of the same `init_model`. Of two models with other
  curves, the one whose rows had the lower hazard looks better for nothing.
- Give `"ibs"` the same `times` for all models: `times_` depends on the training rows and on
  `n_intervals`. It averages from time 0, where the error is taken as 0. Of the times that you
  give, a warning names those that too few of the scored rows could reach, which do not
  count, those after the longest time of the training rows, where the curves are only flat,
  and those from which on the training rows had events that the curve of `init_model` lacks.
- `"ipa"` says how good a model is by itself: the share of the `"ibs"` of the Kaplan-Meier
  curve of the training rows, the same for every row, that the model takes away. 0 is no
  better than that curve, 1 is perfect. The rows of an `init_model` are not in that curve, and
  times after its end do not count, with a warning.

In a search, larger must be better:

```python
GridSearchCV(model, grid, scoring=lambda m, X, y: -m.evaluate(X, y, "ibs", times=[0.5, 1, 2]))
```

A metric of your own gets the two columns time and event as `y_true`. `y_pred` is the
cumulative hazard at `times_`, one column for each; with `"cox"` it is the log hazard ratio.
With `"cox"` and several members that share an epoch (`tabm`, or
`epoch_selection="ensemble"`), metrics see the mean of their log ratios, while predictions
average their curves. With `"hazard"` such members average their curves at `times_`, and
`"survival_nll"` takes the mean to rise between these like the curve of all training rows.

Without an event in the `eval_set`, `"c_index"` is undefined and becomes `nan`, and so do the
other two with `"cox"`. Such a metric cannot select the epoch: `fit` raises before it trains.

## Limits

- After the last event of the training rows the curves stay flat. Up to the longest time of
  a training row this means that no event was seen (after a fit with `init_model`: unless the
  warning of that fit named some). Beyond it read them as "not known", not as "no more events".
- Censoring must not tell anything about the event beyond what the columns do.
- Weights of `"ibs"` assume that censoring does not depend on the columns.
- One kind of event, right-censored. No rows that enter late, no competing events, no
  columns that change over time.
- `tabr`, `modernnca`, `gnn` and `gpt` are not supported, nor are the `RealPack` estimators.
