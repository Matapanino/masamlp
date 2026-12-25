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

`sample_weight`, `eval_set`, early stopping, `n_ens`, `refit` and saving work as for the other
estimators. Weights also count in the curves of the training rows. `validation_fraction` keeps
the share of events. A row of weight 0 still needs a valid time and event.

`init_model` needs the same `objective`. With `"hazard"` the new model gets the network and the
time intervals of the old one, but not its curve, which comes from the new rows. The start keeps
how rows differ from each other. What the new rows have in common, such as a higher risk than
the old ones, is in their curve already, so it is taken out of the factors: in each interval,
one number for all rows is moved to where the new rows are most likely (a registered model
needs an `output_layer` for this). Leave `n_intervals` at `None` and give the times in the same
unit: only a large mistake is noticed, not weeks instead of months. The last interval gets all
later events. With `"cox"` the new model gets the network, and the curve that all rows share comes
from the new rows as well. If these were observed for a shorter time, the curves of both are flat
after it, whatever the old model knew. A warning says so where many events would come later, but
compare the `last_time_` of both too. A curve of few events is coarse. If both tables describe
the same kind of rows, train on both together.

Rows that were not watched from time 0 on need [a start as well](#rows-that-enter-late).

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
few distinct times there are fewer intervals. After a start from an `init_model` with
`"hazard"` they are its intervals, up to the end of the last one, and hold other shares of the
events. `times_` holds the ends, and `last_time_` the longest time of the training rows. With one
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

Only the order of the times counts in the training. Another unit, or any increasing
transformation to times that are not negative, gives the same network, unless `"ibs"` selects
the epoch or `init_model` brings intervals in the old unit.

## Rows that enter late

Often a row is not watched from time 0 on: patients join a registry some time after their
diagnosis, machines are followed from the day the sensors were installed. A row that had its
event before that is not in the table at all, so the rows that did join look as if early events
were rare. Give the start of the observation as well, first, as in `Surv(start, stop, event)`
of R:

```python
start = rng.uniform(0, 0.5, 1000)
in_table = start < time
X_late, y_late = X[in_table], np.column_stack([start, time, event])[in_table]

late = MasaSurvival(model="realmlp").fit(X_late, y_late)
late.predict_survival_function(X_late, [0.5, 1])              # from time 0 on
late.predict_survival_function(X_late, [0.5, 1], alive_at=start[in_table])
```

A tuple, a DataFrame and a structured array with one boolean and two numeric fields work too.
Time and start count from the same 0, the one that the predictions are about, such as the
diagnosis. A patient who joined 3 months after it and died 60 months after joining is
`(3, 63, 1)`, not `(3, 60, 1)`. A start of 0 means "watched from the beginning". A row counts in
the curve, the loss and `"survival_nll"` only after its start, and in `"c_index"` only in pairs
with events after it.

`alive_at`, a number or one for each row, is for a row that is known to have had no event until
then: its curve is 1 up to that time and `S(t) / S(alive_at)` after it. It works for every model
and in `predict_quantile` and `predict_mean_time` too. All times still count from 0.

Take machines, some of which had been running for a while when the study began. Times are ages:
0 is the day on which a machine was switched on. Its start is its age on the day the study began,
or 0 if it was switched on later. Its time is its age when it failed, when it was taken out of
use, or today, whichever came first, and its event is 1 only if it failed. To see ahead, take
those that still run, at their age of today, not at their start. For a machine that has run for
400 days, the next 30 days end at 430:

```python
running = y_late[:, 2] == 0                                   # and not taken out of use
X_now, age = X_late[running], y_late[running, 1]              # one age for each row
late.predict_survival_function(X_now, age[:, None] + 0.1, alive_at=age)    # 0.1 more, (n, 1)
late.predict_quantile(X_now, alive_at=age) - age                           # median time left
```

For the oldest of them a warning says that fewer than ten training rows were watched for so
long, or none. After the last failure the curve is flat, so the oldest machine seems to be the
safest; and if the very oldest one failed, the curve falls to a third there because of it alone.
Fit again with the ages of today before you predict: an age that no training row has reached is
an error.

- Early on few rows may be watched, and the first part of the curve rests on these alone. An
  error there moves the whole curve after it, but not one with a later `alive_at`.
- Where nobody was watched nothing is known: the curve stays flat, as if nothing happened, and is
  too high from there on, at all later times. `unwatched_` lists the stretches of time in which
  fewer than ten rows were watched, or in a small table fewer than half as many as later on. The
  predictions that take `alive_at` warn if they go across one of them, unless it hardly matters:
  if the curves of all rows together fall by less than 1 % in it, and would do so at the rate just
  before or after it or that of the whole table too. For rows with an `alive_at` above 0 the end
  of the curve, where fewer than ten rows are left, counts like such a stretch if you give a
  time in it or a quantile falls there. `predict` and `score` never warn. Only you can know whether
  the rate was higher there: if one in ten patients dies in the first week and all of yours
  joined after it, the curves from 0 on leave that out and may not say so.
- Early event times at which so few rows were watched share one size of step with their
  neighbors, so that a single event seldom takes much of the curve away.
- Choose epochs by `"survival_nll"`, the default. `"c_index"` compares rows by their whole
  curves from 0 on, also by the part before a row entered. So does `score`, by which
  `GridSearchCV` chooses unless you give it another `scoring`, such as
  `lambda model, X, y: -model.evaluate(X, y, "survival_nll")`.
- The start must not tell anything about the event beyond what the columns do.
- If the columns of a subject change, cut its time into one row per stretch: `(0, 5, 0)` and
  `(5, 9, 1)`, each with the columns as they were known at its start. Predictions take the
  columns to stay as they are. Rows of one subject belong on the same side of every split:
  `GroupKFold` does that. `validation_fraction` splits by row, so make the `eval_set` yourself.
  `evaluate` gives the mean of the rows, not of the subjects.
- `"cox"`, `"ibs"` and `"ipa"` do not take such rows. To see how much the columns help, compare
  the `"survival_nll"` with that of a model whose only column is constant.

## Competing events

A patient dies of the disease or of something else, a customer cancels or moves to another
product, a machine fails in part A or in part B: a row can end in one of several ways, and only
the first one counts. `CompetingRisks` gives the probability of each, which others call the
cumulative incidence function (CIF) or the absolute risk:

```python
from masamlp import CompetingRisks

cause = np.where(event, rng.integers(1, 3, 1000), 0)  # 0: censored, 1: relapse, 2: death
y = np.column_stack([time, cause])
one = MasaSurvival(model="realmlp", restore_best=True, validation_fraction=0.2)
both = CompetingRisks(one, causes=[1, 2]).fit(X[:800], y[:800])
both.score(X[800:], y[800:])                          # to compare settings: larger is better
both.evaluate(X[800:], y[800:], times=[0.5, 1, 2])    # Brier score of each cause
both.evaluate(X[800:], y[800:], "auc", times=1)       # who will have it until 1, by cause
final = both.refit(X, y)                              # all rows, each cause to its best epoch
risk = final.predict_cumulative_incidence(X, [0.5, 1])  # (rows, causes, times)
risk[:, 0, 1]                                         # a relapse until 1: the first cause
final.predict_survival_function(X, [0.5, 1])          # neither until then
```

**Which causes.** Name every way in which a row can end, also those that you do not want to
predict. A row that ended by something else is not censored: with the event 0 it counts as one
that could still have the others later, and their probabilities come out too high.

A row ends with its first event. So "death" here is a death without a relapse before it, and
`predict_survival_function` is the probability of neither. Death as such, before or after a
relapse, is another table: fit a plain `MasaSurvival` to the time of the death, or for the living
the last time they were seen, also after a relapse. `(time, cause == 2)` is not that.

**How it works.** It trains one `MasaSurvival` per cause, in `estimators_`, on all rows, with those
that ended by another cause as censored: up to then nothing had happened by this one. These are
cause-specific hazards; it is not the model of Fine and Gray. The cumulative incidences and the
probability of no event add up to 1 at every time. Without effects of the columns they are the
Aalen-Johansen estimates, also where several causes have events at the same time, but not where
steps of few rows were joined because rows enter late. The causes may depend on each other. Only
the rows with event 0 have to be censored for reasons that have nothing to do with what would
have come, given the columns.

**One curve alone is not a forecast.** `1 - S` of one of the `estimators_` leaves out that the other
causes take rows away, so it is too high, and those of all causes can add up to more than 1. With
two causes of equal and constant risk, half of the rows end by each, but `1 - S` goes to 1 for
both. It would be what happens in a world without the other causes only if the causes had
nothing to do with each other, given the columns, and no data can show that.

**Who will have it by when** is a question for `predict_cumulative_incidence(X, [t])[:, k, 0]`,
where `k` counts `causes` from 0, and `evaluate(X, y, "auc", times=t)` says how good that order
is. A row that ended by another cause until `t` counts as one that does not have this event. Do
not sort rows by the prediction of one of the `estimators_`, nor judge the order by its `score`:
a customer who may cancel soon but will move to another product even sooner has a high risk to
cancel at any moment, and yet seldom does. To see what a column does to the incidence, predict
twice, with two values of it.

**Settings.** With `restore_best` or `early_stopping_rounds` every cause gets its own best epoch,
so that a frequent one does not decide for a rare one. All of them validate on the same rows: an
`eval_set`, or what `validation_fraction` holds out. Without one of these two options every cause
keeps its last epoch, even with an `eval_set`. `callbacks` is a list for all causes, or a dict such
as `{1: [...], 2: [...]}`. The causes are trained one after the other, so a callback that stops at
a fixed time leaves less to the later ones, or nothing: give each cause its own, which starts its
clock when it is first called. `refit` keeps the epochs and takes the other settings from
`estimator` as they are then, for example another `estimator__random_state`. `score` is the log-likelihood of when the rows
ended and by which cause, for a `GridSearchCV` over `estimator__learning_rate` and the like, with
`y` as an array. It also takes rows that enter late, which `evaluate` does not. `init_model` is
another `CompetingRisks` with the same causes. `alive_at`, times for each row, `save_model` and
`load_model` work as above; there is no `predict`, quantile or mean time. After the fit,
settings such as the `device` belong to each of the `estimators_`.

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

After the training, `evaluate(X, y, metric)` returns these metrics, and also `"ipa"` and `"auc"`,
by the curves that the model predicts. A `"cox"` model then has its own baseline, from the training rows, so its
`"survival_nll"` and `"ibs"` can be compared with those of a `"hazard"` model of the same rows.

- `"survival_nll"` counts an event in steps of the curve of the training rows, and compares
  models with the same training rows and weights only. Of two others, the one whose rows had
  the lower hazard looks better for nothing.
- Give `"ibs"` the same `times` for all models: `times_` depends on the training rows and on
  `n_intervals`. It averages from time 0, where the error is taken as 0. Of the times that you
  give, a warning names those that too few of the scored rows could reach, which do not
  count, and those after the longest time of the training rows, where the curves are only flat.
- `"ipa"` says how good a model is by itself: the share of the `"ibs"` of the Kaplan-Meier
  curve of the training rows, the same for every row, that the model takes away. 0 is no
  better than that curve, 1 is perfect. Times after its end do not count, with a warning.
- `"auc"` answers "who has the event until `times`", one number: how often a row that has it by
  then got a higher probability than one that has not, with ties as one half. 0.5 is a guess.
  Rows censored before are left out, and the others get the weights of `"ibs"` for that. Prefer
  it to `"c_index"` if a time matters: that also asks who of two rows has the event first when
  both have it, or both later, and there a model with a wrong answer to your question can win
  ([Blanche, Kattan and Gerds 2019](https://doi.org/10.1093/biostatistics/kxy006)).

In a search, larger must be better:

```python
GridSearchCV(model, grid, scoring=lambda m, X, y: -m.evaluate(X, y, "ibs", times=[0.5, 1, 2]))
```

A metric of your own gets the two columns time and event as `y_true`, and the start as a third
one if any row has one after 0. `y_pred` is the
cumulative hazard at `times_`, one column for each; with `"cox"` it is the log hazard ratio.
With `"cox"` and several members that share an epoch (`tabm`, or
`epoch_selection="ensemble"`), metrics see the mean of their log ratios, while predictions
average their curves. With `"hazard"` such members average their curves at `times_`, and
`"survival_nll"` takes the mean to rise between these like the curve of all training rows.

Without an event in the `eval_set`, `"c_index"` is undefined and becomes `nan`, and so do the
other two with `"cox"`. Such a metric cannot select the epoch: `fit` raises before it trains.

## Limits

- After the last event of the training rows the curves stay flat. Up to the longest time of
  a training row this means that no event was seen. Beyond it read them as "not known", not as
  "no more events".
- Censoring must not tell anything about the event beyond what the columns do.
- Weights of `"ibs"` assume that censoring does not depend on the columns.
- Events that a row can have several times are not supported, nor are times that are only
  known to lie between two visits.
- `tabr`, `modernnca`, `gnn` and `gpt` are not supported, nor are the `RealPack` estimators.
