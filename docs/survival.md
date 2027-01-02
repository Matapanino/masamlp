# Survival times (`MasaSurvival`)

`MasaSurvival` learns the time until an event from rows of which some are right-censored: for
those it is only known that nothing had happened until the end of their observation. Every row
has its own time 0, such as the day on which a customer signed up, and its columns say what was
known then. A column that is filled in later, such as the number of invoices, gives the answer
away: the model scores well and knows nothing about a new customer.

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

new, y_new = X[800:], (time[800:], event[800:])
model.predict_survival_function(new, [0.5, 1])       # P(no event until 0.5 and until 1)
model.predict_survival_function(new, [1.6], alive_at=1.5)  # until 1.6, if there was none at 1.5
model.predict_quantile(new, 0.5)                     # median time, inf if it is not reached
model.predict_mean_time(new, until=2)                # mean time without the event, 2 if later
model.predict(new)                                   # risk from time 0 on: larger is earlier
model.score(new, y_new)                              # concordance index: 0.5 is a guess
model.evaluate(new, y_new, "ipa", times=[0.5, 1, 2]) # 0: no better than one curve for all rows
```

**All times count from time 0 of the row**, in predictions too. `[3]` is the first three months
of a new customer. For one who has been with you for 12 months, the next three are `[15]` with
`alive_at=12`; without it you get the risk of a beginner, and no warning. Several rows at once
take `times=age[:, None] + 3, alive_at=age`, with `age` as a NumPy array ([example](#rows-that-enter-late)). The columns stay
those of time 0 all the same, as in the training rows. With the invoices of today, the answer is
about a customer who had that many on the first day. A model that knows columns as they change
learns from [one row per stretch](#rows-that-enter-late).

| Your table | `y` | |
|---|---|---|
| Every row was watched from its time 0 on | `(time, event)`, event 1 if it happened at that time and 0 if the row was only watched until then | this page |
| Some rows were under way when you began to watch, and those that had ended before are missing | `(start, time, event)` | [Rows that enter late](#rows-that-enter-late) |
| You only know between which two visits an event happened, such as a failure found at an inspection | `interval_times(last_visit_before, first_visit_after)` | [Events between two visits](#events-between-two-visits) |
| A row can end in another way too, such as by a death before the relapse that you ask about | `(time, cause)`. With the event 0 for the other ways, the probabilities come out too high | [`CompetingRisks`](#competing-events) |

`y` is a tuple, or an array or DataFrame with these columns in this order, whatever they are
called, or a structured array as in scikit-survival, whose boolean field is the event. Times are
numbers and not negative: from two dates, `(end - begin) / pd.Timedelta(days=1)`. `cross_val_score`
and `GridSearchCV` cannot split a tuple, so give them another form.

`sample_weight`, `eval_set`, early stopping, `n_ens`, `refit` and saving work as for the other
estimators: the network keeps its best epoch with `early_stopping_rounds` or `restore_best`, mixes
several with [`snapshots`](#several-epochs-of-one-fit), and keeps its last one otherwise. With a few
hundred rows that is often worse than one curve for all of them, so set `restore_best=True` and hold
out validation rows; `fit` warns if a network without them orders its training rows almost perfectly.
With less than ten events in the validation rows the choice of the epoch is unsure, and `fit` warns
of it. Weights also count in the curves of the training rows. `validation_fraction` keeps the share
of events. A row of weight 0 still needs a valid time and event.
`realmlp_params("survival")` and `realmlp_td_params("survival")` are the RealMLP recipes for
classification. They are a starting point, not a tuned setting.

## Next to a Cox regression

Fit a Cox regression with a ridge penalty as well, for example with scikit-survival. With fewer than
1,000 events, average its survival curves and those of the network. With more, take the network
alone. This is how the `"ibs"` compared on held-out rows of 52 public tables:

| Events in the table | Tables | Networks against regression | Mean of both against regression | Mean of both against networks |
|---|---|---|---|---|
| fewer than 1,000 | 39 | level: lower on 20, higher on 19 | 0.6% lower: lower on 30 | 0.3% lower: lower on 28 |
| 1,000 and more | 13 | 3.8% lower: lower on 12 | 2.8% lower: lower on 13 | 1% higher: lower on 2 |

In the second row one table, check times of software packages, makes about half of each difference.
A share of the networks chosen on held-out rows, from 0 to 1 in quarters, did no better than this
rule.

"Networks" is the mean of four of `realmlp_td_params("survival")` with `snapshots="cycle"`, each with
another quarter of the rows to choose its epochs, as from [`cross_fit(..., cv=4)`](#one-fit-per-fold).
They had `n_epochs=48`, and more on small tables, so that each trained for at least 384 batches of 32
to 256 rows. The penalty of the regression was chosen within the training rows. If no epoch of a
network had a better `"survival_nll"` on its validation rows than the Kaplan-Meier curve of its
training rows, we took that curve instead. `evaluate(X_valid, y_valid, "ipa")` tells you much the same:
at 0 or below, the network predicts no better than that curve.

**With little time, fit one network and the regression.** With fewer than 1,000 events their mean was
level with four networks (lower on 21 of the 39 tables) in about a quarter of the time. With more
events, four networks were better than one, with or without the regression, on at least 12 of the 13
tables.

In an earlier run, over all 52 tables, neither boosted trees with the Cox loss nor a random survival forest
could be told apart from the regression. On those with fewer than 1,000 events alone, both were about 1% worse.

For the mean, ask both models for the same times and average the probabilities:
`(net.predict_survival_function(new, times) + cox) / 2`, where `cox` holds the curves of the
regression as an array with a row for each row of `new` and a column for each time. `evaluate` scores
only a fitted model. For the mean, `integrated_brier_score` of scikit-survival takes such an array.

## Several epochs of one fit

With `objective="hazard"`, `snapshots="cycle"` mixes the survival curves after the best epoch
and at the ends of the learning-rate cycles. A network trains once, as without it, and chooses
its [weights](parameters.md#several-epochs-of-one-fit) on the validation rows by the first
`eval_metric`. For `"survival_nll"`, the default, this is the score that `evaluate` gives the mixture;
[the other metrics](#metrics) are computed in another way during the fit, so by `evaluate` the mixture can be worse
than the best epoch. Scores in `evals_result_` can differ from `evaluate` even for `"survival_nll"`,
with TabM and with a network that is far too sure of itself. `objective="cox"` refuses `snapshots`,
because every epoch would need a baseline curve of its own.

```python
from masamlp import realmlp_td_params

mixed = MasaSurvival(**realmlp_td_params("survival"), snapshots="cycle", validation_fraction=0.25)
mixed.fit(X[:800], (time[:800], event[:800]))
mixed.predict_survival_function(new, [0.5, 1])
```

Compared with the best epoch alone, on 52 public tables in 46 groups (five folds, RealMLP-TD,
at least 48 epochs), the integrated Brier score was

- 0.6% lower for one network, and lower in 44 of the 46 groups;
- 0.3% lower for the mean of four networks, and lower in 40.

The gain was larger where events are few: 0.9% for one network on tables with less than 200, 0.6% up
to 999, and 0.4% on those with 1,000 or more. For one network no table got worse by more than 0.1%,
and for the mean of four the worst one by 0.2%. The weights matter: in an earlier run on these tables
a plain mean of the same epochs was 1.0% worse than the best epoch alone. One network that mixes its
epochs is still 0.8% behind the mean of four that do not.

**Refit, or more networks?** `refit` repeats the mixture on all rows, with the same epochs and
weights. For classes and numbers that is [mostly a gain](parameters.md#keep-the-first-fit-or-refit).
Here it was none: the score of the refit was 0.1% higher than that of the first fit for one network,
lower in only 19 of the 46 groups, and the same for the mean of four. Spend the time on networks that
hold out different rows instead, as from [`cross_fit`](#one-fit-per-fold), and average their curves:
with `snapshots`, two of them were 0.7% better than one and four were 1.0% better, on all 52 tables.

## Limits

- A curve knows only what happened to training rows while they were watched. `n_at_risk(times)`
  says how many there were at each time. After the last event the curves stay flat: up to
  `last_time_`, the longest time of a training row, this means that no event was seen, and
  beyond it read them as "not known", not as "no more events".
- A flat piece is no proof either. Ten rows that were watched for a year without an event still
  allow a risk of up to 26 % for that year, and `n` rows one of about `3 / n` (one-sided 95 %
  limits).
- In every table few rows are left at the end. `watched_until_` is the last time that ten
  training rows reached (half of them, if there are less than 20). Predictions for later times
  warn, and so do `predict` and `score` if the option `times` has one. There may also be few of
  them early on, if rows enter late: `fit` warns [if that can matter](#rows-that-enter-late).
- Censoring must not tell anything about the event beyond what the columns do. The weights of
  `"ibs"`, `"ipa"` and `"auc"` assume more: that it does not depend on the columns either.
- Events that a row can have several times are not supported.
- For events that are [only known to lie between two visits](#events-between-two-visits), the objective
  `"cox"`, rows with a start and `CompetingRisks` need one time. Give the middle of the two visits, not
  the day on which the event was found, and the last visit as the time of a row without an event. On
  24 made-up problems with 2,000 rows, the squared error of the survival curves with the day of the
  finding was 1.5 times that with the middle when the gaps between visits were a quarter of the median
  time, and 2.3 times when they were as long as it. If the day of another cause is known, such as a
  death, count it only up to the last planned visit of the row, or up to the visit that would have come
  next if the row left earlier: [every row must end by the same rule](#events-between-two-visits).
- The models `tabr`, `modernnca`, `gnn`, `gpt` and `xrfm` are not supported, nor are the
  `RealPack` estimators.

## Rows that enter late

Often a row is not watched from time 0 on: patients join a registry some time after their
diagnosis, machines are followed from the day the sensors were installed. A row that had its
event before that is not in the table at all, so the rows that did join look as if early events
were rare. No score shows that: without the start, `"c_index"` often looks better. Give the start of the observation as well, first, as in `Surv(start, stop, event)`
of R:

```python
start = rng.uniform(0, 0.5, 1000)
in_table = start < time
X_late, y_late = X[in_table], np.column_stack([start, time, event])[in_table]

late = MasaSurvival(model="realmlp", restore_best=True, validation_fraction=0.2)
late = late.fit(X_late, y_late).refit(X_late, y_late)         # its best epoch, on all rows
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
or 0 if it was switched on later. Its time is its age when it failed, with the event 1, or today,
with the event 0. (A machine that was taken out of use in working order did not just leave your
sight, it can never fail: that is a [competing event](#competing-events).) To see ahead, take
those that still run, at their age of today, not at their start. For a machine that has run for
400 days, the next 30 days end at 430:

```python
running = y_late[:, 2] == 0
X_run, age = X_late[running], y_late[running, 1]              # one age for each row
late.predict_survival_function(X_run, age[:, None] + 0.1, alive_at=age)    # 0.1 more, (n, 1)
late.predict_quantile(X_run, alive_at=age) - age                           # median time left
```

These machines are training rows, without a failure. A network that was trained for too long has
learned that of each of them, and takes them for safer than they are. So choose the epoch on
validation rows, as above, or ask for each machine a model of `cross_fit` that did not see it.
For the oldest of them a warning says that fewer than ten training rows were watched for so
long. After the last failure the curve is flat, so the oldest machine seems to be the
safest; and if the very oldest one failed, the curve falls to a third there because of it alone.
Fit again with the ages of today before you predict: a machine that is older than all training rows
were gets NaN, and a warning counts such rows. A day after the fit, the oldest machine is one,
and for a model of `cross_fit` that did not see it, it is one on the day of the fit.

- Early on few rows may be watched, and the first part of the curve rests on these alone:
  `late.n_at_risk([0, 0.01, 0.1])` counts them. Where nobody was watched, or nothing happened to
  the few, the curve is flat. An error there moves the whole curve after it, at all later times,
  but not one with a later `alive_at`: `late.predict_survival_function(X, t, alive_at=a)` leaves
  out all that is before `a`.
- `fit` warns of a long time with fewer than ten rows, and of one in which something happened, or
  probably did, and names it. It cannot be sure, so look at `n_at_risk` even if it is silent.
- What happened where nobody was watched only you can know: if one in ten patients dies in the
  first day and all of yours joined after it, the curves from 0 on leave that out.
- Early event times at which so few rows were watched share one size of step with their
  neighbors, so that a single event seldom takes much of the curve away.
- If a validation set chooses the epoch, let `"survival_nll"` do it, the default. `"c_index"`
  compares rows by their whole curves from 0 on, also by the part before a row entered. So does
  `score`, by which `GridSearchCV` chooses unless you give it another `scoring`, such as
  `lambda model, X, y: -model.evaluate(X, y, "survival_nll")`.
- The start must not tell anything about the event beyond what the columns do.
- If the columns of a subject change, cut its time into one row per stretch: `(0, 5, 0)` and
  `(5, 9, 1)`, each with the columns as they were known at its start. Predictions take the
  columns to stay as they are. Rows of one subject belong on the same side of every split:
  `groups` of `cross_fit` or `GroupKFold` do that. `validation_fraction` splits by row, so make
  the `eval_set` yourself. `evaluate` gives the mean of the rows, not of the subjects.
- `"cox"`, `"ibs"`, `"ipa"` and `"auc"` do not take such rows. To see how much the columns
  help, compare the `"survival_nll"` with that of a model whose only column is constant.

## Events between two visits

An inspection finds a failure, or a yearly test turns positive: the event happened at some time after the
last visit without it. Give both times, and `numpy.inf` as the second one for a row without an event:

```python
import pandas as pd
from masamlp import interval_times

day = np.cumsum(rng.uniform(0.2, 0.6, (1000, 6)), axis=1)     # made up: six visits to each row
log = pd.DataFrame({"row": np.repeat(np.arange(1000), 6), "day": day.ravel()})
log["found"] = log["day"] >= failure[log["row"]]              # what you have: one line per visit

log = log[log["found"].notna()]                               # a visit without a result says nothing
assert log["found"].isin([True, False]).all()
log = log[log["day"] <= 1.5]                                  # the study ends here, for every row
after = log[log["found"].astype(bool)].groupby("row")["day"].min()     # the first visit with the event
without = log[log["day"] < log["row"].map(after).fillna(np.inf)]
before = without.groupby("row")["day"].max()                  # and the last one before it
rows = range(1000)                                            # in the order of X
y = interval_times(before.reindex(rows, fill_value=0), after.reindex(rows, fill_value=np.inf))

model = MasaSurvival(model="realmlp", early_stopping_rounds=20, validation_fraction=0.2)
model.fit(X[:800], y[:800])
model.predict_survival_function(X[800:], [0.5, 1])
model.evaluate(X[800:], y[800:], "survival_nll")                 # or "c_index"
```

Two equal times stand for an event that is known exactly, and 0 as the first one for a row that had its
event before its first visit. All three kinds of rows can be in one table. A row without any visit gets 0 and
`numpy.inf` here, and teaches nothing: if there are many, compare the names of the rows in both tables. Leave
out rows that had the event at the start, such as at a first visit on day 0: `y["upper"]` is 0 there.

On 52 public tables (46 after counting related ones as one) we made up visits for the training rows and
measured the `"ibs"` on rows with the true times, against the middle of the two visits as the time:

| Gap between visits | `interval_times` against the middle | Against the true times |
|---|---|---|
| half the median time of the events | 0.5% lower, lower on 33 of 46 | 0.1% higher (the middle: 0.6%) |
| as long as the median time | 1.3% lower, lower on 38 of 46 | 0.6% higher (the middle: 2.0%) |

With fewer than 200 events the gain was half as large or less. One table was 5% worse at the longer gap, most
likely for the first of these reasons:

- **End every row by a rule that does not look at its event.** What counts for a row ends with its last
  planned visit before the end of the study. Later news counts for no row: neither a later visit, nor a
  complaint or a failure on a known day after that visit. Such a row had no event until its last visit, so
  give that and `numpy.inf`. Otherwise the last stretch of time holds only rows with an event, and the curves
  fall far too fast there. In a made-up study with yearly visits that closed after 6.6 years, 36 such events
  among 2,862 events took the curve of all rows from 0.27 to 0.005 at the end. The c-index does not show it.
  In the table that was worse, visits after the end of the study counted for events alone. `fit` warns if all
  of the last rows end with an event and that can hardly be chance. Leave the table as it is if they would
  have been watched as long without one: a group that was followed until its event, say, or contracts that all
  end after 36 months. And no warning does not mean that all is well. `fit` cannot see the fault if only a few
  events came so late, or if some rows without an event were watched as long, as where the rows entered over
  several years, or where some of the living were last seen long ago and others just now.
- **Who leaves the study has no planned visits any more.** Count an event on a known day only until the visit
  that would have come next, also if a register names later ones. We made up a study of a disease, found at
  visits, or death, known to the day, that 10% of the rows left each year. At 6 years the curve was 0.25 with
  this rule and 0.20 with all deaths until the last visit of the plan; the truth was 0.27. If a register names
  every event, also of those who left, and you ask for nothing else, you need no visits: give `(time, event)`,
  with the day of the register for the rows without one.
- **The event must be the reason neither for a visit nor for a missed one.** A patient who comes because of
  the complaint had it shortly before: give that day twice, as an exact time, if it counts by the two rules
  above. If rows with the event stay away, or die before the next visit, many events are never found, and the
  curves are too high. No form of `y` repairs that.
- **Trust the curves most at the visits.** In between they fall evenly, as far as no other row, with other
  visits or an exact time, says when the events were. Many exact times close together draw the events that the
  next visit found to them. In a made-up study with a visit every half year, 4% of the rows died in the first
  month, on known days: after five weeks the curve of all rows was at 0.87, the truth was 0.93. At the first
  visit they were at 0.84 and 0.83.
- A weight says how much a row counts, not for how many rows it stands. If one line of your table stands
  for 200 persons, repeat it.

This needs `objective="hazard"`, the default. `"ibs"`, `"ipa"` and `"auc"` compare with the times of the
events, so they need rows with `(time, event)`. `init_model` cannot be used.

## Competing events

A patient dies of the disease or of something else, a customer cancels or moves to another
product, a machine fails in part A or in part B: a row can end in one of several ways, and only
the first one counts. `CompetingRisks` gives the probability of each, which others call the
cumulative incidence function (CIF) or the absolute risk:

```python
from masamlp import CompetingRisks

cause = np.where(event, rng.integers(1, 3, 1000), 0)  # 0: censored, 1: relapse, 2: death before one
y = np.column_stack([time, cause])
one = MasaSurvival(model="realmlp", restore_best=True, validation_fraction=0.2)
both = CompetingRisks(one, causes=[1, 2]).fit(X[:800], y[:800])
both.score(X[800:], y[800:])                          # to compare settings: larger is better
both.evaluate(X[800:], y[800:], times=[0.5, 1, 2])    # the error by cause: smaller is better
both.evaluate(X[800:], y[800:], "auc", times=1)       # who has it until 1: larger is better
final = both.refit(X, y)                              # all rows, each cause to its best epoch(s)
risk = final.predict_cumulative_incidence(X, [0.5, 1])  # (rows, causes, times)
risk[:, 0, 1]                                         # a relapse until 1: the first cause
final.predict_survival_function(X, [0.5, 1])          # neither until then
```

**Which causes.** Name every event that ends a row, also those that you do not want to predict.
Censored, 0, is only a row that you stopped watching while all of them could still come. Give
another end a 0, and the others come out too high.

**First event only.** "Death" is a death without a relapse before it, and
`predict_survival_function` the probability of neither. If that is all you need, such as the
relapse-free survival, a plain `MasaSurvival` on `(time, cause > 0)` has it. Death as such is
another table: a plain `MasaSurvival` on `(time of death or last seen, died)`, followed past the
relapse, not `(time, cause == 2)`. Most deaths may come after a relapse, and the second cause
leaves all of these out. `alive_at` means without any of the events until then: for a patient alive
after a relapse, or a customer who has changed the plan, this model has no answer.

**One curve alone is not a forecast.** `1 - S` of one of the `estimators_`, which take rows that
ended otherwise as censored (cause-specific hazards, not Fine and Gray), is too high: with two
equal, constant risks half of the rows end by each, but `1 - S` goes to 1 for both. Sort and
judge rows by `predict_cumulative_incidence(X, [t])[:, k, 0]`, `k` counting `causes` from 0,
never by a prediction or `score` of one of them: a customer who may cancel soon but will move to
another product even sooner has a high risk to cancel at any moment, and yet seldom does.

**Is it good?** `score` is the log-likelihood of when and by which cause; `GridSearchCV` uses it,
with `y` as an array. An event after the last training event of its cause counts as censored there,
with a warning if these are more than a tenth. `evaluate` gives a number for each cause: by default
the Brier score, averaged from the first to the last of `times`, which hardly moves for a rare
one, and with `"auc"` how well the rows are ordered at one time, 0.5 for a guess, or `nan` for a
cause that no row has by then. It does not take rows that enter late. What the columns add shows a
fit on one constant column, `np.zeros((n, 1))`: compare the `score` and the Brier scores with its
own. For a rare cause that may be nothing: in made-up tables with about 28 events of it, its
curves were no better than one curve for all rows, and with about 140 events (and 14 intervals)
12 % better.

**Next to a Cox regression.** [The mean](#next-to-a-cox-regression) has to be one of cumulative
incidences. Fit a Cox regression for each cause, with the other causes as censored, and add up the
steps of its cumulative hazard, each times the probability of no event of any cause before it. When
the mean helps we measured only on tables with one kind of event.

**Settings.** Every cause gets its own best epoch, or with `snapshots` its own mixture of epochs,
on the same validation rows. `refit` keeps these epochs and takes all other settings from `estimator` as they are then. Another `n_epochs`,
`stop_epoch`, `lr_scheduler`, `n_ens` or first `eval_metric` is an error, because the epochs were
chosen with the old one. Another `learning_rate` or `batch_size` is not, but other epochs may be
the best with it: fit again after a large change. The causes are trained one after the other: a
callback that stops at a fixed time leaves less to the later ones, so give each its own list,
`callbacks={1: [...], 2: [...]}`. Other `times` of the `estimator` count from the next `fit` or
`refit` on; until then, give them to the prediction. `alive_at`, times for each row, `n_at_risk`,
`save_model` and `load_model` work as above; there is no `predict`, quantile or mean time.

The cumulative incidences and the probability of no event add up to 1 at every time. Without
effects of the columns they are the Aalen-Johansen estimates, with two exceptions: half a row is
taken to outlive the last event if no row does, and steps of few rows are joined where rows enter
late. The causes may depend on each other; only the censoring must not.

`cross_fit` does not take several causes. Predictions for rows that a model was not trained on,
which only chose its epoch, of each cause until time 1:

```python
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

chances = np.empty((len(X), len(both.causes_)))
for train, held in StratifiedKFold(5, shuffle=True, random_state=0).split(X, cause):
    fold = clone(both).fit(X[train], y[train], eval_set=[(X[held], y[held])])
    chances[held] = fold.predict_cumulative_incidence(X[held], [1])[:, :, 0]
```

## One fit per fold

`cross_fit` trains one model for each fold, with the rows that the fold holds out as its
`eval_set`. [validation.md](validation.md#one-fit-per-fold) says more about it:

```python
from masamlp import cross_fit

fitted = cross_fit(MasaSurvival(model="realmlp", restore_best=True), X, (time, event), cv=5)
fitted.oof_score_, fitted.fold_scores_                # "survival_nll": smaller is better
fitted.out_of_fold(lambda est, rows: est.predict_survival_function(X[rows], [0.5, 1]))
X_new = rng.normal(size=(3, 4))                       # for rows of X this is too good
np.mean([est.predict_survival_function(X_new, [0.5, 1]) for est in fitted.estimators_], axis=0)
```

- `out_of_fold` asks for every row the estimator that held it out: here for the curves at two
  times.
- With `alive_at`, a row that outlived the training rows of one fold gets NaN from that estimator
  only. `np.nanmean` is the mean of the others.
- `oof_prediction_` is the risk that `predict` gives: the probability of the event, averaged over
  `times`. If you do not set these, all estimators get the same ones, event times of `y` that the
  rows on both sides of every fold reached. So the risks of all folds, and of other settings with
  the same `cv`, can be compared. `fitted.estimators_[0].refit(X, (time, event))` keeps the times,
  and a limit that suits the out-of-fold risks suits this model, too.
- A score is what `evaluate` says of one estimator and the rows that it held out, `oof_score_`
  the mean of the folds. To compare two settings, give both the same `cv`. Do not compare the
  folds with each other: each counts in steps of the curve of its own training rows.
- Every fold gets its share of the events. If a subject has several rows, give its number for
  each row as `groups`.

**Folds in the order of time.** With `cv=time_folds(...)` a fold would still learn what happened to
its training rows after the day on which it begins to predict. So fit such folds one by one, with
every training row as it was known at the beginning of that day:

```python
from masamlp import time_folds

began = rng.integers(0, 700, 1000)                    # the day of the time 0 of each row
days = np.ceil(365 * time)                            # how many days it was watched
apart = rng.random(1000) < 0.2                        # no fold trains on these
for train, held in time_folds(began, test_days=90, n_splits=3):
    known = began[held].min() - began                 # so many days of each row until that day
    y_then = np.stack([np.minimum(days, known), event & (days < known)], axis=1)
    train = train[~apart[train]]
    fold = MasaSurvival(model="realmlp", restore_best=True, validation_fraction=0.2)
    fold.fit(X[train], y_then[train])                 # the held rows do not choose the epoch
    fold.evaluate(X[held], (days[held], event[held]), "auc", times=30)
    # The next 90 days of rows that are under way on that day:
    k = np.flatnonzero(apart & (known > 0) & (known < np.minimum(days, fold.last_time_)))
    left = event[k] & (days[k] <= known[k] + 90)
    fold.evaluate(X[k], (known[k], np.minimum(days[k], known[k] + 90), left), "survival_nll")
```

The first score judges predictions for rows that begin in the 90 days, from their time 0 on, the
second those for rows that are under way. If none of the rows `k` was censored within its 90 days,
scikit-learn can score them too: `roc_auc_score(left, 1 - p)` and `brier_score_loss(left, 1 - p)`,
with `p = fold.predict_survival_function(X[k], known[k, None] + 90, alive_at=known[k])[:, 0]`. Of
[rows that enter late](#rows-that-enter-late), only those with `start < known` were in the table
on that day.

## Metrics

| | Better | As `eval_metric` | Rows that enter late | `times` in `evaluate` |
|---|---|---|---|---|
| `"survival_nll"` | smaller | the default | yes | |
| `"c_index"` | larger | look at it, but do not choose the epoch by it | yes | |
| `"ibs"` | smaller | yes | no | where to compare the curves |
| `"ipa"` | larger | no | no | where to compare the curves |
| `"auc"` | larger | no | no | one time |

`evaluate(X, y, metric, times)` returns all of them after the training, by the curves that the
model predicts.

- `"survival_nll"` is the loss of `"hazard"`: how probable the model found what was seen. It
  counts an event in steps of the curve of the training rows, and compares models with the same
  training rows and weights only. Of two others, the one whose rows had the lower hazard looks
  better for nothing. An event after the last one of the training rows counts as censored, with a
  warning if these are more than a tenth: leave such rows out, or judge at a time by `"auc"`.
  While a `"cox"` model trains it is the partial likelihood of the rows of the `eval_set`, because
  there is no baseline yet; afterwards, by `evaluate`, it can be compared with that of a
  `"hazard"` model.
- `"c_index"` is Harrell's concordance index of `predict`: how often the row with the higher risk
  has its event first. Only risks that are exactly equal count as ties. Where the true curves cross
  and many rows are censored, a wrong order can score higher than the right one.
- `"ibs"`, the integrated Brier score, is the squared error of the curves against what happened,
  averaged over the time from the first to the last of `times`, without those that too few of the
  scored rows could reach. With one time it is the Brier score there. Give all models the same
  `times`: by default they are `times_`, which depend on the training rows, on `n_intervals` and on
  `objective` (up to 6 with `"hazard"` and 30 with `"cox"`). That alone can change it by a tenth.
  As `eval_metric` it compares at the ends of all intervals, also those after `watched_until_`,
  and takes the baseline of `"cox"` from the rows of the `eval_set`: `evaluate` gives another
  number than `best_score_`.
- `"ipa"` says how good a model is by itself: the share of the `"ibs"` of the Kaplan-Meier
  curve of the training rows, the same for every row, that the model takes away. 0 is no
  better than that curve, 1 is perfect.
- `"auc"` answers "who has the event until `times`": how often a row that has it by then got a
  higher probability than one that has not (the cumulative/dynamic AUC). 0.5 is a guess. Rows
  censored before are left out, and the others get the weights of `"ibs"` for that. Prefer it to
  `"c_index"` if a time matters: that also asks who of two rows has the event first when both have
  it, or both later, and there a model with a wrong answer to your question can win
  ([Blanche, Kattan and Gerds 2019](https://doi.org/10.1093/biostatistics/kxy006)).

In a search, larger must be better:

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(model, {"weight_decay": [0.0, 0.02]}, cv=3, refit=False,
                      scoring=lambda m, X, y: -m.evaluate(X, y, "ibs", times=[0.5, 1, 2]))
search.fit(X, np.column_stack([time, event])).best_params_
```

A metric of your own gets the two columns time and event as `y_true`, and the start as a third
one if any row has one after 0. `y_pred` is the cumulative hazard at the end of each interval, one
column for each; with `"cox"` it is the log hazard ratio, and that of members that share an epoch
(`tabm`, or `epoch_selection="ensemble"`) the mean of theirs.

Without an event in the `eval_set`, `"c_index"` is undefined and becomes `nan`, and so do the
other two with `"cox"`. Such a metric cannot select the epoch: `fit` raises before it trains.

## Objectives

**`"hazard"`** (default) starts from the Kaplan-Meier curve `S0` of all training rows. Its
cumulative hazard `H0 = -log S0` rises by a step `h_j` at each event time. Some of the event
times cut the time axis into intervals. The network gives `r_ik`, the log of the factor on the
steps of interval `k` for row `i`:

    H(t | x_i) = sum of h_j * exp(r_ik) over the event times j up to t,    S = exp(-H)

The loss is the negative log-likelihood of what was seen of the row. A row censored at `t`
adds `H(t | x_i)`. One with its event at step `j` adds the `H` before that step, less the log
of `(1 - exp(-h_j * exp(r_ik))) / h_j`, the probability of the event there in units of the step.
So a model that says the same as `S0` has a loss of about the share of rows with an event. Many
rows may have their event at the same time, so times in whole days, months or years need no other
treatment. A row whose watch ends at the time of an event counts as under observation there.

An output of 0 is the curve of all training rows. If no row outlives the last event, that curve
would end at 0; half a row is then taken to outlive it. The factors may differ between
intervals, so the curves of two rows may cross.

**`"cox"`** has one output per row, a factor for all times. Its loss is the Cox partial
likelihood, with Breslow's handling of ties, among the rows of each batch; small batches make it
noisy, and a batch without an event teaches nothing. If events are rare, take a `batch_size` that
holds several, or `"hazard"`, which learns from every row. Where many rows have their event at the
same time it finds too small differences between rows: use `"hazard"` there. After the training,
each member gets the baseline under which its hazard ratios make all training rows most likely
(Kalbfleisch and Prentice). A network that fits these much better than new rows makes its curves
too steep; compare `"ibs"` with that of `"hazard"`, at the same `times`, if you need the curves and
not only the order.

Several members, also the inner ones of `tabm`, average `S`.

`predict` is the probability `1 - S` that the event has happened by then, averaged over `times_`.
These are the option `times`, or without it the ends of the intervals up to `watched_until_`, which
are others for other training rows. `MasaSurvival(times=[365])` predicts the probability of an
event in the first year. The option does not change the training, and
`model.set_params(times=[90, 365])` works after it as well. With `"cox"` and a single member any
`times` order the rows like their hazard ratio.

## Intervals

`n_intervals=None` takes a tenth of the number of events, at least 2 and at most 6. The intervals
end at event times and hold the same share of the events, because the events of an interval decide
how well its factor can be learned. With up to 30 of them the `"ibs"` was 0.8% higher on average over
52 public tables: lower on 5, higher on 41 and the same on 6. Ends on the same time are merged, so with few
distinct times there are fewer intervals. After a start from an `init_model` with `"hazard"` they are its
intervals, up to the end of the last one, and hold other shares of the events. If you set no
`times`, `times_` holds the ends up to `watched_until_`, and that time instead of those after it.
`last_time_` is the longest time of the training rows. With one interval the hazards of the rows
are proportional.

A date that matters to one group only, such as the renewal of yearly contracts, is spread over all
rows, because within an interval the hazards of all rows rise and fall together. Up to 30 intervals did not
reliably help in made-up tables, but a fit for each group did.

`"cox"` learns nothing per interval. There `n_intervals` (5 to 30 by default) only sets the
times over which `predict` averages and `"ibs"` integrates.

Curves fall only at the event times of the training rows, and `predict_quantile` returns one
of these. `predict_mean_time` is the area under the survival curve up to `until` (the restricted
mean survival time). A mean without such an end would need the times that censoring hides, and
after `watched_until_` it rests on few rows. With `alive_at` the mean time left is at most
`until - alive_at`: the longer a row is without the event, the shorter it seems. So do not compare
rows of different ages by it. Take `predict_survival_function` for the same time after each
`alive_at`.

Only the order of the times counts in the training. Another unit, or any increasing
transformation to times that are not negative, gives the same network, unless `"ibs"` selects
the epoch or `init_model` brings intervals in the old unit.

## Starting from a fitted model

`init_model` needs the same `objective`. With `"hazard"` the new model gets the network and the
time intervals of the old one, but not its curve, which comes from the new rows. The start keeps
how rows differ from each other. What the new rows have in common, such as a higher risk than
the old ones, is in their curve already, so it is taken out of the factors: in each interval,
one number for all rows is moved to where the new rows are most likely (a registered model
needs an `output_layer` for this). Leave `n_intervals` at `None` and give the times in the same
unit: only a large mistake is noticed, not weeks instead of months. The last interval gets all
later events. With `"cox"` the new model gets the network, and the curve that all rows share comes
from the new rows as well.

If the new rows were observed for a shorter time, the curves are flat after it, whatever the old
model knew: `n_at_risk(old.times_)` shows it, and predictions for such times warn. A curve of few
events is coarse. If both tables describe the same kind of rows, train on both together.
