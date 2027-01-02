# Fitting and validation

How to choose the epoch, train on all rows, get out-of-fold predictions, also for rows in time
order, start from a fitted model, continue an interrupted fit, and act on every epoch.

The examples run from top to bottom, on a table that comes with scikit-learn:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from masamlp import MasaClassifier, realmlp_td_params

X_all, y_all = load_breast_cancer(return_X_y=True, as_frame=True)
X, X_test, y, y_test = train_test_split(X_all, y_all, stratify=y_all, random_state=0)
X_train, X_valid, y_train, y_valid = train_test_split(X, y, stratify=y, random_state=0)
params = realmlp_td_params("classification")
```

## Refit on all rows

```python
search = MasaClassifier(**params, restore_best=True)
search.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
search.best_iteration_, search.best_score_      # the best epoch, counted from 0, and its log loss
final = search.refit(X, y)
```

An `eval_set` alone chooses no epoch: without `restore_best`, `early_stopping_rounds` or
`snapshots`, `fit` only records its scores and keeps the last epoch. It warns if the first metric
was more than 5% better at an earlier one. The AUC seldom falls that far, so silence says little there.

With several pairs in `eval_set`, the first one chooses the epoch; XGBoost takes the last. So put the
validation rows before the training rows if you want scores of both. `fit` warns if at least half of
the first pair are training rows.

The targets of `eval_set` must have the unit and the transform of `y_train`. With `np.log1p` on only one of
the two, `fit` would choose the epoch by a loss without meaning. For regression and times it warns if the
sizes of the two hardly overlap, with at least 20 rows in each. It cannot see every mistake: of a logarithm
on one side it noticed a little more than half on 26 public tables. The targets of another season, or of a
much larger shop, can differ that much too. If they are right, ignore the warning.

`refit` trains a copy on all rows and stops it at the epoch that validated best,
member by member for an ensemble. The learning-rate schedule keeps its original
length: if epoch 40 of 100 was best, `refit` runs the first 40 epochs of the
100-epoch schedule. With more rows, each epoch has more optimizer steps, unless
all rows were one batch in the original fit: then they are in `refit` too.
Leave it so: on 42 public tables, a larger batch that brought the number of steps back to that
of the first fit raised test loss by 0.9% on average, and lowered it in only 18 of 40 groups of tables.
`batch_size="auto"` keeps the size it chose for the original fit.

With [`snapshots`](parameters.md#several-epochs-of-one-fit), the copy repeats the mixture.
For example, with `snapshot_weights_ == [{51: 0.3, 119: 0.7}]` it trains once for 119 epochs.
It gives the prediction after 51 epochs a weight of 0.3 and the last one 0.7. Each member
keeps its own epochs and weights, also after `validation_folds`. To repeat only the best
epoch, call `search.set_params(snapshots=None)` before `refit`, on the original fit.

A refit on all rows leaves none to score it. Keep test rows separate, as above.
[Average the first fit with its refit](parameters.md#keep-the-first-fit-or-refit) if you can keep
both. With `snapshots`, the mean beat the first fit on 41 of 42 public tables, the refit alone on 30.

With a `validation_fraction` the `eval_set` is not needed: `fit` then holds out this share of its
rows, drawn at random, and `refit` trains on them too. Rows that belong together, or are in time
order, need an `eval_set` that keeps them apart.

A plain `fit` on all rows has no rows left to choose an epoch with, and keeps the last one.
For classification its probabilities can be much worse than those of the best epoch: a
network that fits its training rows too closely grows too sure of itself. A classifier warns if its
training loss ends below a tenth of that of a constant prediction. That can also mean that the classes
are easy to tell apart: only rows held out show which.

## One fit per fold

```python
from masamlp import cross_fit

fitted = cross_fit(MasaClassifier(**params, restore_best=True), X, y, cv=5)
fitted.oof_prediction_          # of every row, by the estimator that did not train on it
fitted.oof_score_, fitted.fold_scores_
fitted.predict_proba(X_test)    # the mean of the five estimators
```

Every fold is an ordinary fit whose `eval_set` is the rows it holds out, so each
estimator chooses its epoch on other rows and every row trains four of the five.
With `checkpoint_dir=folder`, the same call goes on where it was interrupted.
The estimators are in `estimators_`, their rows in `splits_`.
For `MasaClassifier` or `MasaRegressor`, use
[`FittedMean(fitted.estimators_)`](parameters.md#keep-the-first-fit-or-refit)
to save the fold models together and predict new rows with their mean.
For any other out-of-fold prediction ask
`fitted.out_of_fold(lambda est, rows: est.predict_quantile(X.iloc[rows]))`,
here with a `MasaSurvival` (see [survival.md](survival.md#one-fit-per-fold)).

- **Blends.** With a number for `cv` and the same `y` and `groups`, all classifiers get the
  same folds, and all regressors do. For any other blend, such as a classifier with a
  regressor, another target or another library, give the others `cv=fitted.splits_`.
- **Scores.** With `restore_best`, `early_stopping_rounds` or `snapshots` the held-out rows also
  choose the epochs, so `oof_score_` is slightly too good, the more so the fewer they are, and a
  model that learns from `oof_prediction_` meets the labels there in part. Neither happens
  without these options, nor with a `validation_fraction` on the estimator: every fold then chooses
  on this share of its own training rows, which costs it these rows.
  With a `sample_weight` the held-out rows choose and score with [their weights](parameters.md#weights-of-validation-rows),
  except for a `MasaSurvival`, where all rows with a positive weight count the same.
- **Columns made from targets.** In all these cases a column of `X` must not be made from the
  targets of all rows, such as a mean per category. Make such a column for each fold, from its
  training rows alone, and fit the folds one by one with `cv=[(train, held_out)]`.
- **Rare classes.** Where fewer than ten of the rows that choose the epoch are outside the largest
  class, `cross_fit` and `fit` warn: such a choice is mostly luck. For `cross_fit` a hundred equal
  rows of one group say as much as one. Take fewer folds, or if there is one a larger
  `validation_fraction`, or leave out `restore_best` and `early_stopping_rounds`: all `n_epochs`
  are trained then. The `"auc"` of three or more classes is the mean over the classes, so that of
  a class with one or two rows counts as much as any other, without a warning.
- **Comparing settings.** The best of several `oof_score_` is too good, because it is the best one
  partly by luck: the more settings you try and the fewer rows you have, the more so. This holds
  for a fixed `n_epochs` that you chose by it, too. Score the setting that wins on rows that had
  no part in the choice, or in time order choose by the earlier `fold_scores_` and score by the
  last one.
- **Starting from a fitted model.** The folds are clean only if the `init_model` has not seen the
  rows that they hold out. Fit it on other rows, not on a part of `X`.
- **Several seeds.** `n_ens=3` trains three networks in every fold and predicts their mean.
- **Folds instead of seeds.** Four networks that each hold out other rows predict better than four
  that share one `eval_set`. On 35 public tables with up to 10,000 training rows, the mean of the
  four folds had a test loss 1.1% lower on average, and was better on 26: on 18 of 21 with classes
  and on 8 of 14 with numbers to predict. The networks were the same on both sides, RealMLPs with
  48 epochs and `hidden_sizes` of about `(120, 120, 120)`, and each learned from about as many
  rows. With the usual 256 units it was 1.2%, and 25 tables.
  Narrow networks are enough: four folds of them beat four networks with 256 units and one
  `eval_set` as well, by 0.9% on average and on 25 tables, in 0.6 times the time on one thread of a
  CPU. That gain was on tables with up to 4,000 training rows; on the 20 larger ones both were
  level. On a GPU they may save no time.
  To train the four together in one fit, set `n_ens=4, validation_folds=4, restore_best=True,
  ens_mode="vectorized"`. They [share preprocessing](parameters.md#a-validation-fold-per-member)
  and choose their epochs on the rows they predict in `oof_prediction_`.
- **Rows that belong together.** `groups=` keeps all rows of a person or a device on one side. What that
  changes is told [below](#new-groups).
- **Rows in time order.** Folds from a number, or by `groups=`, also learn from later rows. Take
  [`time_folds`](#folds-in-time-order), which shows as well what to do if you will predict people
  that are not in the table.
- **One model on all rows.** `fitted.estimators_[i].refit(X, y)` trains as many epochs as fold
  `i` chose. Without `restore_best`, `early_stopping_rounds` or `snapshots` no epoch was chosen: use
  `clone(estimator).fit(X, y)`, with `clone` from `sklearn.base`. An `xrfm` needs none of the three:
  its `refit` repeats the settings that it chose. Give either one what `cross_fit`
  got for the fit, such as `sample_weight`, `ple_bins` and `init_model`; `refit` takes no
  `callbacks`.

## New groups

Will you predict shops, regions or people that are not in the table? Then a score on rows drawn at random can be far too
good, because the model knows other rows of the same groups. Compare it with folds of whole groups:

```python
import numpy as np

person = np.arange(len(X)) % 25                 # made up: whose row it is
estimator = MasaClassifier(**params, restore_best=True)
known = cross_fit(estimator, X, y, cv=5).oof_score_
new = cross_fit(estimator, X, y, cv=5, groups=person).oof_score_
```

We trained `TreeMixClassifier` or `TreeMixRegressor` on a part of the groups of 10 public tables, such as states,
weather stations or kinds of products, with up to 3,000 rows, and predicted the others. On four tables the loss for new
groups was 15% to 100% higher than for other rows of the known ones. On the other six it was at most 2% higher.

- **The score.** On these four tables the validation loss of random rows was 10% to 50% lower than the loss for new
  groups. Over all ten it was off by 16% on average, and that of whole groups still by 13%: one draw of a few groups is
  a matter of luck. So hold out every group once, as above. `cross_fit` does not take a `TreeMixClassifier`. Use
  `cross_val_score(TreeMixClassifier(validation_fraction=0.25), X, y, groups=person, cv=GroupKFold(5),
  scoring="neg_log_loss")`, both names from `sklearn.model_selection`.
- **The fit.** Whole groups as validation rows of the fit itself did not make it better: for new groups the loss was
  0.5% higher in the median than with random rows, and lower on two tables, on one of them by 10%.
- **The column that names the group** may stay. Without it the loss for new groups was lower on seven tables, by 4% at
  most, and 5% higher on one. For known groups it was 3% higher on average, on one table 26%.

## Folds in time order

Each fold of `time_folds` holds out the rows of `test_days` days and learns only from rows whose
target was complete before the first of them:

```python
import numpy as np
from masamlp import time_folds

time = np.arange(len(X)) // 5           # made up: one day or date for each row, here 5 rows a day,
known, as_of = time + 2, time.max()     # whose targets are complete two days later
folds = time_folds(time, known=known, as_of=as_of, test_days=7)
estimator = MasaClassifier(**params, validation_fraction=0.2, restore_best=True)
fitted = cross_fit(estimator, X, y, cv=folds)
```

Describe how you will predict:

| What you will do | `known` | `test_days` | `gap` |
|---|---|---|---|
| Train every Sunday, predict the sales of each day of the week | (day of the row) | 7 | 0 |
| Train every day, predict the sales of each of the next 7 days | (day of the row) | 7 | 0 |
| Train every Sunday, predict each morning whether a machine fails within 30 days | 30 days after the row | 7 | 0 |
| Train every day, predict which customers of today leave within 30 days | 30 days after the row | 1 | -1 |

- `known` is the day on which the target of a row is complete, also where the event happened
  sooner. Keep the rows that are not complete yet, or the quick ones would stand for their
  whole day: their `known` is missing (`NaN`, `NaT`), and `y` may be, too.
- Give the target an end if you can: whether an invoice is paid within 30 days, with a `known` 30
  days after the row, not how long it takes. Else one that is never paid ends the folds at its
  day, and without it the scores are too good, because the slowest are missing. Leave out only
  rows of a kind that you will not predict, as those of a shop that closed.
- A target that is complete after `D` days needs a table of at least `2 * D + 2 * test_days`
  days: the last `D` days wait for theirs, and the rows to learn from end `D` days before those
  held out.
- `as_of` is the day of the table, the last one that the targets have seen, also if you train
  later. Rows with a later `known` train no fold, and no fold holds out the days from the first
  of them on.
- `gap` is the number of days between `as_of` and the first one that you predict: 0, the
  default, if that is the next, and -1 if it is `as_of` itself.
- Features may use only what you know when you predict. The forecast that is made on Sunday for
  Friday does not know the sales of Thursday.
- Rows that no fold held out are NaN in `oof_prediction_`. A fold with few rows to learn from
  counts in `oof_score_` like the others, so look at `fold_scores_` as well.
- Where a fold holds out few rows, such as one day of three shops, let them not choose the epoch:
  leave out `restore_best`. Or set a `validation_fraction`, as here. It draws its rows from all
  days that the fold learns from, not from the latest ones. If rows of neighboring days are alike,
  such as those of one customer, they choose too late an epoch. Then leave `n_epochs` as it is and
  set `stop_epoch` to one that was good for the folds before.
- For new rows, prefer the last fold's model to the mean of all, because it learned from the most
  rows. Its `refit` must not learn from rows that are not complete, as the folds did not: with
  `done = known <= as_of` it is `fitted.estimators_[-1].refit(X[done], y[done])`, or without
  `restore_best` `clone(estimator).fit(X[done], y[done])`.
- If the targets of some rows come much later than the others', such as those of one shop, they
  end the folds of all, and a warning names the first such day. Then make the folds and the score
  of that shop on their own: without its rows the score says nothing about it.
- `MasaSurvival` learns from rows that are not complete too, as far as they were watched. How to
  cut them off at the first day of each fold is in [survival.md](survival.md#one-fit-per-fold).

These folds predict people, shops or devices that the model knows from earlier days. If you will
predict others, hold out a part of them as well, and learn from the rest:

```python
person = np.arange(len(X)) % 25                 # made up: whose row it is
new = np.isin(person, np.unique(person)[::5])   # better: a fifth of them drawn at random
folds = [(train[~new[train]], held[new[held]]) for train, held in folds]
fitted = cross_fit(estimator, X, y, cv=folds, groups=person)
```

## Rows beyond the range of training

Prices rise and machines get older: soon the rows to predict hold larger values than any row of the training. A score on
rows drawn at random knows nothing of this. On up to 19 public tables with a number as the target, we took out the rows
with the largest values of one column, at least 15%, trained `TreeMixRegressor` on up to 5,000 of the others, and
predicted those that we took out. Then the same with the smallest values. Their loss (RMSE) against the validation loss:

| The column | Median | Higher than the validation loss |
|---|---|---|
| The one that the target follows most closely | 1.6 times | on all 19 tables, on a quarter of them 3 times or more |
| Another one that the target follows | 1.2 times | on 9 of 10 tables |
| One that says little about the target | 1.1 times | on 13 of 16 tables |

With classes there was no rule: the log loss was lower on 10 of 18 tables and more than 1.5 times as high on 6.

- **The score.** Hold out the training rows with the largest values of the column instead of random ones. That came
  closer, but was still too good: the loss beyond the range was 1.4 times as high in the median.
- **The model.** Nothing that we tried was reliably better than `TreeMixRegressor` as it is: a linear model first and the
  mixture on what it leaves, the network alone without `clip_predictions`, `numeric_scaler="standard"`, or the rows
  with the largest values as validation rows of the fit. Each of them won on some tables and was far worse on others.
  The choice by held-out rows with the largest values went wrong as well, by up to 47%.

So fit again as soon as you have the targets of rows with the new values.

A prediction warns when at least 5% of its rows (and ten) are above the largest or below the smallest value that `fit`
saw in a column of numbers or dates, and so many cannot be chance. It names the column: if the values are a surprise,
look at the unit first, such as cents instead of euros. Rows that belong together, such as several visits of one
person, can lead to it as well. During `fit`, the rows that it holds out and those of `eval_set` do not warn.

## Columns that hold the answer

A score that is too good often comes from a column that was filled in after the answer was known. `fit` looks for three
forms of it in the training rows and names the column:

- The target itself, or the same classes under other names.
- A blank in exactly the rows of one class or in exactly all others. An example is a cancellation date that is blank for
  every customer who stayed and for no one else. With two classes any other value counts like the blank, such as the
  reason "none".
- For a target of numbers, a blank in exactly the rows of its most common value or in exactly all others, such as the
  date of a refund that is blank exactly where the cost is 0. At least 5% of the rows must have that value. This can be
  right, too: the size of the solar panels is blank where a house has none, and the power from them is 0.

For [survival times](survival.md) it looks for these two instead:

- One value, or a blank, in exactly the rows with an event or in exactly those without, such as a cause of death. With
  `CompetingRisks` an event is one of any cause.
- Numbers, dates or durations that never fall as the time in `y` grows, such as the months until the last visit. Your
  own rows can have such a column for a good reason, for example the number of visits planned for each row. `fit` does
  not look for it where `y` comes from `interval_times`. With a start in `y`, it leaves out a column that has one value
  for each start and never falls as the start grows, such as the age at the start.

A blank or value needs 20 rows, with ten on either side of it. A copy of the target needs 30 rows, and so do numbers
that never fall, with ten different values and ten different times. Rows of weight 0 do not count, nor do rows without a
target in `cross_fit`. Nothing is checked with several targets.

It cannot know when a column was filled in. If you will have the value at prediction time, ignore the warning.

`fit` does not see weaker forms: one customer without a cancellation date is enough to hide that column. Nor does it see
the mean of the target per category when a row's own target is part of the mean, as in
`y.groupby(X["city"]).transform("mean")`. Use `TargetEncoder(...).fit_transform(X, y)` of scikit-learn for the training
rows, which takes each mean from other rows, and its `transform` for all others.

## Start from a fitted model

```python
X_other, X_own, y_other, y_own = train_test_split(  # made up: related rows, and your own
    X_train, y_train, test_size=0.3, stratify=y_train, random_state=0)
first = MasaClassifier(**params, validation_fraction=0.2, restore_best=True)
first.fit(X_other, y_other)

slower = {**params, "learning_rate": 0.1 * params["learning_rate"]}
model = MasaClassifier(**slower, restore_best=True)
model.fit(X_own, y_own, eval_set=[(X_valid, y_valid)], init_model=first)
```

The second fit starts from the weights of the first one. It also keeps its scales,
categories, bins, class order and target scale, because the weights depend on them, and with
`gnn` the columns that connect rows. (`MasaSurvival` takes the curve of the new rows instead:
see [survival.md](survival.md#starting-from-a-fitted-model).)
A category that only the second table has is treated as unknown, however many rows it has there.
With `cat_min_count`, it is a rare one in the columns where the first fit had a level for those (see
[columns with many rare values](parameters.md#columns-with-many-rare-values)). Training settings
such as the learning rate, dropout or number of epochs may differ. Compare the result
with a model trained on your own rows alone, and with one trained on both tables at once. Do so on
rows that no part of the first fit has seen: `cross_fit(..., init_model=first)` on a table with rows
that `first` was trained on gives scores that are too good.

## If the training diverges

A learning rate that is too high for the data can make the loss infinite after some good epochs.
With `restore_best` or `early_stopping_rounds` the fit then ends at its best epoch before that and
warns, and the other members of an ensemble go on. `diverged_at_` holds the epoch for each member,
or `None`. The member still counts in the mean, so compare its score in `best_scores_` with those
of the others: an epoch before the end can be a bad one. Without `restore_best` and
`early_stopping_rounds`, with `epoch_selection="ensemble"`, for `ens_mode="vectorized"` in float16
or if no epoch was good, it is a `NonFiniteError`: lower the `learning_rate`, or set `grad_clip`.
In `refit` it is one as well, and a member that diverged in the fit brings a warning there: with
more rows an epoch has more steps, and the best one may come after the end.
After a change, fit again before the `refit`, because its epochs were chosen with the old settings.

## Continue an interrupted fit

```python
model = MasaClassifier(**params, restore_best=True)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], checkpoint_dir="run1")
```

If the machine goes away, run the same lines again. The fit continues after the
last saved epoch and loads members that had finished. With `device="cpu"` it ends at the same
model as a fit that was never interrupted. On an Apple GPU, which `device="auto"` takes on a Mac,
even two uninterrupted fits [can differ](devices.md#reproducibility).

Continuing needs the same data, settings and masamlp version. Otherwise you get an error that
names what differs, instead of the old model. On another kind of device the fit goes on without an error, but with other
dropout masks and rounding.

A custom objective, metric or `batch_transform` is compared too: its code, the
variables it uses and the values it holds. Some of those may change without changing
the training, such as a start time or a list of past scores. Pass their names from
the error, and the fit continues (`["eval_metric"]` skips the whole metric):

```python
from masamlp import make_metric

history = []

def brier(y_true, p):
    history.append(float(np.mean((p - y_true) ** 2)))
    return history[-1]

model = MasaClassifier(**params, eval_metric=make_metric(brier, minimize=True), restore_best=True)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], checkpoint_dir="run2")

# Again, after an interruption. By now the history holds other values.
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], checkpoint_dir="run2",
          checkpoint_ignore=["eval_metric._fn.history"])
```

Not compared: code inside a module that is called by name (`my_losses.focal`),
settings inside another library's object, and the current values of weights that the
objective itself trains (freeze a teacher model inside it with `requires_grad_(False)`,
and its weights are compared). An objective that changes while it trains must keep that
state in `nn.Module` buffers or parameters, because only those are saved. To continue in
the same session, give a new one of these: the interrupted fit has changed the old one.

`refit` and RealPack's `fit` and `refit` accept `checkpoint_dir` too. Saving takes
at most about 5% of the training time, so very short epochs are not all saved.

## Act on every epoch

```python
from time import monotonic

deadline = monotonic() + 3600

def log(info):
    print(info.epoch, info.train_loss, info.evals_result)
    if monotonic() > deadline:
        info.stop()                         # ends the training after this epoch

model = MasaClassifier(**params, restore_best=True)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], callbacks=[log])
```

`info.train_loss` and `info.evals_result` are keyed by ensemble member, and
`info.state_dict(member)` copies a member's current weights. Read them during the
call; what a callback returns is ignored. With `n_ens > 1` in the default `ens_mode="loop"`, the
members are trained one after the other and `info.stop()` ends only one of them: past a deadline
each later one would stop after its first epoch and still count in the mean. There, raise an
exception instead, and go on with the same call and `checkpoint_dir`. A fit that a callback
stopped continues with the same call if it had a `checkpoint_dir`. That also holds when the call
was interrupted later: members stopped before then train on until the callback stops them again.

The deadline above is one for all fits that get this function. In a search, the first of them
would use it up, and every later one would stop after one epoch. Start the clock with each fit
there:

```python
from sklearn.model_selection import GridSearchCV

started = [0.0]

def one_minute(info):
    if info.epoch == 0:
        started[0] = monotonic()
    if monotonic() > started[0] + 60:
        info.stop()

model = MasaClassifier(**params, validation_fraction=0.2, restore_best=True)
search = GridSearchCV(model, {"weight_decay": [0.0, 0.02]}, cv=3, scoring="neg_log_loss")
search.fit(X, y, callbacks=[one_minute])
```

Which epoch such a fit reaches depends on the machine, so its results do not repeat exactly.
