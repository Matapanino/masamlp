# Changelog

## 0.26 (unreleased)

New:

- `MasaSurvival.fit` and `CompetingRisks.fit` now warn when all of the last rows end with an event and that can hardly
  be chance. Either these rows would have been watched as long without it, such as a group that was followed until
  its event, and the table is right. Or rows were watched longer because of their event, as by a register or by a
  visit after the end of the study, and the curves fall to nearly 0 at the end for all rows. We made this fault in 52
  public tables: with 20 to 49 such events it was named in 91% of the cases, with 50 or more always, with less than 10
  never. As they are, one of the tables is named, and none when all rows end by the same rule. See [Events between two
  visits](docs/survival.md#events-between-two-visits).
- `fit` now warns when a column is blank in exactly the rows of one class, or in exactly all others. An example is a
  cancellation date that is blank for every customer who stayed and for no one else. Such a column was often filled in
  after the answer was known. With two classes any value counts like a blank. For a target of numbers only a blank
  counts, and the rows with the most common value take the place of a class if they are at least 5% of all. It needs ten
  rows on each side. None of 102 public tables has such a column, nor has any of 2,790 random parts of them. Your table
  can have one that is right to keep. See
  [Columns that hold the answer](docs/validation.md#columns-that-hold-the-answer).
- `MasaSurvival.fit`, `CompetingRisks.fit` and `cross_fit` with a survival model do the same for the event, such as a
  cause of death that is blank for exactly the rows without one. They also name a column of numbers, dates or durations
  that never falls as the time in `y` grows, such as the months until the last visit. That needs 30 rows and ten
  different values, and exact times.
  None of 52 public survival tables has either, nor has any of about 1,580 random parts of them.

## 0.25 (unreleased)

New:

- `MasaSurvival` learns from events that are only known to lie between two visits, such as a failure found at an
  inspection: `y = interval_times(last_visit_before, first_visit_after)`. On 46 groups of public tables with made-up
  visits, the error of the curves was 0.5% lower than with the middle of the two visits when the gaps were half the
  median time, and 1.3% lower when they were as long as it. See [Events between two
  visits](docs/survival.md#events-between-two-visits).
- A prediction now warns when a column of numbers arrives without any number, as after a join that found nothing. A
  network reads the training median in every such row, so the predictions looked normal and were far worse. The
  warning appears from 20 rows on, if that many blanks in a row cannot be chance, and for validation rows too. Models
  saved before do not have it until you fit them again.
- A prediction now warns when many rows lie beyond the largest or smallest number (or date) of a column in `fit`, as
  after a change of the unit or for later dates. It needs 5% of the rows, at least ten, and more than chance allows,
  and names the column. Validation rows do not warn. `TreeMix` counts the rows of `eval_set` as seen, because its
  refits learned from them. Models saved before do not have it until you fit them again. See [Rows beyond the range of
  training](docs/validation.md#rows-beyond-the-range-of-training).
- `fit` now warns when the targets of the first `eval_set` can hardly be on the scale of the training targets, as
  after `np.log1p` or a scaler on only one of the two, or prices in cents. Such a mistake chooses the epochs by a wrong
  loss. In `TreeMixRegressor` the shares of the models are wrong too, and its refits learn from both scales.
  `MasaSurvival` and `CompetingRisks` compare the observed times, such as days against months. It needs 20 rows in each
  table, two sets of absolute values that hardly overlap, and a typical one three times as large: on 26 public tables
  no ordinary pair was named. So it does not see a change of unit that is small beside the spread of the targets, nor
  `log1p` of a target between 0 and 1, nor days beside years if one table has exact times and the other visits, the
  first of which found a quarter of the events. Later rows of a target that grows slowly stay silent. Another season
  or a much larger shop can differ as much as another unit, and the message says so.

Repaired:

- `MasaSurvival.fit` without validation rows needed more memory the more different event times there were, in a check
  after the training: 1.4 GB for the whole process at 40,000 rows, and far more than that at 200,000. The check now
  looks at 200 of the times. At 200,000 rows a fit of one epoch takes 0.5 GB, of which 0.3 GB are there before it, and
  the check itself a moment. With many members it takes the rows in parts: 0.1 GB for 160 of them.
- What a prediction of `CompetingRisks`, its `score` or its `evaluate` has to say of a table, it says once, no longer
  once per cause.
- `CompetingRisks.fit` failed when the numbers of all causes were negative, and with some of them negative a warning
  about times at which hardly any row was watched could be missing or wrong.

Documentation:

- For tables with two or more category columns of 100 levels or more, the guide shows how to average `TreeMix` with
  CatBoost. That lowered the log loss on all five such public tables, by 1.6% on average. See [With CatBoost, for
  categories with many levels](docs/parameters.md#with-catboost-for-categories-with-many-levels).
- How a single network can [learn from trees](docs/parameters.md#one-network-that-learned-from-trees), for those who can
  only run a network where they predict. With labels that are half the true label and half the out-of-fold prediction of
  CatBoost, the test loss was 3.8% lower on average and lower on all 17 public tables on which trees are better than the
  network. A mixture with trees is still better. Rows without a label lower the loss further, by 3.7% on average with
  twice as many of them as labelled rows, and bring the network about level with CatBoost.
  For classes, made-up rows help where every row has a label: by 2.6% on average, on all 12 public tables.
- How to return a [list of labels that holds the true one](docs/parameters.md#a-list-of-labels-that-holds-the-true-one)
  for 90% of the new rows of every class, instead of a single label.
- For survival times with `"cox"`, a start of observation or `CompetingRisks`: why the middle of two visits is a better
  time for an event than the day on which it was found, and [what the latter costs](docs/survival.md#limits).

## 0.24 (unreleased)

Before you upgrade:

- Models saved before predict as they did. A new fit on a DataFrame or an array gives the inputs of 0.23, except for
  decimals, days and masked cells (below) and, for `gpt` and for categories, columns of `float32` or `float16`. With
  the default scaler and `gpt`, the ranks also change a little in columns of computed decimals, such as `k / 10 +
  0.1`, and beside a repeated number of 8 or more digits. A new fit on a table of polars or Arrow reads its types,
  so its columns of `True` and `False` are categories now.
- A pandas column of `decimal.Decimal` was a category per value and holds numbers now. To keep the categories,
  list it in `categorical_features`, and all your other categorical columns too.
- Dates or durations as a regression target, and labels that mix numbers and text, are errors now. The first were
  trained in the unit of their type, such as nanoseconds.
- With a `sample_weight`, the rows that `validation_fraction`, `validation_folds` and `cross_fit` hold out are now
  scored with their weights. Such a fit can choose other epochs, and `oof_score_` and `fold_scores_` change. Fits
  without weights, and survival models, stay as they are. On 41 public tables with rows drawn unevenly (weights 1
  and 5), a RealMLP that chose its epochs in this way had a test loss 4% lower on average and lower on 38. All of
  that came from rows drawn by their target (8%). Drawn by another column, the average was the same, and the worst
  table had 15% more. To score without weights, split the table yourself and pass `eval_set=[(X_valid, y_valid)]`.
  In `cross_fit`, a metric of your own without a `sample_weight` argument does the same.
- New warnings (below) can appear. If you turn warnings into errors, try this version first.

New:

- [`TreeMixClassifier` and `TreeMixRegressor`](docs/parameters.md#treemixclassifier--treemixregressor) are the
  recipe with trees in one `fit`: a RealMLP, LightGBM and, with up to 10,000 training rows, an `xrfm`, with shares
  chosen on validation rows, and trained again on all rows. Pass an `eval_set`, or let `validation_fraction` draw
  these rows, as `cross_val_score` needs. They take a `sample_weight`. LightGBM is not installed with masaMLP:
  `pip install "masamlp[trees]"`.
- [For two classes, one of them rare](docs/parameters.md#trees-as-the-second-model) (below 10%), the guide advises
  `min_child_weight=1` for LightGBM, and `TreeMixClassifier` sets it by itself. On 8 public tables the test loss
  of LightGBM trained again on all rows was 17% lower on average (0.5% in the median, 75% on the table with 0.2%
  positives), and that of the whole recipe 0.8% (0.1% and 5.2%).
- [The recipe](docs/parameters.md#after-a-refit) with more than 4,000 training rows skips the refit of a network
  that adds little to the trees. On 14 public tables with 15,000 and 37,500 training rows it took 0.74 times as
  long, with the same test loss on average and 0.1% more on the worst. [For numbers](docs/parameters.md#large-tables)
  the settings for large tables halve the time once more.
- The recipe is now measured [with 75,000 and 225,000 training rows](docs/parameters.md#large-tables) too, with these
  settings: on 12 public tables its test loss was 3.6% lower on average than that of the first network (1.6% in
  the median) and 6.7% lower than that of LightGBM and its refit (0.5%, and 0.03% higher on the worst). The
  largest gain over LightGBM, 41% on a table with a rare class, was 8% with the setting above.
- `eval_set=[(X_valid, y_valid, w_valid)]` gives [weights to the validation rows](docs/parameters.md#weights-of-validation-rows).
  They count in the metrics, the best epoch, early stopping, `snapshots` and RealPack.
- A warning when `X`, `y`, the weights or the groups have the same index labels in another order, as after sorting only
  one of them, also if the table was split since. Rows are still matched by position. See "The order of rows" in
  [the guide](docs/parameters.md#preprocessing-and-numeric-embeddings).
- A warning when a column of `X` holds the target itself, or the same classes under other names.
- A warning when TreeMix predicts the whole table of its `eval_set`. It trains on these rows in the end, so a score on
  them is too good.

Fixed:

- A table of polars, or another library with `to_pandas()`, was read as an array without names. A model
  took its columns by position, so another order than in `fit` gave wrong predictions without a message.
  Such a table is now read as the DataFrame it converts to: another order is an error, and its dates are
  numbers. For polars the conversion needs pyarrow. A model fitted before on such a table predicts as it did.
- A model fitted on `float64` and asked with `float32` or `float16`, or the other way round, could give other
  predictions without a message: a repeated value such as 0.1 got another rank from the default scaler, a category
  such as 0.1 was unknown, and `gnn` found no neighbours. [Decimals of a few
  digits](docs/parameters.md#preprocessing-and-numeric-embeddings) are now the same in all of them, also after
  `df.to_numpy()` made `float64` of a table with `float32` and integers.
- Decimals of polars and Arrow were a category per value too. For a pandas column of other numbers as Python
  objects, `fit` warns and names it. As a category, `Decimal("1.50")` is now the 1.5 of an array or a column of
  numbers, where it was unknown.
- A missing label in a list of texts became a class named `nan`. It is now an error, as in a Series.
- A column of dates that comes back as plain numbers, such as the milliseconds of JSON, was read as seconds
  without a message. There is now a warning.
- The masked cells of a NumPy masked array count as missing. The number under the mask was used.
- One row as `X.iloc[3].to_frame().T`, with `pd.NA`, `NaT` or time stamps in object columns, is predicted like
  `X.iloc[[3]]`.
- `random_state` takes integers of NumPy, such as those of `for seed in np.arange(3)`, and `cross_fit` no longer
  changes the seed of the caller if this is an array.
- A dict, a list of records, a single row or a lazy polars table gets an error that says how to make a table of it.

Guide:

- [When weights help](docs/parameters.md#weights-of-validation-rows): if the chance of a row depended on its target,
  not if it depended on a column that the model sees.
- [If you left out rows of the common classes](docs/parameters.md#weights-of-validation-rows), train without weights
  and divide the probabilities by the share of each class that you kept. With one row in five kept, the test loss of
  TreeMix was 2.8% lower on average than with weights (median 1.2%) and lower on 20 of 25 datasets.
- [Labels when rare classes count as much](docs/parameters.md#labels-when-rare-classes-count-as-much): for the
  balanced accuracy and macro F1, choose them from the probabilities of a fit without weights. On 15 public tables
  the balanced accuracy of TreeMix rose from 0.641 to 0.737 and macro F1 from 0.661 to 0.690, without a new fit.
  Training with balanced weights gave 0.729 and 0.633.
- [Labels when one error costs more than another](docs/parameters.md#labels-when-one-error-costs-more-than-another),
  from the same probabilities and a table of costs.
- [A range for each prediction](docs/parameters.md#a-range-for-each-prediction) of a regressor that holds about 90% of
  new rows, in a few lines and with any model: 90.6% on average on 25 public tables. Two more networks can make the
  ranges wider where the target varies more, and shorter elsewhere.
- [The mean of several fits](docs/parameters.md#the-mean-of-several-fits) of `TreeMixClassifier`: what two, four and
  eight gain, and how to tell where it is worth the time. Four had 2.1% less log loss on average on 37 public tables.
- [New groups](docs/validation.md#new-groups): how much too good a score can be if the rows to predict belong to shops or
  regions that are not in the table, and how to measure it.
- When to mark [missing numbers](docs/parameters.md#preprocessing-and-numeric-embeddings) for a network: if they are
  missing because of what they would have been.
- [What to do if the mean absolute error or the RMSLE counts](docs/parameters.md#treemixclassifier--treemixregressor).
- The figures for [large tables](docs/parameters.md#large-tables) now leave out one of the 15 tables, because one
  of its columns gives the target away. The advice is the same.

## 0.23.0 (2026-12-31)

Before you upgrade:

- An `xrfm` with more than 3,750 training rows can choose other settings than in 0.22, so its predictions can
  change. `model_params={"screen_rows": None}` searches as before.

New:

- An [`xrfm`](docs/parameters.md#xrfm--kernel-regression-with-a-learned-metric) with 4,200 to 10,000 training
  rows fits in about half the time on a CPU. From 3,751 rows on it compares the scalers and bandwidths on 2,000
  rows (`screen_rows`), and the rest of the settings on `selection_rows` for the best pair alone. On 52 public
  tables the test loss was the same in the median and at most 2.3% higher.
- With more than 4,000 training rows, [the recipe](docs/parameters.md#after-a-refit) with trees and an `xrfm`
  takes 0.6 times as long: its second search tries one bandwidth, and it is left out where the first `xrfm` gains
  less than 0.5%. On the same tables its loss was 0.1% higher on average and 2.1% on the worst. The guide
  also says how to tell early which tables gain most, and when CatBoost helps beside LightGBM.
- The recipe with trees, without the `xrfm`, is now measured [up to 50,000 rows](docs/parameters.md#large-tables):
  on 15 public tables its test loss was 5.1% lower on average than that of the first network (2.5% in the
  median) and 6.9% lower than that of LightGBM and its refit (0.5%). The guide says what faster settings
  of the network cost there.
- The guide names [a second network](docs/parameters.md#a-second-network) that is a better partner for the
  preset than another seed: narrower, and with ranks of the numbers. On 62 public tables the test loss of
  the mean was 1.6% lower on average (0.1% in the median, lower on 42), and the second fit took 0.56 times as
  long on one CPU core.
- The guide to survival times says when to [average the curves with a Cox
  regression](docs/survival.md#next-to-a-cox-regression): with fewer than 1,000 events. On 39 such public
  tables the score was 0.3% lower than that of four networks alone, and one network with a regression
  was level with four. On 13 tables with more events the mean was 1% worse than the networks.
- `fit` warns in more cases that nothing showed before:
  - No other rows chose the epoch, and the training loss ended near 0, or a survival model orders its
    training rows almost perfectly. On a made-up table with 7.5% positives, such a fit of a preset had a
    log loss of 1.12 on new rows, the same probability for all rows 0.27.
  - Half of the first pair of `eval_set` or more are training rows, and it chooses the epoch, as after
    `eval_set=[(X_train, y_train), (X_valid, y_valid)]`. XGBoost takes the last pair, this library the first.
    If nothing chooses the epoch, `fit` compares the last one with earlier ones on the first pair of other rows.
  - A column holds what looks like numbers, as text, such as `1,234.50`, `12.5%` or `73,4`, and would be
    a category for each value.
  - `predict_survival_function` gets a list of times that is as long as the table and falls somewhere,
    together with an `alive_at` for each row: this mostly means one time for each row.
- With few validation rows of the rarer class, or few events, `fit` no longer advises to leave out
  `restore_best`: on small, unbalanced tables the last epoch can be far worse. It asks for more rows.
- `CalibratedClassifierCV(FrozenEstimator(...))` of scikit-learn takes a `FittedMean` and what `cross_fit`
  returns, so a temperature can follow a refit.
- The guides have a recipe with trees that makes its own splits, notes on pipelines, and how to score
  survival times of rows that are under way.

Fixed:

- Dates and durations as survival times are an error. They were read in the unit of their type, for
  pandas mostly microseconds, so that nobody seemed to have an event within any number of days.
- Sparse tables, an `eval_set=(X_valid, y_valid)` without the list, and columns that differ from those of
  `fit` get an error that says what to change, or which columns.

## 0.22.0 (2026-12-30)

Before you upgrade:

- A classifier that this version saved predicts labels in the type they had in `fit`. If that was
  object, 0.21 gave numbers or strings instead. scikit-learn metrics refuse integers of type object,
  so convert the labels and the predictions first. A model saved by 0.21 loads as before.
- 0.21 cannot load an `xrfm` that this version saves.

New:

- [`FittedMean`](docs/parameters.md#keep-the-first-fit-or-refit) saves fitted classifiers or
  regressors together as one model. It averages their probabilities or predictions with equal
  weights or weights you give it.
- `refit` works for [`xrfm`](docs/parameters.md#xrfm--kernel-regression-with-a-learned-metric): it
  trains a new model on all rows with the settings that the first fit chose, without a new search.
  It was an error before. An `xrfm` saved by an earlier version has to be fitted again first. The
  new entry `settings` of `model_params` fixes these settings by hand.
- The guide to [a mixture with trees](docs/parameters.md#after-a-refit) weighs the refits, trains the
  trees again for more rounds and adds an `xrfm`. On 42 public tables this lowered the test loss by
  another 2.7% on average (0.8% in the median), and on 22 others with 4,200 to 10,000 training rows,
  tried afterwards, by 9.3% (1.9%). Cut to 2,000 rows, these gave 4.7% (0.8%), but the loss was 37%
  higher on one table. For tables of up to 4,000 rows the guide therefore keeps the settings of the first
  `xrfm`, which avoided such a loss in a later test.

Fixed:

- A classifier saves the type of its labels. Integers of another type came back as `int64`, and
  labels above 2**63 beside smaller ones as rounded decimal numbers. For a model saved by 0.21, save
  the fitted original again.

## 0.21.0 (2026-12-29)

Before you upgrade:

- Finish an interrupted fit with a `checkpoint_dir` first: this version does not continue one of
  0.20.
- Models saved by 0.20 load and predict as before. 0.20 reads the classifiers and regressors that
  this version saves, but no `MasaSurvival` or `CompetingRisks`.

Fixed (models saved by earlier versions predict as before):

- A missing label in a target of type object became a class of its own, once per row. It is an
  error now, also in `eval_set`.
- An `eval_set` target with another number of outputs than the training target could give a wrong
  metric. The error names both numbers.
- Integers beyond `2**53` in an object array were rounded where another cell of the column was
  missing, so that one id could take the code of its neighbour.
- A category such as 1234.015625, fitted in a `Float32` column, was unknown in a `float32` or
  `float64` one.
- Durations in nanoseconds keep what is below a microsecond in both NumPy and Arrow columns.
- An Arrow `date32` column with missing dates now works in `fit` and `predict`.
- Overlapping fits in separate threads restore the program's default torch dtype when the
  last fit ends. A fit or `load_model` that starts after the program changed the default during
  another fit works in float32, too, and gives the new default back.
- `refit` after `n_ens` was changed is an error that says so. With a smaller `n_ens` it trained
  the first members only.
- `MasaSurvival.evaluate` with `"survival_nll"` was too high for a network that is far too sure of
  itself: it lost a small hazard that follows a very large one.
- xRFM can fit a table whose only column is a category with every value missing.
- A table without rows is an error that says so.
- A fit with a `checkpoint_dir` went on after the target of a regression or the times of a
  `MasaSurvival` had moved to another unit, with the old scores in its history. It is another fit.
- `sample_weight` and `class_weight` that together leave no row with a weight gave predictions of
  NaN. They are an error, as is an `init_model` of `gpt` that was fitted on one value of the label
  and now gets others, which it could never predict.
- `refit` after `validation_folds` trained full-batch if the first member had, though others had
  not. It does so only if all had.
- `fit` and `load_model` work in float32 also where the program has made float64 the default
  dtype of torch. The fit was a slower one with other results, and `tab_transformer` failed.
- `load_model` leaves the random generators as it found them, and a relative `checkpoint_dir`
  stays the same folder when a callback changes the working directory.
- A pickled `tabr` or `modernnca` no longer holds the training rows encoded for a prediction.
- `RealPackClassifier` refuses a `MasaRegressor`, and `RealPackRegressor` a `MasaClassifier`.

New:

- [RealPack](docs/realpack.md#mixing-epochs) accepts a template with `snapshots`.
  The pack averages the selected members' mixtures of epochs. `refit` repeats each
  mixture on all rows with the same weights.
- [`MasaSurvival(objective="hazard")`](docs/survival.md#several-epochs-of-one-fit) accepts
  `snapshots="cycle"` or a list of epochs: a network mixes the survival curves of several epochs
  of its fit, with weights chosen on the validation rows. In `CompetingRisks` each cause does so.

Changed:

- After a fit with `snapshots`, `refit` trains each member on all given rows and repeats its
  mixture of epochs with the same weights. Set `snapshots=None` on the original fit before
  `refit` for the best epoch alone.
- `fit` warns if it keeps the last epoch though the first metric was more than 5% better on the
  `eval_set` at an earlier one. An `eval_set` alone never chose an epoch: pass `restore_best=True`.
- xRFM searches once where both scalers give the same inputs: tables with only categories fit in
  about half the time, with the same predictions.
- xRFM is faster on tables with more than 256 inputs and many columns of up to 99 categories: 2 to 9
  times on three public tables with 17 to 61 columns of categories. The predictions are the same up
  to rounding.

## 0.20.0 (2026-12-29)

Before you upgrade:

- Finish an interrupted fit with a `checkpoint_dir` first: this version does not continue one of
  0.19. It reads models saved by 0.19, but 0.19 cannot read those saved by it.

New:

- `cat_min_count=20` reads all values of a category column that fewer than 20 rows of `fit` have
  as one level, in columns with more than `onehot_max_categories` values. Values that `fit` never
  saw take that level too, if at least 20 rows of `fit` are in it. The setting is off by default.
  It can help where many rows have a rare value.
  [The guide](docs/parameters.md#columns-with-many-rare-values) has measurements on public tables,
  also against leaving the column out.

## 0.19.0 (2026-12-28)

Before you upgrade:

- `xrfm_params()` now tries both `"standard"` and `"midrank"`. Results can change. On 27
  public tables a fit took 1.15 times as long in total, 0.6 to 1.7 times on one table. With
  both scalers, `model_.search` starts with an extra column giving the scaler index. For the
  old scaler and columns, use `{**xrfm_params(), "numeric_scaler": "standard"}`.

- xRFM stops updating each metric when the held-out error stops falling. `model_.search`
  can have fewer rows. In a few fits, the chosen setting and predictions can change
  even with `numeric_scaler="standard"`.

- `realmlp_params("classification")`, `realmlp_td_params("classification")` and
  `realm_td_params("classification")` now leave label smoothing off, so training with the same
  code can give different predictions. Pass `label_smoothing=0.1` to `MasaClassifier` for the
  old result. The same holds for a `RealPackClassifier` without an `estimator` whose
  `search_space` or `member_params` do not name `label_smoothing`: add it there. The TD presets
  still set 0.1 with `pytabkit_fidelity=True`. On 15 public tables, the TD preset with
  smoothing had 3.8% higher test log loss on average, with little change in error rate.

- Finish an interrupted fit with a `checkpoint_dir` before you upgrade: this version does not
  continue one of 0.18. It reads models saved by 0.18, but 0.18 cannot read those saved by it.

New:

- With `model="xrfm"`, pass `numeric_scaler=("standard", "midrank")` to try both
  on the same held-out rows. The final fit uses the scaler with the lowest error.
  With `n_ens > 1`, the first member chooses the scaler for all members.
- `validation_folds` gives each classifier or regressor in an ensemble its own hold-out
  for choosing epochs, also with `ens_mode="vectorized"`. After `fit`, `validation_folds_`
  shows which rows each member held out and `oof_prediction_` gives their predictions.

## 0.18.0 (2026-12-27)

There was no release of 0.17: everything since 0.16.1 is here.

Before you upgrade:

- This version cannot read a `checkpoint_dir` of an earlier one. Finish an interrupted fit first. A
  script that runs again over the folder of a finished fit needs a new folder, and trains again.
- Earlier versions cannot read models saved by this one. It reads theirs, with the same predictions
  but for four cases. Categories that arrive in another type than in `fit` are now known: 1 for 1.0,
  or 1 for True, and the reverse. A `gpt` reads rows with a category that `fit` did not see, or a
  missing cell in a column that had none, in another way. An ensemble whose members have different
  `k` gives them the same weight. And `amp_predict=True` rounds predictions less, and on a T4,
  P100 or V100 not at all. For the corrected numbers of `sample`, a `gpt` has to be fitted again.
- Models of yours registered as `"gnn"` or `"xrfm"` need another name now, also as `"model"` in the
  `manifest.json` of saved estimators.
- An estimator class of yours must not use the names of new arguments for something else:
  `batch_transform`, `cat_missing`, `ema_debias`, `eval_every`, `objective_params`,
  `param_factors`, `snapshots` and `validation_fraction`. Methods whose name begins with an
  underscore are not for subclasses: some have new arguments, such as `_resolve_metrics` and
  `_member_predictions`.
- The same `random_state` gives other numbers than before: on a CPU at least by rounding, and more
  with the settings under "Results that change". The most common of them are one-hot columns with
  the default scaler, columns of dates, `objective="quantile"`, and `amp="auto"` on a T4, P100 or
  V100.
- `fit` no longer seeds the global generators. If a script draws from `np.random` after a fit, or
  splits with `KFold(shuffle=True)`, and must repeat, seed that yourself.
- New errors: an `objective` that does not fit the number of classes, such as `"binary_logistic"`
  with three; a single name instead of a list as `categorical_features`; `RealPack` with `amp=True`
  on a T4, P100 or V100, which means fp16 there now; and, in your own code,
  `evals_result_["valid_0"]["rmse"]` after `objective="quantile"`, whose metric is `"pinball"` now.
- Where warnings are errors, see "New warnings" below.

New:

- Add `MasaSurvival` for right-censored survival times. It predicts survival curves, median
  and restricted mean times and a risk score, with a hazard that is free in each time interval
  or the Cox partial likelihood. New metrics for it: `"survival_nll"`, `"c_index"` and `"ibs"`,
  also after the fit by `evaluate`, which knows `"ipa"` and the `"auc"` at a time as well. Rows
  may enter late, with a start before their time, and predictions can start from a time at which
  a row is known to be `alive_at`. `n_at_risk` counts the training rows on which a time rests.
  Predictions for times that hardly any of them reached warn, and `fit` does if few or none were
  watched before others entered. The RealMLP presets take `"survival"`. See
  [docs/survival.md](docs/survival.md).
- Add `CompetingRisks` for rows that can end in one of several ways: it trains a `MasaSurvival`
  per cause and puts them together to the probability of each cause by a time (cumulative
  incidence, from cause-specific hazards). `evaluate` gives the Brier score or the AUC at a time
  for each cause.
- `cross_fit(estimator, X, y, cv=5)` fits one estimator per fold, with the rows it holds
  out as `eval_set`, and returns their out-of-fold predictions, the scores of all folds and
  the mean of all estimators. With `validation_fraction` the epochs are chosen on a part of the
  training rows instead, so that no row has a say in its own score. With a number for `cv` and
  the same `y` and `groups`, all classifiers get the same folds, and all regressors do; a blend
  of both kinds passes `cv=fitted.splits_`. `time_folds` makes folds for rows in time order,
  which learn only from targets that were complete before the days that they hold out.
  `fitted.out_of_fold(predict)` gives any other out-of-fold prediction, such as quantiles or
  survival curves. All folds of a `MasaSurvival` get the same `times`.
- Add `snapshots`, which mixes the predictions after several epochs of one fit, such as the
  ends of the cycles of `lr_scheduler="coslog4"`, with weights chosen on the validation rows.
  Registered models, `xrfm`, `MasaSurvival`, `RealPack` and `epoch_selection="ensemble"` do not
  support it.
- `early_stopping_rounds="cycle"` stops after the first cycle of the learning rate that
  brought no better epoch.
- `label_position="any"` in the `model_params` of `gpt` trains the label as one more
  column, read at any position (`p_label_last`), next to a loss on the columns
  (`gen_weight`). The model then predicts `p(y | x)` directly, with Bayes' rule, or with
  both (`read`).
- `exact_numbers=True` in the `model_params` of `gpt` reads a numeric column whose values
  hardly repeat as one quantile bin and the number itself, and shows the network also the
  numbers of a column with few distinct values.
- `MasaRegressor(model="gpt")` works with `label_position="any"`: it predicts a
  distribution over 16 to 64 points of the label and returns its mean.
- `label_position="any"` and `exact_numbers` are experimental. On 30 public tables the loss was 15%
  above that of RealMLP on average, and mixing the two helped no more than further seeds of RealMLP.
- `model="xrfm"` is kernel regression with a learned metric (one dense leaf of xRFM). It is
  solved in closed form instead of trained. Held-out training rows choose its bandwidth,
  ridge, number of rounds and, up to 256 inputs, between a full and a diagonal metric. Its
  least squares fit of classes is turned into probabilities, whose log loss makes the choice
  where 1,000 rows or more are held out. `xrfm_params()` sets the preprocessing it needs.
- A registered model may set `solved = True` and implement `solve(train, generator)`, which
  then takes the place of gradient training.
- `model="gnn"` connects training rows that share a value (a category, a repeated number,
  a pair of columns) and, with `neighbor_heads`, rows that are near each other in a learned
  space. They pass on their targets, less half of what the inner network predicts for them.
  Any model that reads one vector per row and has no loss of its own can be that network. The
  training rows decide which columns connect rows; `key_columns` names some that must or must
  not.
- `fit(..., init_model=fitted)` starts from the weights of a fitted model, such as one
  trained on related rows, and keeps its preprocessing and target scale.
- Add `batch_transform`, a function that changes every training batch (noise, mixup
  and other augmentation).
- Add `param_factors`, which scales the learning rate and weight decay of parameters
  chosen by name, for example to freeze the embeddings.
- `sample(model, n, given=frame)` keeps the cells of `frame`, any columns and with gaps
  anywhere, and draws the rest of each row given them, for example to fill in missing values.
- Add `validation_fraction`, which holds out a share of the training rows for early
  stopping and `restore_best` when `fit` gets no `eval_set`, so that `cross_val_score` and
  `GridSearchCV` work with them.
- `MasaClassifier.fit` accepts class probabilities as targets, an `(n, n_classes)` matrix
  such as the predictions of another model. A one-hot matrix of floats equals hard labels.
- Add `objective_params` to `MasaRegressor`, such as `{"alpha": 0.9}` for
  `objective="quantile"` and `{"delta": 2.0}` for `"huber"`. They are saved with the model.
  An objective given as an instance is not, so a loaded model cannot be refit without it.
- Add the `tabm_params()` preset, the default recipe of the TabM authors.
- `numeric_scaler="midrank"` is `"quantile"` with a fair rank for repeated values. The
  default puts the largest value at 5.2 even if half of the rows have it; here the ends lie
  at 3.3, or nearer to 0 in a table of less than 1,000 rows.
- `num_embedding="ple"` works with `ft_transformer` (as tokens) and `tab_transformer`,
  and no longer fails on a table without numeric columns, with a constant one or with fewer
  rows than bins.
- `cat_missing="category"` gives missing categories a code of their own, so that a category
  first seen at prediction time is not read as a missing one.
- `linear_skip_cols` also works with `realm` and `tabm`.
- Add `ema_debias`, which leaves the initial weights out of the `ema_decay` average.
- Add `eval_every`, which scores the `eval_set` only every so many epochs.
- Add `preserve_output_bias_init` to `tabm`. `False` starts `variant="full"` at the optimum
  of the target, like `"mini"`, which matters for `"poisson"` with large counts. The default
  keeps the official start.
- `eval_metric="logloss"` and `"auc"` also score multiclass fits, instead of raising an
  error. AUC is the mean over the classes in the `eval_set`, each against the rest.
- `eval_metric="multi_logloss"` also scores binary fits, instead of raising an error.
- The networks of a fitted `model="gpt"` have an attribute `n_orders`: predict with fewer
  or more column orders than in `fit`.

New warnings:

- If training overflows repeatedly in float16, `fit` warns how many steps were skipped and
  continues. Try `amp=False`.
- A column of dates as text, such as 2024-01-31, 31.1.2024 or 1/31/24, brings a warning: each
  date is a category there, and the later ones are unknown. The results are the same. Where
  warnings are errors, `fit` now stops.
- `refit` without a `sample_weight` warns if the fit had one: it does not repeat the weights. The
  same holds for `ple_bins`.
- `fit` warns if fewer than ten validation rows, or for classes fewer than ten outside the
  largest one, choose the epoch.
- All warnings name the line of your code, also those that come from inside the training.
- `predict`, and `fit` for its `eval_set`, warn if 20 or more rows have a value in a column of
  categories and `fit` saw none of these, for example `"YES"` for `"yes"`, or only new weeks in
  rows that were split by time.
- `optimizer_fused=True` warns for vectorized members with different learning rates or weight
  decays, where it has no effect.

Results that change without a new argument:

- With `cat_encoding="onehot"` or `"hybrid"` and the default `numeric_scaler="quantile"`, one-hot
  columns keep their values 0 and 1, or -1 and 1. They were ranked like numbers. That made one of
  two categories nearly the same input as an unknown one, and put the other at 5.2.
- `numeric_scaler="standard"` and `"robust"` give 0 for a column that was constant in `fit`,
  whatever it holds later, as the default scaler does: its new values reached the network unscaled.
  `"robust"` divides a column whose quartiles are equal by half of its range, not by 1.
- Rows given as lists keep their booleans, which are categories as in a DataFrame. They were the
  numbers 0 and 1, unknown to a model that was fitted on a DataFrame.
- `amp="auto"` takes bf16 only on GPUs that compute in it. A T4, P100 or V100 emulates it, and most
  models trained more slowly than in float32 that way. There, `tabm`, `ft_transformer`,
  `tab_transformer` and `gpt` now train in fp16, in 0.4 to 0.6 of the time on a T4, and the others
  in float32.
  An explicit `amp=True` took the emulated bf16 there and now takes fp16, and `amp_predict=True`
  predicts in float32 there, with a warning.
- A training that diverges after its best epoch keeps that epoch and warns, with `restore_best` or
  `early_stopping_rounds`. `diverged_at_` holds the epoch at which each member diverged. It was an
  error that also lost the other members. `RealPack` still drops such a member; if fewer than
  `top_k` are left it now warns and takes these. `refit` warns of members that diverged in the fit.
- A function of `sklearn.metrics` as `eval_metric` is maximized if its name ends in `_score`, like
  `roc_auc_score`. Before, a warning said that lower is taken as better, and the worst epoch was
  chosen. One that ends in `_error`, `_loss` or `_deviance` is minimized as before, now without
  the warning.
- `model="gpt"` reads a row without its columns that hold an unseen category, or a missing cell
  where `fit` had none in that column. Until now they were read as empty ones, which no training
  row had. Such rows get other predictions, also from saved models. All others keep theirs.
- `sample` of a `gpt`; a model saved by an earlier version has to be fitted again for the first
  three:
  - Without a `label` it draws the classes as often as the training rows had them, also with
    `class_weight`. With `"balanced"`, a class of 1% came in half of the rows.
  - It draws a number inside its quantile bin as the values of `fit` are spread there, no longer
    evenly, which was far too large on average in the last bin of a skewed column.
  - It keeps every number between the smallest and the largest of its column: new combinations of
    digits could give 1099 in a column that ends at 1000. Predictions read a number outside this
    range as the end of it, no longer as such a combination.
  - Columns of integers with missing cells stay whole numbers, and boolean columns stay boolean.
- A `fit` with a `random_state` leaves the global generators of Python, NumPy and torch as
  it found them. It used to seed them, so every `np.random` draw after a fit repeated, and
  `KFold(shuffle=True)` without a seed made the same folds in every run. Seeds in
  `member_params` no longer reach them either.
- With `random_state=None`, every fit shuffles its minibatches differently, and so does
  every ensemble member of `ens_mode="loop"`. They all used the same order. A member
  whose own `random_state` is set no longer fixes the random numbers of the others.
- A `datetime64` or `timedelta64` column is one number, in seconds, and `NaT` a missing one.
  Until now `categorical_features="auto"` made every time stamp a category, so that all new
  dates were unknown. Such columns come after the other numeric inputs, whose positions
  (`linear_skip_idx`, for example) stay the same. Where the categories were listed, dates
  were numbers already, in a unit that depended on their dtype. Saved models keep reading
  dates as they did. `docs/parameters.md` shows how to add months or weekdays.
- A fit with `objective="quantile"` and no `eval_metric` is scored by its own loss,
  `"pinball"` in `evals_result_`. It was the RMSE, by which early stopping and `restore_best`
  chose the epoch whose quantiles were closest to the mean.
- A category is its value, not the dtype of its column: `1` and `1.0` are the same one.
  A single missing cell turns a column of integers into floats, and every category in it
  was then read as unknown, without a warning. Saved models gain this too. Equal numbers
  that one column holds in several forms (`1` and `1.0`, `0.0` and `-0.0`) now share a
  category in new fits. The same goes for fractions in a nullable `Float32` column. And 1 and 0 are
  read as `True` and `False` in a column that held these in `fit`, and the other way round.
- An object array, such as `df.to_numpy()` of a table with strings, or a list of rows gets
  one dtype per column. Until now all of its columns, also the numbers, became categories.
  DataFrames keep their dtypes, and saved models read such rows as before.
- The log loss of a binary fit (unless `binary_two_logits=True`) keeps the probability away
  from 0 and 1 by the eps of its dtype, as scikit-learn does. In float32 one row costs at
  most 15.9. A row of class 0 predicted as exactly 1 used to cost 27.6, while the same
  mistake on a row of class 1 was scored by its tiny probability. Validation log losses of
  very sure models change, and with them possibly the epoch that early stopping selects.
  Multiclass fits are as before. For float64 probabilities, such as out-of-fold predictions
  that you give to `get_metric("logloss")`, the limit for one row rises from 27.6 to 36.0.
- With `amp_predict=True`, probabilities are computed in float32 from the network's bf16
  outputs. In bf16 every probability above 0.998 was rounded to 1.0, so that one wrong row
  among them could dominate the validation log loss.
- Per-step schedules also advance on batches in which every `sample_weight` is zero.
  They used to fall behind and end the training before they reached their last value.
- Vectorized members that train in several groups or chunks (`ens_chunk_size`, or members
  with different networks) no longer share their dropout masks across them. Such fits give
  other results than before if they use dropout, and so does RealPack with its default
  search space, which has several groups.
- Several metrics with the same name `f` (two functions made by a factory, say) no longer
  share one history, and the first of them selects the epoch instead of the last. The others
  are numbered in `evals_result_`: `f`, `f_2`.
- `selection="greedy"` of RealPack ranked the members by a meaningless number when
  `y_valid` was a one-column table instead of a vector. Such fits select other members now.
- `refit` keeps one optimizer step per epoch where the fit had one because `batch_size`
  was at least the number of rows. The added validation rows used to make a second batch
  and so double the updates up to the chosen epoch. Results of such a `refit` change.
- `predict` and `predict_proba` are the mean of `predict_members` and
  `predict_proba_members`, as documented, also when `member_params` gives the members of an
  ensemble different `k`. A member with a small `k` used to weigh as much as one with a
  large `k`. The greedy selection of RealPack averages in the same way.
- A custom objective gets the rows of one inner member of `tabm`, `realm` and
  `ft_transformer` (`k > 1`) per call. It used to get those of all members at once, so a
  loss that compares the rows of a batch, such as a ranking loss, compared the outputs of
  different members. Losses that treat every row alone change only by rounding, unless they
  count their calls or draw random numbers: there are `k` calls per step now.
- `objective="poisson"` with several targets starts each of them at the logarithm of its own
  mean, as with one target. They all started at a rate of about 1. Such fits give other results.
- `objective="poisson"` pushes a raw output above 30, the log of the largest prediction,
  back down. Its gradient was zero there, so such a row never recovered by itself.
- `modernnca` predicts with `objective="poisson"` and other log links the weighted mean of
  the neighbors' targets. It used to predict the exponential of that mean. Such fits
  change; a saved model still predicts as it did. Objectives with a link or a number of
  outputs that a mean of targets cannot serve raise an error before the training.
- `"accuracy"` and `"balanced_accuracy"` read a binary probability of exactly 0.5 as class
  0, as `predict` does.
- `model="gpt"` splits a column of more than 65,536 categories into three tokens. With two,
  the first one had thousands of values, and every other token paid for its width.
- `model="gpt"` gives a class without weight in `fit` (absent from the rows of an
  `init_model` fit, or with `class_weight` 0) the share of half an average row. It had
  probability zero for every row, whatever the columns said. A class with less weight than
  that gets the same share. `sample` still draws no class without weight.
- Rows without weight no longer change the values that the bias of `model="gpt"` starts from.
- `linear_skip_lr_factor` also applies to a skip given as `linear_skip_idx` in
  `model_params` or in the `backbone_params` of `hierarchical_realmlp`, which trained at
  factor 1.0 whatever the argument said. Where `model_params` or
  `member_params` set an input routing option themselves, they now win over the
  estimator's own argument, which used to replace them silently.
- `num_scaling=False` leaves the learnable scale out with `scale_position="first_layer"`
  too, in `realmlp`, `realm` and the `backbone_params` of `hierarchical_realmlp` and
  `auxiliary_ordinal`. It was built and trained all the same. Saved models load unchanged.
- With `tower_remainder=True` and `zero_init_output=False` the bias of the whole network
  starts at the prior of the target. The dense part added a random bias of its own to it.
  Such fits give other results than before.
- `tower_hidden_sizes` with a single group of all columns in `tower_groups` gives the widths
  of the network. It was ignored in favor of `hidden_sizes`. Saved models load unchanged.
- The data-driven start (`init_mode="std+he5"` or `"std+negud2"`) reads only rows with a
  positive weight. The inputs of a row with weight zero used to set the scale of the first
  weights. Such fits give other results than before.
- The training loss in `verbose` and `EpochInfo.train_loss` is the mean over the batches
  that trained, each counted by its number of rows. Batches left out by `drop_last` or for
  having no weight counted as loss zero.
- Of the entries under "Faster and leaner" and "Fixed", these change results as well: the start of
  a `realm` with `k > 1` on many rows, vectorized members of `ft_transformer` and `tab_transformer`
  (by rounding), `categorical_features` as a mask or with negative positions, `tabm` without numeric
  inputs or with Muon, the training table as `eval_set` of `tabr` and `modernnca`, and two options
  of `auxiliary_ordinal`.

Faster and leaner:

- Faster on a CPU, measured with one thread on a cloud machine: about 10% less time per training
  step for `realmlp` and `resnet`, 17% for `realmlp` with the `mish` activation; prediction takes
  0.7 times as long with `realmlp`, 0.8 with `tabr` and 0.4 with `modernnca`. Adam and AdamW update
  all parameters with one kernel. This changes results by rounding, which a long training can
  amplify into visible differences between single predictions.
- `model="gpt"` draws new rows several times faster.
- `model="gpt"` no longer repeats equal column orders when it predicts: with one column it
  runs the network once per class instead of 8 times, with two twice. Same predictions.
- Without an `eval_set` or callbacks, a fit with `ema_decay` no longer swaps the averaged
  weights in and out every epoch, and the weights of the best epoch stay on the device
  during the fit instead of being copied to the CPU. The results are the same.
- `predict` moves `eval_batch_size` rows at a time to the GPU instead of the whole table.
- On one GPU, the members of a `tabr` or `modernnca` ensemble share one copy of the training
  rows, also after loading the ensemble or moving it to another device. Each
  member had its own there, and the fit kept one more.
- `init_mode="std+he5"` of a `realm` with `k > 1` holds at most about 256 MiB in the
  activations of its layers. It held `k` copies of up to 65,536 rows, about 10 GiB with
  `k=32` and layers of 256 units. Above that limit (there more than 2,048 rows, with `k=8`
  more than 8,192) the start uses a random part of the rows, so such fits give other results
  than before.
- The preprocessing needs about half as much memory on top of the table: `fit` holds one float64
  copy of it instead of two, and predictions work on 100,000 rows at a time.

Fixed:

- A save that is interrupted leaves the old model or the new one. It left a mixture, which could
  load without an error. `save_model` writes its files into a new folder next to `manifest.json`,
  which then names it. While nothing saves or loads, you can delete any `files-...` folders that
  `manifest.json` does not name, left by failed, interrupted or simultaneous saves.
- A name that two columns share raises an error where it is meant to choose one of them, for
  example in `categorical_features`. Text in a column of numbers raises one that names the column.
- `ens_mode="vectorized"` trains `ft_transformer` and `tab_transformer` on a T4 and on Apple GPUs.
  It ended in "LSE is not correctly aligned" or in another error of PyTorch, whose attention
  kernels cannot train several members at once on every GPU. The members now use the plain formula.
- A fit that continues a checkpoint on another device uses the optimizer kernel of that
  device. A checkpoint of another version of masamlp names the two versions in the error, not
  the options that one of them lacks. The folder of a finished fit cannot be used to skip it
  either: the same call in a new folder trains again.
- Vectorized members with different learning rates or weight decays check their optimizer
  settings like all other fits. A misspelled `weight_decay_mode` or a negative rate used to
  train silently.
- Evaluation and prediction that ran out of GPU memory remember the number of rows that
  fitted, instead of failing again in every epoch and every `predict`. Setting another
  `eval_batch_size` starts over.
- In a fit on several devices, Ctrl-C and an error on one device stop the other devices at
  the end of their epoch. They used to train their current member to its end, after Ctrl-C
  even all of their members, in the background.
- A `fit` that fails or is interrupted leaves an estimator that was fitted before as it
  was. It used to keep the old network with the new target scale or class names.
- An `objective` whose number of outputs does not fit the classes is an error, such as
  `"binary_logistic"` with three classes, which never predicted the third one. An
  ordinal loss with one output less than classes works with `MasaRegressor`. A
  `MulticlassSoftmax` object given as `objective` is no longer changed by the fit.
- `n_threads` holds for `predict` too, also after loading a model, and the process gets
  its former number of threads back. A fit used to change it for everything that followed.
- The target of a row with weight zero can be any number with every objective, with
  `target_standardize=False` and as a soft label (a hard class label: any that also occurs
  elsewhere). A placeholder there used to stop the fit.
- `resnet`, `danet` and other models with batch normalization no longer fail when one row
  is left for the last batch of an epoch (4,097 rows with the default batch size). It
  joins the batch before it, in registered models with batch normalization too.
- `candidate_budget` works with a class of one row and with a budget just below the number
  of rows.
- `class_weight={0: 1.0, 1: 5.0}` survives `save_model` and `load_model`. The labels came
  back as strings, which the next fit or `refit` rejected.
- `categorical_features` accepts a boolean mask, negative positions, arrays and `pd.Index`,
  and rejects positions that do not exist. A mask used to be read as the positions 0 and 1,
  and `[-1]` made the last column both a category and a number. One name has to be in a
  list too: `"c"` alone used to work if it had a single letter.
- A category column with only missing values no longer breaks `tabm` with one-hot
  categories, or groups that name it.
- Numbers in nullable columns (`Int64`, `Float64`) may be missing with every supported
  pandas; older versions raised an error.
- `eval_metric="auc"` is `nan`, with one warning, on an `eval_set` with a single class. It
  used to end the fit after its first epoch, even on a set that is only monitored. If the
  epoch is to be selected there, the fit raises an error before it trains.
- `tabm` ignores `num_embedding` on a table without numeric inputs (one-hot columns are
  such inputs), as `TabM.make` has it:
  `variant="full"` gets 3 blocks (it was 2 with `"plr"`, `"pbld"` and the like;
  `n_blocks=2` keeps them), and there and with `official_adapter_init` the first adapters
  start at random signs. Such fits give other results than before. Saved models load
  unchanged.
- `linear_skip_cols` works with a registered model that takes `linear_skip_idx` but no
  `linear_skip_lr_factor`. The default factor 1.0 was passed on and rejected.
- A `tabm` with `first_layer_groups` can be pickled and saved with joblib. Models saved by
  earlier versions load unchanged. With `optimizer="muon"` its first layer is now updated
  by Muon, like that of a `tabm` without groups; AdamW updated it before.
- An `eval_set` that is the training table no longer shows `tabr` and `modernnca` the label
  of the row that they score: each row is left out of its own prediction, as in
  training. `modernnca` could reach an accuracy of 0.99 there on random labels, and early
  stopping believed it. Such fits may stop at another epoch. `predict` does not know its
  training rows; `docs/parameters.md` says what to use instead.
- `modernnca` names `sample_rate` when it leaves a batch of one row without any other row to
  retrieve. That was reported as a loss that is not finite.
- `tabr` fits several regression targets at once.
- `tabr` and `modernnca` keep a copy of `sample_weight`. Writing into a float32 array after
  the fit used to change the predictions.
- `pytabkit_decay` and `preserve_output_bias_init` in the `backbone_params` of
  `auxiliary_ordinal` take effect. They were accepted and ignored.
- With `ens_mode="vectorized"`, every member of a registered model keeps the buffers that it was
  trained with. What the training wrote in place into a buffer with `persistent=False` was kept
  for the first member only, and the others got the last value that `set_schedule_t` wrote into a
  persistent one. A `set_schedule_t` that puts a new tensor there now has its effect: the
  training went on with the old one. If it fills or empties a buffer, or separates two names of
  one tensor, the fit says to use `ens_mode="loop"`.
- In fp16, a batch whose loss overflows no longer ends the fit with "non-finite loss": its
  step was skipped and changes nothing, also not the statistics of batch normalization,
  which the forward pass has already touched. An epoch without any finite loss counts
  as a diverged one. A fit whose steps were all skipped raises an error. It used to return an
  untrained model.

## 0.16.1 (2026-12-23)

Fits without `sample_weight` and `class_weight` give the same results as in 0.16.0.

- The label of a row with weight zero no longer enters the target's mean and scale, the
  range of `clip_predictions` or the counts of `class_weight="balanced"`. A placeholder
  such as -999 there used to spoil a regression fit.
- `tabr` and `modernnca` read `sample_weight` and `class_weight` in retrieval as well, not
  only in the loss. Until now, a row with weight zero still showed its label to its
  neighbors, and `modernnca` could not follow `class_weight` at all.
- `candidate_budget` draws only rows that have a weight.
- Fitted `tabr` and `modernnca` models can be pickled, also through joblib.
- `numeric_scaler="rssc"` maps values beyond 1e154 to its bound, not to the center.

## 0.16.0 (2026-12-23)

Generative classifier:

- `model="gpt"` learns `p(x | y)` with an autoregressive Transformer over the
  columns, in random column orders, and predicts with Bayes' rule. Raw columns
  become tokens (categories, digit groups, quantile bins), with missing as a value.
  `masamlp.generative.sample` draws new rows and `field_log_likelihood` returns each
  column's evidence per class. Preset: `gpt_params()`. See `docs/generative.md`.
- A model can compute its own per-row training loss (`computes_loss = True`).
- Add the `onecycle` schedule.

Fitting:

- `est.refit(X, y)` trains a copy on new rows and stops each member at the epoch
  selected by the original fit, keeping the learning-rate schedule.
- `fit(..., checkpoint_dir=...)` saves progress. The same call continues an
  interrupted fit and gives the same model as an uninterrupted one. If anything
  differs, the error names it; `checkpoint_ignore` skips values that do not matter.
- `restore_best=True` runs the whole schedule and keeps the best epoch. Without it
  or `early_stopping_rounds`, a fit still ends with its last epoch.
- `epoch_selection="ensemble"` stops a vectorized ensemble at the epoch where its
  averaged prediction is best, instead of each member at its own best epoch.
- `fit(..., callbacks=[fn])` calls `fn` after every epoch with the losses, the metric
  history and the weights. `info.stop()` ends the training.
- Evaluation and prediction that run out of GPU memory continue with half the rows at
  a time instead of failing.
- `numeric_missing="indicator"` adds an input that marks imputed numbers.
- A one-hot expansion beyond 2,048 inputs warns and names the alternative.
- `numeric_scaler="standard"` no longer divides some constant columns by a rounding
  error, which blew up any other value at prediction time.
- PLE bins follow their columns when `num_embedding_idx` is not in ascending order.

Column structure:

- `estimate_cols` and `reliability_cols` give the model per-row weighted averages of
  columns that estimate the same quantity, such as target encodings at several
  resolutions.
- `tower_remainder=True` adds RealMLP's dense network to its `tower_groups`, and
  `tower_hidden_sizes` sizes the towers separately.
- `tower_groups` and `first_layer_groups` accept column names.

Ensembles whose members differ:

- `member_params` gives each ensemble member its own learning rate, weight decay,
  label smoothing, stop epoch, seed or `model_params`, in both ensemble modes.
  Vectorized fits group members by network graph (`ens_groups_`), and
  `ens_chunk_size` bounds how many train at once.
- `best_iterations_`, `best_scores_` and `member_evals_results_` report every
  member and are saved with the model. A finished vectorized member's history now
  ends when it stops instead of running on with the longest member.
- `ens_mode="vectorized"` supports `ema_decay`, per-member `grad_clip` and
  explicit `amp=True`.
- `RealPackClassifier` and `RealPackRegressor` search over configurations inside
  one ensemble fit, keep the best members (`top-k` or greedy) and `refit` them on
  all rows as an ordinary estimator. See `docs/realpack.md`.

Optimizers:

- Add `optimizer="muon"` (native `torch.optim.Muon`) and
  `optimizer="schedulefree_adamw"` (`pip install 'masamlp[optimizers]'`).
- Add `optimizer_fused` for fused Adam/AdamW kernels.

Opt-in switches that follow a model's reference implementation (off by default):
`binary_two_logits`, and in `model_params` `official_attention`,
`categorical_bias`, `official_weight_decay`, `official_adapter_init`,
`pytabkit_decay`, `preserve_output_bias_init` and `unknown_category_zero`. Add the
`modernnca_params()` preset.

Changed behaviour:

- ModernNCA with `n_blocks > 0` now encodes each training row once and reuses the
  query embeddings as candidates, as the reference implementation does. Its
  predictions differ from 0.15.0.
- A DataFrame passed to `predict` or as an `eval_set` must have the fitted column
  names in the fitted order. Reordered columns were silently misread before.
- A plain callable metric without a declared direction still minimizes, but now
  warns. Use `make_metric(fn, minimize=...)`.
- Non-finite evaluation predictions raise an error instead of being scored. A
  non-finite score counts as an epoch without improvement, and early stopping
  raises an error if the score was never finite.
- `optimizer="sgd"` with `weight_decay_mode="decoupled"` is an error. PyTorch's SGD
  only has coupled decay, which is what the setting silently used.
- TabR and ModernNCA need `current_batch_indices` when called in training mode from
  your own loop. Without it, every row retrieved itself.
- With data-driven initialization (`init_mode="std+he5"`), a constant input no
  longer gives its units enormous weights.
- `scipy>=1.8` is a required dependency.
- `torch>=2.5` is required. 0.15.0 declared `torch>=2.1`, but every fit failed on
  2.1, which has no `torch.amp.GradScaler`.

Fixes:

- Vectorized ensembles no longer train parameters that a model freezes (GANDALF
  with `learnable_sparsity=False`).
- NumPy booleans and float32 values in `model_params` can be saved.
- `ens_mode="vectorized"` trains a registered model that shares weights between layers.

Speed, with unchanged results except for floating-point rounding. RealMLP and
ResNet fits of 200,000 rows on a T4 take 10-19% less time than with 0.15.0:

- Preprocessing keys each distinct category once instead of once per cell, and
  computes both quartiles of the robust scalers in one pass. Columns mixing
  equal-but-distinct objects (`1`, `True`, `1.0`) keep the per-cell path.
- The quantile scaler sorts each column once. Fitting many columns with repeated
  values, such as one-hot columns, was slow, above all with older NumPy versions.
- Vectorized ensembles score every member in one call for built-in objectives
  and keep best-epoch weights on the training device.
- Scheduled dropout and vectorized ensembles no longer walk the whole model on every
  training step.
- EMA updates use foreach kernels. Fits whose sample weights are all positive, and
  retrieval models, no longer read a value back from the device on every step.
- AUC sorts each class separately.

## 0.15.0 (2026-12-19)

- Add optional `stop_epoch` to limit executed epochs while retaining the original
  `n_epochs` schedule horizon in both loop and vectorized ensemble training;
  existing initialization-only (`n_epochs=0`) fits remain supported.
- Add shared per-step `flat_anneal`, `cos_log_15`, `invsqrtp1e-3` and `sqrt_cos`
  schedules for learning rate, weight decay, label smoothing and RealMLP dropout.
- Preserve NumPy integral constructor settings when saving an estimator.
- Add RealMLP SiLU and `std+negud2` data-driven initialization, including grouped
  and tower layers. Existing defaults and recipes remain unchanged. These
  controls alone do not imply prediction equivalence with pytabkit.
- Keep `get_params` and cloning available for pre-0.15 estimator state
  that lacks the optional stopping count.
- Both ensemble modes now validate the weight-decay schedule. In vectorized
  mode, supported names previously ignored now take effect and unknown
  names raise an error. Epoch counts must be nonnegative integers.

## 0.14.0 (2026-09-07)

- Add opt-in RealMLP `tower_groups`: disjoint whole-feature towers remain
  separated through every hidden layer and sum their readouts with one shared
  output bias. Per-tower widths, data-driven initialization, scheduled dropout,
  optimizer factors, EMA and saved-model round trips are covered by tests;
  dense defaults and `first_layer_groups` retain their existing behavior.
  No accuracy claim is made by this library PR (#31).

## 0.13.0 (2026-09-06)

- Add opt-in TabM full `mixture_alpha`: mix independent-member binary BCE with
  stable BCE of the deployed probability mean. Supports soft targets, sample
  weights, structured views and additive Brier terms. Requires shared batches
  and the built-in binary objective; multiple outer members use loop execution.
  Zero preserves the exact original training path and state layout; inference
  and saved-model predictions retain probability averaging (#29).

## 0.12.0 (2026-09-06)

- Add opt-in `realmlp` `first_layer_groups`: disjoint feature groups restrict the
  first hidden layer, with active-fan-in scaling and matching data-driven
  initialization. Dense defaults retain their RNG and predictions. Group masks,
  weighted training and saved estimator round trips are covered by tests (#27).
- Add opt-in TabM full first-layer feature groups, fixed member feature views,
  and an auxiliary binary Brier term through the existing weighted training-term
  interface. Defaults preserve original initialization, predictions and state
  layout; enabled masks and terms support soft targets and save/load (#26).

## 0.11.0 (2026-09-05)

- WP3 (2026-09-05): register `hierarchical_realmlp`, adding coarse-to-fine,
  zero-initialized numeric residual tables to the existing smooth RealMLP
  embeddings without widening the trunk. Unseen values back off to supported
  parents. Full-table support-dependent shrinkage uses WP2 training terms,
  independently of minibatch frequency; tables and support state survive save/load.
- Add opt-in `auxiliary_ordinal`: two RealMLP branches with explicit parent/excluded
  routing, a shared latent and stable ordinal per-row likelihood via WP2. Separate
  auxiliary target carriers support shuffled controls; binary prediction and
  save/load remain ordinary. Includes routing, zero-weight, falsifier and persistence tests.
- WP2 (2026-09-05): opt-in model `training_terms(batch, raw)` hook with
  trainer-weighted per-row auxiliary losses and separately normalized scalar
  model penalties; zero coefficients preserve the existing training path.
  Registered term state uses existing checkpoint and save/load handling.
- Correct independent TabM member weighting to the mean of separately
  normalized member risks when weight totals differ. Zero-total members
  contribute zero to the fixed-member mean; all-zero batches remain skipped.
- Reject training-term models in vectorized outer ensembles; document the
  research interface, scaling contract, and example in `docs/training-terms.md`.
- **Explicit PLE knots (2026-09-05 WP5)** — `fit(..., ple_bins={name: edges})`
  accepts raw-coordinate edges for every embedded numeric column. Names follow
  numeric routing through preprocessing, converted edges are validated after
  scaling/float32 conversion and persist in the existing saved embedding state.
  Default quantile fitting is unchanged. Supervised knot fitting remains the
  caller's training-boundary responsibility; refits require the mapping again.

## 0.10.0 (2026-09-04)

- **Soft binary targets** — `MasaClassifier.fit` accepts a floating 1-D `y`
  with values in `[0, 1]` and trains the built-in binary objective with
  BCE-with-logits against the probabilities themselves. Hard `{0, 1}` labels
  retain the 0.9.4 path byte-for-byte. Multiclass soft targets remain out of
  scope and raise a direct error.
- **Validation stays hard** — `eval_set` requires hard labels even when the
  training target is soft, so AUC/logloss evaluation, best-epoch selection,
  and early stopping keep their existing semantics.
- **Exact uniform-weight identity** — any positive constant `sample_weight`
  vector is canonicalized to the unweighted path. Non-uniform weights retain
  the normalized `(loss * w).sum() / w.sum()` reduction and stay aligned
  through minibatches and inner/outer ensembles.
- **Constant-weight regression bias fix** — canonicalizing constant weights
  also gives `MasaRegressor` MAE and quantile objectives their unweighted
  NumPy quantiles for `init_bias` (for `y=[1,2,3,4]`, median `2.5` and the
  0.9 quantile `3.7`) instead of the weighted step quantiles `2.0` / `4.0`.
- **Constant-weight compatibility note** — constant `sample_weight` now
  canonicalizes to unweighted; fits with a constant weight vector differ from
  0.9.4 at the 1e-4 level on resnet.
- **Zero-weight minibatches** — a row with weight zero contributes no training
  loss, and an all-zero-weight minibatch is skipped instead of producing a
  divide-by-zero loss.

## 0.9.4 (2026-09-04)

- **`num_embedding_cols` / `num_embedding_idx` on `ft_transformer`** —
  token-model input routing: the listed numeric columns still go through
  `num_embedding` (PLR family) as tokens; every other numeric column becomes
  a plain linear token (`x_j * w_j + b_j`, the FT-Transformer paper's own
  numeric tokenizer) instead of the previous hard `ValueError`. Every
  numeric column still becomes exactly one token either way — no linear
  bypass, since token models have no flat first layer to bypass into.
  `None` (the default) is byte-identical to before
  (`tests/test_transformers.py::test_ft_transformer_num_embedding_idx_none_matches_main_pin`,
  pinned from `main`); naming every numeric column reproduces the unrouted
  PLR tokenizer exactly
  (`test_token_embedding_full_coverage_routing_is_the_unrouted_path`).
  Composes unchanged with the inner-`k` adapter
  (`test_ft_transformer_num_embedding_idx_composes_with_inner_k`).
  `tab_transformer` still rejects the option: its numerics bypass the
  transformer as a flat vector and never become tokens, so there is nothing
  to route between (moved to
  `test_input_routing.py::test_selective_embedding_rejected_for_non_tokenizing_token_model`).
- **Documentation: `eval_batch_size` is the memory-safe mitigation for large
  `k` on `ft_transformer`.** No code change — `predict_transformed`'s
  existing chunking (driven by `eval_batch_size`, default `8192`) already
  reaches every prediction path (the per-epoch eval used by early stopping,
  `predict_proba`/`predict_members`, the vectorized-ensemble eval loop, and
  the multi-GPU sharded predict path) and is a pure memory knob — chunked
  and unchunked predictions are numerically identical to 1e-6
  (`tests/test_ftt_inner_k.py::test_chunked_predict_matches_unchunked_at_k8`
  / `test_chunked_per_epoch_eval_matches_unchunked_at_k8`, plus the XLA:CPU
  CI smoke in `tests/test_xla.py`). This is confirmed as the fix for the
  `mp_k=8` TPU v5e-8 HBM OOM that we measured: the per-epoch
  eval split (4,800 rows) was smaller than the default `eval_batch_size`
  (8,192), so no chunking occurred and the whole split folded `×8` into the
  attention batch dim in one call — lower `eval_batch_size` below the eval
  split size when `k` is large and the device is memory-constrained. See
  `docs/parameters.md`'s `ft_transformer` sizing notes.

## 0.9.3 (2026-09-03)

- **Faithful full TabM** — `model="tabm"` now accepts
  `model_params={"variant": "mini" | "full"}`. Mini preserves the 0.9.2
  predictions byte for byte; full puts official BatchEnsemble `r`/`s`/bias
  parameters on every plain ReLU-MLP linear and uses independent uniformly
  initialized member heads.
- **TabM† PLE-vB** — `num_embedding="ple"` fits quantile boundaries on the
  training rows, stores them with the estimator, and implements the fixed
  piecewise-linear encoding plus zero-initialized projection and linear
  residual. The shared width key is `model_params["d_num_embedding"]`; bin
  count is `model_params["n_bins"]` (default 48).
- **Independent member batches** — `share_training_batches=False` gives each
  inner-ensemble member its own shuffled row stream while keeping labels and
  sample weights aligned. The default remains `True` for compatibility.
- **Documentation correction** — `plr-lite` is a Fourier/periodic embedding,
  not the TabM paper's PLE-based TabM†.

## 0.9.2 (2026-09-03)

- **`model="realm"` — RealM: the RealMLP backbone under TabM-style *full*
  BatchEnsemble.** `k` members share one weight matrix per layer and differ
  only through rank-1 adapters (`r` on the input, `s` on the output), a
  per-member bias and a per-member output head, so diversity is *learned
  jointly* on a shared feature extractor instead of bought with `n_ens`
  independent fits. New module `masamlp/models/realm.py`
  (`BatchEnsembleLinear`, `EnsembleNTPHead`, `RealMNet`), preset
  `masamlp.realm_td_params(task, k=8)`, docs in
  [docs/realm.md](docs/realm.md).
  - Member *i*'s effective weight is `W ⊙ (r_i s_iᵀ)` but is **never
    materialized**: the forward broadcasts the adapters around one shared
    matmul. `k` is a fixed config value, every shape is static, and there is
    no `torch.vmap` and no Python loop over members — one XLA graph per
    batch shape (`tests/test_xla.py::test_realm_traces_one_static_graph_per_step_xla`).
  - Ensembling knobs: `k` (default 8), `member_init` (default `"auto"` —
    TabM's rule: `"normal"` with a numeric embedding, `"signs"` without),
    `adapter_std` (0.5) and `adapter_lr_factor` (1.0, one optimizer group
    for every per-member parameter). Every `realmlp` knob carries over
    unchanged with the same meaning.
  - Members train on the **mean of the per-member losses** through the
    existing `(n, k, out)` flatten path (so every objective, `sample_weight`
    and custom losses work untouched), while the per-epoch metric,
    `predict_proba` and the **single joint** best epoch are all the member
    mean on the prediction scale. EMA and the best-epoch snapshot reach every
    k-shaped tensor with no special casing.
  - `init_mode="std+he5"` walks the trunk on the members flattened into rows
    `(n*k, d)` — one shared weight must be fitted against all member
    representations — and copies the resulting bias to every member.
  - **`realmlp` is untouched.** At `k=1` with `member_init="ones"` RealM is
    bit-identical to `realmlp` at init (same draws, same order, `std+he5`
    included) and, with the adapters frozen, trains bit-identically through
    the full TD recipe (`tests/test_realm.py`).
  - Not carried over, deliberately: `linear_skip_idx` stays a `realmlp`
    option, and `ens_mode="vectorized"` is rejected for `realm` — it already
    vectorizes its inner ensemble, so stacking whole models on top is the
    wrong axis. The outer `n_ens` axis composes in the default loop mode.
- Models may now set `supports_vectorized = False` to opt out of
  `ens_mode="vectorized"` with a message naming the model, instead of
  silently training something else.
- **Fixed** — three trainer settings `ens_mode="vectorized"` silently dropped,
  so a vectorized ensemble trained a different recipe from the loop path it is
  supposed to be a faster copy of (`tests/test_ensemble.py`). The loop path is
  unchanged:
  - **Scheduled dropout was frozen.** `stack_module_state` stacks
    `ScheduledDropout`'s non-persistent `_keep` buffer, and the vmapped forward
    reads only the stacked copies — so `set_schedule_t`, called on the
    meta-device template whose buffers nothing reads, moved nothing and every
    member trained at the initial `1 - p` for the whole run. The hook now runs
    on a live member and its buffers are broadcast into the stacked slices
    (measured: 4 epochs of `dropout=0.4` + `dropout_schedule="flat_cos"` ended
    at keep 0.600 vectorized vs 0.800 in the loop).
  - **`weight_decay_mode` was ignored**, falling through to `_make_optimizer`'s
    own `"decoupled"` default: every vectorized fit built an AdamW. The default
    was affected too — `optimizer="adam"` couples the decay in the loop path and
    decoupled it here.
  - **`label_smoothing_schedule` and `drop_last` were ignored** — the smoothing
    epsilon stayed constant (and an unknown schedule name was not rejected), and
    the short tail batch of each epoch was still trained on.

## 0.9.1 (2026-09-02)

- **Input routing** — two opt-in options on both estimators that say *how*
  individual numeric columns reach the network. Both take column **names**,
  resolved at `fit` against the numeric block the model sees, and both
  default to `None` = the 0.9.0 behaviour, byte for byte
  (`tests/test_input_routing.py`):
  - `num_embedding_cols` — apply `num_embedding` (`"pbld"`, `"plr"`, …) to
    **these numeric columns only**; every other numeric column bypasses the
    embedding and enters the first layer linearly, still under
    `num_scaling`. The flat embedding's layout becomes
    `[embedded | bypassing | categorical]`, each block in ascending column
    order. The motivating case: a numeric block that mixes raw measurements
    (where a periodic embedding buys a flexible 1-D response) with
    target-encoded log-odds columns (already monotone scores, whose linear
    use is the point). Positional form: `num_embedding_idx` in
    `model_params`, a new [shared embedding key](docs/parameters.md).
    Rejected for token models, which have no linear bypass.
  - `linear_skip_cols` + `linear_skip_lr_factor` (`realmlp`) — a linear map
    from those (scaled) numeric columns straight onto the output,
    `raw = trunk(x) + x_skip @ W_skip + b_skip`, in its **own optimizer param
    group** at `linear_skip_lr_factor` (default 1.0) with **zero weight
    decay**. `W_skip`/`b_skip` are zero-initialized, so switching the skip on
    draws no random numbers: every other parameter stays bit-identical and
    the fit starts exactly where it would have. The skip reads the numeric
    input *before* the learnable scaling layer and any numeric embedding, so
    its weights are plain per-unit output coefficients. Positional form:
    `linear_skip_idx` in `model_params`.
  - Column selection runs through registered non-persistent **int64 buffers**
    and `index_select`, so there is no data-dependent shape or host sync on
    the forward path: CPU, CUDA and XLA/TPU all trace one graph per batch
    shape (`tests/test_xla.py::test_input_routing_xla`), and
    `ens_mode="vectorized"` works unchanged.
- **Fix** — `ens_mode="vectorized"` unstacked *every* stacked buffer through
  a strict `load_state_dict` at the end of training, which raises on any
  **non-persistent** buffer (`ScheduledDropout`'s keep probability, and now
  the routing index selectors). Those are copied in place instead.
- `masamlp.models.model_accepts(name, param)` — whether a registered model
  takes `param` in `model_params`; used to reject an estimator-level option
  a model does not implement while naming the option the user actually typed.

## 0.9.0 (2026-09-02)

- **RealMLP-TD fidelity** — several structural differences between masaMLP's
  `realmlp` and pytabkit's `RealMLP_TD_*` are now options, every one of them
  defaulting to the 0.8.0 behaviour, so existing results reproduce
  bit-for-bit (`tests/test_realmlp_fidelity.py`); this is legacy compatibility,
  not proof of complete pytabkit fidelity:
  - `init_mode="std+he5"` — pytabkit's **data-driven layerwise init**: each
    `NTPLinear`'s weight is redrawn and rescaled so its pre-activations have
    unit sample std on a batch of training rows, and its bias is set to minus
    a random Exp(1)-simplex combination of five sampled pre-activations of
    that unit (`he+5`). The trunk is walked in order, so every layer sees the
    activations the re-initialized layers before it actually produce. Models
    declare `needs_data_init` and the estimator supplies a capped random
    subsample (`masamlp.sklearn.DATA_INIT_ROWS`).
  - `zero_init_output=False` — RealMLP-**TD** does not zero its output layer
    (only TD-S does).
  - `scale_position="first_layer"` — TD's `add_front_scale` diagonal gain
    sits on the first hidden layer's *input* (after the numeric embedding),
    not on the raw numerics.
  - `scale_lr_factor` / `first_layer_lr_factor` / `bias_lr_factor` are now
    parameters (were hard-coded 6.0 / 1.0 / 0.1). `first_layer_lr_factor`
    multiplies the first layer's weight **and** bias, as pytabkit does.
  - `realmlp_td_params(task, pytabkit_fidelity=True)` bundles the above with
    `onehot_max_categories=8` and `drop_last=True`.
- **Trainer levers** — `weight_decay_mode` (`"auto"` / `"decoupled"` /
  `"coupled"`), `label_smoothing_schedule` (`"none"` / `"coslog4"` /
  `"flat_cos"`, pytabkit's `ls_eps_sched`; the objective is restored
  afterwards) and `drop_last` (drops each epoch's short tail batch and
  shortens the per-step schedule denominator accordingly).
- **`onehot_max_categories`** is exposed on both estimators — the
  `cat_encoding="hybrid"` threshold was fixed at 9.
- **Correction.** The preset docs claimed pytabkit couples weight decay into
  Adam. It does not: pytabkit's decay is decoupled and lr-scaled
  (`p *= 1 - wd*lr`), which is what `optimizer="adamw"` already did. The
  `weight_decay_mode` lever does not reproduce its squared per-parameter
  factors; the init, output layer, scale position and decay all have
  additional fidelity differences.

## 0.8.0 (2026-07-20)

- **`ft_transformer` inner-`k` ensembling** — TabM-style inner ensembling
  (ADR 0005 §4) on the FT-Transformer: a per-member multiplicative token
  adapter `(k, 1, d)` after `TokenEmbedding`, the members folded into the
  batch dim through the *shared* attention (a batched forward, not a
  `torch.func.vmap` over `k` modules — so it works where
  `ens_mode="vectorized"` cannot, on attention archs), then a per-member
  `EnsembleHead`. `k=1` (the default) builds the exact legacy module tree, so
  0.5.0+ FT-Transformer checkpoints keep loading and every existing result is
  byte-unchanged; `k>1` returns the `(n, k, out)` inner-ensemble contract
  (0.6.0) and composes with the outer seed ensemble `n_ens`. Compute is
  `~k×` (attention included); docs recommend `k=4–8`. Pairs with
  `num_embedding="plr-lite"` (the paper's TabM†). Measurement-gated per
  ADR 0005 §7: on a large imbalanced tabular task (690k rows, 7-fold,
  prior-free balanced logloss) inner-`k=4` improved a single FT-Transformer
  by **−0.00038 nat (6/7 folds)** — a real gain, though an independent seed
  ensemble (`n_ens`) remained the stronger variance reducer there.

## 0.7.0 (2026-07-16)

- **`predict_members` / `predict_proba_members`** — per-member predictions
  for ensembles (the API pre-decided in ADR 0005 §6, on the existing
  `transform_members` hook; the averaged `predict` path is unchanged).
  `MasaRegressor.predict_members(X)` returns `(n, m)` (`(n, m, n_targets)`
  for multi-output) and `MasaClassifier.predict_proba_members(X)` returns
  `(n, m, n_classes)`, where `m = n_ens · k` counts outer seed-ensemble
  members × weight-shared inner members (`tabm`; `k = 1` elsewhere),
  ordered outer-major. Members are on the prediction scale — probabilities
  for classification, the original target scale for regression — and the
  mean over the member axis reproduces `predict` / `predict_proba` (with
  `clip_predictions=True` each member is clipped individually, so the
  equality holds where clipping does not bind). Works after
  `save_model`/`load_model`, in every `ens_mode`, and with non-identity
  prediction transforms (e.g. Poisson's `exp`).

## 0.6.0 (2026-07-16)

TabM, and inner ensembling as a model contract (design: ADR 0005).

- **New architecture: `tabm`** — TabM (Gorishniy et al. 2024,
  arXiv:2410.24210): a parameter-efficient deep ensemble where `k` members
  share one MLP backbone and diverge via per-member embedding adapters and
  output heads (the TabM-mini structure; naive per-layer BatchEnsemble
  measured worse than a single model on synthetic and was rejected).
  Defaults follow the paper (`k=32`, `d=512`, `n_blocks=3`); pairs with
  `num_embedding="plr-lite"` (the paper's TabM†).
- **The `(n, k, out)` inner-ensemble contract.** Any model — including
  third-party ones registered via `register_model` — may return per-member
  raw outputs; the trainer flattens members into rows for the loss
  (`core.trainer.weighted_loss`) and `apply_transform` averages members on
  the prediction scale (probability averaging). Consequences: every
  objective — binary, multiclass, regression, Poisson, quantile, **and
  customs** — trains inner ensembles unchanged (objectives never see a
  member dim); `sample_weight` semantics stay exact (weight 3 ≡ the row
  duplicated 3×, tested); prediction after `load_model` still needs only
  the stored transform name. Multiclass TabM predictions are unchanged by
  the refactor (member-wise softmax then mean ≡ the previous in-model
  logsumexp averaging).
- `n_ens` composes with the inner axis — `n_ens=m` × `k` gives `m·k`
  members with a two-stage mean, in every `ens_mode` including
  `"vectorized"`. Inner-`k` early stopping monitors the ensemble-average
  metric: per-member best-epoch restoration is ill-defined on shared
  weights (a documented asymmetry with `n_ens`).

## 0.5.0 (2026-07-13)

TPU optimization round 2 (follow-ups from the 0.4.0 verification; design:
ADR 0003/0004, measurements: docs/verdicts/).

- **`xla_fuse_steps`** — fuse K optimizer steps into one XLA program
  (default 1 = the 0.4.0 one-barrier-per-step behavior). Measured verdict
  (TPU v5e): the default stays 1 — fusing buys ~20% steady-state per-step
  overhead but XLA compile time grows super-linearly with the fused graph
  and dominates at realistic fit lengths; shipped as a documented escape
  hatch for very long fits. `torch_xla.experimental.scan` (the in-graph
  loop that would amortize compilation) is blocked on torch_xla 2.8 —
  `torch.func.grad` fails inside the scan body. Deterministic per K; a
  different K gives training-time device RNG (dropout, retrieval sampling)
  a different — equally random — stream, like changing `batch_size` does.
  RNG-free training is K-invariant. No effect on non-XLA devices.
- **`amp_predict`** — opt-in bf16 autocast for evaluation and prediction
  (training `amp` has never covered them). XLA/TPU, bf16-capable CUDA, and
  CPU; fp16 never. Retrieval models key their eval-encoding cache by the
  ambient autocast dtype so alternating fp32/bf16 predicts stay correct,
  and ModernNCA's streamed eval softmax now accumulates in fp32 (a no-op
  for the default fp32 path). Verified on TPU v5e: rmse-equivalent on all
  six benchmark models; speed-neutral (fp32 prediction is already fast) —
  a memory/marginal knob, not a speedup.
- **TabR TPU eval search: cross-chunk fusion restored on large corpora.**
  Models now declare `xla_eval_sync_chunks`: TabR fuses 8 eval chunks per
  XLA graph barrier when its corpus holds ≥100k candidates — measured on
  TPU v5e at 345k rows: predict 86.1s → **48.4s (−44%)**, identical
  predictions, no OOM (recovering the fusion the 0.4.0 per-chunk barrier
  — added for ModernNCA's HBM safety — had cost it). Small corpora keep
  per-chunk barriers (the fused mega-graph measured slower there);
  ModernNCA is pinned at 1.
- **ADR 0004:** no in-library TPU multi-device path (xmp.spawn rejected);
  the `TPU_VISIBLE_CHIPS` one-process-per-chip recipe remains the
  full-board story until TorchTPU is public.
- Benchmarks: step-fusion sweep/parity modes, bf16-predict matrix,
  tab_transformer TPU profile, a torch_xla `scan` step-loop prototype, and
  a masamlp-free openxla-backend inaccuracy repro for the upstream report.
- **Docs:** Colab TPU (v5e-1) verified end to end — the runtime preinstalls
  torch/torch_xla, so `pip install masamlp` suffices there. devices.md
  documents that torch_xla 2.9 dropped TPU fp32 matmuls to one-pass bf16 by
  default (0.4.0's bitwise TPU↔CPU prediction parity was a 2.8 artifact)
  and the `torch_xla.backends.set_mat_mul_precision` recipe — which must
  run before the first fit in the process — plus a TPU batch/lr tuning
  note.

## 0.4.0 (2026-07-11)

- **TPU / XLA support (experimental).** `device="tpu"` / `"xla"` /
  `"xla:N"` via `torch_xla` (lazily imported; not a dependency —
  torch↔torch_xla versions are strictly paired, see docs/devices.md).
  `device="auto"` prefers a detected TPU. bf16 autocast under
  `amp="auto"`; training runs in lazy-tensor mode with one graph barrier
  per optimizer step; all ten models train, predict, and round-trip
  through `save_model`/`load_model` (bitwise CPU-load parity measured on
  a Kaggle TPU VM v5e-8). `ens_mode="vectorized"` and `compile=True` are
  refused on XLA (the openxla backend trained inaccurately in
  verification). CI runs the XLA suite on the PJRT CPU backend. Design:
  ADR 0002/0003; measurements: docs/verdicts/2026-07-10-tpu-report.md.
- **Per-model AMP policies are now device-aware.** `amp_auto` may map
  device types to policies; the retrieval models' KI-010 fp32 opt-out is
  CUDA-only — on TPUs bf16 trained them moderately faster (ModernNCA −28%,
  TabR@345k −9%) at equivalent rmse. Prediction is amp-independent.
- **Cross-version note:** the tabr exclusion mask and ModernNCA candidate
  sampling were rewritten to static-shape forms (required for XLA, also
  removes a host sync on CUDA), and `save_model` now normalizes state
  dicts to CPU tensors. Same-seed results may differ at ulp level from
  0.3.x; ModernNCA's candidate-sampling RNG stream changed.
- **Parameter reference (`docs/parameters.md`).** Complete documentation of
  every estimator constructor parameter and every architecture's
  `model_params` (depth/width/dropout knobs, defaults, sizing notes with
  sources), plus the shared embedding keys. The README gains a
  "Key parameters" summary table. Kept in sync with the code by
  `tests/test_docs_parameters.py` (signature inspection).
- **Friendlier `model_params` errors.** Unknown keys now raise a
  `ValueError` listing the model's valid keys and the shared embedding keys
  (previously a bare `TypeError` from the constructor). Builders accepting
  `**kwargs` are exempt.

## 0.3.0 (2026-07-03)

Speed release: retrieval-model inference cost, per-model AMP policy, and
multi-GPU ensemble training.

- **Multi-GPU ensemble-member sharding.** With `device="auto"` (or the
  index-less `"cuda"`), more than one CUDA device, and `n_ens > 1`, ensemble
  members are distributed round-robin across all GPUs and trained
  concurrently (one worker thread per device). Prediction after a sharded
  fit runs on the members' resident devices. Opt out with an explicit
  device (`device="cuda:0"`). Loop-mode only; `ens_mode="vectorized"`
  stays single-device. Reproducible for a fixed GPU topology
  (`docs/devices.md`).
- **TabR inference-time key caching + chunked retrieval (KI-008).** In eval
  mode candidate keys are computed once per predict pass and reused across
  query batches, and the top-k search is streamed over
  `candidate_chunk_size` blocks — peak memory B x chunk instead of the
  B x N distance matrix (~11 GB at 345k rows before).
- **ModernNCA chunked eval scoring.** The soft-nearest-neighbor aggregation
  streams over the corpus with a numerically stable running softmax and a
  cached encoded corpus, fixing an 8.4 GiB eval OOM at 345k rows
  (`candidate_chunk_size` constructor kwarg, default 8192).
- **Per-model `amp="auto"` policy (KI-010).** Models can qualify the auto
  policy via a class attribute: `amp_auto = False` opts out entirely — the
  retrieval models do (autocast made TabR ~2x slower on T4 and fp16
  distances lose accuracy) — and `amp_auto = "bf16"` accepts bf16 but not
  fp16, as `ft_transformer` does (fp16 measured slower and less accurate on
  T4: fit 19.4s -> 24.7s, rmse 0.296 -> 0.345 at 30k rows; bf16 GPUs keep
  AMP). Explicit `amp=True` still forces AMP.
- **`eval_batch_size`** is now an estimator parameter (was a fixed 8192),
  used by both the per-epoch eval loop and `predict`.
- Early-stopping snapshots no longer CPU-copy static retrieval corpus
  buffers on every improvement (hundreds of MB at scale).

## 0.2.0 (2026-07-03)

Follow-up from running the models of 0.1.0 on a large, imbalanced classification
task.

- **DANet stability fix.** `danet` could diverge to a non-finite training
  trajectory and crash inside `entmax15` (`gather(-1)` IndexError / CUDA
  device-side assert) at real-data scale. Root cause: feeding DANet's raw
  `mask_weight` parameter through entmax's `sqrt`, whose gradient is infinite
  at the support boundary and poisoned the parameter to NaN. `entmax15` now
  uses a gradient-bounded `sqrt` (no more NaN genesis) and clamps `k_star >= 1`
  (a non-finite input degrades to a clean non-finite-loss error instead of a
  hard crash). Also hardens `gandalf`, which shares `entmax15`.
- **`ema_decay`** — exponential moving average (Polyak averaging) of the model
  parameters on both estimators. When set (e.g. `0.999`), per-epoch
  evaluation, early-stopping best-epoch selection, and the final fitted
  weights all use the EMA copy. Not supported with `ens_mode="vectorized"`.
- **`candidate_budget`** — bounds the retrieval corpus of `tabr`/`modernnca`
  (and the aligned training rows, keeping per-row self-exclusion valid) with a
  seeded, class-stratified subsample. Fixes `modernnca` OOM and `tabr`
  superlinear scaling on large data; a no-op for non-retrieval models.
- **Vectorized-ensemble guardrail.** `ens_mode="vectorized"` with a BatchNorm
  or retrieval model now raises a model-named error *before* training starts
  (previously only deep in the fit), and the limitation is documented on the
  estimator.
- Docs: note that early stopping should monitor a probability-quality metric
  (`logloss`/`multi_logloss`) rather than a discrete task metric on imbalanced
  data (`docs/known_issues.md`).

## 0.1.0 (2026-07-02)

Initial release.

- `MasaRegressor` / `MasaClassifier` sklearn-compatible estimators with
  `fit(X, y, sample_weight=..., eval_set=...)`, early stopping on any metric,
  and directory-format save/load.
- Models: `resnet` and `ft_transformer` (Gorishniy et al. 2021), `realmlp`
  (Holzmüller et al. 2024, TD-S architecture with the full training recipe
  in `masamlp.realmlp_params`), `tab_transformer` (Huang et al. 2020),
  `danet` (Chen et al. AAAI 2022), `tabr` (retrieval-augmented, Gorishniy
  et al. 2023), `modernnca` (Ye et al. 2024, soft-nearest-neighbor),
  `gandalf` (Joseph & Raj 2022, GFLU with t-softmax feature masks),
  `grn` (stacked TFT Gated Residual Networks), and `lnn` (experimental
  CfC-based liquid network for static tabular data), plus a
  `register_model` hook for custom architectures (token-based models via
  `embedding_kind = "tokens"`).
- `n_ens` seed ensembling on both estimators (pytabkit semantics: members
  seeded `random_state + i`, predictions averaged on the transformed scale);
  save/load stores all members. `ens_mode="vectorized"` trains all members
  in one vmapped forward/backward (torch.func) for BatchNorm-free models,
  with per-member best-epoch tracking.
- Full RealMLP-TD recipe via `masamlp.realmlp_td_params(task)`: parametric
  activations (`act_lr_factor`), flat_cos-scheduled dropout and weight decay
  (`weight_decay_schedule`, zero decay on biases), PBLD embedding lr factor,
  and `cat_encoding="hybrid"` (one-hot up to 9 categories, embeddings of
  size 8 above).
- RealMLP insights as composable estimator options: `numeric_scaler="rssc"`,
  `cat_encoding="onehot"`, numeric embedding zoo
  (`num_embedding="pbld"/"plr"/"pl"/"periodic"`), learnable input scaling
  (`num_scaling`), `lr_scheduler="coslog4"` with per-group learning-rate
  factors, `optimizer_betas`, and regression `clip_predictions`.
- Objective plugin system: per-sample torch losses with a uniform
  sample-weight contract; built-ins for regression (squared error, MAE,
  Huber, quantile, Poisson) and classification (binary logistic, multiclass
  softmax, both with label smoothing).
- Metric plugin system ported from repleafgbm (`get_metric` / `make_metric`).
- Built-in preprocessing: quantile/standard/robust numeric scaling, median
  imputation, categorical index encoding with embeddings.
- Device support: CPU, CUDA (bf16 AMP, optional `torch.compile`), and MPS,
  behind `device="auto"`. Verified on Colab T4 (docs/verdicts/).
- DANet made GPU-practical (KI-009): the grouped 1x1 conv is computed as a
  batched einsum over the same parameters and GhostBatchNorm's training
  path is fused — 50x on T4, 14x on CPU, bit-for-bit state_dict compatible.
