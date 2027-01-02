# masaMLP

![CI](https://github.com/Matapanino/masamlp/actions/workflows/ci.yml/badge.svg)
![PyPI](https://img.shields.io/pypi/v/masamlp.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

PyTorch models for tables with a scikit-learn API: RealMLP, TabM, FT-Transformer, TabR,
ModernNCA, a generative GPT-style classifier and more, behind the same `fit` and `predict`.
Sample weights, a loss or metrics of your own, and early stopping on any metric work with them.

- **Input:** a DataFrame or an array with numbers, categories, dates and missing cells. `fit`
  scales and encodes them. The training rows have to fit into the memory of the device.
- **Target:** two or more classes, one or several numbers, or survival times.
- **Compared with gradient boosting:** train both. On 42 public tables with up to 10,000 training rows,
  RealMLP had the lower test loss on 22 and LightGBM on 20, both with fixed settings. [A mixture of the
  two](#next-steps) was better than the one with the lower validation loss on 34.

> **Status: alpha.** Built with heavy use of [Claude Code](https://claude.com/claude-code). A
> sibling of [repleafgbm](https://github.com/Matapanino/repleafgbm), with the same API philosophy.

## Install

```bash
pip install masamlp        # Python 3.10 or newer; brings torch, pandas and scikit-learn
pip install "masamlp[trees]"        # with LightGBM, for the mixture with trees below
```

## The first model

The examples on this page run from top to bottom, in one session.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from masamlp import MasaClassifier, realmlp_td_params

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

params = realmlp_td_params("classification")
model = MasaClassifier(**params, validation_fraction=0.2, restore_best=True)
model.fit(X_train, y_train)
print(log_loss(y_test, model.predict_proba(X_test)))
final = model.refit(X, y)          # a new model from all rows, trained up to the best epoch.
                                   # It has seen X_test too: no row is left to score it
final.save_model("my_model")       # a folder; loading it runs no pickled code
final = MasaClassifier.load_model("my_model")
```

- **The recipe.** `realmlp_td_params` follows the RealMLP paper: preprocessing, learning rate
  and its schedule, 256 epochs. One difference: the paper smooths the labels by 0.1, and the preset
  [does not](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#probabilities-for-a-log-loss).
  For numbers as the target, take `MasaRegressor(**realmlp_td_params("regression"), ...)`.
- **The validation rows.** `validation_fraction` holds out a share of the training rows, drawn at
  random, and `restore_best` keeps the epoch with the best log loss on them. If rows belong
  together, such as those of one person, or are in time order, leave out `validation_fraction`, keep
  `restore_best=True` and pass `eval_set=[(X_valid, y_valid)]` to `fit`. Judge the model on other
  rows, because these chose the epoch.
- **The refit** has seen more rows, and mostly predicts a little better than the first fit, but not on
  every table. [The mean of both](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#keep-the-first-fit-or-refit) is safer than either.
  To see which is best on your table, refit on `X_train` and score on `X_test`.
- **Without `restore_best`,** `early_stopping_rounds` or `snapshots`, `fit` keeps the last epoch, also
  if it gets an `eval_set`. If the last epoch is overfitted, its probabilities can be much worse than
  those of the best one, and worse than the same probability for all rows. `fit` warns if it sees this
  in an `eval_set`, or without one if the training loss of a classifier ended near 0.
- **Time** grows with rows × epochs. For a first look at tens of thousands of rows take [32 epochs and larger
  batches](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#large-tables).
  Nothing is printed unless you ask: `verbose=8` does so after every 8th epoch.
- **Columns of text** are read as categories, without any encoding on your side. That includes numbers
  that `read_csv` left as text, such as `1,234`: read them with `thousands=","`, or every amount is a
  category of its own.
- **Dates** come out of `read_csv` as text, and as text every new date is an unknown category.
  [Convert them](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#preprocessing-and-numeric-embeddings) with `pd.to_datetime`, and
  `dayfirst=True` if the day comes first.

## Next steps

**Mix the network with trees**:

```python
from masamlp import TreeMixClassifier        # or TreeMixRegressor

mix = TreeMixClassifier(validation_fraction=0.25).fit(X_train, y_train)
print(log_loss(y_test, mix.predict_proba(X_test)), mix.weights_)
```

This is the first fit with `snapshots`, LightGBM and, with up to 10,000 training rows, an `xrfm`. A
quarter of the rows, drawn at random, choose their shares, then the models are trained again on all rows. If rows
belong together, give your own: `TreeMixClassifier().fit(X_fit, y_fit, eval_set=[(X_valid, y_valid)])`. [What it does and its
settings](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#treemixclassifier--treemixregressor).

- On 42 public tables the network, the trees and their refits had a test loss 6.4% lower on average than the
  first fit alone (3.7% in the median), and on 22 other tables, tried afterwards, 8.3% lower (6.5%). These had up to
  10,000 training rows. On 14 tables with [15,000 and 37,500](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#large-tables)
  it was 5.0% lower (2.4%). With more than 50,000 rows give the network [faster
  settings](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#large-tables): on 12 tables with 75,000 and
  225,000 training rows the loss was then 3.6% lower (1.6%).
- With the `xrfm`: 8.5% lower on the 42 (3.8%) and 16.0% on the 22 (7.6%), or 8.5% without the three best of
  these. With more than 4,000 rows its two fits take longer than the rest together. `xrfm=False` leaves it out.
- To correct its probabilities with [a temperature](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#probabilities-for-a-log-loss),
  set rows aside before the fit.

The table goes roughly from cheap to expensive. Each figure is for that step alone.

| Step | Cost | What to expect |
|---|---|---|
| [Several epochs of one fit](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#several-epochs-of-one-fit): `snapshots="cycle"` | No extra training. Set it before the fit: it averages the predictions after several epochs. `refit` repeats this mixture on all rows. | Better than the best epoch alone on 25 of 27 public tables with up to 10,000 training rows. The test loss was 2.2% lower on average, 0.8% in the median. For the mean of three networks it was 1.3% and 0.5%. A refit with the mixture beat one to the best epoch on 41 of 42 tables, with a loss 3.9% lower on average. |
| [Trees beside the network](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#trees-as-the-second-model): one RealMLP and LightGBM, with the share chosen on validation rows | 4% of the time of a second RealMLP, on one CPU core | Better than two RealMLPs on 33 of 42 public tables with up to 10,000 training rows. The test loss was 2.2% lower on average and 0.7% in the median. With fewer than 3,000 training rows it is less certain: most of the gain on those nine tables came from two, and the worst was 7% worse. With time to spare, `xrfm` in place of the trees: 2.9% lower on average, better on 37 of the 42. |
| [Average the first fit with its refit](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#keep-the-first-fit-or-refit) | One more training, on all rows | With `snapshots`, better than the first fit alone on 41 of 42 public tables with up to 10,000 training rows. The test loss was 3.1% lower on average and 1.6% in the median. The refit alone was better than the first fit on 30, and up to 15% worse. |
| [`xrfm`](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#xrfm--kernel-regression-with-a-learned-metric) as the third model beside two seeds, up to 10,000 rows | On one CPU core and with the longer search of version 0.18, about as long as a third RealMLP on the median table, 1.5 times in total and 10 times on the slowest | With equal weights, two RealMLPs and `xrfm` beat three RealMLPs on 21 of 27 public tables. Test loss was 2.1% lower on average and 10% higher on the worst table. Choose its weight on validation rows. Beside trees too: with 3,000 training rows, two RealMLPs, LightGBM and `xrfm` beat three RealMLPs and LightGBM on 20 of 22 other tables, with a loss 4.4% lower on average, 1.1% in the median and 1.7% without the three best tables. What it adds [to a network, trees and their refits](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#after-a-refit) differs: with 4,200 to 10,000 training rows 8.4% on average on these 22 tables (1.5% in the median) and 0.9% on 28 others (0.2%). |
| Several seeds: `n_ens=4` | 4 times the training | The mean of four networks that share their validation rows. Two networks were better than one on all of 42 public tables, with a test loss 1.4% lower on average and 0.8% in the median. Four networks of 64 epochs were better than two on 34, by 1.8% and 0.7%. For two networks, [a narrower one that reads ranks](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#a-second-network) is a better partner than another seed: on 42 of 62 tables, by 1.6% on average but only 0.1% in the median, in 0.56 times the time on one CPU core. |
| Four folds instead: [`cross_fit(..., cv=4)`](#cross-validation) | 4 times the training, but no rows set aside for validation | The mean of four networks that each hold out other rows. Better than four seeds with one validation set on 26 of 35 public tables with up to 10,000 training rows, for narrow networks with 48 epochs. The test loss was 1.1% lower on average. |
| [RealPack](#realpack-search-and-ensemble-in-one-fit): try 16 settings, keep the best 4 | 16 networks. With the default of 32 epochs they take twice the epochs of the first model, with the 64 measured here four times | With 64 epochs for each network, better than 4 seeds on 23 of 25 public classification tables with up to 10,000 training rows, in 4.5 times their time. The test log loss was 2.6% lower on average, 1.3% in the median. 20 seeds take slightly longer to train: on 42 other public tables RealPack was better on 29, with a test loss 0.8% lower on average and 0.3% in the median. It predicts with 4 networks, not 20. Not compared with four folds, nor with networks of 256 epochs. |
| [A temperature](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#probabilities-for-a-log-loss) for the probabilities | Rows that you set aside before the first fit, neither for training nor for the score, and scikit-learn 1.8 or newer. After `refit(X, y)` there are none left | Corrects a network that is too sure of itself. The mean of several needs it less. |
| A blend with other models, such as `gpt` | The training of that model | Other mistakes, which a mean can cancel. Choose its weights on [out-of-fold predictions](#cross-validation). |
| Not at first: `epoch_selection="ensemble"`, [mixup](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#mixup) | | Worse than the default on 21, and on 18, of 25 public classification tables. |

## Models

`model=` chooses the network, not how it is trained: the learning rate stays at `1e-3`, for example.
A preset, such as `tabm_params()`, brings the training settings along; where the table names none,
there is none. The options of each model are in
[docs/parameters.md](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#per-architecture-parameters), the papers in
[docs/attribution.md](https://github.com/Matapanino/masamlp/blob/main/docs/attribution.md). `register_model` adds a network of
[your own](https://github.com/Matapanino/masamlp/blob/main/docs/design.md#the-one-core-idea).

| Kind | Model | What it is | When to use it |
|---|---|---|---|
| **One row at a time** | `realmlp` | MLP with learned input scales. `realmlp_td_params(task)`, or the simpler `realmlp_params(task)` | As the first model. RealPack searches its settings |
| | `tabm` | 32 networks that share most of their weights. `tabm_params()` | For an ensemble in one fit. The preset stops by patience, so it needs validation rows |
| | `realm` | `realmlp` with `k` members that share weights. `realm_td_params(task, k=8)` | The same with the recipe of `realmlp`. A step computes about [`k` times as much](https://github.com/Matapanino/masamlp/blob/main/docs/realm.md#cost--read-this-before-raising-k) |
| | `resnet` | MLP with residual blocks | The default of `model` |
| | `gandalf` | Learns masks over its inputs | To compare. The masks are [not one number per column](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#gandalf--gandalf) |
| | `grn`, `danet`, `lnn` | Gated residual blocks; learned groups of columns; a [liquid network](https://github.com/Matapanino/masamlp/blob/main/docs/lnn.md) (experimental) | To compare, or as further members of a blend |
| **Attention between columns** | `ft_transformer` | Every column is a token | Tables with few columns: the cost grows with the square of their number |
| | `tab_transformer` | Only the categories are tokens | Tables with many categorical columns |
| **Uses the training rows** | `tabr` | Looks up the nearest training rows | The cost grows faster than the number of rows: `candidate_budget` limits them on a large table |
| | `modernnca` | Weighted mean of the targets of near rows. `modernnca_params()` | As `tabr` |
| | `gnn` | Rows that share a value pass on their targets, [around another network](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#gnn--graph-network-over-the-rows) | Ids and categories with few rows each. With a few hundred rows it can be worse than the other network alone |
| | `xrfm` | Kernel regression that [learns which directions matter](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#xrfm--kernel-regression-with-a-learned-metric), without epochs. `xrfm_params()` | Up to some 10,000 rows, mostly numbers, some of which matter more than others, and a target that is not mostly noise. On one CPU core the time triples from 2,000 to 5,000 rows and doubles from there to 10,000 |
| **Generative** | `gpt` | Learns how the rows of each class look, and applies Bayes' rule. `gpt_params()` for large tables on a GPU | As a member of a blend, because it makes other mistakes, and to [draw or complete rows](https://github.com/Matapanino/masamlp/blob/main/docs/generative.md) |

`tabr`, `modernnca` and `gnn` keep the training rows with their labels. Asked about such a row, they
find the row itself, and look far better than they are:
[score them on other rows](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#target-and-fit-data-contract).

## Key parameters

| Parameter | Default | Meaning |
|---|---|---|
| `model`, `model_params` | `"resnet"`, `None` | The network, and its options such as depth, width and dropout. A new `model_params` replaces that of a preset: [spread it too](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#presets). |
| `n_epochs` | `256` | Length of the training and of its schedules. |
| `batch_size` | `"auto"` | All rows at once up to 4,096, else 1,024. The recipe above has 256. |
| `learning_rate` | `1e-3` | The recipe above has 0.04 for classes and 0.2 for numbers. |
| `restore_best`, `early_stopping_rounds` | `False`, `None` | Keep the epoch that was best on the validation rows. The second also stops after so many epochs without a better one. |
| `validation_fraction` | `None` | Share of the training rows to hold out for these two, or for `snapshots`, if `fit` gets no `eval_set`. |
| `snapshots` | `None` | `"cycle"` mixes several epochs of the fit, with weights chosen on the validation rows. |
| `eval_metric` | `None` | A name, `make_metric(...)` or a list; the first one chooses the epoch. `None` is the log loss or the RMSE. |
| `objective` | `None` | The loss: a name such as `"huber"` or `"quantile"`, or your own. |
| `n_ens` | `1` | Number of networks with different seeds, whose predictions are averaged. |
| [all others](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md) | | Preprocessing, optimizers, schedules, devices and more. |

## Cross-validation

```python
from masamlp import cross_fit
estimator = MasaClassifier(**params, restore_best=True)
fitted = cross_fit(estimator, X_train, y_train, cv=5)
fitted.oof_prediction_, fitted.oof_score_   # of every row, by the model that did not train on it
fitted.predict_proba(X_test)                # the mean of the five models
```

- The rows that a fold holds out also choose its epoch, so `oof_score_` is slightly too good, and
  each prediction depends a little on the label of its own row. For a stack or a blend give the
  estimator a `validation_fraction`: each fold then chooses on a share of its own training rows.
- A column made from the targets of all rows, such as a mean per category, makes the scores far too
  good. Make it [for each fold](https://github.com/Matapanino/masamlp/blob/main/docs/validation.md#one-fit-per-fold), from its training rows alone.
- `groups=` keeps rows that belong together, such as those of one person, on one side.
- For rows in time order, folds from a number also learn from later rows. `time_folds` makes folds
  that learn only from targets that were complete before the days that they hold out:

```python
time = X.index // 10                        # made up: ten rows a day,
known, as_of = time + 2, time.max()         # whose targets are complete two days later

from masamlp import time_folds
folds = time_folds(time, known=known, as_of=as_of, test_days=7)
fitted = cross_fit(estimator, X, y, cv=folds)
```

Rows that no fold holds out, such as those before the first one, have NaN in `oof_prediction_`.

[docs/validation.md](https://github.com/Matapanino/masamlp/blob/main/docs/validation.md) says how to describe your case. It also has blends, one
model from all rows, starting from a fitted model and continuing an interrupted fit.

### RealPack: search and ensemble in one fit

```python
from masamlp import RealPackClassifier
X_fit, X_valid, y_fit, y_valid = train_test_split(X_train, y_train, random_state=0)
pack = RealPackClassifier(n_members=16, top_k=4)
pack.fit(X_fit, y_fit, eval_set=(X_valid, y_valid))
final = pack.refit(X, y)                # an ordinary MasaClassifier with 4 members
```

It trains settings of `realmlp` together, 32 epochs each, and keeps those that validate best. The
validation rows choose the epochs and the settings: judge it on others.
On 42 public tables, training the four members again with `pack.refit(X, y)` lowered test loss
by 2.4% on average compared with the original pack. [Guide and example with snapshots](https://github.com/Matapanino/masamlp/blob/main/docs/realpack.md#mixing-epochs).

## Weights, losses and metrics

```python
import numpy as np
import torch
from sklearn.datasets import load_diabetes
from masamlp import MasaRegressor, make_metric

def loss(y_true, raw):          # a number for each row. Both are (rows, targets), standardized
    return (torch.where(raw < y_true, 4.0, 1.0) * (raw - y_true) ** 2).mean(dim=1)

def cost(y_true, pred, sample_weight=None):     # one number for all rows, in the units of the target
    rows = np.where(pred < y_true, 4.0, 1.0) * (pred - y_true) ** 2
    return np.average(rows, weights=sample_weight)

X_num, y_num = load_diabetes(return_X_y=True, as_frame=True)
reg = MasaRegressor(**realmlp_td_params("regression"), objective=loss,
                    eval_metric=[make_metric(cost, minimize=True), "rmse"],
                    validation_fraction=0.2, restore_best=True)
reg.fit(X_num, y_num, sample_weight=np.where(y_num > 200, 2.0, 1.0))
reg.evals_result_["valid_0"]["cost"]    # after every epoch
```

- **A loss** is a function, or an `nn.Module` whose weights are trained too. It must not take the
  mean over the rows, or `sample_weight` cannot work. `gpt` and `xrfm` take no loss of yours.
  `save_model` does not store it: set it again before a `refit` of the loaded model.
- **The first metric chooses the epoch.** Without `eval_metric` that is the RMSE, also for a loss of
  yours that prefers other predictions. For classes leave it to the log loss: F1 and accuracy jump
  from epoch to epoch, and with rare classes it was [measurably worse](https://github.com/Matapanino/masamlp/blob/main/docs/known_issues.md) to stop
  by the balanced accuracy (KI-012).
- **Weights** multiply the loss of each row, and `class_weight="balanced"` does so by class. The
  probabilities then lean towards the classes that weigh more. For a better balanced accuracy or macro F1, train
  without them and [choose the labels afterwards](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#labels-when-rare-classes-count-as-much). Rows held out by `validation_fraction` keep their
  `sample_weight` in the metrics, if your own metrics take it, like `cost`. An `eval_set` [needs its own](https://github.com/Matapanino/masamlp/blob/main/docs/parameters.md#weights-of-validation-rows): `eval_set=[(X_valid, y_valid, w_valid)]`.
  Give `sample_weight` to `refit` again: it does not remember them.

## Survival times

```python
from masamlp import MasaSurvival
rng = np.random.default_rng(0)  # made up: days until the event, and until you stop watching
failure, end = rng.exponential(60, len(X_train)), rng.exponential(90, len(X_train))
surv = MasaSurvival(**realmlp_td_params("survival"), validation_fraction=0.2, restore_best=True)
surv.fit(X_train, (np.minimum(failure, end), failure <= end))   # when, and whether by the event
surv.predict_survival_function(X_test, times=[30, 90])          # P(no event until then)
age = np.full(len(X_test), 40)                                  # without the event for 40 days:
surv.predict_survival_function(X_test, age[:, None] + 90, alive_at=age)  # for another 90 days?
```

If you only know between which two visits an event happened, give `interval_times(before, after)` as `y`.
If a row can end in one of several ways, such as a relapse or a death without one,
`CompetingRisks` gives the probability of each: see [the guide](https://github.com/Matapanino/masamlp/blob/main/docs/survival.md).

## Devices

Recent CUDA cards, such as an A100, L4 or RTX 30, train most models in mixed precision, older ones only
some, and a CPU and Apple GPUs none. With several GPUs,
the members of `n_ens` train at the same time, one per GPU. TPUs are experimental and need
`torch_xla`. On a Mac, `device="auto"` uses the Apple GPU (MPS) when available. Fits can then
differ even with the same seed. For repeatable results use `device="cpu"` with the same seed
and thread settings. More in [docs/devices.md](https://github.com/Matapanino/masamlp/blob/main/docs/devices.md).

## Development and license

`pip install -e ".[dev]"`, then `bash scripts/check.sh` for ruff, pytest and the quickstart. See
the [rules](https://github.com/Matapanino/masamlp/blob/main/CLAUDE.md), the [design](https://github.com/Matapanino/masamlp/blob/main/docs/design.md), the [known issues](https://github.com/Matapanino/masamlp/blob/main/docs/known_issues.md), the
[roadmap](https://github.com/Matapanino/masamlp/blob/main/docs/roadmap.md) and the [changelog](https://github.com/Matapanino/masamlp/blob/main/CHANGELOG.md). MIT license. The papers and code
behind the models are in [docs/attribution.md](https://github.com/Matapanino/masamlp/blob/main/docs/attribution.md).
