# Parameter reference

Every knob in masaMLP lives in one of three places:

- **Estimator parameters** — constructor arguments of `MasaRegressor` /
  `MasaClassifier` / `MasaSurvival` (training loop, preprocessing, hardware). Listed first.
- **`model_params`** — a dict forwarded to the selected architecture's
  constructor. Depth, width, dropout, and every other architecture knob is
  free per model; the per-architecture tables below are the complete list.
- **Shared embedding keys** — keys accepted *inside* `model_params` for
  every model; they configure the feature embedding rather than the trunk.

```python
from masamlp import MasaClassifier

clf = MasaClassifier(
    model="ft_transformer",
    model_params={"n_blocks": 4, "d_block": 256,     # architecture knobs
                  "cat_emb_dim": 12},                # shared embedding key
    learning_rate=3e-4,                              # estimator parameter
)
```

Unknown `model_params` keys raise a `ValueError` listing the valid keys for
the selected model.

This file is checked against the code by `tests/test_docs_parameters.py`:
every constructor parameter must appear here, so the tables cannot silently
go stale.

## Estimator parameters

Shared by `MasaRegressor` and `MasaClassifier` unless marked otherwise.

### Target and fit-data contract

`MasaClassifier.fit(X, y, sample_weight=None, eval_set=None)` accepts the
existing 1-D hard-label target for binary or multiclass classification. A
floating 1-D `y` containing fractional values is instead a **soft binary
target**: every value must be finite and in `[0, 1]`, `classes_` is `[0, 1]`,
and the default objective is BCE-with-logits against those probabilities.
Hard `{0, 1}` targets keep the pre-0.10.0 label-encoding and training path
byte-for-byte. A floating `(n, n_classes)` matrix whose rows sum to 1 holds one
**probability per class**, such as the predictions of another model. Its columns
are the classes `0, 1, ...` in `classes_`, and the default objective is the
cross-entropy against those probabilities. Two columns are the same as the
second one alone, and a one-hot matrix is the same as hard labels.
`class_weight` and the retrieval models (`tabr`, `modernnca`, `gnn`) do not
support soft targets; use `sample_weight` for per-row weighting.

An `eval_set` holds pairs `(X, y)`, or `(X, y, w)` with [weights of the validation
rows](#weights-of-validation-rows). A soft training target still requires **hard validation labels** (0/1, or the column
numbers of a matrix). Thus
the configured validation metric (`auc`, `logloss`, and so on), best-epoch
selection, and early stopping have exactly their hard-label semantics.

The target of an `eval_set` has the scale of the `y` that `fit` gets. If you train on `log(y)`, pass
the logarithm there too: scikit-learn's `TransformedTargetRegressor` transforms only `y`, and
the epoch would be chosen by a meaningless score, without an error.

`sample_weight` is a finite, non-negative 1-D vector aligned with the
training rows. It multiplies each per-row loss and the trainer normalizes by
the batch's sum of weights. Weights stay aligned through shuffled batches and
inner/outer ensembles. Any positive constant vector is canonicalized to the
unweighted path, giving byte-identical seeded fits rather than merely
scale-equivalent gradients. A zero weight means that row contributes no
training loss. If every row in a minibatch has zero weight, that minibatch is
skipped; the full vector must still contain at least one positive weight.
In `tabr`, `modernnca` and `gnn`, which answer from training rows, a weight also scales
what a row passes on: a weight of 2 counts like two copies of the row (in `gnn` relative to
the mean weight, so the unit of the weights does not matter). The same holds for
`class_weight`. The label of a row with weight zero is never read, so any number can stand
in its place (as a class label: any that also occurs elsewhere; for `MasaSurvival`: a valid
time and event), as long as another row with a weight can be retrieved, which may fail in
`modernnca` with a small batch and `sample_rate`; its features still
enter the scaling of the inputs.

#### Weights of validation rows

If your validation rows were drawn as unevenly as the training rows, give them their weights too:

```python
model.fit(X_train, y_train, sample_weight=w_train, eval_set=[(X_valid, y_valid, w_valid)])
```

- **They count wherever these rows choose or score:** in the built-in metrics, the best epoch, early stopping,
  the mixture of `snapshots`, and the members and the mixture of RealPack. A row of weight 2 scores like two
  rows, a row of weight 0 like none. Only the ratios within one table matter.
- **They never train.** `sample_weight` does that. Each works without the other, except in
  [TreeMix](#treemixclassifier--treemixregressor), which trains on both tables in the end.
- **A metric of your own** needs an optional argument `sample_weight=None` for this, as the metrics of scikit-learn
  have. Without one, `fit` stops with an error before it trains.
- **A few rows with nearly all the weight** choose the epoch alone. `fit` and `cross_fit` warn if the weights count
  like fewer than ten equal rows, `w.sum() ** 2 / (w ** 2).sum()`.
- **Rows that the estimator holds out itself**, by `validation_fraction`, `validation_folds` or in `cross_fit`, keep
  the weights they have in `sample_weight`. A `class_weight` does not count in the metrics. With a metric of your own
  that takes no `sample_weight`, these rows are scored without weights, and a warning says so.
- **Not for survival models:** `MasaSurvival` and `CompetingRisks` take pairs only, and score the rows they hold out
  without weights.

**When to use weights at all.** They help if the chance of a row to be in your table depended on its target, and
the rows you will predict come evenly. We drew rows of 41 public tables in this way, some always and the others one
time in five, gave the latter a weight of 5, and tested on evenly drawn rows. The fits had about 5,000 rows,
validation included:

| What the chance of a row depended on | Test loss of TreeMix with weights, against none | Better on |
|---|---|---|
| The target | 18% lower on average: 28% with classes, 2% with numbers. On the worst table 34% higher | 38 of 41 |
| One other column, which the model sees | 1.5% higher on average. On the worst table 25% higher | 10 of 41 |

So leave them out in the second case: the model learns from the column itself, and weights only make fewer rows
count. We did not measure stronger weights than 1 to 5 for a target of numbers or for another column.

**If only the class decided** which rows are in your table, there is something better than weights. Say you kept all
rows of the rare class and one in five of the others. Train without weights, and divide the probabilities by the
share of each class that you kept:

```python
kept = {"yes": 1.0, "no": 0.2}  # the share of each class that is in your table
p = model.fit(X, y).predict_proba(X_new) / [kept[c] for c in model.classes_]
p /= p.sum(axis=1, keepdims=True)
labels = model.classes_[p.argmax(axis=1)]  # `predict` does not know of the division
```

On 25 public datasets (8,000 rows before some were left out), the test loss of TreeMix against TreeMix with weights:

| Kept of the common classes | On average | Median | Better on | Worst dataset |
|---|---|---|---|---|
| One row in two | 0.6% lower | 0.2% lower | 15 of 25 | 2.0% higher |
| One in five | 2.8% lower | 1.2% lower | 20 of 25 | 1.1% higher |
| One in ten | 5.7% lower | 1.7% lower | 19 of 25 | 1.2% higher |

One RealMLP gained less: 1.9% on average with one row in five (median 0.4%) and 1.6% with one in ten (median 0.6%),
where the worst dataset had 5.9% more. With one in two it gained nothing, and the worst had 5.3% more. If you do not know the shares that you
kept, but the shares of the classes among the rows to predict, multiply by these and divide by the shares in your
table instead. That did as well.

Leave out validation rows in the same way: TreeMix trains on them too in the end, and `kept` has to hold for all of its
rows. To choose labels for [rare classes](#labels-when-rare-classes-count-as-much) or by
[the cost of an error](#labels-when-one-error-costs-more-than-another), start from the divided `p`.

`tabr`, `modernnca` and `gnn` keep the training rows and answer from them. A training row
leaves itself out during training, but `predict` does not know which rows it was trained on.
For a training row it finds that row, label included, so the predictions look far better than
they are: `modernnca` can score almost perfectly on labels that are pure noise. For scores,
thresholds and blends, use the **out-of-fold predictions** of `cross_fit`. An `eval_set` that
is the training table itself, in the same order, is recognized, and each row is scored without
its own label; scores of `predict` on that table are higher. Parts of the table, or the table
in another order, are not recognized. With `candidate_budget`, a row that is not kept can still meet a copy of itself.

`fit` also takes `init_model`, `checkpoint_dir` and `callbacks`: [validation.md](validation.md)
shows how to start from a fitted model, continue an interrupted fit and act on every epoch.

### Model and objective

| Parameter | Default | Meaning |
|---|---|---|
| `model` | `"resnet"` | Architecture name (see [per-architecture tables](#per-architecture-parameters)). Third-party models plug in via `register_model`; the [rules for their buffers](design.md#the-one-core-idea) keep their predictions right. |
| `model_params` | `None` | Dict of architecture kwargs + shared embedding keys; merged over per-model defaults (e.g. the classifier sets RealMLP's `activation="selu"`, and retrieval models get `n_label_classes` injected automatically). The resolved dict is stored as `resolved_model_params_` after `fit`. |
| `objective` | `None` | Training loss. `None` picks the task default; a string picks a built-in (table below); a callable / `BaseObjective` is a custom per-sample torch loss (returns an `(n,)` tensor — the trainer owns the weighted reduction, so `sample_weight` works for free). A custom loss gets the batch of one ensemble member per call, also from the `k` inner members of `tabm`, `realm` and `ft_transformer`, so it may compare the rows of a batch. |
| `eval_metric` | `None` | Metric(s) computed on each `eval_set` after every epoch (see `eval_every`): a string (table below), a `make_metric(...)` result, or a list of these; wrap plain NumPy callables with explicit `minimize=True/False` (functions of `sklearn.metrics` whose names end in `_score`, `_error`, `_loss` or `_deviance` need no wrapper). The first metric on `valid_0` drives early stopping. In `evals_result_`, further metrics of the same name are numbered: `f`, `f_2`. `None` = task default (`rmse` / `logloss` / `multi_logloss`; the loss itself for `objective="quantile"`). |

Built-in objectives (string values; regression unless noted):

| Value | Loss |
|---|---|
| `"squared_error"` (aliases `"l2"`, `"mse"`) | Squared error — regressor default. |
| `"mae"` (alias `"l1"`) | Absolute error. Set `eval_metric="mae"` too: epochs are chosen by the RMSE otherwise. Against the default loss, both together lowered the mean absolute error of a RealMLP on 20 of 25 public tables (median 2.5%) and raised it by up to 11%. |
| `"huber"` | Huber loss with `delta=1.0`; `objective_params={"delta": 2.0}` or an instance, `masamlp.core.objectives.Huber(delta=2.0)`, sets another one. `delta` is on the scale of the training target, standard deviations with `target_standardize=True`. |
| `"quantile"` | Pinball loss for the median; `objective_params={"alpha": 0.9}` or `masamlp.core.objectives.Quantile(alpha=0.9)` predicts another quantile. The same loss on the original target scale is the default metric of such a fit, `"pinball"` in `evals_result_`. |
| `"poisson"` | Poisson deviance with log link (predictions come out through `exp`; target standardization is skipped). |
| `"binary_logistic"` | Logistic loss — classifier default for 2 classes. |
| `"multiclass_softmax"` | Softmax cross-entropy — classifier default for 3+ classes. |

Built-in metrics (string values):

| Value | Task | Notes |
|---|---|---|
| `"rmse"`, `"mae"` | regression | Computed on the original (un-standardized) target scale. Several targets are pooled into one mean over all rows and targets, so `"rmse"` is not scikit-learn's average of one RMSE per target, and the target with the largest scale counts most. |
| `"logloss"`, `"multi_logloss"` | classification | Task defaults (binary / multiclass). Either name scores fits with any number of classes. The probability of class 1 in a binary fit (without `binary_two_logits`) is clipped to `[eps, 1 - eps]` with the eps of its dtype, as in scikit-learn (at most 15.9 per row in float32). With a column per class, the probability of the true class counts down to 1e-12 (at most 27.6 per row), further than in scikit-learn. |
| `"accuracy"`, `"balanced_accuracy"` | classification | Score the class that `predict` returns: the most probable one, class 0 at a binary probability of exactly 0.5. |
| `"auc"` | classification | Rank-based (Mann–Whitney U), tie-aware. With 3+ classes, the mean AUC of each class in `y_true` against the rest. On an `eval_set` whose labels hold a single class it is undefined: `nan` in `evals_result_`, with one warning, or an error before training if it is to select the epoch there. |

### Training loop

| Parameter | Default | Meaning |
|---|---|---|
| `early_stopping_rounds` | `None` | Patience in epochs on the first metric of `valid_0`; restores the best epoch's weights. `"cycle"` stops after the first cycle of `lr_scheduler` that brought no better epoch, for a learning rate that falls and rises again (`"coslog4"`, `"cos_log_15"`, `"sqrt_cos"`): while the rate is high the scores get worse for a while, which a number of epochs can take for the end. The first cycle never stops the fit. Another schedule is an error. Requires `eval_set`, `validation_fraction` or `validation_folds`. |
| `restore_best` | `False` | Keep the best epoch's weights without stopping early: every epoch of the schedule runs, then the best one on `valid_0` is restored. Requires `eval_set`, `validation_fraction` or `validation_folds`. `early_stopping_rounds` alone already restores the best epoch. |
| `snapshots` | `None` | Mix the predictions after several epochs of one fit, with weights chosen on `valid_0`: `"cycle"`, or a list of epochs such as `[10, 20, 30]`. See [Several epochs of one fit](#several-epochs-of-one-fit). `fit` needs `eval_set`, `validation_fraction` or `validation_folds` and includes `restore_best`. `refit` repeats the mixture without validation rows. For `MasaClassifier`, `MasaRegressor` and [`MasaSurvival(objective="hazard")`](survival.md#several-epochs-of-one-fit) (use `eval_set` or `validation_fraction` for survival). Not for `model="xrfm"`. |
| `validation_fraction` | `None` | Share of the training rows, between 0 and 1, that `fit` holds out as `valid_0` when `early_stopping_rounds`, `restore_best` or `snapshots` needs validation rows and no `eval_set` is given. Tools that call `fit(X, y)`, such as `cross_val_score`, work with early stopping this way. `random_state` draws the rows, for a classifier in proportion to the classes, with a row of every class that has several; rows of weight 0 are never drawn. They do not train the model; `refit` trains on every row. In `cross_fit`, each fold holds out this share of its training rows, or of their `groups`, to choose on, so that the rows it predicts choose nothing. Rows that belong together (one person, one period) can end up on both sides: pass an `eval_set` for those, and with soft class targets. `None` holds out nothing. Without an option that needs validation rows, every row trains and `fit` warns. |
| `validation_folds` | `None` | Give each ensemble member [its own validation fold](#a-validation-fold-per-member) for classification or regression. Use an integer of at least 2 that divides `n_ens`. |
| `epoch_selection` | `"member"` | Which epoch an ensemble keeps with `early_stopping_rounds` or `restore_best`. `"member"` picks the best epoch of each member. `"ensemble"` picks the one epoch at which the members' averaged prediction is best and gives it to all of them. Averaging cancels part of the overfitting, so this epoch is often later. `best_scores_` then holds the score of the average. On 25 public classification tables it was worse than the default on 21, by 1% on average and 0.3% in the median. Needs `ens_mode="vectorized"` and members that all train together. |
| `eval_every` | `1` | Score each `eval_set` only at epochs 0, `k`, 2`k`, ... and at the last one, also if a callback or a member's `stop_epoch` makes it the last. Saves time where scoring takes as long as training. The best epoch is the best of these, and `evals_result_` has one value for each of them; `best_iteration_` is still the number of the epoch. `early_stopping_rounds` keeps counting epochs: training stops at the first scored epoch that is at least that many after the best one. The epochs that `snapshots` keeps and, with `early_stopping_rounds="cycle"`, the ends of the cycles are always scored. |
| `n_epochs` | `256` | Nominal epoch budget and schedule horizon; early stopping or `stop_epoch` can end training sooner. Zero retains initialization-only fitting and requires `stop_epoch=None`. |
| `stop_epoch` | `None` | Optional number of epochs to execute, an integer from 1 through `n_epochs`. Keeps every schedule on the original `n_epochs` horizon. For a refit selected at epoch 5 (`best_iteration_=4`) of a 6-epoch search, use `n_epochs=6, stop_epoch=5`. Early stopping, when enabled, may stop earlier. This does not select an epoch or refit automatically. |
| `batch_size` | `"auto"` | `"auto"`: full-batch when the training set has ≤ 4096 rows, else minibatches of 1024. `None`: always full-batch. An int is used as-is (capped at the row count). Batch normalization cannot train on one row, so in a model that has it, a single row left at the end of an epoch joins the batch before it. |
| `eval_batch_size` | `8192` | Forward-pass batch for evaluation and `predict`; a memory knob with no effect on results beyond rounding (which decides between nearly equal training rows in `tabr`, and in `modernnca` at a very low `temperature`). `predict` moves that many rows at a time to the device, so the table itself need not fit there. On a CPU, the built-in models take at most 1,024 rows at a time, which is faster. Lower it on models whose per-call memory scales with a model-internal axis (e.g. `ft_transformer`'s inner `k`, which folds members into the batch dim — see its sizing notes). |
| `learning_rate` | `1e-3` | Optimizer learning rate. Models may scale it per parameter group (RealMLP does). |
| `weight_decay` | `0.0` | Decoupled weight decay (AdamW-style). |
| `optimizer` | `"adamw"` | `"adamw"`, `"adam"`, `"sgd"`, or opt-in `"schedulefree_adamw"` / `"muon"`. Schedule-free requires the optional `optimizers` extra, `lr_scheduler="none"`, and no EMA; Muon requires native `torch.optim.Muon` and uses AdamW for non-hidden-matrix parameters. Both reject coupled decay. See [optional optimizers](optimizers.md). |
| `optimizer_fused` | `False` | Opt into fused Adam/AdamW on CUDA (including vectorized ensembles, unless `member_params` gives their members other learning rates or weight decays: those share an optimizer without a fused kernel, with a warning). Otherwise a CPU always uses it; XLA, MPS and SGD keep their original path. Weight-decay mode, betas and parameter-group factors are preserved; floating-point rounding may differ. |
| `optimizer_betas` | `None` | `(beta1, beta2)` for adam/adamw (`None` = torch defaults). The RealMLP recipe uses `(0.9, 0.95)`. |
| `lr_scheduler` | `"none"` | `"none"`, `"cosine"` (per-epoch cosine annealing), or any [shared per-step schedule](#shared-per-step-schedules). |
| `weight_decay_schedule` | `"none"` | `"none"` or any [shared per-step schedule](#shared-per-step-schedules). Parameter groups retain their weight-decay factors, including zero for opted-out groups. |
| `weight_decay_mode` | `"auto"` | How weight decay enters the update. `"auto"` keeps each optimizer's own convention (`adamw` decoupled, `adam`/`sgd` coupled) — the pre-0.9.0 behaviour. `"decoupled"` is AdamW's `p *= 1 - lr·wd`; `"coupled"` adds `wd·p` to the gradient so it passes through Adam's second moment. pytabkit's RealMLP-TD is **decoupled**. |
| `param_factors` | `None` | Extra factors on the learning rate and weight decay of parameters chosen by name. See [factors for chosen parameters](#factors-for-chosen-parameters). |
| `label_smoothing_schedule` | `"none"` | `"none"` or any [shared per-step schedule](#shared-per-step-schedules), multiplying the objective's initial `label_smoothing`. Requires an objective with that attribute. |
| `drop_last` | `False` | Drop each epoch's final short batch, so every optimizer step sees exactly `batch_size` rows (pytabkit's dataloader default). Also shortens the per-step schedule denominator to `floor(n/batch_size)` steps per epoch. |
| `share_training_batches` | `True` | Inner ensembles (`tabm`, `realm`): `True` broadcasts the same shuffled row batch to every member (the historical code default); `False` gives every member an independently shuffled row stream, as in the TabM paper's headline experiments. Labels and `sample_weight` follow the member-indexed rows. |
| `batch_transform` | `None` | Function that changes every training batch, for augmentation such as noise or mixup. See [batch transforms](#batch-transforms). |
| `grad_clip` | `None` | Global gradient-norm clip; `None` disables. |
| `ema_decay` | `None` | Exponential moving average (Polyak averaging) of the weights, e.g. `0.999`; evaluation, early stopping, and the final model use the averaged parameters. |
| `ema_debias` | `False` | Leave the initial weights out of that average. Without it they keep a share of `ema_decay ** steps`: 37% after 1000 steps with `0.999`, so the first epochs of a short fit score too low. |

### A validation fold per member

With `n_ens=4, validation_folds=4, restore_best=True`, each network trains on three folds
and chooses its epoch and any snapshot weights on the fourth. `random_state` shuffles the
rows, keeping class proportions, and draws a fresh split for each group of four members.
An `eval_set` takes precedence. Without epoch selection, all rows train and `fit` warns.
Choose either `validation_folds` or `validation_fraction`. `refit` turns both off.
Every member then trains on all given rows and keeps its own choice of epochs and weights.

On nine public tables with 50,000 to 900,000 rows, four RealMLPs with a fold each had a lower
test loss than four that shared a quarter of the rows for validation on eight: 0.7% lower on
average, 0.2% in the median, for 2% more time. They were 512 wide and trained for 32 epochs
with batches of 1,024.

For `validation_folds=K`, member `i` holds out fold `i % K` of split `i // K`.
Each row of `validation_folds_` gives the fold numbers of one split in input order.
`oof_prediction_` averages `predict_proba` or `predict` over members that held each row out.
Rows with a `sample_weight` of 0 train nowhere, and the only row of a class trains everywhere.
Both get fold `-1` and prediction `NaN`, so score with
`held = (model.validation_folds_ >= 0).any(axis=0)`, `y[held]` and `oof_prediction_[held]`.
Neither array is saved. `best_score_` and `evals_result_` describe the first member only.
An `init_model` that has seen the rows makes these predictions, and the choice of epochs, far too
good: fit it on other rows.

Preprocessing sees all inputs once, and members share the target mean and deviation,
class weights and clipping range. The held-out targets choose the epochs, so scores on
these predictions can be optimistic. Use `cross_fit` for separate preprocessing, groups,
`tabr`, `modernnca`, `gnn` or `xrfm`. Turn off `validation_folds` for `cross_fit` and RealPack.
Use hard class labels, `epoch_selection="member"` and a seed with `checkpoint_dir`.
Keep custom losses and transforms stateless. A loss with parameters of its own (`torch_modules`)
needs `cross_fit`, too. A registered model has to predict every row by itself: in vectorized mode
the shorter folds are filled up with rows of zeros.
In vectorized training, a member with an extra training row skips a random row each epoch.

### Factors for chosen parameters

`param_factors` maps name patterns to `"lr_factor"` and `"wd_factor"`, which multiply
the learning rate and the weight decay of the matching parameters. This fine-tunes a
fitted model with its embeddings frozen and its hidden layers at a tenth of the rate:

```python
from masamlp import MasaClassifier

settings = {"model": "realmlp", "learning_rate": 0.01}
start = MasaClassifier(**settings).fit(X_all, y_all)
MasaClassifier(**settings, param_factors={
    "embedding.*": {"lr_factor": 0.0},
    "trunk.*": {"lr_factor": 0.1},
}).fit(X, y, init_model=start)
```

`[name for name, _ in start.models_[0].named_parameters()]` lists the names. Patterns
use shell wildcards (`*`, `?`, `[...]`) and match the whole name. The first matching
pattern applies, so `{"output_layer.*": {}, "*": {"lr_factor": 0.0}}` trains only the
output layer. The factors multiply those the model already sets, such as the higher rate
of RealMLP's scaling layer. With `pytabkit_decay=True` its rule applies to the products: the
decay grows with the square of `wd_factor`, and with `lr_factor`. A pattern that matches
nothing is an error.

A parameter with `"lr_factor": 0.0` keeps its value, but `grad_clip` still counts its
gradient. The parameters of an objective are not covered.

### Batch transforms

`batch_transform` receives each training batch, already on the device, and
returns it or a changed copy. Evaluation and prediction never see it. The batch
has four tensors:

- `x_num` — the numeric inputs after imputation and scaling, in the column order
  of `X` (dates [after the others](#preprocessing-and-numeric-embeddings)), followed by
  one-hot and missing-value indicator columns if those are on
- `x_cat` — category codes; `0` means unknown or missing (see `cat_missing`). In `gpt`, which
  reads only tokens, it holds the codes of every column, and `x_num` has none
- `y` — class indices, or the standardized regression target. For `MasaSurvival` it says in
  columns where in the intervals each row ended: take or repeat rows of it, but do not average them
- `weight` — row weights, or `None`

```python
from dataclasses import replace
import torch
from masamlp import MasaClassifier

def noise(batch):
    return replace(batch, x_num=batch.x_num + 0.05 * torch.randn_like(batch.x_num))

MasaClassifier(batch_transform=noise)
```

This shows the form, it is not a recommendation: with `realmlp` on 25 public classification tables,
noise on the inputs made no difference, and [mixup](#mixup) made most of them worse. Giving a share
of the cells the value that another row of the batch has in the same column made `realmlp` worse on
average: on 40 public tables with 300 to 10,000 training rows the loss rose by 2.4 % with 5 % of the
cells and by 9.8 % with 20 %.

Random numbers that `torch` draws on the device of the batch follow `random_state`,
and a resumed fit draws the same ones. Draw all of them there: with several GPUs, the
members train at the same time and share the CPU's generator, so which member gets which
of its numbers changes from fit to fit.

The number of rows may change, except for `tabr`, `modernnca` and `gnn`.
These three exclude a row from what it retrieves by its position in the batch, so the
rows must also keep their order: re-drawing or shuffling them inside the batch leaks
targets. With `gnn`, do not mix the targets of different rows (mixup) either.
With `ens_mode="vectorized"` members share the changed batch unless `validation_folds`
gives each its own. In that case return the same batch size and weight layout for all members. With
`share_training_batches=False` the tensors have an extra member dimension after
the rows. The function is not stored by `save_model`; a loaded model predicts
without it, and `refit` asks for it again.

### Several epochs of one fit

```python
params = realmlp_td_params("classification")          # lr_scheduler="coslog4"
model = MasaClassifier(**params, snapshots="cycle", early_stopping_rounds="cycle")
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
model.snapshot_weights_                               # such as [{51: 0.3, 119: 0.7}]
final = model.refit(X, y)                             # training and validation rows together
```

A network makes other mistakes after another cycle of its learning rate. A mean of a few
epochs, with weights chosen on `valid_0`, therefore mostly predicts better than the
best epoch, at no cost in training. On 27 public tables with up to 10,000 training rows, the test
loss of one RealMLP with `"cycle"` was 2.2% lower on average (0.8% in the median), and lower on 25.
For the mean of three networks it was 1.3% (0.5%), and 24 tables. On nine public tables with
50,000 to 900,000 rows, the loss of one RealMLP was 1.8% lower on average (0.5% in the median),
and lower on all nine. With equal weights a mixture is often worse. It works with `n_ens`: every member gets a mixture of its own.

- `snapshots="cycle"` keeps the weights where a cycle of `lr_scheduler` ends (after every
  epoch at which the learning rate is at a local minimum) and after the last epoch that
  runs. It needs a schedule with such an epoch before the end: `"coslog4"`, `"cos_log_15"`
  or `"sqrt_cos"`. With any other, name the epochs.
- `snapshots=[10, 20, 30]` keeps the weights after the 10th, 20th and 30th epoch, counted
  like `stop_epoch`. Those that an early stop leaves out are ignored.

The cycles of `"coslog4"` end after 1/15, 1/5 and 7/15 of `n_epochs` (17, 51 and 119 of 256;
3, 10 and 22 of 48). `early_stopping_rounds="cycle"` can stop only at the second or third of
them: the last cycle, once begun, runs to its end.

Longer schedules gave nothing in our measurements. On 33 public tables with 3,000 to 10,000 training
rows (two splits each), RealMLP-TD with about 341 or with 512 epochs in place of 256, all with
`snapshots="cycle"` and `early_stopping_rounds="cycle"`, had a test loss 0.1% and 0.5% higher on
average. More rows did help: a [refit](#after-a-refit) on the training and validation rows, shortened
to the same number of steps, lowered it by 2.4% (1.1% in the median).

After the training, the kept epochs and the best one predict `valid_0` once more, as
`predict` does (a retrieval model leaves a row out of its own neighbors if `valid_0` is the
training table), and get weights by greedy selection: ten times, the epoch that most improves
the first metric of the mean joins it, and the best mean on the way is taken. An epoch that
does not help gets no weight. This calls the metric up to ten times for each of these
epochs, which counts for a slow one. `snapshot_weights_` holds the result, one dict per
member. Its keys count finished epochs, as `stop_epoch` does. The best epoch of the first
member, `best_iteration_ + 1`, need not be among them. The scores and the best epoch can
come from other predictions than these: `model="gpt"` takes fewer column orders during the
fit, and a vectorized one ignores `amp_predict`.

`predict`, `predict_proba` and the per-member predictions return the mixture. During `fit`
every kept epoch needs memory on the CPU for a copy of the weights. Afterwards each one with
a weight costs what another member costs: a forward pass, its weights and, in a retrieval
model, its own encoding of the training rows. `models_`, `best_iteration_`, `best_score_` and
`evals_result_` describe the best epoch, from which a fit with this model as `init_model`
starts too. To see what the mixture gains, score `predict_proba` on rows of their own.

Set `snapshots` before `fit`. If you set it only afterwards, `refit` has no mixture to repeat.
Fit again with validation rows or set `snapshots=None` to refit to the best epoch alone.

On `valid_0` no member's mixture is worse than its best epoch, but the mean of several
members can be. The weights are fitted to these rows. Of nine public tables with 100 to 1,000
validation rows, the mixture had a lower test loss on eight and the same on the ninth (four splits
each). With some dozens of them, or a class with a handful of rows, it can fit their noise and be
worse than the best epoch on new rows. Predictions for
`valid_0` know its labels, more so than with the best epoch alone: compare models on other rows.
For the out-of-fold predictions of `cross_fit` that feed a stack or a blend, give the estimator
a `validation_fraction`: each fold then chooses on rows of its own.

For RealPack, set [`snapshots` on the template](realpack.md#mixing-epochs).
`xrfm`, a model that you registered and, with several members,
`epoch_selection="ensemble"` do not work with `snapshots`.

#### Repeating the mixture on all rows

`refit` trains each member once. In the example above it keeps the network after 51 epochs,
stops after 119 and gives their predictions the same weights as before, 0.3 and 0.7.
The copy's `models_` and `best_iterations_` refer to the last epoch of each mixture.
It keeps `snapshots` and `snapshot_weights_` even after saving and loading, so you can refit
it again. To use only the best epoch, call `model.set_params(snapshots=None)` on the original
fit before `model.refit(X, y)`. On a refitted copy this gives the last epoch of the mixture.

#### Keep the first fit, or refit?

Average the two if you can. A refit has seen the validation rows too, but nothing checks it any more.
With `FittedMean` you can save both fits as one model. Here `final` is the refit above and
`X_new` holds rows that neither fit has seen.

```python
from masamlp import FittedMean

mean = FittedMean([model, final])
mean.save_model("mean")
mean = FittedMean.load_model("mean")
proba = mean.predict_proba(X_new)
```

`FittedMean` averages the probabilities of fitted `MasaClassifier` models with the same
classes in the same order. `predict` returns the class with the largest mean probability.
For fitted `MasaRegressor` models it averages the predictions on the original target scale.
Each model counts equally by default. Use `FittedMean([model, final], weights=[1, 3])` to
give the refit three times the weight of the first fit.

The test loss on 42 public tables with up to 10,000 training rows. Each column compares with its own
first fit; the one with `snapshots` was itself 2.9% better than the best epoch alone.

| Prediction | With `snapshots="cycle"` (four splits) | With the best epoch alone (two splits) |
|---|---|---|
| The refit | 2.5% lower on average, 0.8% in the median. Lower on 30 tables, up to 15% higher | 2.2% lower on average, 0.3% in the median. Lower on 25 tables, up to 9% higher |
| The mean of the first fit and its refit | 3.1% lower on average, 1.6% in the median. Lower on 41 tables, up to 1% higher | 4.0% lower on average, 1.8% in the median. Lower on 38 tables, up to 1% higher |

The nine tables with fewer than 1,000 validation rows are where the refit alone is a gamble: with
`snapshots` it was better than the first fit on four of them. The mean was better on eight.

The mean of two fits that hold out different rows is as good as the mean of a fit and its refit:

```python
from masamlp import MasaClassifier

fits = [MasaClassifier(**params, snapshots="cycle", validation_fraction=0.25, random_state=seed)
        .fit(X, y) for seed in (0, 1)]
```

Both beat two seeds with the same validation rows, and neither clearly beat the other.
[Trees](#trees-as-the-second-model) beside the network take less time, and [their gain adds to this
one](#after-a-refit). Set aside test rows first: a refit on all rows leaves none to score it.

We compared RealMLP-TD with `snapshots="cycle"` and `early_stopping_rounds="cycle"` on
42 public tables with up to 10,000 training rows, two splits each. Validation took 25% to
29% of the training and validation rows together. Test loss was log loss on 28 classification
tables and RMSE on 14 regression tables. Averages are geometric means of loss ratios across
tables. These two comparisons were planned in advance. They use two of the four splits above, so the
figures differ a little.

| Prediction | Compared with | Lower test loss on | Average reduction | Median reduction |
|---|---|---:|---:|---:|
| Refit with the mixture | Refit to the best epoch alone | 41 of 42 (one tie) | 3.9% | 1.3% |
| Mean of the first fit and its refit with the mixture | Mean of two seeds with the same validation rows | 33 of 42 | 2.1% | 0.3% |

We also looked at the results in another way.

- **Which pair?** Holding out other rows for the second seed lowered the loss of the mean
  by 1.8% on average compared with keeping the validation rows the same (0.9% in the median,
  lower on 38 tables). The first fit and its refit beat that new pair on 19 of 42 tables.
- **Do not drop the mixture.** After a fit with `snapshots`, refitting to the best epoch alone raised
  loss by 0.9% on average compared with keeping the first fit, and won on 15 tables.

### Large tables

Our measurements on public tables with 50,000 to 900,000 rows used 32 epochs, batches of 1,024 rows
and layers of 512:

```python
params = realmlp_td_params("classification")
params.update(n_epochs=32, batch_size=1024, snapshots="cycle",
              model_params={**params["model_params"], "hidden_sizes": (512, 512, 512)})
```

With these settings `snapshots` lowered the test loss on all nine tables
([1.8% on average](#several-epochs-of-one-fit)), and [a validation fold per member](#a-validation-fold-per-member)
on eight (0.7%). For columns with many rare values try [`cat_min_count`](#columns-with-many-rare-values).
On a T4 one such network took 15 to 22 seconds with 75,000 training rows and about two minutes with
675,000.

**Up to 50,000 rows, use [the recipe with trees](#after-a-refit), without the `xrfm`.** We tried it on
14 public tables with 15,000 and with 37,500 training rows, and a third as many for validation (two splits
each), by rules that were fixed before the fits. The figure of a table is the mean over both sizes:

| Test loss of the recipe against | On average | Median | Without its two best tables | Lower on | Worst table |
|---|---:|---:|---:|---:|---:|
| The first network alone | 5.0% lower | 2.4% lower | 1.8% lower | 14 of 14 | equal |
| LightGBM and its refit | 7.3% lower | 0.4% lower | 0.8% lower | 12 of 14 | 0.7% higher |

- **With 15,000 training rows alone** the recipe was better than the network on 13 of the 14 tables and
  better than LightGBM on 10, with 37,500 on 14 and 13.
- **Is the network worth its time beside trees?** On most of these tables it lowers the loss a little, on a
  few a lot: by 51% and 22% on two, by 6% on a third and by at most 1.8% on the others. On one CPU core and
  37,500 training rows a network took 9 minutes on average, its refit 10, and LightGBM 11 and 9 seconds.
- **For numbers, take the settings above in the recipe too.** On the 6 of these tables with numbers as the target
  (two new splits) the recipe with them took 0.52 times as long as with the preset. The test loss was 0.1% lower
  on average and 0.1% higher on the worst table.
  In one `fit`: `TreeMixRegressor(network_params=dict(n_epochs=32, batch_size=1024,
  early_stopping_rounds=None, model_params={"hidden_sizes": (512, 512, 512)}))`.
- **For classes, keep the 256 epochs, batches of 256 and layers of 256 of the preset if you have the time.** On
  all 14 tables the settings above took 0.56 times as long. In the recipe they were as good in the median and at
  most 0.7% worse on 13 tables, but 15% worse on the last, which has seven classes. Alone, that network was
  1.6% worse on average, 0.1% in the median and 21% on the same table.
- **For numbers and little time, LightGBM and its refit alone** had a test loss 0.4% higher on average than the
  recipe on these 6 tables, and 2.0% on the worst, in 2.4% of its time on one CPU core. For classes this
  is no advice: on two of the 8 tables the loss was 27% and 68% higher.
- **Leave out the `xrfm` above 10,000 training rows.** With 15,000 it lowered the loss on 4 of the 14
  tables, by 0.2% to 8.2%, raised it by 1.7% on one and got no share on the others. Its two fits took
  longer than those of the network.
- **Keep the first fits in the mixture.** The refit of the network alone had a higher loss than the first
  fit on 6 of the 14 tables, by 9% on the worst.

**With more than 50,000 rows, use the same recipe with the settings above:**

```python
mix = TreeMixClassifier(validation_fraction=0.25, network_params=dict(
    n_epochs=32, batch_size=1024, early_stopping_rounds=None,
    model_params={"hidden_sizes": (512, 512, 512)}))
```

We tried this on the 12 of these tables that are large enough, with new splits: 75,000 training rows (two splits
each), on 7 of them also 225,000 (one split), and a third as many for validation. The rules were again fixed
before the fits:

| Test loss of the recipe against | On average | Median | Without its two best tables | Lower on | Worst table |
|---|---:|---:|---:|---:|---:|
| The first network alone | 3.6% lower | 1.6% lower | 1.3% lower | 11 of 12 | 0.6% higher |
| LightGBM and its refit | 6.7% lower | 0.5% lower | 0.5% lower | 8 of 12 | 0.03% higher |
| The first network and LightGBM, mixed, without refits | 1.8% lower | 0.3% lower | 0.3% lower | 12 of 12 | 0.04% lower |

- **Where the network pays:** against LightGBM and its refit it lowered the loss by 41% and 22% on two tables, by 2%
  on a third and by at most 1.1% on the others. On 3 of the 6 tables with numbers as the target it changed nothing
  (0.03% at most).
- **Time on one CPU core:** with 75,000 training rows a network took 11 minutes on average and its refit as long,
  LightGBM 34 seconds and its refit 38. With 225,000 it was about half an hour each for the network, and 4 and 6
  minutes. LightGBM and its refit alone need an eighth of the time of the recipe.
- **Do not trust the refit of LightGBM alone.** On one table with 0.2% positives its loss was 2.6 times
  that of the first fit; for such a table see the next point. The mixture of both in the recipe was better than the first fit on all 12 tables.
- **Give LightGBM [`min_child_weight=1`](#trees-as-the-second-model) if one of two classes is rare.** We found this
  after the measurements on this page for large tables. The gains of 51% and 41% over LightGBM and the loss of 68%
  without the network are all from one table with 0.2% positives. There the recipe was only 6% to 8% better than
  LightGBM with this setting, on new splits.
- **For classes, 64 epochs in place of 32** did not pay in the mixture of the first fits: 0.4% lower on average, all
  of it from one table (5.7%), and 3.5% higher on another, in 2.3 times the time.
- **With up to 675,000 training rows** we have tried only the mixture of the first fits, on 7 tables. It was better
  than the network on all 7 (by 1.7% on average) and than LightGBM on 6 (0.5% in the median, 0.05% worse on the last).

### Shared per-step schedules

The LR, weight-decay, label-smoothing and RealMLP dropout controls accept the
following names. A schedule multiplies its configured base value at progress
`t = completed_batches / (n_epochs * steps_per_epoch)`, starting at
zero. A batch without any weight counts although it makes no optimizer step.
`stop_epoch` limits execution without changing this denominator. With
an explicit stop and no early stopping, `best_iteration_` records the last
executed **zero-based** epoch; the default no-stop behavior is unchanged.

| Name | Multiplier |
|---|---|
| `"none"` | Constant 1. |
| `"coslog4"`, `"cos_log_15"` | Four cosine cycles in log time: `0.5 - 0.5*cos(2*pi*log2(1+15*t))`. The two names are aliases. |
| `"flat_cos"` | Constant 1 through the first half, then cosine decay to 0. |
| `"flat_anneal"` | Constant 1 through 60% of the horizon, then cosine decay to `1e-5`. |
| `"invsqrtp1e-3"` | `sqrt(0.001) / sqrt(t+0.001)`. |
| `"sqrt_cos"` | `0.05/(sqrt(t)+0.05) * (0.5-0.5*cos(10*pi*t))`. |
| `"onecycle"` | Cosine warm-up from 1/25 to 1 over the first 5%, then cosine decay to 0. |

`cos_log_15`, `flat_anneal`, `invsqrtp1e-3` and `sqrt_cos` follow pytabkit 1.7.3. Matching these options alone does
not establish identical preprocessing, optimizer updates or ensemble behavior.

### Preprocessing and numeric embeddings

| Parameter | Default | Meaning |
|---|---|---|
| `numeric_scaler` | `"quantile"` | `"quantile"` (rank → normal), `"midrank"` (the same, but equal values get the middle of their ranks and the ends stop near ±3.3: with `"quantile"`, a 0/1 or count column has its largest value at 5.2 and an imputed value its highest rank; neither of the two ranks one-hot columns), `"standard"`, `"robust"`, `"rssc"` (RealMLP's robust-scale-smooth-clip), or `"none"`. Fitted on the training set only. For `xrfm`, a tuple of distinct names tries each scaler. |
| `numeric_missing` | `"impute"` | Missing (or infinite) numbers are replaced by the training median. `"indicator"` also appends one input per numeric column that had missing values in `fit`, telling the model which cells were imputed (1, else -1, whatever the scaler). |
| `categorical_features` | `"auto"` | `"auto"` takes the columns that are neither numbers nor dates (strings, booleans, `category`). A DataFrame decides by its dtypes, where a column of `decimal.Decimal` holds numbers, an object array by the values in each column. Or pass a list of columns: names, positions (negative ones count from the end), or a mask with one boolean per column, as in scikit-learn. |
| `cat_encoding` | `"embedding"` | `"embedding"` (per-column `nn.Embedding`, index 0 reserved for unknown/missing), `"onehot"` (RealMLP-style: binary → ±1, missing → 0), or `"hybrid"` (one-hot up to 9 categories, embeddings above — RealMLP-TD). |
| `onehot_max_categories` | `9` | Cardinality threshold for `cat_encoding="hybrid"`: columns with at most this many observed categories are one-hot encoded (and then scaled with the numerics, except by `numeric_scaler="quantile"` or `"midrank"`), the rest get embeddings. pytabkit's `max_one_hot_cat_size` counts its reserved missing slot as well, so its 18 corresponds to `17` here. With any `cat_encoding`, `cat_min_count` leaves columns with at most this many categories alone. |
| `cat_missing` | `"unknown"` | `"unknown"` encodes a missing category like one that `fit` never saw, so what the model learned about missing cells it also applies to every new category (but for columns in which `cat_min_count` gives those a level). `"category"` makes missing a category of its own in the columns that had missing cells in `fit`: the last code, or one more one-hot input. It counts towards `onehot_max_categories`, and a column with two categories and missing cells gets three one-hot inputs instead of one ±1. |
| `cat_min_count` | `None` | Values of a category column that fewer than this many rows of `fit` have share one level, if the column has more than `onehot_max_categories` values. See [columns with many rare values](#columns-with-many-rare-values). Not for `gnn`, which has `id_min_count`, and `gpt`. |
| `num_embedding` | `None` | Numeric-feature embedding: `None` (raw), `"ple"` (quantile-bin PLE-vB from the TabM paper), `"periodic"`, or the Fourier/periodic PLR family `"pl"` / `"plr"` / `"plr-lite"` / `"pbld"` (arXiv:2203.05556 + PBLD per pytabkit). Token models accept `"ple"` and the PLR family, but not `"periodic"`, as their tokenizer. Tune the embedding via the [shared embedding keys](#shared-embedding-keys-inside-model_params). |
| `num_embedding_cols` | `None` | Input routing: apply `num_embedding` to **these numeric columns only** (a list of column names). Every other numeric column bypasses the embedding and enters the first layer linearly, still under `num_scaling`. `None` embeds all of them. Requires `num_embedding`. On `ft_transformer` (0.9.4) the unlisted columns become plain linear tokens instead — every numeric column still gets exactly one token — since there is no flat first layer to bypass into; on `tab_transformer`, whose numerics never become tokens at all, only `"ple"` accepts it. |
| `linear_skip_cols` | `None` | Input routing: add a linear map from these (scaled) numeric columns straight onto the output — `raw = trunk(x) + x_skip @ W_skip + b_skip`. `W_skip`/`b_skip` are zero-initialized, so the fit starts exactly where it would without the skip, and they train in their own param group with **zero weight decay**. Available on `realmlp`, `realm` and `tabm`; the last two share one map between their members. |
| `linear_skip_lr_factor` | `1.0` | Learning-rate factor for the parameters of `linear_skip_cols`, or of a skip given as `linear_skip_idx` in `model_params`. `0.0` freezes them at zero (an exact no-op control, unless `grad_clip` is set: their gradient still counts in its norm). |
| `estimate_cols` | `None` | Numeric columns that estimate the **same quantity**, such as target encodings of one feature at several resolutions, as log-odds. The model also receives `n_mixtures` weighted averages of them, with softmax weights that a small network chooses for every row. These columns are standardized with one shared mean and scale instead of `numeric_scaler`, so their differences keep their meaning. Every model except the transformers and `gpt`. |
| `reliability_cols` | `None` | Numeric columns that tell how far each estimate can be trusted (row counts, standard errors). They feed the weights of `estimate_cols` in addition to the estimates themselves. Give counts on a log scale. |

**In a scikit-learn `Pipeline`** the estimator still scales and encodes by itself, so most tables
need no transformer in front of it. If you have one:

- `OneHotEncoder` needs `sparse_output=False`, because the estimator takes no sparse input.
- An `OrdinalEncoder` turns categories into numbers for it. Leave the text as it is
  (`remainder="passthrough"`), or list the encoded columns in `categorical_features`, by their place
  in what the step before returns, such as `[0]`.
- A pipeline does not transform an `eval_set`. Set `validation_fraction` instead: the estimator then
  holds out rows that the steps before it have transformed.

**Types of numbers.** The type of a column may change between `fit` and `predict`: 37.4 stays the same number,
and the same category, in `float64`, `float32` and `float16`. This holds too for a `float32` column that
became `float64`, where 0.1 is 0.10000000149, as in `df.to_numpy()` of a table that also has integers. It
cannot hold for numbers with more digits than the smaller type keeps, about 6 in `float32` and 3 in `float16`,
nor for whole numbers above 16.7 million in `float32` and 2,048 in `float16`. So the result of a calculation,
such as 1/9 or 10.399999999999999, can be an unknown category in another type, and get another rank in
`float16`. Round such a column before `fit`, or keep its type. As a category, a number above 100 that `fit`
did not have can also be read as its neighbour, 129.25 as 129.2, because both are the same in `float16`. Keep
the type also for a `gnn`, which connects the rows with equal numbers. If the column of `fit` has both 0.1 and
0.10000000149, as after `pd.concat` of the two types, they stay two numbers. For the same reason give an
`eval_set` the types of the training table. Ask about one row as `X.iloc[[3]]`: `X.iloc[3]` has one type for
all columns, and a `float16` 0.1 cannot be told from 0.09998 then.

A column of decimals, as from a `NUMERIC` column of a database, holds numbers in tables of pandas, polars and
Arrow. As with integers, two ids of more than 15 digits can be the same number then: to keep them apart, list the
column in `categorical_features`. As a category, 1.50 is 1.5 in every kind of table, and whole numbers keep all
their digits. Text finds a number that is written in the same way, `"1.5"`, and after a `fit` on
`decimal.Decimal` also `"1.50"`.

**Missing numbers.** A network gets the training median for a missing number, and does not learn that it was missing.
If a whole column arrives blank for a prediction, and had numbers in `fit`, the model warns: the rows then all read the
same number.

Set `numeric_missing="indicator"` if a number is missing because of what it would have been, such as incomes that
people leave out when they are high. We blanked 40% of the numbers above the median on 20 public tables with up to
1,600 training rows: with the marks the test loss of a RealMLP was 8% lower on average (4% in the median) and lower on
17 tables. Do not expect a gain for other reasons. On nine public tables with missing numbers of their own the loss was
the same on average and lower on three. With 20% of all numbers blanked at random it was higher on 13 of 20 (0.9% in
the median; one table made the average 1.3% lower). The trees of TreeMix see missing numbers by themselves, so marks
for its network (`network_params={"numeric_missing": "indicator"}`) gave less there: 1.2% on average in the first case
(0.2% in the median), nothing on the nine tables, and 15% more loss on one table with random blanks. An `xrfm` is
alike: on 20 other tables the marks made its loss 5.4% lower on average in the first case (2.6% in the median), and
changed nothing on average with random blanks, where one table got 11% worse.

**The order of rows.** `X`, `y` and `sample_weight` are matched by position, as in scikit-learn. If `X` was sorted or
shuffled and `y` was not, the model learns noise. `fit`, `refit` and `cross_fit` warn when the pandas objects among
them have the same index labels in another order, or many of them, as after a split. They do not reorder anything.

- If the order is wrong, use `y = y.loc[X.index]`, and do it before you split the rows.
- If it is right, `y = y.set_axis(X.index)` ends the warning. This is so if you shuffled a whole table and then built
  `y` or the weights anew from its rows, for example with `pd.Series(compute_sample_weight("balanced", y))`.

No warning does not mean that the order is right. An index with duplicates, one that was numbered anew, and NumPy
arrays tell nothing about it.

**The target in `X`.** `fit` and `cross_fit` also warn if a column of `X` equals the target in every row, or names the
same classes in other words, such as `alive` beside `survived`. They see only an exact copy, and do not look with fewer
than 30 rows, fewer than 3 rows outside the largest class or several targets. If the column is meant to be there, ignore
the warning. Two weaker forms, also for survival models, are in [validation.md](validation.md#columns-that-hold-the-answer).

**Dates and durations.** `pandas.read_csv` leaves dates as text, and a text column is a
category per different value: a new date is then unknown, and `fit` warns of it. Convert such a
column, and one of `datetime.date` objects, with `pd.to_datetime` first, and periods with
`.dt.to_timestamp()`. If the day comes before the month, as in 5.3.2024 for March 5, give
`pd.to_datetime` a `format` or `dayfirst=True`: without it this is May 3. To keep the dates as
categories, name the column in `categorical_features`, and all your other categorical columns
too, because a list there replaces `"auto"`.
A `datetime64` or `timedelta64` column is one numeric
input, in seconds: since 1970 in UTC for a date (one without a time zone counts
as UTC), its length for a duration. `NaT` is a missing number. Where a later table has plain numbers in such a
column, as after JSON, which counts milliseconds, they are read as seconds with a warning:
`pd.to_datetime(column, unit="ms")` gives the dates back. All dates after
the last one in `fit` look the same to the default `"quantile"` scaler and to `"midrank"`;
`"rssc"`, which the RealMLP presets have, and `"standard"` keep them apart. Seasons, weekdays and hours are
hard to read from one number, so add the ones that may matter:

```python
X["month"] = X["date"].dt.month.astype("category")
X["weekday"] = X["date"].dt.dayofweek.astype("category")
X["hour"] = X["date"].dt.hour
```

A date listed in `categorical_features` is a category per time stamp instead, and
new time stamps are then unknown.

**Input routing.** Both options take column **names**, resolved at `fit`
against the numeric block the model sees: the non-categorical columns in
their original order, but dates that `categorical_features="auto"` found after
the other numbers, followed by the one-hot block `cat_encoding` produces
(so a one-hot column never shifts a named column's position, and is not
itself addressable). Naming a categorical or unknown column raises. A plain
ndarray works too — pandas' positional names `"0"`, `"1"`, … Note that with
`cat_encoding="onehot"`/`"hybrid"` the one-hot columns *are* part of the
numeric block, so naming only the real numerics in `num_embedding_cols`
deliberately keeps the one-hots out of the embedding. Positions can be given
directly instead via `num_embedding_idx` / `linear_skip_idx` in
`model_params`; there, or in the `model_params` of one member, they and
`linear_skip_lr_factor` win over the estimator's options. Typical use: a
target-encoded log-odds column is a monotone score whose linear use is the
point, while a raw measurement benefits from the periodic embedding's flexible
1-D response.

`ft_transformer`'s tokenizer accepts `num_embedding_idx` on the same terms —
listed columns keep going through `num_embedding` as PLR tokens, the rest
become linear tokens (`x_j * w_j + b_j`, the FT-Transformer paper's own
numeric tokenizer) — so every numeric column still becomes exactly one
token, just via a different tokenizer. `tab_transformer` still rejects it:
its numerics bypass the transformer as a flat vector and never become
tokens, so there is nothing to route between. The exception is `"ple"`,
which embeds the listed columns inside that vector.

#### Columns with many rare values

A model learns something about each value of a category column. From two or three rows, it can
learn their noise as well. Product numbers, accounts or plates can have thousands of such values.
`cat_min_count=20` reads all values that fewer than 20 rows of `fit` have as one level:

```python
est = MasaClassifier(**realmlp_td_params("classification"), cat_min_count=20)
```

- It concerns columns that are read as categories and have more than `onehot_max_categories` values
  (9 by default). Columns with a numeric dtype are categories only if `categorical_features` names
  them.
- A value that `fit` never saw takes the same level, if at least `cat_min_count` rows of `fit` are in
  it. Otherwise it is unknown, as without the setting. Missing cells stay missing.
- `cat_encoding="hybrid"` chooses between one-hot columns and embeddings after merging.
- Rows count once, whatever their weight. Rows held out by `validation_fraction` do not count, but
  those of `validation_folds` do. `cross_fit` counts in each training part, so it can merge more
  values than a fit on all rows.
- `est.preprocessor_.rare_keys_` holds the merged values, by the position among the category
  columns. In `categories_`, the first of them stands for the level.

Try it on held-out rows, and also try leaving the column out. The table shows the change in test
loss (log loss, for Allstate RMSE) against the same model with all columns and without
`cat_min_count`. Each figure is the mean over two splits of one RealMLP, trained as for
[large tables](#large-tables) but with its best epoch alone. "Left out" removes the columns in which most rows have a rare value.

| Table | Training rows | Rows with a rare value | `cat_min_count=20` | Left out |
|---|---|---|---|---|
| SDSS17 | 37,500 | 93% to 94% in one column | -16.0% | -16.8% |
| road-safety | 67,500 | 15% to 18% in two columns | -4.7% | |
| Click_prediction_small | 75,000 | 74% to 87% in six columns | -2.7% | +0.4% |
| Diabetes130US | 37,500 | 6% to 7% in three columns | -0.2% | |
| Allstate_Claims_Severity | 75,000 | below 1% in every column | -0.2% | |

We had used road-safety and Click_prediction_small to choose this way of treating rare values among
three, so their numbers may be too good. The columns of these two are codes with a numeric dtype
that we named in `categorical_features`. On road-safety, the same codes read as numbers did better
still: 6% below the loss with `cat_min_count=20`. If your codes are numbers, compare with that too.

### Ensembling

| Parameter | Default | Meaning |
|---|---|---|
| `n_ens` | `1` | Seed-ensemble size: members train with seeds `random_state + i` and predictions are averaged on the probability/value scale. |
| `ens_mode` | `"loop"` | `"loop"` trains members sequentially (sharded across GPUs when several are visible). `"vectorized"` trains all members in one vmapped forward/backward (`torch.func`) — BatchNorm-free models only (`grn`, `realmlp`, `ft_transformer`, `gandalf`, `lnn`). Members share batches (shuffled by `random_state`) unless they have separate validation folds. `ema_decay`, `grad_clip` (per member), every `optimizer` and an explicit `amp=True` work in both modes; `amp="auto"` trains vectorized ensembles in float32. In fp16 (GPUs without bf16) the members share one loss scale, so an overflow in one skips that step for all. |
| `member_params` | `None` | One dict per member (length `n_ens`) of settings that replace the estimator's for that member: `learning_rate`, `weight_decay`, `label_smoothing` (classifier), `stop_epoch`, `random_state` and `model_params` (merged over the shared ones, and so are the `trunk_params` in it unless the member has another `trunk`). In vectorized mode, members whose networks compute the same graph train together and the rest in their own group (`ens_groups_`); learning rate, decay, smoothing and stop epoch never split a group, and neither do `realmlp`'s initialization, optimizer factors and scheduled dropout rate. `best_iterations_`, `best_scores_` and `member_evals_results_` report every member. |
| `ens_chunk_size` | `None` | Upper bound on the members trained together in vectorized mode. Use it when a large ensemble does not fit in memory; `None` trains each group at once. The parts draw their own dropout masks, and with `validation_folds` their own batches, so the split changes the result with either. |
| `candidate_budget` | `None` | For `tabr` / `modernnca` / `gnn`: bounds the retrieval corpus with a seeded, class-stratified subsample of at most this many training rows (memory/compute control on large data). This also removes those rows from training, for every epoch, to keep self-exclusion indices aligned. No-op for other models. |

`model="tabm"` adds a second, **inner** ensemble axis: `k` weight-shared
members inside one model (see the [`tabm` section](#tabm--tabm-parameter-efficient-deep-ensemble)).
It is orthogonal to `n_ens` and the two compose — `n_ens=m` trains `m`
independent TabM models for `m·k` members in total, in any `ens_mode`.

Member-level predictions are exposed on both axes:
`MasaRegressor.predict_members(X)` returns `(n, n_ens · k)`
(`(n, n_ens · k, n_targets)` for multi-output) and
`MasaClassifier.predict_proba_members(X)` returns `(n, n_ens · k,
n_classes)`, ordered outer-major (the `k` inner members of `models_[0]`
first), on the prediction scale — probabilities for classification, the
original target scale for regression. The mean over the member axis
reproduces `predict` / `predict_proba`, also if `member_params` gives the
outer members different `k`: each then counts as `k` members. The per-member
spread is the usual deep-ensemble uncertainty signal. With
`clip_predictions=True` members are clipped individually, so the
mean-equality holds only where clipping does not bind.

#### A second network

`n_ens=2` trains the same network again with another seed. On the tables that we tried, a better
partner for the preset was a narrower network that reads the ranks of the numbers. It also trains faster:

```python
from masamlp import FittedMean, MasaClassifier, realmlp_td_params

params = dict(realmlp_td_params("classification"),
              snapshots="cycle", early_stopping_rounds="cycle")
first = MasaClassifier(**params).fit(X_train, y_train, eval_set=[(X_valid, y_valid)])

params.update(numeric_scaler="midrank",
              model_params={**params["model_params"], "hidden_sizes": (128, 128, 128)})
second = MasaClassifier(**params).fit(X_train, y_train, eval_set=[(X_valid, y_valid)])

both = FittedMean([first, second])
```

On 62 public tables with 300 to 10,000 training rows, this mean had a test loss 1.6% lower on average
than the mean of two networks that differ only in their seed. It was lower on 29 of the 40 tables on which we
had chosen this network (now with new splits), and on 13 of 22 others. On one CPU core the second network took
0.56 times as long as one with another seed. For numbers, take `MasaRegressor` and
`realmlp_td_params("regression")`.

- **Often it hardly matters.** The loss was 0.1% lower in the median. Without the two best and the two
  worst tables it was 0.9% lower on average. On the worst table it was 8.5% higher.
- **On small tables it is less certain.** With up to 4,000 training rows (12 tables, and the 22 others cut to
  2,000 rows) the narrower partner was better on 21 of 34, by 1.0% on average and 0.1% in the median.
- **Not in place of the first network.** Alone, the narrower one was better than the preset on 32 of the
  62 tables, and 24% worse on one.
- **Not beside trees and an `xrfm`.** Added to [that mixture](#after-a-refit), with its refit, it lowered
  the loss on 11 of 22 tables. The median did not change, and the average (1.2% lower) came from one
  table. [Trees](#trees-as-the-second-model) come first: they take a small part of the time.

#### Trees as the second model

[`TreeMixClassifier` and `TreeMixRegressor`](#treemixclassifier--treemixregressor) do all of this section in one
`fit`. Here are the steps and what we measured of them, for a mixture of your own. If no trees can run where you
predict, see [one network that learned from trees](#one-network-that-learned-from-trees).

A second network with another seed makes much the same mistakes as the first. Boosted trees make
others, and on a CPU they take a small part of the time. [LightGBM](https://lightgbm.readthedocs.io)
is not part of masaMLP: `pip install lightgbm`.

```python
from masamlp import MasaClassifier, realmlp_td_params    # before lightgbm: see below
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

# X_all, y_all: your table. Leave out stratify if y_all holds numbers.
X, X_test, y, y_test = train_test_split(X_all, y_all, stratify=y_all, random_state=0)
X_train, X_valid, y_train, y_valid = train_test_split(X, y, stratify=y, random_state=0)

net = MasaClassifier(**realmlp_td_params("classification"),
                     snapshots="cycle", early_stopping_rounds="cycle")
net.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])

trees = LGBMClassifier(n_estimators=5000, learning_rate=0.05, num_leaves=63,
                       colsample_bytree=0.8, subsample=0.8, subsample_freq=1, n_jobs=1,
                       verbose=-1)
trees.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], callbacks=[early_stopping(200)])

p_net = net.predict_proba(X_valid)
p_trees = trees.predict_proba(X_valid).astype("float32")     # like the network's
share = min([0, 0.25, 0.5, 0.75, 1],                  # share of the trees
            key=lambda s: log_loss(y_valid, (1 - s) * p_net + s * p_trees))
proba = (1 - share) * net.predict_proba(X_test) + share * trees.predict_proba(X_test)
```

Rows that belong together, or are in time order, need [other splits](validation.md).

Choose the share with the original network. The copy from `net.refit(X, y)` has trained
on the validation rows too, so its predictions there cannot tell you how much to give the trees.
[Below](#after-a-refit) is what to do with the refit. Here the same rows also choose the epochs and the number of trees, which favors both models a
little. The gain below was measured this way, on separate test rows. For a stack that learns
more than one share, use [out-of-fold predictions](validation.md#one-fit-per-fold).

LightGBM needs text columns as pandas categories, with the same categories in every table, and dates as
numbers, such as `(X_all[c] - pd.Timestamp("1970-01-01")).dt.total_seconds()`. Convert both in `X_all`,
before the splits, and new rows in the same way.
Version 4.7 warns that `eval_set` is deprecated, but still takes it.
For numbers, take the regressors, `realmlp_td_params("regression")`, `predict`, the squared error and
splits without `stratify`.

PyTorch and LightGBM each bring an OpenMP library. On a Mac the two crashed the process in our
tests, unless `masamlp` was imported first and LightGBM had `n_jobs=1`. On Linux you can try
more threads.

On 42 public tables with 300 to 10,000 training rows (two splits each), this mixture had a test loss
2.2% lower on average than the mean of two RealMLPs (0.7% in the median), and lower on 33. The trees
took 4% of the time of the second RealMLP, on one CPU core.

- **Against one model alone,** the mixture had a loss 1.8% lower on average than whichever of the two
  was better on the validation rows, and lower on 34 tables. Alone, the RealMLP was better on 22 tables and
  LightGBM on 20. Neither was tuned to the table.
- **CatBoost as well, if you stop before the [`xrfm`](#after-a-refit).** Take the mean of LightGBM and
  [CatBoost](https://catboost.ai) in place of LightGBM, on validation rows, on new rows and for the
  refits. On 61 public tables with 300 to 10,000 training rows, the loss of network, trees and their
  refits was then 1.0% lower on average and 0.3% in the median. It was lower on 50 tables, equal on 5
  and 1.6% higher on the worst. We used 5,000 rounds at most, `learning_rate=0.05`,
  `early_stopping_rounds=200` and text columns as `cat_features`, with missing text as `"<NA>"`. For the
  refit, scale `tree_count_` like the rounds of LightGBM. With two classes or numbers the two fits of
  CatBoost took 0.15 times as long as the network and its refit on the median table, on one CPU core. **With three
  or more classes they can take very long:** 5 to 9 times as long on 5 of 9 such tables, and on
  a sixth they did not end within an hour.
- **Choose the share.** With equal weights the loss was 1.1% higher on average than with the chosen
  share, and 26% higher on the worst table, where the trees alone were much worse than the network.
- **With two classes and a rare one**, below 10% of the training rows but at least 25 of them, give LightGBM
  `min_child_weight=1`. With its default of 0.001 a single row of the rare class can move a leaf very far. On 8
  such public tables (0.2% to 9%, 2,900 to 75,000 training rows, new splits) it lowered the test loss of the refit
  of LightGBM alone by 17% on average and 0.5% in the median. Most of that came from the table with 0.2%, where
  the loss fell by 75%. The [whole recipe](#after-a-refit) gained 0.8% on average, 0.1% in the median and 5.2% on that table.
  Averaged over its splits, no table lost more than 0.03%. Single splits lost up to 1.6%.
  **Keep the default otherwise.** With fewer rows of the class, or with class weights that are small numbers, the
  trees may not split at all. On 37 other tables, two classes without a rare one or three and more classes, the
  recipe was the same on average, but up to 2.4% worse on a table.
- **With few rows it is less certain.** On the nine tables with fewer than 3,000 training rows the gain
  came from two of them, and the worst was 7% worse than two RealMLPs (507 training rows).
- **`xrfm` in place of the trees** gave 2.9% on average (1.0% in the median), lower on 37 tables, but it
  took 2.7 times as long in total as the second RealMLP, which stopped early (`early_stopping_rounds="cycle"`).
- **The next model on a small table** is an [`xrfm`](#xrfm--kernel-regression-with-a-learned-metric), not
  another seed. On 22 other public tables, cut to 3,000 training rows (four splits each), two RealMLPs,
  LightGBM and `xrfm_params()` had a test loss 4.4% lower on average than three RealMLPs and
  LightGBM (1.1% in the median, 1.7% without the three best tables). It was lower on 20 tables and at
  most 0.2% higher. Mix it in last, with a share chosen on the validation rows as above. On one CPU core
  it took 1.5 times as long as a RealMLP that stopped early on the median table and 4.7 times on the slowest.
  Beside a network, trees and their refits it [helped on larger tables too](#after-a-refit).
- **`xrfm` in place of the second RealMLP**, beside trees, is not confirmed: on nine tables with
  1,000 to 4,000 training rows the loss was 2.7% lower on average, but 0.7% higher without the two
  best tables.

##### After a refit

With the share of the trees chosen, add an `xrfm` and choose its share in the same way, but [not with more
than 10,000 training rows](#large-tables). Then train them again on the training and validation rows
together, here `X` and `y`. `X_new` are rows that none of the models has seen:

```python
from math import ceil
from masamlp import xrfm_params

share_kernel = 0
if len(X_train) <= 10_000:
    kernel = MasaClassifier(**xrfm_params()).fit(X_train, y_train)
    p_two = (1 - share) * p_net + share * p_trees
    p_kernel = kernel.predict_proba(X_valid)
    losses = {s: log_loss(y_valid, (1 - s) * p_two + s * p_kernel) for s in [0, 0.25, 0.5, 0.75, 1]}
    share_kernel = min(losses, key=losses.get)
    if len(X_train) > 4000 and losses[share_kernel] > 0.995 * losses[0]:
        share_kernel = 0                                # not worth the second fit

net_all = net
mixed, alone = (log_loss(y_valid, (1 - s) * p_net + s * p_trees) for s in (share, 1))
if len(X_train) <= 4000 or not share or mixed <= 0.995 * alone:   # not where the network adds little
    net_all = net.refit(X, y)
rounds = ceil(trees.best_iteration_ * len(X) / len(X_train))      # more rows, more trees
trees_all = LGBMClassifier(**{**trees.get_params(), "n_estimators": rounds}).fit(X, y)
r = 0.75 if len(X_train) > 3000 else 0.5                          # share of the refits
new_net = (1 - r) * net.predict_proba(X_new) + r * net_all.predict_proba(X_new)
new_trees = (1 - r) * trees.predict_proba(X_new) + r * trees_all.predict_proba(X_new)
proba = (1 - share) * new_net + share * new_trees

if share_kernel:                                                  # its second fit alone predicts
    if len(X_train) <= 4000:
        kernel_all = kernel.refit(X, y)                           # with the settings of the first
    else:                                                         # search again, for this bandwidth
        width = kernel.model_.refit_params()["settings"]["bandwidth"]
        kernel_all = MasaClassifier(**xrfm_params(), model_params={"bandwidths": [width]}).fit(X, y)
    proba = (1 - share_kernel) * proba + share_kernel * kernel_all.predict_proba(X_new)
```

For numbers compare root mean squared errors, or 0.99 instead of 0.995 with squared errors. With a share of 1
for the trees the network does not predict, and needs no refit.

We found this recipe on 42 public tables with up to 10,000 training rows and then tried it on 22 others,
once with 4,200 to 10,000 training rows and once cut to 2,000. The test loss against the
first network alone, all with `snapshots="cycle"`, as the average and the median over the tables (two
pairs of the 42 have the same rows and count once each):

| Prediction | 42 tables | 22 other tables | The 22 cut to 2,000 rows |
|---|---:|---:|---:|
| The network and the trees | 3.8% lower (1.3%) | 4.2% (2.2%) | 3.4% (2.4%) |
| Both and their refits | 6.4% (3.7%) | 8.3% (6.5%) | 5.0% (4.1%) |
| With an `xrfm` that always searched again | 8.5% (3.8%) | 16.0% (7.6%) | 9.5% (6.8%) |
| The same without its three best tables | 6.0% | 8.5% | 4.3% |

With the `xrfm` the loss was lower on 39 of 40, 21 of 22 and 21 of 22 tables.

- **What each part adds**, on the 42 tables and by rules that were fixed before the fits: the refits
  of network and trees lowered the loss by 1.8% and 0.8%, the `xrfm` with a chosen share by 1.3% and
  its second fit by another 1.0%.
- **Three quarters for the refits** instead of one half, and more rounds for the trees, lowered the loss
  by 0.9% on the 22 other tables with more than 4,000 training rows (0.5% in the median, lower on 17,
  at most 0.4% higher). With fewer than 3,000 rows three quarters gained nothing: the loss was 0.4%
  higher on nine tables and equal on the 22 cut to 2,000 rows.
- **The `xrfm` with more than 4,000 training rows** did little harm with a chosen share: no table lost
  more than 0.2%. The gain differs from table to table. On the 22 others it lowered the loss of the
  mixture by 8.4% on average and 1.5% in the median, on 28 of the 42 by 0.9% and 0.2%.
- **With up to 4,000 training rows, `refit` keeps the settings of the first fit.** A new search
  nearly always ends at other settings. Mostly that does no harm, but on one of the 22 tables cut to
  2,000 rows the loss was 37% higher. So we compared both ways on these 22, cut to 1,000 and to 3,000 rows
  and split anew, and on 12 with up to 4,000, all with one half for the refits. With `refit` the `xrfm` lowered the loss of the mixture
  by 4.8% on average and 1.4% in the median, on 32 of the 34, and raised it by at most 0.1%. After a
  new search the loss was lower by 4.7% and 1.4%, on 29 tables, and up to 2.9% higher on the others. With 1,000 rows alone, the loss
  still rose on the worst table, by 5.6% with `refit` and 5.7% after a new search.
- **With more rows, search again.** On 40 tables with 4,200 to 10,000 training rows, where the
  mixture took an `xrfm`, `refit` needed 42% of the time of a search over all settings (the shorter search
  below needs 55%). But the loss of the mixture was 0.2% higher on average and 16% on the worst table.
- **Skip the second `xrfm` where the first gains little.** On 52 tables with 4,200 to 10,000 training
  rows (two splits each) the `xrfm` lowered the validation loss by less than 0.5% in 62 of 104 cases, and
  in 31 of these its best share was 0. In the other 31, skipping the second fit raised the test loss by 0.2% on
  average and by 1.1% at worst. It saved 11% of the time of the whole recipe. With up to 4,000 rows there is
  little to save, because `refit` is fast.
- **Skip the refit of the network where it adds little to the trees**, with more than 4,000 training rows: the
  first fit then keeps the whole share of the network. We fixed the limit of 0.5% of the validation loss, then
  tried it on the 14 [large tables](#large-tables) with new splits. It skipped 23 of 56 refits, 19 of these on the
  six tables with numbers as the target. The test loss of the recipe was the same on average and 0.1% higher on the
  worst table, and it took 0.74 times as long (0.57 for numbers, 0.96 for classes). On the 52 tables with 4,200 to
  10,000 training rows it would have saved 5% of the time, with a loss at most 0.2% higher.
- **Search for one bandwidth the second time.** On the same tables we compared two searches
  with `screen_rows`, the second for the bandwidth of the first, with two full searches as in version 0.22.
  The loss of the mixture was the same on average, 1.6% higher on the worst table and 4.4% lower on the best.
  The two fits took 0.52 times as long. With both changes the recipe took 0.6 times as long as in 0.22, with
  a loss 0.1% higher on average and 2.1% on the worst table.
- **The time**, on one CPU core and on average over these tables: the network took 134 seconds, its refit
  135, the trees 4 and 3, and the `xrfm` 132 and, where it was fitted again, 197. In earlier runs on tables with up to
  4,000 training rows these were 28, 27, 3, 1 and 35, and the second `xrfm` took 65 seconds with a search and
  7 with `refit`.
- **Who gains?** Look at the first three fits. Where their mixture had a validation loss at least 10%
  below that of the network alone, on 8 of these 52 tables, the finished recipe lowered the test loss by at
  least 10% as well on 7. Of the other 44 tables it did so on 4. This limit and the 0.5% were chosen on the
  same tables, with other splits.
- **Choose its share.** In an earlier test a fixed quarter raised the loss by 18% on the worst table,
  where the `xrfm` alone was much worse than the network.
- **Only the refits** are less to keep, but the first fits guard against a refit that goes wrong. With
  3,000 to 10,000 training rows the mixture was as good on average without them. With fewer rows its
  loss was 1.2% higher on average, and 10% on the worst table. On the 14 [large tables](#large-tables) it
  was 0.8% higher on average and 0.1% in the median, and 8.9% and 3.1% on the two worst.

#### One network that learned from trees

If only a network can run where you predict, it can still learn from trees. Train
[CatBoost](https://catboost.ai) as well, and give the network labels that are half the true label and half what CatBoost
says of the row without having seen its label.

CatBoost takes categories as text, and `text` names these columns. In all tables, first turn into numbers what is not
a category: dates, such as `(pd.to_datetime(X["day"]) - pd.Timestamp("2020-01-01")).dt.days`, and with
`.astype(float)` columns of `Decimal`, as prices from a database often are. Numbers that are codes, such as a shop
number, are categories: `.astype("category")`.

```python
import numpy as np
import pandas as pd

text = list(X_train.select_dtypes(exclude=["number", "datetime", "datetimetz", "timedelta"]))

def word(v):     # 12 and 12.0 are one category, and so are True and 1
    if pd.isna(v):
        return "<NA>"
    whole = isinstance(v, (bool, np.bool_, int, float, np.number)) and float(v).is_integer()
    return str(int(v)) if whole else str(v)

plain = lambda X: X.assign(**{c: X[c].astype(object).map(word) for c in text})
```

For classes, each with at least two training rows:

```python
from catboost import CatBoostClassifier     # pip install catboost
from masamlp import MasaClassifier, realmlp_td_params
from sklearn.model_selection import StratifiedKFold

true = np.ravel(y_train)
assert pd.notna(true).all() and np.isin(y_valid, np.unique(true)).all()     # none missing, none only in y_valid
classes, numbers = np.unique(true, return_inverse=True)     # soft labels need the classes 0, 1, ...
numbers_valid = np.searchsorted(classes, np.ravel(y_valid))

params = dict(learning_rate=0.05, cat_features=text, verbose=0)
trees = CatBoostClassifier(iterations=5000, **params)
trees.fit(plain(X_train), numbers, eval_set=(plain(X_valid), numbers_valid), early_stopping_rounds=200)

teachers, taught = [], np.empty((len(X_train), len(classes)))
for others, part in StratifiedKFold(4, shuffle=True, random_state=0).split(X_train, numbers):
    teacher = CatBoostClassifier(iterations=trees.tree_count_, **params)
    teachers.append(teacher.fit(plain(X_train.iloc[others]), numbers[others]))
    taught[part] = teacher.predict_proba(plain(X_train.iloc[part]))
half = (np.eye(len(classes))[numbers] + taught) / 2

net = MasaClassifier(**realmlp_td_params("classification"),
                     snapshots="cycle", early_stopping_rounds="cycle")
net.fit(X_train, half, eval_set=[(X_valid, numbers_valid)])
proba = net.predict_proba(X_test)     # its columns are in the order of classes
labels = classes[proba.argmax(axis=1)]                         # net.predict gives the numbers 0, 1, ...
```

For a target of numbers:

```python
from catboost import CatBoostRegressor
from masamlp import MasaRegressor, realmlp_td_params
from sklearn.model_selection import KFold

true = np.ravel(y_train).astype(float)     # by position from here on, whatever the index of the table
params = dict(learning_rate=0.05, cat_features=text, verbose=0)
trees = CatBoostRegressor(iterations=5000, **params)
trees.fit(plain(X_train), true, eval_set=(plain(X_valid), y_valid), early_stopping_rounds=200)

teachers, taught = [], np.empty(len(true))
for others, part in KFold(4, shuffle=True, random_state=0).split(true):
    teacher = CatBoostRegressor(iterations=trees.tree_count_, **params)
    teachers.append(teacher.fit(plain(X_train.iloc[others]), true[others]))
    taught[part] = teacher.predict(plain(X_train.iloc[part]))
half = (true + taught) / 2

net = MasaRegressor(**realmlp_td_params("regression"), snapshots="cycle", early_stopping_rounds="cycle")
net.fit(X_train, half, eval_set=[(X_valid, y_valid)])
values = net.predict(X_test)
```

Rows that belong together must be in the same fold: take `StratifiedGroupKFold` for classes and `GroupKFold` for numbers.

We measured this on 17 public tables with 4,200 to 10,000 training rows, on which a tree model had been at least 3%
better than the network. We chose among four such labels on two splits of each table. On two new ones the network that
learned from CatBoost had a test loss 3.8% lower on average than the same network with the true labels (2% in the
median), and lower on all 17 tables (0.1% to 10.5%).

- **Only where trees are clearly better.** First compare the validation loss of `trees` with that of a network with the
  true labels. We have not measured tables on which the network is as good.
- **If trees can run there too, let them.** On none of these tables did this network reach CatBoost itself, which had a
  loss 10.3% below that of the plain network. A [mixture](#trees-as-the-second-model) of the plain network with LightGBM
  was better as well: the loss of the taught network was 4.0% higher on average. In place of the plain network in that
  mixture, the taught one gained only 0.5%.
- **CatBoost, not LightGBM.** With LightGBM as the teacher the loss was 2.2% lower on average, but 13% higher on the
  worst table. With only one tenth of the true label it was 1.4% higher on average.
- **It is not the softness of the labels.** With the predictions of LightGBM exchanged among the rows of one class, the
  loss was 2.3% higher than with the true labels.
- **The time.** On one CPU core all of this took 4 times as long as the plain network in the median. With three classes
  or more, CatBoost alone can take 20 times as long. The network predicts as fast as any other.

**Rows without a label help here.** If you have more rows than labels, such as customers whose outcome is not known yet,
let the four teachers label them, and train on both. The rows that you want to predict may be among them.

```python
from_trees = np.mean([t.predict_proba(plain(X_more)) for t in teachers], axis=0)     # X_more: rows without a label
both = pd.concat([X_train, X_more], ignore_index=True)
both = both.astype({c: "category" for c in text})     # or pandas makes numbers of categories such as 12
net.fit(both, np.concatenate([half, from_trees]), eval_set=[(X_valid, numbers_valid)])
proba = net.predict_proba(X_test)
labels = classes[proba.argmax(axis=1)]
```

For a target of numbers, `t.predict`, `y_valid` and `net.predict` take the places of `t.predict_proba`, `numbers_valid`
and `net.predict_proba`.

We hid the labels of two thirds of the training rows of the same 17 tables, which left 1,400 to 3,300 rows with a label
and twice as many without, from the same table. The 1,400 to 4,000 validation rows kept theirs: there
were about as many labels for validation as for training. On four new splits of each table:

| Test loss, on average | 12 tables with classes | 5 with numbers |
|---|---|---|
| Against the taught network without these rows | 3.1% lower, on all 12 (0.5% to 7.7%) | 5.3% lower, on all 5 (0.9% to 12.5%) |
| Against the plain network | 7.9% lower | 6.0% lower |
| Against CatBoost with the same labels | 1.6% higher, lower on 2 | 0.3% lower, lower on 4 |
| Against the plain network with the true labels of all rows | 0.3% higher | 3.3% higher |

- It is not the longer training: with each labelled row three times and none without a label, the loss was 2.9% higher
  than with these rows.
- The rows were drawn from the same table at random. Take rows that come from where the rows to predict come from.
- Fitting this network took 2.5 times as long as the taught one without them, in the median.

**For classes, made-up rows help where every row has a label.** Make twice as many as you have for training. Each is a
training row in which every value has a chance of 0.2 to be replaced by that of another row. The teachers label them:
put `made` in the place of `X_more` above.

```python
rng, n = np.random.default_rng(0), len(X_train)
made = X_train.iloc[rng.integers(n, size=2 * n)].reset_index(drop=True)
for column in made:
    swap = rng.random(2 * n) < 0.2
    made.loc[swap, column] = X_train[column].iloc[rng.integers(n, size=swap.sum())].array
```

We measured this on four more splits of the 12 tables with classes, with the labels of all 4,600 to 10,000 training
rows. The test loss was 2.6% lower on average than that of the taught network without these rows (1.8% in the median),
and lower on all 12 (0.5% to 6.0%). It was 7.2% lower than that of the plain network and 3.6% higher than that of
CatBoost.

- It is not the longer training: with each row three times and none made up, the loss was 2.4% higher than with these
  rows.
- Real rows without a label are better. With a third of the labels, as in the table above, they lowered the loss by 3.1%
  and made-up ones by 2.2%.
- For a target of numbers we do not recommend it. On the 5 tables, with a third of the labels, the loss was 0.9% lower
  on average and 3.7% higher on one of them.
- Fitting this network took 2.9 times as long as the taught one without them, in the median, and everything together 9
  times as long as the plain network.

### Hardware and execution

| Parameter | Default | Meaning |
|---|---|---|
| `device` | `"auto"` | `"auto"` resolves tpu > cuda > mps > cpu; or an explicit `"cpu"` / `"cuda"` / `"cuda:0"` / `"mps"` / `"xla"` / `"tpu"` (experimental — `"tpu"` requires the XLA backend to really be a TPU, `"xla"` accepts any, e.g. `PJRT_DEVICE=CPU`; needs `torch_xla`). With multiple GPUs and `n_ens > 1`, members train concurrently, one worker per GPU (see [devices.md](devices.md)). |
| `amp` | `"auto"` | Mixed precision on CUDA and XLA: `"auto"` follows each model's policy (bf16 where the device computes in it, else float32, and [fp16 for four models](devices.md#cuda); `tabr` and `modernnca` opt out on CUDA only, `gnn` follows its trunk but does not take fp16), `True`/`"on"` forces AMP, in fp16 on GPUs without bf16, `False`/`"off"` disables it. TPUs always use bf16 (never fp16) and need no gradient scaling. Wraps the training step only — see `amp_predict` for inference. |
| `amp_predict` | `False` | Opt-in bf16 autocast for evaluation and `predict` (training `amp` never covers them). `True`/`"on"` casts on XLA/TPU, bf16-capable CUDA, and CPU; warns and stays fp32 elsewhere. fp16 is never used. Expect prediction-scale differences at bf16 precision (~3 significant decimal digits); metrics and early stopping see the bf16 predictions when enabled. Measured on TPU v5e: rmse-equivalent, speed neutral (fp32 prediction is already fast there) — a memory/marginal knob. |
| `xla_fuse_steps` | `1` | XLA/TPU only (no effect on other devices): optimizer steps per XLA graph barrier. `K > 1` fuses `K` steps into one XLA program. **Measured on TPU v5e: keep 1** — compile time grows super-linearly with the fused graph and outweighs the ~20% steady-state dispatch saving at realistic fit lengths (see devices.md); an escape hatch for very long fits only. Deterministic for a fixed `K` (same seed + same `K` ⇒ same model); models whose training step draws device RNG (dropout, retrieval sampling) draw a different — equally random — stream under a different `K`, like changing `batch_size` does. RNG-free training is `K`-invariant. |
| `compile` | `False` | Opt-in `torch.compile` with eager fallback. Refused (warning) on XLA — the openxla backend trained inaccurately in TPU verification; lazy-tensor mode is the XLA path. |
| `n_threads` | `None` | Number of torch CPU threads that `fit` and `predict` use on a CPU (`None` = as many as the process uses). Afterwards the process has its former number again. |
| `verbose` | `0` | `0` is silent; `k > 0` logs the metrics every `k` epochs. |
| `random_state` | `42` | Seed for init, shuffling, and subsampling. On a Mac, `device="auto"` can select MPS, where fits with the same seed can differ. For repeatable results use `device="cpu"` with the same seed and thread settings. A seeded `fit` leaves the global generators of Python, NumPy and torch as it found them. `None` leaves the RNGs unseeded: fits differ and draw from the global generators. Fits that overlap in threads of one process share these generators and the number of threads, so their results vary: use processes, which is joblib's default. |

### MasaClassifier only

| Parameter | Default | Meaning |
|---|---|---|
| `class_weight` | `None` | `"balanced"` or a `{label: weight}` dict for hard-label classification; multiplied into `sample_weight` before the shared weighted reduction, so it composes with custom objectives. Not supported for soft targets. For balanced accuracy or macro F1, [choose the labels afterwards](#labels-when-rare-classes-count-as-much) instead. |
| `label_smoothing` | `0.0` | Label smoothing for the built-in logistic/softmax objectives. |

#### Probabilities for a log loss

With `label_smoothing=s` the training loss is lowest at `(1 - s) * p + s / n_classes`, not at the
true probability `p`. This puts a floor on the log loss where the classes are easy to tell apart.
Both RealMLP presets leave smoothing off for classification, and so should you. The paper has 0.1: set
it only to compare with the paper, or let `realmlp_td_params("classification", pytabkit_fidelity=True)`
do it.

On 15 public tables with up to 10,000 training rows, we trained one RealMLP per seed with
`realmlp_td_params("classification")` for 256 epochs (four seeds, best epoch on validation rows).
With smoothing at 0.1, test log loss averaged 3.8% higher than without (worse on 10 tables,
95% interval 0.5% to 7.2%) and 2.8% higher after fitting a temperature on validation rows
(worse on 11), with similar error rates (18.3% vs 18.5%) and AUC of 0.792 vs 0.800 on the
12 binary tables.

A fitted network is often too sure of itself. scikit-learn 1.8 or newer corrects that with one
number, a temperature, fitted on rows that were not used for training. Set them aside before the
first `fit` and leave them out of `refit` too. A refit on all rows leaves none for calibration
or scoring. Keep `X_calib` separate from the test rows. The class order in each row stays the same.

```python
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="temperature")
calibrated.fit(X_calib, np.asarray(y_calib))    # version 1.9.0 fails on most pandas Series
calibrated.predict_proba(X_test)
```

If no rows are left for a temperature, mix a thousandth of the class shares into the probabilities of a
single network. This limits the loss of a row that it is sure about and wrong:

```python
shares = np.array([np.mean(np.asarray(y_train) == label) for label in model.classes_])
proba = 0.999 * model.predict_proba(X_test) + 0.001 * shares
```

It is a guard, not a gain: on 37 public tables with up to 1,200 training rows it lowered the test log loss of one RealMLP
by 0.4% on average but by 0.03% in the median, and raised it by at most 0.2%. On the 25 of them with 3,750 training rows
it was 0.1% lower on average and up to 0.7% higher. A temperature did more, even one fitted on the `eval_set` rows that
had chosen the epochs: 1.0% on average and 0.6% in the median, but 2.0% higher on the worst table.

The mean of several members (`n_ens`) needs it less. scikit-learn's `log_loss` can warn that these
probabilities do not sum to one. They do up to the rounding of float32, about 1e-7, which does not
change the score.

#### Labels when rare classes count as much

`predict` returns the most probable class. That is right for the accuracy, but for the balanced accuracy or the macro
F1 it names rare classes too seldom. Train without weights and choose the labels from the probabilities:

```python
import numpy as np

proba = model.predict_proba(X_test)
shares = np.array([np.mean(np.asarray(y_train) == label) for label in model.classes_])

# balanced accuracy
labels = model.classes_[(proba / shares).argmax(axis=1)]

# macro F1: divide by a power of the shares, the one with the best score if the probabilities are right
def expected_f1(h):
    return np.mean([2 * proba[h == c, c].sum() / (np.sum(h == c) + proba[:, c].sum()) for c in range(len(shares))])

choices = [(proba / shares**b).argmax(axis=1) for b in np.arange(0, 1.51, 0.05)]
labels = model.classes_[max(choices, key=expected_f1)]
```

No label of `X_test` is needed, and no validation row. `y_train` holds labels here, not a probability for each class. If
you left out rows of the common classes, [divide by the shares that you kept](#weights-of-validation-rows) first.
For macro F1, predict many rows at once. For the F1 of one class,
take its term in place of the mean. The mean test score of 15 public tables, whose rarest class has 0.1% to 29% of the
rows, with up to 8,000 rows to train and validate:

| Score | The most probable class | Chosen as above | Trained with balanced weights |
|---|---|---|---|
| Balanced accuracy, TreeMix | 0.641 | **0.737** | 0.729 |
| Balanced accuracy, one RealMLP | 0.615 | **0.704** | 0.691 |
| Macro F1, TreeMix | 0.661 | **0.690** | 0.633 |
| Macro F1, one RealMLP | 0.630 | **0.658** | 0.607 |

Each time it was better than the most probable class on all 15 tables. Where the classes are about equally common there
is little to gain, and macro F1 can get a little worse. Balanced weights (`compute_sample_weight("balanced", y)`, for
the validation rows too) came close in the balanced accuracy only: better on 4 and 2 of the 15 tables, by at most 0.013. They also
spoil the probabilities: the log loss of TreeMix was 0.57 with them and 0.37 without.

#### Labels when one error costs more than another

If you know what each error costs, choose the label with the lowest expected cost. Train without weights here too:

```python
cost = np.array([[0, 1],     # a row of classes_[0]: cost of each label
                 [5, 0]])    # a row of classes_[1]: to miss it costs 5 times as much as a false alarm
labels = model.classes_[(model.predict_proba(X_test) @ cost).argmin(axis=1)]
```

It works for any number of classes, with one row and one column for each, in the order of `classes_`. If an error on a
row of the rarer class cost 5 times as much as the other one, the labels of TreeMix on 29 public tables of two classes,
with up to 8,000 rows to train and validate, cost 40% less on average than those of `predict` (median 38%). They cost
less on 27 tables and at most 0.3% more on the other two. Against one label for every row, the cheaper one, the median
was 20% less, and three tables cost up to 0.3% more.

#### Labels when the classes have an order

For ratings or grades, an error of two steps is worse than an error of one. Fit `MasaClassifier` or
`TreeMixClassifier` as usual, and take the median class instead of the most probable one: the first class at which
the sum of the probabilities reaches one half. It is the best answer for the mean absolute error, if the
probabilities are right.

```python
order = ["bad", "fair", "good"]     # all your classes, the lowest first
assert sorted(order) == sorted(model.classes_)
proba = model.predict_proba(X_test)[:, [list(model.classes_).index(c) for c in order]]
labels = np.array(order)[(proba.cumsum(axis=1) >= 0.5).argmax(axis=1)]
```

With `TreeMixClassifier` on 24 public tables whose target was cut into five ordered classes, this had a mean absolute
error 1.8% below that of the most probable class on average (median 1.2%), and at worst 0.6% above. It gave up 0.17
points of accuracy on average, and 2.8 at worst. Nothing else is needed for the order: a loss that knows it, four
yes-or-no models ("above the first class?" and so on), and the average with a regression on the class numbers did not
reliably give better probabilities.

#### A list of labels that holds the true one

To say "one of A and C" instead of "A" where the model is not sure, keep some rows away from every fit and set a limit
for each class there. Each class is then in the list for about 90% of its own new rows:

```python
import numpy as np
from sklearn.model_selection import train_test_split
from masamlp import TreeMixClassifier

X_fit, X_keep, y_fit, y_keep = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
model = TreeMixClassifier(validation_fraction=0.25).fit(X_fit, y_fit)

def limit(p, outside=0.1):                     # p: the probability of a class on its own kept rows
    k = int((len(p) + 1) * outside)
    return np.sort(p)[k - 1] if k else 0.0

proba = model.predict_proba(X_keep)
limits = [limit(proba[np.asarray(y_keep) == c, j]) for j, c in enumerate(model.classes_)]

inside = model.predict_proba(X_test) >= limits
labels = [list(model.classes_[row]) for row in inside]
```

It works with any classifier. On 9 public tables with 3 to 7 classes, with 94 to 1,000 rows kept away:

| List | Rows with the true label inside | The same for the worst class | Labels in a list |
| --- | --- | --- | --- |
| The most probable labels until they sum to 90% | 96% | 78% | 2.2 |
| One limit for all classes | 90% | 58% | 1.8 |
| **A limit for each class** | 90% | 86% | 2.4 |

- **A person should look at the rows with several labels, and at those with none.** In an empty list no class reached
  its limit, so the model is unsure there too. Under 1% of the rows of these tables had one.
- **With a good model, ask for more than 90%.** Where 97% of its labels are right, the lists can only leave out the true
  label in 10% of the rows if many are empty, and hardly any has two labels. If the classes are about equally frequent,
  set `outside` below the share of labels that the model gets wrong, such as 0.02. Stay at 0.1 if one class is rare, or
  keep more rows away: in a made-up table with a class of 3%, 0.02 put several labels into every list with 400 such rows,
  and into 24% of them with 2,000.
- A class with fewer than `1 / outside - 1` kept rows is in every list: that is 9 for 0.1, and 49 for 0.02. Two such
  classes made the lists of one table 4.9 labels long.
- The 90% are an average over rows like those kept away. If rows belong together or are in time order, keep whole
  groups or the latest rows away.

### MasaRegressor only

| Parameter | Default | Meaning |
|---|---|---|
| `objective_params` | `None` | Parameters of a built-in `objective` given by its name: `{"alpha": 0.9}` for `"quantile"`, `{"delta": 2.0}` for `"huber"`. Unlike an instance, they are saved with the model, so a loaded one can be refit. A name that the objective does not have is an error. |
| `target_standardize` | `True` | Standardize the target for training; predictions are transformed back, and metrics are computed on the original scale. Skipped for log-link objectives (`"poisson"`). |
| `clip_predictions` | `False` | Clip predictions to the observed target range (RealMLP-style). |

#### A range for each prediction

To say "between 210 and 290" instead of "250", keep some rows away from every fit and look at the errors there. This
gives ranges that hold about 90% of new rows, with a width of their own for small and for large predictions:

```python
import numpy as np
from sklearn.model_selection import train_test_split
from masamlp import TreeMixRegressor

X_fit, X_keep, y_fit, y_keep = train_test_split(X, y, test_size=0.2, random_state=0)
model = TreeMixRegressor(validation_fraction=0.25).fit(X_fit, y_fit)

def ends(errors, outside=0.1):
    errors, n = np.sort(errors), len(errors)
    k = max(int((n + 1) * outside / 2), 1)
    return errors[k - 1], errors[n - k]

pred = model.predict(X_keep)
cuts = np.quantile(pred, [0.25, 0.5, 0.75])            # four groups, from small to large predictions
group = np.searchsorted(cuts, pred, side="right")
errors = np.asarray(y_keep) - pred
shift = np.array([ends(errors[group == g]) for g in range(4)])

pred = model.predict(X_test)
low, high = pred + shift[np.searchsorted(cuts, pred, side="right")].T
```

It works with any regressor. On 25 public tables, with 165 to 1,000 rows kept away, the ranges held 90.6% of new rows
on average, and 89% to 94% on each table. Ranges of one width for all rows held 90.2%, but only 88% in the quarter with
the largest predictions. The interval score, which adds a penalty for the rows outside to the width, was 3.2% lower
with four groups on average (1.9% in the median), and at most 3.7% higher.

- The rows kept away do not train. Each group needs at least 19 of them for 90%, and had 41 or more here.
- The 90% are an average over rows like those kept away. If rows belong together or are in time order, keep whole
  groups or the latest rows away.

**A width for each row.** Two more networks, fitted to the ends of the range, tell where the target varies more. Used
only for the width, they make the ranges shorter at the same share of rows inside. These lines follow the ones above:

```python
from masamlp import MasaRegressor, realmlp_td_params

edges = [
    MasaRegressor(
        **realmlp_td_params("regression"), snapshots="cycle", early_stopping_rounds="cycle",
        objective="quantile", objective_params={"alpha": a}, validation_fraction=0.25,
    ).fit(X_fit, y_fit)
    for a in (0.05, 0.95)
]

def gap(X):
    return np.abs(edges[1].predict(X) - edges[0].predict(X))

usual = np.median(gap(X_keep))

def scale(X):                                         # 1 for a usual row, at least 1/2 and at most 2
    return np.sqrt(np.clip(gap(X) / usual, 0.25, 4)) if usual else 1.0

errors = (np.asarray(y_keep) - model.predict(X_keep)) / scale(X_keep)
shift = np.array([ends(errors[group == g]) for g in range(4)])
low, high = pred + scale(X_test) * shift[np.searchsorted(cuts, pred, side="right")].T
```

On other rows of the same 25 tables, the interval score was 2.9% lower than with the four groups alone (1.9% in the
median), lower on 23 tables and at most 0.8% higher. Both held 90.4% of new rows on average. In the quarter of the rows
with the largest `gap`, the four groups alone held 86% and these ranges 89%. The two networks added two thirds to the
training time.

- Do not take the two networks for the ends themselves. Without the kept rows such ranges held 88% on average and 83%
  on the worst table. Moved by a shift from these rows, they had 2.8 times the score of the four groups on one table.
- Two `TreeMixRegressor` with the same objective for network and trees, in place of the two networks, gained 3.2%
  instead of 2.9% and took twice as long. Two LightGBM fits cost almost nothing and gained 1.8%, but one table got 7.8%
  worse.

### MasaSurvival only

| Parameter | Default | Meaning |
|---|---|---|
| `n_intervals` | `None` | Number of intervals into which event times cut the time axis; the hazard of a row is a constant multiple of the common one inside each. `None` = a tenth of the number of events, at least 2 and at most 6 (`"cox"`: 5 and 30). Each holds the same share of the events; ends that fall on the same time are merged, so there can be fewer. |
| `times` | `None` | The times that count where none are asked for, such as `[90, 365]`: `predict` averages the probability of the event over them. `None` = the ends of the intervals, which depend on the training rows; `cross_fit` gives all its fits the same. Does not change the training. |

Its `objective` is `"hazard"` (default) or `"cox"`, and its
`eval_metric` is `"survival_nll"` (default), `"c_index"`, `"ibs"` or a metric of your own. See
[survival.md](survival.md).

## Shared embedding keys (inside `model_params`)

Accepted in `model_params` for **every** model; they configure the
`FeatureEmbedding` / token embedding, not the trunk.

| Key | Default | Meaning |
|---|---|---|
| `d_num_embedding` | `16` | Output dim per numeric feature for `"ple"` and the PLR-family embeddings. This is the shared embedding-width key used by TabM†. Token models ignore it in favor of the token width. |
| `n_frequencies` | `16` | Number of random frequencies for `"periodic"`/PLR embeddings. |
| `n_bins` | `48` | Quantile-bin count for `num_embedding="ple"`. Boundaries are fitted on training rows only at `linspace(0, 1, n_bins + 1)`, duplicate quantiles are removed, a constant column gets one bin, `n` rows get at most `n - 1` bins, and the fitted boundaries are serialized with the estimator. |
| `sigma` | `0.1` | Scale of the initial frequencies (`c ~ N(0, sigma²)`); the most sensitive periodic-embedding knob in arXiv:2203.05556. |
| `cat_emb_dim` | `None` | Per-column categorical embedding dim; `None` = auto (`min(32, max(2, round(1.6 · cardinality^0.56)))`). Token models ignore it (tokens are `d_token`/`d_block` wide). |
| `num_scaling` | `None` | Learnable per-feature scale on numeric inputs before embedding (RealMLP's scaling layer, trained at 6× lr there). `None` = none there; `False` also leaves out the one of `scale_position="first_layer"`. Defaults to `True` when `model` (or the `trunk` of `gnn`) is `"realmlp"` or `"realm"`. |
| `num_embedding_idx` | `None` | Positional form of the estimator's `num_embedding_cols`: a list of positions in the numeric block the embedding applies to; the rest bypass it. Output layout becomes `[embedded | bypassing | categorical]`, each block in ascending column order. Rejected for `tab_transformer` (numerics never become tokens there) unless `num_embedding="ple"`; accepted on `ft_transformer` (0.9.4), where the rest become linear tokens instead of bypassing — see [Input routing](#preprocessing-and-numeric-embeddings). |
| `n_mixtures` | `2` | Number of weighted averages built from `estimate_cols`. |
| `mixture_hidden` | `32` | Width of the network that chooses their weights. |

## Per-architecture parameters

Everything below goes in `model_params`. Defaults follow each paper's
reference configuration (see [attribution.md](attribution.md)); ranges cited
in the sizing notes come from the named papers or reference packages — where
a model has no published tuning space, the note only says what each knob
does. `realmlp` and `realm` have a width for every layer (`hidden_sizes`). Most others keep one
width in all layers, as in their papers: size them with this width (`d`, `d_token`, `d_block`)
and the number of layers (`n_blocks`, `n_layers`).

### `resnet` — TabularResNet

| Parameter | Default | Meaning |
|---|---|---|
| `n_blocks` | `3` | Number of residual blocks (depth). |
| `d` | `192` | Main width: block input/output dim, projected from the embedding. |
| `d_hidden_factor` | `2.0` | In-block expansion: hidden dim = `d × d_hidden_factor`. |
| `dropout1` | `0.25` | Dropout after the in-block ReLU — the main regularizer. |
| `dropout2` | `0.0` | Dropout after the second in-block linear (before the skip add). |

**Sizing notes.** Depth and width are `n_blocks` and `d`; defaults are the
paper's baseline configuration (Gorishniy et al. 2021, arXiv:2106.11959).
Regularize with `dropout1` first; `dropout2` stays 0 in the reference
defaults.

### `tabm` — TabM (parameter-efficient deep ensemble)

| Parameter | Default | Meaning |
|---|---|---|
| `variant` | `"mini"` | `"mini"` preserves masaMLP 0.9.2 byte for byte: one input adapter, shared plain MLP, independent heads. `"full"` is headline TabM: every backbone linear has shared `W` plus member-specific `r`, `s`, and bias, with an independent head. |
| `k` | `32` | Inner-ensemble members, vectorized on a static `(n, k, d)` axis. |
| `d` | `512` | Backbone width. |
| `n_blocks` | automatic | Plain `Linear → ReLU → Dropout` depth. Mini stays at 3. Full defaults to 3 with raw numerics and 2 when a numeric embedding is configured, matching `TabM.make`. A table without numeric columns has nothing to embed and gets 3. |
| `dropout` | `0.1` | Dropout after every backbone activation. |
| `adapter_std` | `0.5` | Mini-only std of its legacy input adapter `N(1, adapter_std)`. Full uses the official initialization: chunk-shared first `r` is random ±1 for raw input (and a table without numeric columns) or `N(0,1)` with a numeric embedding; every later `r` and every `s` starts at one. |
| `preserve_output_bias_init` | automatic | Keep the biases the head was built with instead of starting it at the optimum of the target (class log odds, or the log mean for `"poisson"`). Automatic is `True` for full, whose official start has independent random biases near zero, and `False` for mini. Set it to `False` for full if the target is not standardized and far from zero, as with `"poisson"` and large counts: the head has to learn that offset otherwise. |
| `first_layer_groups` | `None` | Full-only integer group ID per `embedding.feature_chunk_sizes` entry; `-1` is shared across groups. Hidden units cycle through sorted nonnegative groups, with all other first-layer connections fixed to zero. Initial active weights are rescaled for their effective fan-in. |
| `member_feature_mask` | `None` | Full-only `k` lists of booleans, one per embedding feature chunk. False removes that entire chunk from the member in training and prediction. Each member must retain at least one chunk. Fixed masks are saved with the model. |
| `brier_coefficient` | `0.0` | Full-only nonnegative auxiliary squared probability error for **binary classification**, added to the primary objective through trainer-weighted per-row terms. Requires one logit; use only with binary targets in `[0,1]`. Soft targets and independent member weights are supported. Zero creates no term tensors. |
| `linear_skip_idx`, `linear_skip_lr_factor` | `None`, `1.0` | As in [`realmlp`](#realmlp--realmlp-td-s): a zero-initialized linear map from these numeric inputs onto the output, shared by all members. The estimator sets them from `linear_skip_cols`. |
| `mixture_alpha` | `0.0` | Full-only finite coefficient in `[0,1]` mixing mean-member BCE with BCE of the deployed probability mean. Positive values require the built-in `BinaryLogistic` objective, one binary logit, and `share_training_batches=True`; hard and soft targets and sample weights are supported. Multiple outer members require `ens_mode="loop"`. |

These four options are experimental departures from the paper defaults. They
retain the full model's shared backbone weights, member adapters, independent
heads, and probability-mean prediction. Default values preserve initialization
and the original state-dict layout. Chunk indices describe the **embedding
output**, not input dataframe order: selectively embedded numeric chunks come
first, then bypass numeric/one-hot chunks, then embedded categorical chunks.
Use the fitted preprocessor and embedding routing to derive this ordering.
Connectivity restricts only the first layer; later dense layers can mix groups.
Member masks do not add inverse-retention scaling.
The Brier option follows the training-terms interface's existing execution
limits (outer vectorized ensembling rejects enabled hooks). With coefficient
zero, no hook is attached and the original outer ensembling support is intact.

With `mixture_alpha=alpha`, the primary loss for shared row target `q` is
`(1-alpha) * mean_m BCE(q, sigmoid(z_m)) + alpha * BCE(q, mean_m sigmoid(z_m))`.
The trainer computes both mixture log probabilities as
`logsumexp_m(logsigmoid(+/-z_m)) - log(k)` for stability at extreme logits;
objectives still see flattened rows. Row sample weights use the existing
weighted mean, with no extra weight factor. The built-in objective's current
label smoothing applies to both BCE branches (including scheduled smoothing).
Custom objectives and regression objectives are rejected for positive alpha.

If Brier is also enabled, the total per-row risk adds
`brier_coefficient * mean_m (sigmoid(z_m) - q)**2`, using the unsmoothed target
as before. This auxiliary disagreement penalty remains even at `alpha=1`;
Brier is neither scaled by `(1-alpha)` nor changed to a squared mean error.
Model regularizers, if supplied, are still added once after data reduction.
Positive alpha rejects independent member batches even with `k=1` and rejects
`ens_mode="vectorized"` when `n_ens>1`; `n_ens=1` uses the ordinary trainer and
is allowed. Alpha zero keeps all prior execution support and exact arithmetic;
`k=1` also bypasses mixture arithmetic for every valid alpha. Group and member
masks compose unchanged. The option is saved in model configuration, adds no
state-dict tensors, and never affects `predict_proba` or `predict_proba_members`.

Full layers initialize shared weights and initially equal member biases from
`U(-1/sqrt(fan_in), 1/sqrt(fan_in))`; the independent head initializes both
member weights and biases from the same fan-in bounds, unless
`preserve_output_bias_init=False` sets the biases. PLE-vB uses the fixed
`[1, …, 1, fraction-in-current-bin, 0, …, 0]` encoding, a zero-initialized
per-feature PLE projection, and a linear residual embedding with no
activation. Thus `model="tabm"`, `model_params={"variant": "full"}` plus
`num_embedding="ple"` is TabM†; `plr-lite` is a Fourier/periodic embedding
and is not TabM†.

`masamlp.tabm_params()` returns the authors' default recipe, for `fit` with an
`eval_set`. For a faithful paper-scale run, set the training protocol explicitly:

| Aspect | Paper/official value | masaMLP setting |
|---|---:|---|
| Variant / members | full / 32 | `model_params={"variant": "full", "k": 32}` |
| Width / depth / dropout | 512 / raw 3 or PLE 2 / 0.1 | `d=512`; automatic `n_blocks`; `dropout=0.1` |
| PLE | quantile PLE-vB, 48 bins, width 16 | `num_embedding="ple"`; `n_bins=48`; `d_num_embedding=16` |
| Optimizer | AdamW, lr 0.002, wd 0.0003 | `optimizer="adamw"`; `learning_rate=0.002`; `weight_decay=0.0003` |
| Schedule / stop / clip | none / patience 16 / global 1.0 | `lr_scheduler="none"`; `early_stopping_rounds=16`; `grad_clip=1.0` |
| Batch protocol | 1024 at this scale; independent members | `batch_size=1024`; `share_training_batches=False` |

Training remains the mean of per-member losses; classification prediction
is the mean of per-member probabilities, and regression prediction is the
mean value. Early stopping monitors the one joint ensemble-average metric.
The inner axis composes with outer `n_ens` in loop or vectorized mode.

### `realmlp` — RealMLP-TD-S

| Parameter | Default | Meaning |
|---|---|---|
| `hidden_sizes` | `(256, 256, 256)` | Width of every hidden layer, fully free — e.g. `(512, 256, 128)` gives a tapered 3-layer MLP. |
| `activation` | `"mish"` | `"mish"`, `"selu"`, `"relu"`, or `"silu"`. The classifier switches the default to `"selu"` (RealMLP-TD-S uses SELU for classification). |
| `dropout` | `0.0` | Dropout after each activation. The TD recipe uses 0.15, scheduled. |
| `dropout_schedule` | `"none"` | `"none"` or any [shared per-step schedule](#shared-per-step-schedules). |
| `use_parametric_act` | `False` | Learnable per-unit activation scale (RealMLP-TD), trained at `act_lr_factor`. |
| `act_lr_factor` | `0.1` | Learning-rate factor for the parametric activations. |
| `plr_lr_factor` | `1.0` | Learning-rate factor for the numeric-embedding parameters (RealMLP-TD uses 0.1 with PBLD). |
| `init_mode` | `"ntp"` | `"ntp"` — weights and biases both `N(0, 1)`, the standalone TD-S reference's init. `"std+he5"` — pytabkit's RealMLP-**TD** init, applied layer by layer on a batch of training rows: each weight is rescaled so its pre-activations have unit sample std, and each bias is minus a random Exp(1)-simplex combination of five sampled pre-activations of that unit. `"std+negud2"` uses the same weight normalization with bias `-mean(pre) - sqrt(3)*std(pre)*U(0,1)` (population std). These data-driven modes require the estimator to supply training rows; direct construction alone does not run initialization. Only `std+negud2` with `zero_init_output=False` preserves this output bias instead of applying the estimator's class-prior bias. |
| `zero_init_output` | `True` | Zero-initialize the output layer (RealMLP-TD-S). RealMLP-TD does **not** — set `False` to init it like any other layer. |
| `scale_position` | `"input"` | Where the learnable diagonal gain sits. `"input"` scales the raw numeric features before any embedding (TD-S, and what `num_scaling` builds). `"first_layer"` moves it to the first hidden layer's input — after the numeric embedding and beside the one-hots and categorical embeddings — which is where RealMLP-TD's `add_front_scale` puts it. `num_scaling=False` leaves out both. |
| `scale_lr_factor` | `6.0` | Learning-rate factor for the scaling layer. RealMLP-TD's tuned configurations use values around 2–10. |
| `first_layer_lr_factor` | `1.0` | Extra learning-rate factor on the first hidden layer's weight **and** bias (pytabkit applies it to both, and to neither the scaling layer nor the numeric embedding). |
| `first_layer_groups` | `None` | Opt-in disjoint source groups for the first hidden layer. A list of lists partitioning indices of `embedding.feature_chunk_sizes` exactly once; each group gets a contiguous, nearly equal share of first-layer units and its own active-fan-in normalization. Whole embedded feature chunks stay together. Later layers remain dense. `None` or one full group preserves the dense model and RNG draws. Requires a hidden layer with at least one unit per group. Groups address the embedding output order (embedded numerics, bypass numerics, then categorical embeddings), including any preprocessing expansion; callers own semantic source mapping. Fixed masks constrain both training and data-driven initialization and persist through save/load. |
| `tower_groups` | `None` | Opt-in parallel towers separated through every hidden layer. A list of lists partitioning indices of `embedding.feature_chunk_sizes` exactly once, using the same whole-chunk contract and embedding output order as `first_layer_groups`; callers own semantic source mapping. Requires at least one hidden layer and positive widths; mutually exclusive with `first_layer_groups`. Every tower's first linear receives `first_layer_lr_factor`. Data-driven initialization and scheduled dropout reach every tower, and coordinate index buffers persist through save/load. |
| `tower_remainder` | `False` | Add the ordinary dense network over all features to the sum of the towers. Towers capture what each group explains on its own, the dense part captures interactions between groups. |
| `tower_hidden_sizes` | `None` | Layer widths of each tower; `None` uses `hidden_sizes`. With `tower_remainder=True`, `hidden_sizes` describes the dense network, so small towers can sit beside a large one. |
| `bias_lr_factor` | `0.1` | Learning-rate factor for every NTP bias (biases also never receive weight decay). |
| `linear_skip_idx` | `None` | Positional form of the estimator's `linear_skip_cols`: positions in the numeric block that also feed a zero-initialized linear map onto the output (`raw = trunk(x) + x_skip @ W_skip + b_skip`), read *before* the scaling layer and any numeric embedding. Its parameters form their own optimizer group at `linear_skip_lr_factor` with zero weight decay. |

**Sizing notes.** `hidden_sizes` is the whole architecture: length = depth,
entries = per-layer width. The `(256, 256, 256)` default is the RealMLP-TD(-S)
architecture of Holzmüller et al. 2024 (arXiv:2407.04491). This model is
about its *training recipe* as much as its shape — pair it with
`masamlp.realmlp_params(task)` or `realmlp_td_params(task)` rather than
tuning in isolation.

With two or more `tower_groups`, `hidden_sizes` gives the widths of **each
tower**. Their readouts add with per-tower NTP normalization and one shared
output bias (`logit = sum_g readout_g(tower_g(x_g)) + b`), with no hidden-layer
mixing or gate; any linear skip is added as usual. Groups in `tower_groups` and
`first_layer_groups` may list column names instead of positions, for example
`[["age", "income"], ["city", "country"]]`. A name covers everything made from that
column: its embedding, one-hot block, missing indicator and, for the leftmost of
`estimate_cols` in the table, the averages. `tower_groups=None` or a
single full group (in any order) uses the original dense path, preserving
state, RNG draws, optimizer-group ordering, and predictions exactly. The widths of a
single full group are `tower_hidden_sizes`, if given.

### `realm` — RealM (RealMLP + full BatchEnsemble)

The `realmlp` architecture with `k` weight-shared members, TabM-style. The
original `realmlp` knobs carry over (`hidden_sizes`, `activation`,
`dropout`, `dropout_schedule`, `use_parametric_act`, `act_lr_factor`,
`plr_lr_factor`, `init_mode`, `zero_init_output`, `scale_position`,
`scale_lr_factor`, `first_layer_lr_factor`, `bias_lr_factor`) with the same
meaning; the table below is only the ensembling half. RealM retains its
original activation choices (`mish`, `selu`, `relu`), initialization modes
(`ntp`, `std+he5`) and dropout schedules (`none`, `flat_cos`). The new SiLU,
`std+negud2` and additional dropout schedules apply to `realmlp` only. See
[realm.md](realm.md).

| Parameter | Default | Meaning |
|---|---|---|
| `k` | `8` | Ensemble members. Each layer keeps **one shared weight matrix** and gives every member a rank-1 input adapter `r`, output adapter `s`, its own bias and its own output head, so parameter cost stays near one backbone — but **compute is ~k member-forwards** and one `(n, k, d)` activation grows linearly in `k`. `k=1` is RealMLP plus an (unused) rank-1 reparametrization. Start at 8/16; `k=32` is a scale-up confirmation. |
| `member_init` | `"auto"` | Init of the **first** adapter — the one that turns the shared embedding into k different member representations. `"auto"` follows masaMLP's adapter convention: `"normal"` (`N(1, adapter_std)`) when a numeric embedding is configured, `"signs"` (random ±1) when the numeric features enter raw. `"ones"` is the degenerate parity mode — every member starts *and stays* identical — kept as a control and for the k=1 equivalence test. |
| `adapter_std` | `0.5` | Std of the `"normal"` first-adapter init `N(1, adapter_std)` (masaMLP's `tabm` convention). |
| `adapter_lr_factor` | `1.0` | Learning-rate factor for every **per-member** parameter: the first adapter, each layer's `r`/`s`, and the head weight. The per-member biases keep RealMLP's `bias_lr_factor` and zero weight decay, with this factor applied on top — so at `1.0` every group's effective (lr, wd) factor equals RealMLP's. TabM's tuning space is {1, 2, 4}. |

**Sizing notes.** RealM's members train as independent predictors on the
**mean of their per-member losses** (never the loss of the mean prediction),
and the per-epoch metric — hence the single, **joint** best epoch — is
computed on the member-averaged prediction, which is also what
`predict_proba` returns. `linear_skip_idx` and `linear_skip_lr_factor` work as in
`realmlp`, with one map for all members. `ens_mode="vectorized"` is rejected: `realm`
already vectorizes its inner ensemble, and the outer `n_ens` axis composes
with it in the default loop mode. Pair with
`masamlp.realm_td_params(task, k=...)`.

### `ft_transformer` — FT-Transformer

| Parameter | Default | Meaning |
|---|---|---|
| `n_blocks` | `3` | Transformer blocks (depth). |
| `d_block` | `192` | Token width; must be divisible by `attention_n_heads`. |
| `attention_n_heads` | `8` | Attention heads. |
| `attention_dropout` | `0.2` | Dropout inside multi-head attention. |
| `ffn_d_hidden_multiplier` | `4/3` | FFN hidden dim = `d_block × multiplier` (ReGLU feed-forward). |
| `ffn_dropout` | `0.1` | Dropout inside the FFN. |
| `residual_dropout` | `0.0` | Dropout on both residual branches. |
| `k` | `1` | TabM-style inner ensemble members (ADR 0005 §4): a per-member multiplicative adapter on the feature tokens, a shared attention backbone + `[CLS]` query, and a per-member output head; predictions averaged on the probability scale. `k=1` is the plain FT-Transformer (byte-identical module tree — pre-0.6.0 checkpoints load). Composes with the outer seed ensemble `n_ens`. |
| `adapter_std` | `0.5` | Std of the per-member adapter init `N(1, adapter_std)` (used only when `k>1`); members start near the single model and diverge during training. |

**Sizing notes.** Defaults are the reference package's
`get_default_kwargs(n_blocks=3)` (rtdl_revisiting_models, arXiv:2106.11959);
the reference scales `d_block` and the dropouts together with `n_blocks` in
its presets, so when you deepen the model, widen it too. Compute grows
quadratically with the number of features (attention over one token per
feature). Inner ensembling (`k>1`) recommends `k=4–8` here: the members fold
into the batch dim so the shared attention runs ~k× the compute (unlike the
MLP-backbone `tabm`, where `k=32` is cheap) — and ~k× the *memory* per
forward call, since every chunk `predict_transformed` runs (per-epoch eval,
`predict_proba`/`predict_members`) effectively becomes `chunk_size * k` rows
through attention at once. `eval_batch_size` is the mitigation: it is a
pure memory knob (identical predictions at any value)
already applied to every prediction path, so lower it when `k` is large and
the device is memory-constrained: on a TPU v5e-8 chip with 15.75 GB, `k=8` ran
out of memory at the default `8192` and fitted with a smaller one.

### `tab_transformer` — TabTransformer

| Parameter | Default | Meaning |
|---|---|---|
| `d_token` | `32` | Width of the categorical tokens; must be divisible by `n_heads`. |
| `n_layers` | `6` | Transformer blocks over the categorical tokens (depth). |
| `n_heads` | `8` | Attention heads. |
| `ffn_d_hidden_multiplier` | `4.0` | FFN hidden dim = `d_token × multiplier`. |
| `dropout` | `0.1` | Dropout in attention and FFN. |
| `head_dropout` | `0.0` | Dropout in the final MLP head. |

**Sizing notes.** Defaults follow Huang et al. 2020 (arXiv:2012.06678). Only
categorical features go through the transformer; numerics bypass it into the
`(4×, 2×)` MLP head, whose width scales automatically with the token count.
With few categorical columns the transformer part is nearly idle — prefer
`ft_transformer` there.

### `danet` — Deep Abstract Network

| Parameter | Default | Meaning |
|---|---|---|
| `n_layers` | `8` | Abstract Layers (depth); must be even and ≥ 2 (each block holds two on the main path). |
| `k` | `5` | Sparse feature-group masks per Abstract Layer. |
| `base_outdim` | `64` | Per-block output width. |
| `virtual_batch_size` | `256` | Ghost BatchNorm chunk size; keep it ≤ the effective `batch_size`. |
| `dropout` | `0.1` | Dropout on the block shortcut and before the head. |

**Sizing notes.** `n_layers` counts Abstract Layers as in the paper (Chen et
al. AAAI 2022, arXiv:2112.02962): the published DANet-20/24/32 variants are
`n_layers=20/24/32`; the default 8 is a deliberately lighter net. Capacity
also grows with `k` (more feature groups) and `base_outdim` (wider groups).

### `tabr` — TabR (retrieval-augmented)

| Parameter | Default | Meaning |
|---|---|---|
| `d_main` | `96` | Main width of encoder, retrieval module, and predictor. |
| `d_multiplier` | `2.0` | Hidden dim of the internal blocks = `d_main × d_multiplier`. |
| `encoder_n_blocks` | `0` | Residual blocks before retrieval. |
| `predictor_n_blocks` | `1` | Residual blocks after retrieval. |
| `context_size` | `96` | Nearest training rows retrieved per prediction. |
| `dropout0` | `0.1` | Dropout inside blocks and the value transform. |
| `dropout1` | `0.0` | Dropout on block outputs. |
| `context_dropout` | `0.2` | Dropout on the retrieved-context attention weights. |
| `candidate_chunk_size` | `8192` | Streaming chunk for the candidate search — a pure memory knob (peak memory is batch × chunk instead of batch × corpus). |

**Sizing notes.** These are smaller masaMLP defaults, not the reference configuration of
Gorishniy et al. 2023 (arXiv:2307.14338; reference width 265, here 96). `context_size` is the retrieval knob; `d_main`
the width knob. Training cost grows superlinearly with the corpus — on large
data bound it with the estimator's `candidate_budget`. A regression
needs one output for each target.

### `modernnca` — ModernNCA (retrieval-augmented)

| Parameter | Default | Meaning |
|---|---|---|
| `dim` | `128` | Width of the learned metric space (encoder output). |
| `d_block` | `512` | Hidden width of the optional encoder MLP blocks. |
| `n_blocks` | `0` | Encoder MLP blocks; `0` = a plain linear encoder (the paper's default). |
| `dropout` | `0.1` | Dropout inside the encoder blocks. |
| `temperature` | `1.0` | Scales the negative distances before the softmax over neighbors. |
| `sample_rate` | `0.5` | Fraction of non-batch training rows used as candidates each step (in `(0, 1]`). |
| `candidate_chunk_size` | `8192` | Streaming chunk for inference over the whole corpus (memory knob, as in `tabr`). |

**Sizing notes.** The architecture follows Ye et al. 2024 (arXiv:2407.03257); estimator
training defaults do not reproduce the official recipe. The
paper's strongest configuration adds PLR-lite numeric embeddings
(`num_embedding="plr-lite"`) and trains with lr 0.01, weight decay 2e-4.
`sample_rate` trades step cost against gradient quality; inference always
uses the full corpus (bound it with `candidate_budget`).

**Objectives.** A regression output is a weighted mean of training targets. With a log
link (`objective="poisson"`, or `transform="exp"` in `make_objective`) the network returns
its logarithm, so that the prediction is that mean. A fit raises an error for other
links, and for an objective that needs more or fewer outputs than there are targets.
Classification needs `"softmax"` outputs, or one `"sigmoid"` output for two classes.

### `gnn` — graph network over the rows

| Parameter | Default | Meaning |
|---|---|---|
| `trunk` | `"realmlp"` | The network that reads each row: any model that takes one vector per row and retrieves nothing (`"realmlp"`, `"realm"`, `"tabm"`, `"resnet"`, `"grn"`, ...). |
| `trunk_params` | `None` | Its own `model_params`. The options of the shared embedding (`cat_emb_dim`, `num_scaling`, ...) may be given here or in `model_params`. |
| `n_keys` | `16` | Columns and pairs of columns whose equal values connect rows, at most. `0`: none. |
| `pair_keys` | `True` | Whether pairs may connect rows. |
| `key_columns` | `None` | Columns that must or must not connect rows, by name: `{"force": ["store", ["store", "item"]], "forbid": ["week"]}`. A forced key (a column or a pair) needs no evidence and is never cut by `n_keys`, but counts towards it: with `n_keys=0` only the forced ones connect rows. A forbidden column joins no pair either. `None`: the training rows decide. |
| `id_min_count` | `20` | In a column that connects rows, a category with at most this many rows reads as unknown in the trunk, and its level comes from the messages. A later fit from this one (`init_model`) with more rows of it starts from the embedding of the unknown category. `0`: never. |
| `neighbor_heads` | `0` | Learned neighborhoods; `4` is a good number to try. `0`: none, only shared values connect rows. |
| `neighbor_dim` | `4` | Dimensions of each neighborhood. |
| `neighbor_rows` | `1024` | Training rows drawn per step for the neighborhoods. Prediction reads four times as many. |
| `candidate_chunk_size` | `8192` | Training rows per forward pass when what they pass on is computed (memory knob, as in `tabr`). |

**What it adds.** Each training row passes on its target minus the mean and minus half of
the trunk's prediction: partly what its own columns do not explain, partly the target
itself, because the trunk has seen that row and explains it too well. A row receives the
shrunken sum from the rows that share a value with it and from those near it. Use it for ids
and other categories with few rows each, for numbers that repeat exactly, and for entities
that only two columns together identify. The number of rows that share a value is an input
of its own. For a log link (`objective="poisson"`) the level is multiplicative, and robust
objectives (`"mae"`, `"huber"`, `"quantile"`) limit what a row passes on to five robust
standard deviations. The weights of the messages learn at 30 times the `learning_rate`,
since a short fit must settle them, but at most at 0.03; `param_factors={"message_*":
{"lr_factor": 0.1}}` slows them down further.

**What connects rows.** At least 16 values of a column must occur in two rows or more, and
its groups must differ on the training rows by more than luck explains; the bar rises with
the number of columns, and it is higher for pairs. One-hot columns have two values and
connect nothing alone, only in a pair with another column: use `cat_encoding="embedding"`
or `"hybrid"`. That includes `realmlp_params()`, which sets `"onehot"`. In a pair, a number with many values is first cut
into 16 quantile bins, so a pair can also be an interaction of two continuous columns. If
nothing passes, the trunk trains alone, with a warning. `key_columns` overrules the choice,
for an id whose effect is too weak to be found, or a column whose groups will not come back,
such as a date; the inner network and the neighborhoods still read a forbidden column.
Values are compared after preprocessing: a missing number counts as the value it was
imputed with, and the default scaler moves numbers beyond the training range onto its ends.

**Leakage.** In training, a row never receives what it passed on itself. The sums are added
after the last layer with weights that cannot be negative, so the network cannot recover a row's target
from its group's total. Copies of a row carry its target, so a training row does not
receive theirs either, and in the number of rows that share a value copies count once.
Equal inputs with equal targets may be copies or repeated measurements, so one decision holds
for the table. For classes, and targets with few values, nearly all groups of equal rows must
agree. For other targets the equal rows are copies if on average more than 5% of the mean of
a row's equals is its own target, beyond the agreement that rounding explains; values that
many groups of equal rows share, such as zeros, are not counted. Then a row leaves out all
rows equal to it, repeated measurements among them; otherwise they inform each other like any
rows. Repeated measurements can pass for copies where one part of the table is rounded more
than the rest. A column that numbers the rows (a row number, a saved index, a time stamp)
makes every row different and hides the copies: drop it. `predict` does not know which rows
it was trained on: for a training row it includes what the row itself passes on, so use other rows
for scores.

`est.model_.connections()` lists what connects rows and the weight each message got. The
weight of a key starts at 0.5, so read it only after a fit that has converged.

**Cost.** Shared values cost about as much as a forward pass over the training rows per
epoch. New rows that bring new ids gain nothing from the old ones; validate with grouped
folds in that case.

**What to expect.** On 42 public tables with 300 to 10,000 training rows, the model with the
settings of `realmlp_td_params` was about as good as a RealMLP with the same settings: its loss
was more than 5% lower on six tables and more than 5% higher on six others. It helps more in an
average: that of one `gnn` and one RealMLP had a loss 1.1% below that of two RealMLPs (0.4% on
the median table), and was better on 30 tables and worse on 9.

**Neighborhoods.** `neighbor_heads=4` also connects rows that are near each other in a few
learned dimensions. On 33 public tables with up to 10,000 training rows they were worse than
shared values alone on 18 and better on 15, at about four times the training time on a CPU.
Try them on a table with few columns (up to about ten) and some thousands of rows, where many
of these columns act together: the loss halved for positions on a chess board and fell by 2
to 4% on three other such tables. With fewer than about 1,200 rows they mostly did harm (up to 8%).
They cost `batch × neighbor_rows × neighbor_heads` kernel values per step and four times that in
prediction, which also runs after every epoch if there is an `eval_set`; `eval_every` scores
less often.

**Small tables.** With a few hundred rows the messages can fit the noise of the labels, and
the model can be worse than its trunk (by 8 to 19% on three of four public tables with fewer
than 1,200 training rows). Pass an `eval_set`, stop early, and compare it with the trunk
alone on validation rows.

### `gandalf` — GANDALF

| Parameter | Default | Meaning |
|---|---|---|
| `n_stages` | `6` | GFLU stages (depth) — the main capacity knob. |
| `mask_function` | `"t_softmax"` | Sparse mask: `"t_softmax"`, `"entmax15"`, or `"sparsemax"`. |
| `feature_sparsity` | `0.3` | Initial fraction of near-zero mask mass (t-softmax only). |
| `learnable_sparsity` | `True` | Whether the t-softmax temperature is trained (t-softmax only). |
| `dropout` | `0.0` | Dropout on the GFLU hidden state. |
| `input_batch_norm` | `False` | BatchNorm on the embedded input, for strict parity with the reference (masaMLP's preprocessing already scales inputs). |
| `temperature_parameterization` | `"rectified"` | t-softmax temperature mapping. `"softplus"` starts from the same mask and lets a negative raw temperature parameter receive gradients. |

**Sizing notes.** Defaults follow Joseph & Raj 2022 (arXiv:2207.08548).
There is no width knob: the GFLU operates in the embedded feature space, so
capacity scales with `n_stages` and the embedding width (e.g.
`d_num_embedding` via a PLR `num_embedding`).

**Which columns matter.** `clf.model_.feature_importances()` is the mass of the masks for each input
of the network, summed over the stages: numbers first, then one value for each one-hot level or
each dimension of an embedding. With categories it has another length and order than the columns
of your table, and it says what the network looks at, not what the prediction would lose. For the
columns themselves use `permutation_importance` of scikit-learn on rows that did not train the
model. It works with every classifier and regressor here.

### `grn` — Gated Residual Network stack

| Parameter | Default | Meaning |
|---|---|---|
| `d` | `128` | Main width (block input/output dim). |
| `d_hidden` | `128` | Hidden width of the ELU branch inside each block. |
| `n_blocks` | `2` | GRN blocks (depth). |
| `dropout` | `0.1` | Dropout before each block's GLU gate. |

**Sizing notes.** The GRN block is from the Temporal Fusion Transformer (Lim
et al. 2021, arXiv:1912.09363); the standalone stack is masaMLP's own
composition with no published tuning space. Its gates can suppress whole
blocks, so it tolerates extra depth; `d` and `n_blocks` are the knobs.

### `lnn` — TabularLNN (experimental)

| Parameter | Default | Meaning |
|---|---|---|
| `d_hidden` | `128` | Width of the recurrent cell state. |
| `n_steps` | `6` | Virtual time steps the CfC cell is unrolled (depth-like; parameter count stays constant, compute grows linearly). |
| `d_backbone` | `128` | Width of the cell's shared backbone layer. |
| `fuse_projections` | `False` | Group the four CfC head projections into one matrix multiplication per step while retaining their original parameters. Measure with the target batch size and device. |
| `dropout` | `0.1` | Dropout inside the cell backbone. |

**Sizing notes.** An experimental in-house adaptation of the CfC cell
(Hasani et al. 2022) to static tabular data — there is no published tuning
space; see [lnn.md](lnn.md) for what is and isn't established. Because the
cell is shared across steps, `n_steps` adds depth without adding parameters.

### `gpt` — generative classifier

Learns `p(x | y)` one column at a time and predicts with Bayes' rule; see
[the guide](generative.md). Hard labels, `ens_mode="loop"`; `MasaRegressor` needs
`label_position="any"` with `read="last"`.
The shared embedding keys do not apply.

| Parameter | Default | Meaning |
|---|---|---|
| `d_model` | `256` | Token width; must be divisible by `n_heads`. |
| `n_layers` | `6` | Transformer blocks. |
| `n_heads` | `8` | Attention heads. |
| `ff_factor` | `4.0` | Feed-forward width relative to `d_model`. |
| `dropout` | `0.1` | Dropout on attention weights and both residual branches. |
| `n_orders` | `8` | Column orders averaged at prediction, 1 or an even number. Cost grows with `n_orders` × classes. Can change [after the fit](generative.md#how-it-reads-a-row). |
| `n_fit_orders` | `2` | Orders used to score `eval_set` during `fit`. |
| `label_position` | `"first"` | `"first"` gives the label before the columns and never predicts it. `"any"` makes it one more column, read at any position. Only then do `p_label_last`, `gen_weight` and `read` have an effect. |
| `p_label_last` | `0.5` | Share of the training rows that always read the label after all columns. Half of the others read it before all columns, and half at a random position, both ends included. |
| `gen_weight` | `1.0` | Weight of the columns' mean negative log-likelihood, next to that of the label. `0` with `p_label_last=1` is a plain classifier. |
| `read` | `None` | The prediction: `"last"` (what `None` means with `label_position="any"`) reads `p(y \| x)` at the last position, one pass per order; `"first"` applies Bayes' rule; `"both"` averages the two log posteriors. `"first"` and `"both"` need `p_label_last < 1` and `gen_weight > 0`, as `sample` and `field_log_likelihood` do. |
| `exact_numbers` | `False` | A numeric column with fewer than 20 rows per distinct value becomes one token, a quantile bin. The network also reads the number itself, for these columns and for every other numeric column of one token and more than two values. `read="first"` and `"both"` still score such a number [only as its bin](generative.md#exact-numbers). |

### `xrfm` — kernel regression with a learned metric

| Parameter | Default | Meaning |
|---|---|---|
| `metric` | `"auto"` | `"full"` learns a matrix, which can also stretch along combinations of columns; `"diag"` learns one factor per input. `"auto"` tries both and keeps the better one, or only `"diag"` with more than 256 inputs. |
| `n_rounds` | `4` | Maximum number of metric updates per path. A path ends at the first update that does not lower the held-out error. `0`: kernel regression with the plain distance. |
| `bandwidths` | `(0.5, 1.5, 5.0)` | Kernel widths that are tried, as multiples of the median distance between two rows. One number or a sequence of them; `save_model` needs a list or tuple, not an array. |
| `ridges` | `(0.001, 0.01, 0.1, 1.0)` | Ridge penalties that are tried, given like `bandwidths`. |
| `exponent` | `1.0` | The power `p` in the kernel `exp(-(distance / width) ** p)`, above 0 and at most 2. `1.0` is the Laplace kernel, `2.0` the Gaussian one. |
| `selection_rows` | `4000` | Most rows fitted while the settings are chosen. |
| `screen_rows` | `2000` | With more than 1.5 times this many rows to choose on, the search has two stages. It first compares the scalers and `bandwidths` on `screen_rows` rows, then the metrics, updates and `ridges` for the best pair alone on up to `selection_rows`. By default this starts at 3,751 training rows. `None` compares everything on `selection_rows`, as version 0.22 did. |
| `max_centers` | `10000` | Most rows that carry a coefficient. |
| `settings` | `None` | Fit with these settings and skip the search, for example `{"bandwidth": 1.5, "metric": "diag", "path": [0.1, 0.01], "ridge": 0.01}`: `path` has the ridge of each metric update. They replace the first four parameters, and `numeric_scaler` has to be one name. `refit` fills them in. |

Start from `masamlp.xrfm_params()`:

```python
from masamlp import MasaRegressor, xrfm_params

est = MasaRegressor(**xrfm_params()).fit(X, y)
```

The preset tries `numeric_scaler=("standard", "midrank")` on the same held-out rows.
Standardization preserves relative distances within a column. Ranks limit the effect of
extreme values. The lowest error wins, with ties going to the first scaler. With
`n_ens > 1`, the first member chooses the scaler before the others start. Each later
member searches only with that scaler. All use it for prediction. Read its name from
`est.preprocessor_.numeric_scaler` or use `verbose=1`.

On 27 public tables, trying both took 1.15 times as long in total as one scaler took in version 0.18,
and 0.6 to 1.7 times on one table: a search now ends sooner (see `n_rounds`). To try
one scaler only, use `{**xrfm_params(), "numeric_scaler": "standard"}`. A tuple of one
name works like the name alone.

**How much does scaling matter?** Usually little changes. On some tables with extreme
values the gain is large. We compared the two-scaler search with standardization alone on
27 public tables with up to 10,000 training rows and four seeds.

| Model | Average test loss | Better | Worse | Same | Largest increase |
|---|---|---|---|---|---|
| `xrfm` alone | 1.3% lower | 13 | 7 | 7 | 2.5% |
| Mean of two RealMLPs and `xrfm` | 0.6% lower | 14 | 6 | 7 | 0.4% |

Three tables account for almost all the gain. Without them the reductions were 0.2%
and 0.1%, respectively. In these fits every path ran to `n_rounds`. Ending it sooner, as now,
gave the same settings in 104 of 108 fits and the same loss on average (0.9% higher on the
worst table).

**What it does.** A prediction is a weighted sum over the training rows, and near rows
count more. After a first fit, the model measures along which directions of the input
space its predictions change most, stretches the space along them, and fits again. Columns
that do not matter shrink, so they no longer decide which rows are near. This is the
recursive feature machine, or [xRFM](attribution.md) with a single leaf.

**When to try it.** On tables of up to some 10,000 rows with mostly numeric columns, some of
which matter more than others, or only in combination, and with a target that is not mostly
noise: there the learned metric gains most. On a noisy target, `n_rounds=0` is as good and
much faster. Where thousands of rows with little noise follow a complicated pattern,
the networks are better. Every category level counts as one 0/1 input.

**Beside two RealMLPs.** On the same 27 tables, the equal-weight mean of two RealMLPs
and the default `xrfm` beat the mean of three RealMLPs on 21. Test loss was 2.1% lower
on average and 10% higher on the worst table. On one CPU core, fitting `xrfm` with the longer search of
version 0.18 took about 1.5 times as long as training a third RealMLP for all 256 epochs in total, about as
long on the median table, and 10 times as long on the slowest. The RealMLPs used `realmlp_td_params(task)` and
kept their best epoch on validation rows (`restore_best=True`).

So choose its weight on validation rows that none of the three was fitted to: of 0, 1/6, 1/3, 1/2 and
2/3 for `xrfm`, with the rest shared by the RealMLPs, take the one with the lowest loss.

```python
import numpy as np
from masamlp import MasaRegressor, realmlp_td_params, xrfm_params

params = {**realmlp_td_params("regression"), "restore_best": True}
nets = [MasaRegressor(**params, random_state=s) for s in (0, 1)]
nets = [net.fit(X_train, y_train, eval_set=[(X_valid, y_valid)]) for net in nets]
kernel = MasaRegressor(**xrfm_params()).fit(X_train, y_train)

def mix(rows, w):
    return (1 - w) * np.mean([net.predict(rows) for net in nets], axis=0) + w * kernel.predict(rows)

weight = min((1/3, 1/6, 0, 1/2, 2/3), key=lambda w: np.mean((y_valid - mix(X_valid, w)) ** 2))
prediction = mix(X_test, weight)
```

We tested this advice with standardized numbers alone. Against equal weights, choosing the
weight lowered test loss by 1.1% on average on these 27 tables (better on 21, worse on 5)
and by 1.0% on 42 other tables (28 and 13). Leaving `xrfm` out only where its own
loss was 10%, 20% or 50% higher gained nothing reliable.

**What it costs.** Up to some 5,000 training rows the time grows fast. From there to 10,000 it grows
less, because at most `selection_rows` choose the settings: in one test on one CPU core, 2,000 rows
took 4 seconds, 5,000 took 14 and 10,000 took 26. Memory grows with the square of the rows: 10,000 take 1.2 GB. For each scaler and bandwidth, the search fits each ridge
once with the plain distance and once per update tried on each path. `verbose=1` prints a
line after each bandwidth. Beyond `max_centers`
rows, a balanced sample of that size (for classes, of the rows that are not held out) learns the
metric and carries the coefficients, which are then fitted to all rows; time grows with
rows × `max_centers`². Without `screen_rows`, as in version 0.22, a fit takes about twice as long: on
52 public tables with 4,200 to 10,000 training rows (two splits each) the two stages needed 0.49 times the
time on one CPU core. The test loss was the same in the median and 1.2% lower on average, mostly
from one table. On the worst table it was 2.3% higher. We did not compare the two searches on larger
tables or on a GPU. When a fit takes
too long, try fewer `bandwidths` or one scaler. With many more rows, lower `max_centers`. A larger
one, such as 20,000 with 4.8 GB, can predict better. The model
keeps its centers, so it contains training rows.

**Solved, not trained.** There are no epochs, and `eval_set` is scored once. The options of
the training have no effect, also inside `member_params`: `n_epochs`, `stop_epoch`,
`batch_size`, `drop_last`, `share_training_batches`, `learning_rate`, `weight_decay`,
`optimizer`, `lr_scheduler` and their variants, `label_smoothing_schedule`, `grad_clip`,
`amp`, `compile`, `eval_every` and `xla_fuse_steps`. `early_stopping_rounds` and `restore_best`
choose nothing, and `validation_fraction` is an error. The training loss
of `callbacks` and `verbose` is estimated on at most 10,000 rows, evenly spaced over the
table; a fit that finds its solution in `checkpoint_dir` does not report it again.
The loss is squared error, also for classes. Other objectives, `label_smoothing`,
`num_embedding`, `batch_transform`, `param_factors`, `ema_decay`, `init_model`, `snapshots` and
`ens_mode="vectorized"` are errors.

**A model of all rows.** `est.refit(X, y)` trains a new `xrfm` with the scaler and the settings that
the first fit chose. It does not search again, so it is fast; classes get a new map to probabilities.
After a search, read the settings from `model_params["settings"]` of the new model, or from
`member_params` for an ensemble. An `xrfm` saved before 0.22 has to be fitted again first.

We tried `refit` on 34 public tables with up to 4,000 training rows, by adding the validation
rows. The test loss was 5.5% lower than that of the first fit on average (2.4% in the median, lower on 32 tables, at most 1.3% higher). A new search on all rows took
9 times as long. Its loss was lower than that of `refit` on 20 tables, by up to 14%, but 1.4% higher on
average and 61% on the worst one.

With more rows a new search can be worth its time. In version 0.22, on 40 tables with 4,200 to 10,000 training rows,
the loss of `refit` was equal in the median, but 0.8% higher on average and 19% on the worst table. It
took 42% of the time.

**How the settings are chosen.** A fifth of the training rows (at most 10,000) is held out,
balanced over the target. The bandwidth, the kind of metric, the number of rounds and the
ridge with the least squared error on them are used for a fit to all rows; `eval_set` has no
part in it. With classes and 1,000 held-out rows or more (5,000 training rows), the least log
loss decides instead, after the map to probabilities that is described below.
After two stages, `est.model_.search` holds only the second.
With several scalers, it starts with the zero-based index in the tuple.
The remaining columns (the only ones for a single scaler and for later members) give
bandwidth, 1 for a full metric, round, ridge, held-out
error (in units of the scaled target) or log loss. The rows are drawn one by one, so if several
rows belong to one person or device, the choice favors settings that recognize them.

**Probabilities.** The least squares fit of 0/1 classes leaves the range from 0 to 1. The
held-out rows also fit the scale, the floor and the class shifts that turn it into
probabilities. When `selection_rows` left out part of the table, they are first predicted
again by a fit of the final size that leaves them out, with a metric that has not seen them
either. That costs one more factorization. In a small table few rows fit this map (60 of 300), so
its probabilities are less exact than its order of the rows.

**Weights.** Only the ratios of `sample_weight` count. A row with weight 2 acts like two
copies of it in every solution, with the ridge relative to the mean weight. The whole fit
equals that of repeated rows only approximately: the held-out rows, the centers of a table
with more than `max_centers` rows and the 500 rows that measure the median distance are
drawn without looking at the weights.

**Ensembles.** Members of `n_ens` hold out different rows. If they choose the same settings,
they are nearly the same model, so give them something to differ in, for example
`member_params=[{"model_params": {"metric": "full"}}, {"model_params": {"metric": "diag"}}]`.

**The metric.** `est.model_.metric` holds the learned matrix or factors, first the numeric
columns, then the levels of each category. Its diagonal shows how much each input counts.

**Devices.** Everything is computed in float64. Apple GPUs and TPUs do not have it, so
there the CPU computes.

## Presets

`masamlp.realmlp_params(task)`, `masamlp.realmlp_td_params(task)` and
`masamlp.realm_td_params(task, k=...)` return plain kwargs dicts for the
RealMLP-TD-S / RealMLP-TD / RealM-TD recipes, `masamlp.gpt_params()` one for `model="gpt"`,
and `masamlp.xrfm_params()` the preprocessing for `model="xrfm"` — spread and override them
freely:

```python
from masamlp import MasaClassifier, realmlp_params

clf = MasaClassifier(**{**realmlp_params("classification"), "n_epochs": 128})
```

`realmlp_params` has robust scaling with a smooth clip, one-hot categories, the schedule
`"coslog4"` and `optimizer_betas=(0.9, 0.95)`. `realmlp_td_params` adds parametric activations,
dropout and weight decay on the schedule `"flat_cos"`, PBLD embeddings with a learning-rate factor
of their own, hybrid categories (one-hot up to 9 of them, embeddings above) and, for regression,
`clip_predictions`. Adding `"num_embedding": "pbld"` to the first recipe is a step towards the
second. `realm_td_params(task, k=8)` is the second one with `k` members instead of one network.
Scalers, encodings, embeddings of numbers and schedules are options of the estimator, so other
models take them too.

`model_params` is a dict of its own, and a new one would replace that of the recipe. To
change one of its options, spread it too:

```python
from masamlp import tabm_params

recipe = tabm_params()
clf = MasaClassifier(**{**recipe, "model_params": {**recipe["model_params"], "d": 256}})
```

A search cannot reach into the dict: `model_params__d` is an error. Give it whole ones:

```python
grid = {"model_params": [{**recipe["model_params"], "d": d} for d in (256, 512)]}
```

### Hierarchical RealMLP (`model="hierarchical_realmlp"`)

The smooth root is the existing numeric embedding (`num_embedding="pbld"`,
`"plr"`, etc.). Zero-initialized residual tables add coarse-to-fine deviations
inside the same numeric token; trunk width and initialization remain unchanged.
Shared embedding options stay at the top level of `model_params`.

- `hierarchies` (required): JSON list of `{"feature": numeric_index, "levels": [...]}`.
  Feature indices address the preprocessed numeric block **before learnable scaling**
  and must select embedded columns. Each coarse level is
  `{"boundaries": [ascending split points], "counts": [count per interval]}`;
  intervals are left-closed at a boundary (`searchsorted(..., right=True)`).
  Finer boundaries must include every coarser boundary. The final level is
  `{"values": [ascending exact values], "counts": [count per value]}`.
  Counts must be finite and nonnegative, with positive support in every level.
  Coordinates must remain distinct after float32 conversion.
- `shrinkage` (default `1.0`): nonnegative coefficient of the full-table penalty.
  `0.0` disables the training term and defines the unregularized control.
- `support_power` (default `1.0`): nonnegative exponent for precision
  `max(count, 1) ** (-support_power)` at supported entries. At zero, the prior
  precision is constant; positive values further shrink rare effects relative
  to common effects. Counts are fixed training support, never minibatch counts.
- `backbone_params` (default `None`): dictionary of the ordinary `RealMLPNet`
  constructor options, e.g. `{"hidden_sizes": [384, 384, 384], "activation": "selu"}`.
  Set shared `num_scaling=True` explicitly to match the estimator's `realmlp`
  defaults; the new registration does not change estimator defaults.

Fit all coordinates and counts within the model's fitting boundary, excluding
scoring and early-stopping rows. The caller supplies coordinates transformed by
the same fitted `TabularPreprocessor` used by the estimator (or chooses
`numeric_scaler="none"` for already-transformed inputs). Do not recompute keys
from values after the model's learnable numeric scaling. No targets are needed
to construct the hierarchy. Save/load stores constructor configuration and
registered tables, coordinates, counts, support masks and precision buffers.

An unseen exact value contributes no leaf deviation and retains any supported
parent deviations; an unsupported parent contributes zero. The smooth root is
always retained. Nonfinite keys contribute no residual (ordinary preprocessor
imputation still applies before the model sees inputs).

The objective adds `shrinkage * sum(precision * residual**2) / N`, where `N`
is the fixed number of supported residual coordinates across every level.
It is computed in FP32 through `ModelRegularizer`, once per optimizer step,
independent of batch size, sampled value frequency, sample-weight scale or
steps per epoch. Different numbers of steps can still change the optimization
trajectory. Residual tables use zero optimizer weight decay, so this penalty
is their only explicit regularization; backbone optimizer groups are preserved.
See [training terms](training-terms.md) for loop/EMA/compile support and the
explicit rejection of vectorized outer ensembles.
### Explicit fitted PLE knots

`fit(X, y, ..., ple_bins={"income": [0., 10., 25., 100.]})` accepts
raw-coordinate **edges including endpoints**, with `num_embedding="ple"`.
Use `num_embedding_cols=["income"]` to restrict the embedded block. The mapping
must cover exactly the embedded original numeric columns; categorical/one-hot
columns and duplicate input names are rejected. Arrays and lists are accepted; the
edges of a date or duration column are seconds, or a `datetime64`/`timedelta64` array.
Each column may have a different edge count; `model_params["n_bins"]` controls
only the default quantile path, not explicit resolution.

The fitted preprocessor converts edges through the same scaling path as inputs.
Edges must remain finite and strictly increasing after float32 conversion;
clipping/collisions fail instead of silently changing resolution. Converted
edges live in `resolved_model_params_["_ple_bins"]` and saved model buffers,
so loaded predictions need no knot builder. A subsequent `fit` must receive
`ple_bins` again; omitting it recomputes quantiles. Supervised edge selection
is the caller's responsibility and must exclude scoring and validation labels.

## Masked ordinal auxiliary model (`auxiliary_ordinal`)

The primary output is a single binary logit; ordinary `MasaClassifier.predict_proba`
and directory save/load keep their usual two-column probability contract. Set
`cat_encoding="embedding"` to keep the auxiliary target carrier categorical.
All routing indices below address the **preprocessed** arrays, not raw DataFrame
positions. The caller owns causal provenance and must exclude every target-derived
feature. Numeric preprocessing and auxiliary-label vocabularies must be fitted
inside the training boundary.

- `parent_num_idx`, `parent_cat_idx`: explicit allowlists for auxiliary predictors.
- `excluded_num_idx`, `excluded_cat_idx`: explicit complements; overlaps, duplicate
  indices, missing declarations and out-of-range indices raise. This prevents
  an unreviewed new input from silently becoming an auxiliary predictor.
- `auxiliary_target_cat_idx`: separate categorical target carrier, excluded from
  **both** prediction branches. The observed response may remain as a separate
  primary input. At inference supply a missing carrier column; its value is ignored.
- `auxiliary_class_order`: all nonmissing category codes `1..K` in ordinal order.
  Resolve against the fitted preprocessor vocabulary. Code 0 is unknown/missing
  (keep the defaults of `cat_missing` and `cat_min_count`) and has zero auxiliary row loss, with the ordinary primary-weight denominator.
- `auxiliary_weight` (0.1): nonnegative multiplier of the proper cumulative-logit
  category negative log likelihood. Zero returns empty training terms before auxiliary
  likelihood computation and reproduces the same architecture without the hook.
- `latent_dim` (8), `auxiliary_hidden_sizes` ((32, 32)): auxiliary RealMLP dimensions.
  The deterministic auxiliary branch uses SELU, learnable scaling and a nonzero
  NTP latent head. The primary binary head reads its latent alongside the primary
  RealMLP hidden representation; both losses update the shared latent branch.
- `backbone_params` (None): JSON-compatible RealMLP constructor options for the
  primary branch, e.g. `hidden_sizes`, dropout, initialization and scheduling.
  `linear_skip_idx` is currently unsupported and raises. Shared numeric embedding
  options configure the primary branch; the auxiliary branch embeds only parents.

The ordinal head uses increasing softplus-spaced cutpoints and FP32 stable log
probabilities. It returns one unreduced row loss as a [training term](training-terms.md), so sample weighting
remains the Trainer's responsibility. This is an opt-in research architecture;
no causal claim or competition gain is implied. Vectorized outer ensembles are
unsupported with training terms. Auxiliary-only pretraining can use the
ordinary Trainer with a zero primary objective, then a fresh binary Trainer over
the same module with `auxiliary_weight=0`; optimizer state is reset between stages.


## RealPackClassifier / RealPackRegressor

Random search over the configurations of an ensemble in one fit, with selection
on validation data and a refit; see [the guide](realpack.md). These are separate
estimators, not `model=` values.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `estimator` | `None` | `MasaClassifier` / `MasaRegressor` template whose settings all members share. `None` is `realmlp_td_params()` with 32 epochs and `ens_mode="vectorized"`. |
| `n_members` | `8` | Configurations to train. |
| `top_k` | `4` | Members kept for prediction and `refit`. |
| `selection` | `"top-k"` | `"top-k"` ranks members by their own score; `"greedy"` repeatedly adds the member that helps the averaged prediction most; with `snapshots` it tries the mixture of each. |
| `search_space` | `None` | Setting name to a list of choices or a scipy distribution. `None` is `realpack_search_space()` (RealMLP only). |
| `member_params` | `None` | The configurations themselves (see `member_params` above), instead of a search space. |
| `random_state` | `42` | Seeds the sampling; member `j` starts from seed `random_state + j`. |

## TreeMixClassifier / TreeMixRegressor

The mixture of a RealMLP, LightGBM and an `xrfm` of [the recipe above](#trees-as-the-second-model), in one
`fit`. These are separate estimators, not `model=` values. They need LightGBM:
`pip install "masamlp[trees]"`, on a Mac also `brew install libomp`.

```python
from masamlp import TreeMixClassifier

mix = TreeMixClassifier(random_state=0)
mix.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
mix.predict_proba(X_test)
mix.weights_                    # {"network": 0.13, "network_refit": 0.38, "trees": ...}
mix.save_model("my_mixture")    # a folder, without pickled code
```

1. It fits the trees and the network on `X_train`. The validation rows choose the epochs, the number of
   trees and the share of the trees.
2. With up to 10,000 training rows it fits an `xrfm` and chooses its share in the same way.
3. It trains each model that got a share again on the training and validation rows together, and mixes
   these refits with the first fits. Of the `xrfm` only the second fit predicts. With more than 4,000 training
   rows, a network that lowers the validation loss of the trees by less than 0.5% keeps its first fit alone.

How the shares are chosen, and what each step gained on public tables, is told [above](#after-a-refit). The
estimator predicts the same as that code with the same `random_state`, and with `min_child_weight=1` for the trees
[where one of two classes is rare](#trees-as-the-second-model). It sets this by itself, unless you give
`min_child_weight` or a `class_weight` in `tree_params`, or weights of the rows that differ.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `network_params` | `None` | Settings of the network on top of `realmlp_td_params()` with `snapshots="cycle"` and `early_stopping_rounds="cycle"`. For a RealMLP its `model_params` are added to those of the preset. |
| `tree_params` | `None` | Settings of `LGBMClassifier` / `LGBMRegressor` on top of those above (5,000 rounds at most, `early_stopping_rounds=200`, `n_jobs=1`). Some other names of LightGBM, such as `eta` for `learning_rate`, are errors that tell the right one. `"dart"` is an error too. Take more threads on Linux; on a Mac they can crash the process. |
| `xrfm` | `"auto"` | `"auto"` uses it with up to 10,000 training rows, without those held out for validation. `True` always, `False` never. |
| `validation_fraction` | `None` | Share of the rows, between 0 and 1, that `fit(X, y)` holds out when no `eval_set` is given. `random_state` draws them, for classes in proportion. |
| `device` | `"auto"` | For the network and the `xrfm`; LightGBM stays on the CPU. Can be changed after a fit or a load. |
| `random_state` | `42` | The seed of every model. |
| `verbose` | `0` | `1` prints the time of each fit, the validation loss of each first fit, and the shares. |

- **To search over settings**, give whole dictionaries: `{"tree_params": [{"num_leaves": 15}, {"num_leaves": 63}]}`,
  not `tree_params__num_leaves`.
- **Validation rows are needed**, and are trained on in the end. Judge the mixture on rows that are in neither table:
  on the rows of the `eval_set` its score is too good. `predict`, `predict_proba` and `score` warn if they get this
  whole table in the same order, but not for a part of it or with other rows beside it. If you will predict
  [new groups](validation.md#new-groups) or [later days](validation.md#folds-in-time-order), do not draw the rows to
  judge it at random.
- **With `validation_fraction=0.25`**, `fit(X, y)` draws them by itself. Tools that give no `eval_set` need
  this, such as `cross_val_score`, or `cross_val_predict` for predictions on rows that did not train. On 62
  public tables, with up to 8,000 rows for `fit`, neither fewer nor more did better: with 0.125 the test loss was
  1.2% higher on average (0.3% in the median), with 0.4 it was 0.7% higher (0.2%).
- **Attributes:** `weights_` holds the share of each model in the prediction and `models_` the models under the
  same names (the trees as LightGBM boosters). `validation_scores_` holds the log loss, or the root mean
  squared error, of each first fit and of the mixtures. The same rows chose the shares, so these are a little too good.
- **With more than 50,000 rows**, give the network the [settings for large tables](#large-tables). Those of the
  preset take much longer there, and we have not measured them.
- **Text and categories** need no conversion for LightGBM here: it gets the columns that the network
  treats as categories, and dates as numbers.
- **Rows for validation:** we measured with a third to a half as many as training rows. With more
  validation than training rows the refit can get too many trees: it grows their number with the rows.
- **Weights:** `fit(X, y, sample_weight=w)` with a `validation_fraction` gives the held-out rows theirs. With an
  `eval_set` it needs `eval_set=[(X_valid, y_valid, w_valid)]` on the same scale, because the refits train on
  both tables. The weights count in every fit, in the epochs, the number of trees and the shares.
  An `objective` of your own in `tree_params` gets them only as a third argument, `(y_true, y_pred, weight)`.
- **If the mean absolute error counts:** the regressor is built for the squared error. You can train two of its models
  for the absolute one, with `network_params=dict(objective="mae", eval_metric="mae")` and
  `tree_params=dict(objective="mae")`; the `xrfm` and the shares stay with the squared error. On 25 public tables
  with up to 5,000 rows for `fit` this lowered the mean absolute error on 21 (median 0.7%, average 2.5%). It was 3.4%
  higher on a table where 3% of the rows have a target far from all others: such a fit can give up a small group.
  Compare both on rows of your own.
- **If the RMSLE counts**, fit on `np.log1p(y)`, with `np.log1p(y_valid)` in the `eval_set`, and predict
  `np.expm1(mix.predict(X_test)).clip(0)`: the RMSLE is the RMSE of these logarithms. Without `clip`, a prediction can
  be a little below 0.
- **Not in it:** soft labels and several target columns. A `class_weight` in `network_params` or `tree_params` weights only that model,
  and the shares are still chosen by the loss without it.

### With CatBoost, for categories with many levels

If two or more of your columns are categories with 100 levels or more, such as shops, car models or places, train
[CatBoost](https://catboost.ai) as well and average the predictions. There is no share to choose:

```python
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier     # pip install catboost
from masamlp import TreeMixClassifier

text = list(X_train.select_dtypes(exclude=["number", "datetime", "datetimetz", "timedelta"]))

def word(v):     # 12 and 12.0 are one category, and so are True and 1
    if pd.isna(v):
        return "<NA>"
    whole = isinstance(v, (bool, np.bool_, int, float, np.number)) and float(v).is_integer()
    return str(int(v)) if whole else str(v)

plain = lambda X: X.assign(**{c: X[c].astype(object).map(word) for c in text})

mix = TreeMixClassifier(random_state=0).fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
number = lambda y: np.searchsorted(mix.classes_, y)            # the same order of the classes in both
cat = CatBoostClassifier(iterations=5000, learning_rate=0.05, cat_features=text, verbose=0)
cat.fit(plain(X_train), number(y_train), eval_set=(plain(X_valid), number(y_valid)), early_stopping_rounds=200)
proba = (mix.predict_proba(X_test) + cat.predict_proba(plain(X_test))) / 2
labels = mix.classes_[proba.argmax(axis=1)]
```

Numbers that are codes, such as a shop number, are categories too: convert them with `.astype("category")` in all
tables first, and `text` names them. Do not turn them into text, which makes two categories of 12 and 12.0. Turn into
numbers what is not a category: dates, which CatBoost refuses, such as `(pd.to_datetime(X["day"]) -
pd.Timestamp("2020-01-01")).dt.days`, and with `.astype(float)` columns of `Decimal`, as prices from a database often
are. As text, every day and every price would be a category of its own, and the average can be much worse than
`TreeMix` alone. Compare the two on rows that no fit has seen: `TreeMix` has learned from `X_valid` in the end.

| Public tables, 300 to 10,000 training rows | Log loss or RMSE against `TreeMix` alone | Better on |
| --- | --- | --- |
| Two or more columns with 100 levels or more | 1.6% lower on average (0.9% to 2.2%) | 5 of 5 |
| Fewer, but a category with 20 levels or more | 0.6% higher on average (0.5% lower to 1.6% higher) | 2 of 5 |

On one CPU core CatBoost took 6% to 10% of the time of `TreeMix` at 10,000 training rows and two classes, and 41% to 70%
with three. All five tables of the first line have classes; we have not measured numbers there.

We also gave the LightGBM of `TreeMix` the mean of the target and the number of rows of each level in place of such
columns. That lowered the loss by only 0.5% on these ten tables, so it is not built in.

### The mean of several fits

If you have four times the time, for training and for predictions, fit the classifier four times. Each seed draws
validation rows of its own:

```python
import numpy as np
from masamlp import TreeMixClassifier

fits = [TreeMixClassifier(validation_fraction=0.25, random_state=seed).fit(X, y) for seed in range(4)]
proba = np.mean([mix.predict_proba(X_test) for mix in fits], axis=0)
labels = fits[0].classes_[proba.argmax(axis=1)]
```

On 37 public tables with up to 1,600 rows for `fit`, the log loss of this mean was 2.1% lower than that of one fit on
average (1.1% in the median), and lower on every table. Two fits gained 1.4%, eight 2.4%.

It pays most where the classes are easy to tell apart. To find out, compare the validation loss of the first fit with
the log loss of a model that only knows the share of each class:

```python
share = np.unique(y, return_counts=True)[1] / len(y)
easy = list(fits[0].validation_scores_.values())[-1] < -0.5 * (share * np.log(share)).sum()
```

Where `easy` was true (12 tables), four fits gained 4.7% on average (2.8% in the median), elsewhere 0.9% (0.8%). Eight
in place of four gained another 0.7% and 0.1%. We have not measured this with more rows, or for numbers.

## Reference-implementation options

Each switch below reproduces one choice of a model's reference implementation.
All are off by default and leave existing fits unchanged.

| Parameter | Default | Meaning |
|---|---|---|
| `preserve_output_bias_init` | `False` | RealMLP/RealM `model_params` (TabM has [its own default](#tabm--tabm-parameter-efficient-deep-ensemble)): retain the model-initialized head bias instead of replacing it with class priors. Use with `init_mode="std+he5"`, `zero_init_output=False` to preserve the PyTabKit he+5 rule. |

For numeric-only PBLD on hybrid data, use the existing estimator option
`num_embedding_cols=[...original numeric column names...]`. One-hot columns
then bypass PBLD. `None` retains the legacy all-numeric-block embedding.

`categorical_bias` (default `False`) (FT `model_params`) enables a trainable bias per
categorical column when true, shared across its category values. Both the
category weights and the new bias use uniform ±1/√d initialization, as in
rtdl `CategoricalEmbeddings`. False preserves the legacy parameter tree.

`official_weight_decay` (default `False`) (TabM/FT `model_params`) uses official no-decay
parameter groups when true. FT excludes feature embeddings, CLS, block norms
and all biases, but keeps the final head norm weight decayed. TabM excludes
biases, normalization, linear numeric embeddings and periodic frequencies;
PLR projection weights, PLE projection weights, adapters and learned category
embeddings still decay. Parameters without official counterparts retain decay
unless covered by these rules. False retains one legacy group.

`masamlp.presets.modernnca_params()` is an opt-in copy of TALENT commit
39b54024's ModernNCA model and optimizer recipe: PLR-lite (77 frequencies,
scale 0.04431360576139521, embedding width 34), lr 0.01, wd 0.0002.
It does not specify preprocessing, stopping or batch size and does not claim
complete experiment equivalence.

`official_attention` (default `False`) (FT `model_params`) selects rtdl's independent
`nn.Linear` Q/K/V weight initializations when true, with Q/K/V and output biases set to zero.
For one head it omits the output projection; for multiple heads it uses an
independently initialized Linear output map. False keeps PyTorch's packed
MultiheadAttention and its original RNG sequence/checkpoint structure.

`unknown_category_zero` (default `False`) (shared embedding `model_params`) masks the
whole categorical embedding/token to zero for the preprocessor's reserved
unknown/missing index 0, including any FT column bias. Known categories are
unchanged and index 0 receives no gradient. This transfers TabM's zero-OOV
representation to learned embeddings; it does not convert them to official
one-hot encoding or change the numeric/scaled one-hot branch.

`official_adapter_init` (default `False`) (TabM-mini `model_params`) redraws the initial
adapter with the TabM reference rule: random ±1 without numeric embeddings,
N(0,1) with embeddings, one draw shared across each original feature's
coordinates. It ignores `adapter_std`. It changes no backbone/head weights
or depth at initialization; it is applied after the ordinary construction.
Full TabM already uses this rule and rejects this mini-only option.

`pytabkit_decay` (default `False`) (RealMLP/RealM `model_params`) opts into PyTabKit's
historical squared hyper-factor decay: `p *= 1 - lr * wd * lf**2 * wf**2`.
Requires decoupled Adam/AdamW; lr and wd schedules still apply once each.
It applies in both ensemble modes.

`binary_two_logits` (default `False`) (MasaClassifier) selects a two-output softmax head
and per-row cross-entropy when true, including label smoothing and sample
weights. This is PyTabKit's binary parameterization; it changes the optimizer
trajectory relative to one-logit BCE. Requires hard binary labels and
`objective=None`; rejects soft targets, multiclass targets and custom objectives.
Binary AUC/logloss accept the two probability columns; prediction, member
probabilities and serialization retain the ordinary classifier contract.

## Mixup

Mixup trains on weighted means of two rows. We keep it as an example of a
[batch transform](#batch-transforms) that changes the number of rows and their weights. Do not start with it:
with `realmlp` on 25 public classification tables it raised the test log loss on 18 (by 7% on average,
0.6% in the median).

```python
from dataclasses import replace
import torch
from masamlp import MasaClassifier

def mixup(batch):
    other = torch.randperm(len(batch), device=batch.x_num.device)
    share = torch.rand((), device=batch.x_num.device)
    x_num = share * batch.x_num + (1 - share) * batch.x_num[other]
    weight = batch.weight
    if weight is None:
        weight = torch.ones(x_num.shape[:-1], device=x_num.device)
    # Each mixed row appears twice: once per label, weighted by its share.
    return replace(
        batch,
        x_num=torch.cat([x_num, x_num]),
        x_cat=torch.cat([batch.x_cat, batch.x_cat]),
        y=torch.cat([batch.y, batch.y[other]]),
        weight=torch.cat([share * weight, (1 - share) * weight[other]]),
    )

MasaClassifier(batch_transform=mixup)
```
