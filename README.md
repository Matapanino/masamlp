# masaMLP

![CI](https://github.com/Matapanino/masamlp/actions/workflows/ci.yml/badge.svg)
![PyPI](https://img.shields.io/pypi/v/masamlp.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

**Extensible tabular deep learning** — RealMLP, TabM, FT-Transformer, TabR,
ModernNCA, a generative GPT-style classifier and more, behind
sklearn-compatible estimators with first-class **sample_weight**,
**custom objectives**, **custom metrics**, and **early stopping on any
metric**. The sibling library of
[repleafgbm](https://github.com/Matapanino/repleafgbm) (same author, same API
philosophy), for the neural side of tabular ML.

> **Status: alpha.** Built with heavy use of
> [Claude Code](https://claude.com/claude-code) (coding and architecture
> design).

## Why masaMLP

Excellent tabular DL libraries exist — [pytabkit](https://github.com/dholzmueller/pytabkit)
ships state-of-the-art models like RealMLP and TabM, and
[rtdl](https://github.com/yandex-research/rtdl) provides reference modules.
What they don't make easy is *extension*: `sample_weight` in `fit`, custom
training losses, custom evaluation metrics, and early stopping driven by
them. masaMLP is built around exactly those hooks:

- **`fit(X, y, sample_weight=..., eval_set=...)`** — LightGBM-style, sklearn
  compatible. Weights flow through a single reduction
  `(loss * w).sum() / w.sum()` that every objective shares.
- **Custom objectives** are per-sample torch losses — a plain function (or
  `nn.Module` with trainable parameters). Because the trainer owns the
  weighted reduction, your loss gets correct `sample_weight` and
  `class_weight` handling for free.
- **Custom metrics** are plain NumPy callables via `make_metric`, and any of
  them (minimize or maximize) can drive early stopping with best-epoch weight
  restoration.
- **Multiclass, multioutput regression, class_weight, label smoothing**
  supported natively; built-in preprocessing (quantile scaling, missing
  values, categorical embeddings) so DataFrames go straight into `fit`.
- **CPU / CUDA / MPS / multi-GPU** behind `device="auto"`: device-resident
  tensors with no DataLoader overhead, automatic full-batch mode for small
  data, per-model bf16 AMP on CUDA, opt-in `torch.compile` with eager
  fallback — and when several GPUs are detected, `n_ens` members train
  concurrently, one worker per GPU.

masaMLP deliberately does *not* try to re-benchmark the field — see
[docs/attribution.md](docs/attribution.md) for the research and libraries it
builds on.

## Models

| name | source | notes |
|---|---|---|
| `resnet` | Gorishniy et al. 2021 (arXiv:2106.11959) | default; strong baseline |
| `tabm` | Gorishniy et al. 2024 (arXiv:2410.24210) | parameter-efficient deep ensemble: byte-compatible `variant="mini"`, or headline full BatchEnsemble on every backbone linear with `variant="full"`; supports quantile PLE-vB (`num_embedding="ple"`) and independent member batches. Preset `masamlp.tabm_params()` |
| `realmlp` | Holzmüller et al. 2024 (arXiv:2407.04491) | RealMLP-TD-S architecture (scaling layer, NTP linear layers, SELU/Mish); pair with `masamlp.realmlp_params(task)` for the full training recipe |
| `realm` | Holzmüller et al. 2024 + Gorishniy et al. 2024 | **RealMLP backbone under TabM-style full BatchEnsemble** (new in 0.9.2): `k` members share one weight matrix per layer and differ through rank-1 `r`/`s` adapters, per-member biases and per-member heads — diversity is *learned jointly* instead of bought with k independent fits. `k`, `member_init`, `adapter_lr_factor`; preset `masamlp.realm_td_params(task, k=...)`. See [docs/realm.md](docs/realm.md) |
| `ft_transformer` | Gorishniy et al. 2021 (arXiv:2106.11959) | feature tokens + [CLS] + PreNorm/ReGLU transformer, per the rtdl reference |
| `tab_transformer` | Huang et al. 2020 (arXiv:2012.06678) | transformer over categorical tokens; numerics bypass (or embed via `num_embedding`) |
| `danet` | Chen et al. AAAI 2022 (arXiv:2112.02962) | Abstract Layers with learnable sparse feature groups (in-house entmax15) |
| `tabr` | Gorishniy et al. 2023 (arXiv:2307.14338) | retrieval-augmented: nearest training rows are aggregated into each prediction |
| `modernnca` | Ye et al. 2024 (arXiv:2407.03257) | soft-nearest-neighbor aggregation with stochastic candidate sampling; pairs well with `num_embedding="plr-lite"` |
| `gnn` | masaMLP's own design (see [attribution](docs/attribution.md)) | graph over the rows, around another model: rows that share a value (and, as an option, rows near in a learned space) pass on their targets, less half of what the network predicts for them |
| `gandalf` | Joseph & Raj 2022 (arXiv:2207.08548) | GFLU stages: learnable sparse feature masks (t-softmax) with GRU-style gating; exposes `feature_importances()` |
| `gpt` | order-agnostic autoregressive Transformer (see [attribution](docs/attribution.md)) | **generative classifier**: learns how rows of each class look, `p(x \| y)`, and predicts with Bayes' rule; a different kind of member for a blend. Can also `sample` rows. Preset `masamlp.gpt_params()`. `masamlp.aoarm_params(n_rows)` trains it on the label as well, at any position of the row, for classification and regression; see [docs/generative.md](docs/generative.md) |
| `xrfm` | Beaglehole et al. 2025 (arXiv:2508.10053) | kernel regression that learns which directions of the input space matter (one dense leaf of xRFM); solved in closed form, without epochs. For small and medium tables. Preset `masamlp.xrfm_params()` |
| `grn` | GRN blocks from TFT, Lim et al. 2021 (arXiv:1912.09363) | stack of Gated Residual Networks over embedded features (masaMLP's own composition) |
| `lnn` | CfC cells, Hasani et al. 2022 | **experimental** liquid-network adaptation for static tabular data — see [docs/lnn.md](docs/lnn.md) |

Third-party architectures plug in with `register_model` and get the whole
estimator surface (weights, objectives, metrics, early stopping) for free.

Every architecture is fully configurable through `model_params` — depth,
width, dropout, and the model-specific knobs (e.g. TabR's `context_size`).
The complete list per model, with defaults and sizing notes, is in
[docs/parameters.md](docs/parameters.md):

```python
clf = MasaClassifier(model="ft_transformer",
                     model_params={"n_blocks": 4, "d_block": 256})

# realmlp is the free-form MLP: hidden_sizes IS the architecture
# (length = depth, entries = per-layer width)
reg = MasaRegressor(model="realmlp",
                    model_params={"hidden_sizes": (512, 256, 128)})
```

Layer-by-layer width control (`512 → 256 → 128`) is a `realmlp` feature —
its `hidden_sizes` is the whole stack. The other architectures keep a
constant width per their papers (residual streams require it); size those
with `d`/`d_token` × `n_blocks`/`n_layers`.

## Key parameters

Constructor parameters shared by both estimators (the full reference,
including everything below plus preprocessing, ensembling, and hardware
options, is [docs/parameters.md](docs/parameters.md)):

| Parameter | Default | Meaning |
|---|---|---|
| `model` | `"resnet"` | Architecture (see Models above). |
| `model_params` | `None` | Architecture knobs, e.g. `{"n_blocks": 5, "d": 384}` — per-model tables in [docs/parameters.md](docs/parameters.md). |
| `objective` | `None` | Training loss: task default, a built-in name (`"huber"`, `"quantile"`, ...), or a custom per-sample torch loss. |
| `eval_metric` | `None` | Metric(s) on `eval_set`: built-in name or `make_metric(fn, minimize=True/False)`; the first one drives early stopping. |
| `early_stopping_rounds` | `None` | Patience in epochs, or `"cycle"` for a schedule with cycles; restores the best epoch's weights. Needs an `eval_set`, or `validation_fraction` to hold out training rows. |
| `snapshots` | `None` | `"cycles"` or a list of epochs: mix the predictions after several epochs of one fit, weighted on the `eval_set` ([how](docs/parameters.md#several-epochs-of-one-fit)). |
| `n_epochs` | `256` | Planned training length used by the schedules. |
| `stop_epoch` | `None` | Stop after this many epochs while keeping the original schedule. |
| `batch_size` | `"auto"` | Full-batch ≤ 4096 rows, else minibatches of 1024. |
| `learning_rate` | `1e-3` | Optimizer learning rate. |
| `n_ens` | `1` | Seed-ensemble members (averaged predictions; multi-GPU aware). Per-member predictions: `predict_members` / `predict_proba_members`. |
| `class_weight` | `None` | (classifier) `"balanced"` or a `{label: weight}` dict. |
| `device` | `"auto"` | cuda > mps > cpu. |
| `random_state` | `42` | Seed; same seed ⇒ same model. |

### RealPack: search and ensemble in one fit

```python
from masamlp import RealPackClassifier

pack = RealPackClassifier(n_members=16, top_k=4)
pack.fit(X_train, y_train, eval_set=(X_valid, y_valid))
final = pack.refit(X_all, y_all)   # an ordinary MasaClassifier with 4 members
```

RealPack trains many configurations together, keeps the ones that validate best
and refits them on all rows. See [the guide](docs/realpack.md). To set each
member's learning rate, decay or architecture yourself, pass `member_params` to
any estimator.

### Refit on all rows

```python
search = MasaClassifier(**params, restore_best=True)
search.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
final = search.refit(X_all, y_all)
```

`refit` trains a copy on all rows and stops it at the epoch that validated best,
member by member for an ensemble. The learning-rate schedule keeps its original
length: if epoch 40 of 100 was best, `refit` runs the first 40 epochs of the
100-epoch schedule. With more rows, each epoch has more optimizer steps, unless
all rows were one batch in the original fit: then they are in `refit` too.
`batch_size="auto"` keeps the size it chose for the original fit.

A plain `fit` on all rows has no rows left to choose an epoch with, and keeps the last one.
For classification its probabilities can be much worse than those of the best epoch: a
network that fits its training rows too closely grows too sure of itself.

### One fit per fold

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
The estimators are in `estimators_`, their rows in `splits_`. For any other out-of-fold
prediction ask `fitted.out_of_fold(lambda est, rows: est.predict_quantile(X.iloc[rows]))`,
here with a `MasaSurvival` (see [docs/survival.md](docs/survival.md)).

- **Blends.** With a number for `cv` and the same `y` and `groups`, all classifiers get the
  same folds, and all regressors do. For any other blend, such as a classifier with a
  regressor, another target or another library, give the others `cv=fitted.splits_`.
- **Scores.** With `restore_best`, `early_stopping_rounds` or `snapshots` the held-out rows also
  choose the epochs, so `oof_score_` is slightly too good, the more so the fewer they are. It is
  clean without these, or if the estimator has a `validation_fraction`: every fold then chooses
  on this share of its own training rows, which costs it these rows. In both cases a column of
  `X` must not be made from the targets of all rows, such as a mean per category. Make such a
  column for each fold, from its training rows alone, and fit the folds one by one with
  `cv=[(train, held_out)]`.
  `sample_weight` counts in the training only, but rows of weight 0 are not scored.
- **Several seeds.** `n_ens=3` trains three networks in every fold and predicts their mean.
- **Rows that belong together.** `groups=` keeps all rows of a person or a device on one side.
- **Rows in time order.** Folds from a number, or by `groups=`, also learn from later rows. Take
  `time_folds`, as below: each of its folds holds out the rows of `test_days` days and learns only
  from rows whose target was complete before the first of them. Describe how you will predict:

  | What you will do | `known` | `test_days` | `gap` |
  |---|---|---|---|
  | Train every Sunday, predict the sales of each day of the week | (day of the row) | 7 | 0 |
  | Train every day, predict the sales of each of the next 7 days | (day of the row) | 7 | 0 |
  | Train every Sunday, predict each morning whether a machine fails within 30 days | 30 days after the row | 7 | 0 |
  | Train every day, predict which customers of today leave within 30 days | 30 days after the row | 1 | -1 |

  - `known` is the day on which the target of a row is complete, also where the event happened
    sooner. Keep the rows that are not complete yet, or the quick ones would stand for their
    whole day: their `known` is missing (`NaN`, `NaT`), and `y` may be, too. Only leave out rows
    whose target will never be complete, such as that of a closed shop.
  - `as_of` is the day of the table, the last one that the targets have seen, also if you train
    later. Rows with a later `known` train no fold, and no fold holds out the days from the first
    of them on. Leave them out of a later `refit` too.
  - `gap` is the number of days between `as_of` and the first one that you predict: 0, the
    default, if that is the next, and -1 if it is `as_of` itself.
  - Features may use only what you know when you predict. The forecast that is made on Sunday for
    Friday does not know the sales of Thursday.
  - Rows that no fold held out are NaN in `oof_prediction_`. A fold with few rows to learn from
    counts in `oof_score_` like the others, so look at `fold_scores_` as well.
  - Where a fold holds out few rows, such as one day of three shops, let them not choose the epoch:
    set `n_epochs`, and leave out `restore_best`.
  - For new rows, prefer `fitted.estimators_[-1].refit(X, y)` to the mean of all: the last fold
    learned from the most rows. Without `restore_best` it is `clone(estimator).fit(X, y)`.
  - `MasaSurvival` learns from rows that are not complete too, as far as they were watched. How to
    cut them off at the first day of each fold is in [docs/survival.md](docs/survival.md).
- **One model on all rows.** `fitted.estimators_[i].refit(X, y)` trains as many epochs as fold
  `i` chose. Without `restore_best` or `early_stopping_rounds` no epoch was chosen: use
  `clone(estimator).fit(X, y)`. Give either one what `cross_fit` got for the fit, such as
  `sample_weight`, `ple_bins` and `init_model`; `refit` takes no `callbacks`.

```python
from masamlp import time_folds

# One day or date for each row
folds = time_folds(time, known=known, as_of=as_of, test_days=7)
fitted = cross_fit(estimator, X, y, cv=folds)
```

### Start from a fitted model

```python
first = MasaClassifier(**params).fit(X_other, y_other)           # related rows
params["learning_rate"] = 0.1 * params["learning_rate"]
model = MasaClassifier(**params).fit(X, y, eval_set=[(X_valid, y_valid)], init_model=first)
```

The second fit starts from the weights of the first one. It also keeps its scales,
categories, bins, class order and target scale, because the weights depend on them, and with
`gnn` the columns that connect rows. (`MasaSurvival` takes the curve of the new rows instead:
see [docs/survival.md](docs/survival.md).)
A category that only the second table has is treated as unknown. Training settings
such as the learning rate, dropout or number of epochs may differ. Compare the result
with a model trained on `X` alone, and with one trained on both tables at once.

### Continue an interrupted fit

```python
model.fit(X, y, eval_set=[(X_valid, y_valid)], checkpoint_dir="run1")
```

If the machine goes away, run the same line again. The fit continues after the
last saved epoch and ends at the same model as a fit that was never interrupted;
members that had finished are loaded. This needs the same data, settings and
masamlp version, and the same kind of device for identical dropout masks.
Otherwise you get an error that names what differs, instead of the old model.

A custom objective, metric or `batch_transform` is compared too: its code, the
variables it uses and the values it holds. Some of those may change without changing
the training, such as a start time or a list of past scores. Pass their names from
the error, and the fit continues (`["eval_metric"]` skips the whole metric):

```python
model.fit(X, y, eval_set=[(X_valid, y_valid)], checkpoint_dir="run1",
          checkpoint_ignore=["eval_metric.history"])
```

Not compared: code inside a module that is called by name (`my_losses.focal`),
settings inside another library's object, and the current values of weights that the
objective itself trains (freeze a teacher model inside it with `requires_grad_(False)`,
and its weights are compared). An objective that changes while it trains must keep that
state in `nn.Module` buffers or parameters, because only those are saved.

`refit` and RealPack's `fit` and `refit` accept `checkpoint_dir` too. Saving takes
at most about 5% of the training time, so very short epochs are not all saved.

### Act on every epoch

```python
import time

deadline = time.monotonic() + 3600

def log(info):
    print(info.epoch, info.train_loss, info.evals_result)
    if time.monotonic() > deadline:
        info.stop()                         # ends the training after this epoch

model.fit(X, y, eval_set=[(X_valid, y_valid)], callbacks=[log])
```

`info.train_loss` and `info.evals_result` are keyed by ensemble member, and
`info.state_dict(member)` copies a member's current weights. Read them during the
call; what a callback returns is ignored. A fit that a callback stopped continues
with the same call if it had a `checkpoint_dir`. That also holds when the call was
interrupted later: members stopped before then train on until the callback stops them again.

### RealMLP insights are composable options

The tricks from the RealMLP paper are estimator-level options usable with
*any* model (`lnn` included), not baked into one architecture:

- `numeric_scaler="rssc"` — robust scale + smooth clip preprocessing
- `cat_encoding="onehot"` — RealMLP-style one-hot (binary → ±1, missing → 0)
- `num_embedding="ple" | "pbld" | "plr" | "plr-lite" | "pl" | "periodic"` —
  PLE-vB (`"ple"`, the TabM† embedding) plus the Fourier/periodic embedding
  zoo (arXiv:2203.05556 + PBLD); `ft_transformer` can use PLE or the PLR family
  as its feature tokenizer
- `num_embedding_cols=[...]` / `linear_skip_cols=[...]` (new in 0.9.1) —
  **input routing**: embed only *these* numeric columns and let the rest enter
  the first layer linearly, and/or send *these* numeric columns straight to
  the output through a zero-initialized linear skip
  (`raw = trunk(x) + x_skip @ W_skip + b_skip`, own param group at
  `linear_skip_lr_factor`, no weight decay; `realmlp`, `realm` and `tabm`).
  For numeric blocks
  that mix raw measurements with target-encoded log-odds columns
- `model_params={"num_scaling": True}` — learnable per-feature input scale
- `lr_scheduler="coslog4"`, `optimizer_betas=(0.9, 0.95)` — the training
  schedule
- `clip_predictions=True` (regressor) — clip to the observed target range
- `n_ens=k` — seed ensembling as in pytabkit's RealMLP: k members trained
  with seeds `random_state + i`, predictions averaged on the probability /
  value scale; works with every model including the retrieval ones.
  `ens_mode="vectorized"` trains all members in one vmapped forward/backward
  (`torch.func`) for BatchNorm-free models — pytabkit's speed trick
- `epoch_selection="ensemble"` — with `ens_mode="vectorized"`, stop all members
  at the epoch where their *averaged* prediction scores best, instead of each
  member at its own best epoch
- `estimate_cols=[...]` — for several estimates of one quantity, such as target
  encodings at different resolutions: adds per-row weighted averages of them
- `optimizer="muon"` or `"schedulefree_adamw"` — see
  [docs/optimizers.md](docs/optimizers.md)
- inner ensembling — `tabm` (always), `realm` (always, new in 0.9.2) and
  `ft_transformer` (`k>1`, new in 0.8.0) run `k` weight-shared members inside
  one model, composing with the outer `n_ens`; the `n_ens·k` members are
  exposed by `predict_members` / `predict_proba_members`. `tabm` and
  `ft_transformer` use the TabM-**mini** adapter; `tabm` additionally offers
  `variant="full"`, while `realm` uses **full BatchEnsemble** over the RealMLP trunk
- `weight_decay_schedule="flat_cos"` — RealMLP-TD's scheduled weight decay
  (param groups can opt out, e.g. biases)
- `ema_decay=0.999` — exponential moving average (Polyak averaging) of the
  weights; evaluation, early stopping, and the final model all use the
  averaged parameters
- `candidate_budget=N` — bound the retrieval corpus of `tabr`/`modernnca`/`gnn`
  with a seeded, class-stratified subsample (keeps memory/compute in check on
  large data; no-op for other models)
- `masamlp.realmlp_td_params(task)` — the **full RealMLP-TD recipe**:
  parametric activations, flat_cos-scheduled dropout and weight decay, PBLD
  embeddings with their own lr factor, and hybrid categorical encoding
  (one-hot ≤ 9 categories, embeddings above)
- `masamlp.realm_td_params(task, k=8)` — the same recipe on the `realm`
  architecture: identical training knobs, `k` BatchEnsemble members instead
  of one model

```python
from masamlp import MasaClassifier, realmlp_params

clf = MasaClassifier(**realmlp_params("classification"))    # the TD-S recipe
clf = MasaClassifier(**{**realmlp_params("classification"),
                        "num_embedding": "pbld"})           # toward RealMLP-TD
```

## Install

```bash
pip install masamlp        # torch, numpy, pandas, scikit-learn
```

## Quickstart

```python
import numpy as np
from masamlp import MasaClassifier, make_metric

def f1(y_true, y_proba):
    pred = y_proba > 0.5
    tp = np.sum(pred & (y_true == 1))
    return 2 * tp / max(pred.sum() + (y_true == 1).sum(), 1)

clf = MasaClassifier(
    model="resnet",
    eval_metric=make_metric(f1, name="f1", minimize=False),
    early_stopping_rounds=15,
    class_weight="balanced",
)
clf.fit(X_train, y_train, sample_weight=w_train, eval_set=[(X_val, y_val)])
proba = clf.predict_proba(X_test)
print(clf.best_iteration_, clf.best_score_, clf.evals_result_["valid_0"]["f1"][:3])
```

Custom objective (regression, asymmetric loss):

```python
import torch
from masamlp import MasaRegressor

def asymmetric_mse(y_true, raw_pred):          # -> per-sample (n,) tensor
    err = raw_pred - y_true                    # raw_pred: (n, out_dim)
    return torch.where(err < 0, 4.0 * err**2, err**2).mean(dim=1)

reg = MasaRegressor(model="danet", objective=asymmetric_mse)
reg.fit(X, y, sample_weight=w)                 # weights just work
```

Survival times with right-censoring ([docs/survival.md](docs/survival.md)):

```python
from masamlp import MasaSurvival

surv = MasaSurvival(model="realmlp").fit(X, (time, event))  # event: 1, or 0 if censored
surv.predict_survival_function(X_test, times=[30, 90])      # (n, 2) probabilities
```

If rows can end in one of several ways, such as a relapse or a death without one,
`CompetingRisks` gives the probability of each by a time, the cumulative incidence.

Save/load is a plain directory (`manifest.json` + tensors, loaded with
`weights_only=True` — no pickle execution):

```python
reg.save_model("model_dir")
reg2 = MasaRegressor.load_model("model_dir")
```

## Devices

`device="auto"` resolves tpu > cuda > mps > cpu. CUDA gets bf16 AMP by
default (per-model policies apply) and optional `compile=True`; MPS and CPU
train in float32. With multiple GPUs and `n_ens > 1`, ensemble members are
sharded across all GPUs and trained concurrently; opt out with
`device="cuda:0"`.

**TPU (experimental, 0.4.0/0.5.0):** `device="tpu"` (or `"xla"`) trains on
Cloud/Kaggle/Colab TPUs via `torch_xla` — bf16 by default; all ten 0.5.0
models verified on Kaggle v5e-8 and Colab v5e-1 (`tabm`, new in 0.6.0, has
XLA CI coverage but no TPU measurement yet). Kaggle grants TPU quota
*separately* from GPU quota, so this is extra free accelerator time for
competition workloads. 0.5.0 adds opt-in bf16 prediction (`amp_predict`)
and large-corpus TabR eval fusion (predict −44% at 345k rows on TPU).
Details, install pairing, tuning guidance, and measured numbers:
[docs/devices.md](docs/devices.md).

## Development

```bash
pip install -e ".[dev]"
bash scripts/check.sh      # ruff + pytest + examples/quickstart.py
```

Development rules live in [CLAUDE.md](CLAUDE.md); roadmap in
[docs/roadmap.md](docs/roadmap.md).

## License

MIT. Architecture attributions: [docs/attribution.md](docs/attribution.md).
