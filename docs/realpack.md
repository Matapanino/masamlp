# RealPack

RealPack is random search and ensembling in one fit. It draws `n_members`
configurations, trains them together, keeps the `top_k` that validate best and
averages their predictions. `refit` then trains only those on all rows.

```python
from masamlp import RealPackClassifier

pack = RealPackClassifier(n_members=16, top_k=4, random_state=42)
pack.fit(X_train, y_train, eval_set=(X_valid, y_valid))

pack.predict_proba(X_test)      # average of the selected members
pack.selection_records_         # settings, seed, best epoch, score and rank per member

final = pack.refit(X_all, y_all)   # an ordinary MasaClassifier
final.save_model("model")
```

`RealPackRegressor` works the same way, and multiclass targets need nothing
extra. The validation rows choose both the epochs and the members, so their score
is optimistic: compare models on rows that `fit` never saw.

## What it buys

On 25 public classification tables with up to 10,000 training rows, 16 configurations of
which the best 4 are averaged beat 4 seeds of the preset on 23, with 64 epochs for every
network and without label smoothing. The test log loss was
2.6% lower on average and 1.3% in the median, for 4.5 times the training time. Against 8
seeds it was 1.5% and 0.9% lower (22 tables), for 2.4 times the time.

20 seeds of 64 epochs take slightly longer to train than those 16 configurations. On 42
other public tables, 28 with classes and 14 with numbers, two seeds each, RealPack was
better on 29. Its test loss was 0.8% lower on average and 0.3% in the median. Much of that
comes from a few tables: without the three best ones it was 0.3% lower on average, and on
the worst table it was 5.5% higher. These tables were tried in two rounds, and the first
one, with 23 of them, showed no clear difference (0.3% lower on average). So expect a small
gain over seeds, and prediction with 4 networks instead of 20. Selecting is what makes the
configurations useful: the mean of all 16 was 5% worse than 20 seeds on average on those 23
tables, and 44% on the worst.

The search still draws label smoothing, although the preset no longer uses it. Without it,
the test log loss was not lower: 0.8% higher on average on 11 public tables, lower on 4.

## The template and the search space

`estimator` carries everything the members share: preprocessing, batch size,
optimizer, schedules, metric, device. RealPack's own `n_members`, `member_params` and
`random_state` replace the template's `n_ens`, `member_params` and `random_state`. By
default the template is the RealMLP-TD recipe with 32 epochs. Pass your own to
change it:

```python
from scipy.stats import loguniform
from masamlp import MasaClassifier, RealPackClassifier, realmlp_td_params

template = MasaClassifier(**{
    **realmlp_td_params("classification"),
    "n_epochs": 64, "batch_size": 1024, "eval_metric": "auc", "ens_mode": "vectorized",
})
pack = RealPackClassifier(
    template, n_members=16, top_k=4, selection="greedy",
    search_space={
        "learning_rate": loguniform(0.005, 0.05),
        "weight_decay": [0.0, 0.01, 0.03],
        "dropout": [0.05, 0.15, 0.3],
    },
)
```

`learning_rate`, `weight_decay`, `label_smoothing`, `stop_epoch` and
`random_state` are training settings; every other name goes to `model_params`.
Any registered model can be the template as long as you provide its search space.
Models that cannot train vectorized use `ens_mode="loop"`.
`realpack_search_space(task)` returns the default distribution to start from.
To choose the configurations yourself, pass `member_params` (one dict per
member) instead of `search_space`.

## What trains together

Vectorized members share batches and one forward/backward pass, never weights,
gradients or optimizer moments. Settings that change the network's graph, such as
layer widths, split the pack into groups that train one after another
(`pack.candidates_.ens_groups_`). Learning rate, decay, label smoothing and seeds do
not split a group, nor do dropout rates while the network has a `dropout_schedule`, as in
the default template; so a few widths and many rates search fastest. `ens_chunk_size` on the template limits the members per group when memory
runs out.

Without `early_stopping_rounds` on the template, every member runs the whole
schedule and keeps its best epoch. A member that diverges, or whose metric is
never finite, is recorded
(`"diverged": True`) and never selected; if fewer than `top_k` are left, `fit` warns and
takes these. The template cannot use `snapshots`.

## Refit

`refit` keeps each member's settings and seed, and stops it at its selected epoch
of the original schedule. It fits a new preprocessor and takes no validation data.
With more rows, an epoch has more optimizer steps than during selection.

`pack.estimator_` holds the selected members as an ordinary estimator, which you
can save, and `pack.candidates_` holds all of them.
