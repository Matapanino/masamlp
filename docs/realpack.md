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

final = pack.refit(X, y)        # on training and validation rows: an ordinary MasaClassifier
final.save_model("model")
```

`RealPackRegressor` works the same way, and multiclass targets need nothing
extra. The validation rows choose both the epochs and the members, so their score
is optimistic: compare models on rows that `fit` never saw.

## What it buys

On 25 public classification tables with up to 10,000 training rows, 16 configurations of
which the best 4 are averaged beat 4 seeds of the preset on 23. Every network had 64 epochs; the
defaults are 8 configurations and 32 epochs. The seeds had no label smoothing. The test log loss was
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
Drawing it for a quarter of the configurations instead of two thirds is not confirmed either:
after a refit the loss was 1.9% lower on average on 27 tables, but 0.1% in the median, and
lower on only 16.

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
takes these.

## Mixing epochs

By default each member predicts with its best epoch alone. To mix predictions from
several epochs with the usual 32-epoch recipe, set [`snapshots`](parameters.md#several-epochs-of-one-fit)
on the template.

```python
from masamlp import MasaClassifier, RealPackClassifier, realmlp_td_params

params = realmlp_td_params("classification")
params.update(n_epochs=32, ens_mode="vectorized", snapshots="cycle")
pack = RealPackClassifier(estimator=MasaClassifier(**params), n_members=16, top_k=4)
pack.fit(X_train, y_train, eval_set=(X_valid, y_valid))
final = pack.refit(X, y)
```

The validation rows set the weights of the epochs for each member. The pack averages
the selected members' mixtures. `selection="top-k"` still ranks members by the score
of their best epoch. `selection="greedy"` tries each mixture in the average.
`selection_records_` gives the best epoch and its score in both cases.

## Refit

`refit` keeps each member's settings, seed and schedule. It stops at the best epoch
or, with `snapshots`, repeats the mixture with the same epochs and weights. It fits a
new preprocessor and takes no validation data. With minibatches, more rows can mean
more optimizer steps per epoch.

`pack.estimator_` holds the selected members as an ordinary estimator, which you
can save, and `pack.candidates_` holds all of them.
To save the mean of the selected models and their refit, use
[`FittedMean([pack.estimator_, final])`](parameters.md#keep-the-first-fit-or-refit).

Refitting lowered test loss by 2.4% on average with the best epochs and 2.7% with
mixtures. After refitting, mixtures lowered loss by 0.6% compared with the best
epochs. Before refitting, mixing gained 0.3%, too little to count on.

With mixtures we measured the refit again on two other splits, with other configurations,
and it gained 2.7% once more. The mean of the pack and its refit gained 1.9% both times.
So the refit alone is better on average, and the mean is safer: on the worst table of the
second run its loss was 1.7% higher than that of the pack, and 5.3% for the refit alone.

We tried two splits of each of 42 public tables with up to 10,000 training rows, and two more
for the last three rows of the table.
We trained 16 configurations for 32 epochs and kept the best 4. The refit used
both training and validation rows. We measured log loss for classification and
RMSE for regression on separate test rows.

The ratios below divide the first loss by the second. Lower is better. We grouped
related tables together and took geometric means within and across the 40 groups.

| Comparison | Mean ratio | Median | Lower in | Worst table |
| --- | ---: | ---: | ---: | --- |
| Refit vs. pack, both at the best epochs | 0.9761 | 0.9914 | 28 of 40 | APSFailure (1.022) |
| Refit vs. pack, both with mixtures | 0.9734 | 0.9889 | 30 of 40 | dresses (1.022) |
| Mixtures vs. best epochs, after refit | 0.9944 | 0.9970 | 31 of 40 | phoneme (1.024) |
| Mixtures vs. best epochs, before refit | 0.9971 | 0.9986 | 29 of 40 | phoneme (1.017) |
| Refit vs. pack, both with mixtures, again | 0.9735 | 0.9858 | 36 of 40 | wilt (1.053) |
| Mean of pack and refit vs. pack, with mixtures | 0.9810 | 0.9890 | 37 of 40 | wilt (1.017) |
| `selection="greedy"` vs. top-k, mixtures, after refit | 0.9969 | 0.9995 | 23 of 40 | KDDCup09_appetency (1.051) |

Ranking members by their mixtures helped in at most 22 of 40 groups, with or without
a refit. We kept the best epoch as the basis for the ranking. `selection="greedy"` with
mixtures lowered the loss on 23 groups, which is no gain to count on, so `"top-k"` stays
the default.
