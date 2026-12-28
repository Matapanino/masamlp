# Generative classifier (`model="gpt"`)

Every other model here learns `p(y | x)`. This one learns `p(x | y)`, how a row of
each class looks, and classifies with Bayes' rule. It reads a row one column at a
time, GPT-style, so it can also generate rows and say which columns support a class.
It makes different mistakes from discriminative models, so try it as a member of a
blend rather than as a replacement.

```python
from masamlp import MasaClassifier, gpt_params

model = MasaClassifier(**gpt_params(), eval_metric="auc", device="cuda")
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
model.predict_proba(X_test)
```

Everything around the model works as usual: `sample_weight`, `class_weight`,
multiclass targets, early stopping, `n_ens`, saving. It needs hard labels and the
built-in objective, and trains with `ens_mode="loop"`. `MasaRegressor` can use it with
the label [at any position](#the-label-at-any-position).
On a [T4, P100 or V100](devices.md#cuda) it trains in float16 by default, so if the
result is poor, compare it with a fit with `amp=False`.

## How it reads a row

Columns become tokens directly from the raw values, so `numeric_scaler`,
`cat_encoding`, `cat_missing` and `num_embedding` have no effect or are rejected.

- Categories, and numbers with few distinct values, are one token each. A column with
  more than 256 categories takes several: the first tells which stretch of the
  alphabetical list a category is in, the last which one it is.
- Numbers with a short decimal form are split into digit groups: 37.4 may become
  `37 | 4`. Rows that share leading digits share what was learned about them.
- Other numbers become a quantile bin and a sub-bin inside it.
- Dates and durations are read as numbers of seconds.
- Missing is a value like any other, if the column had missing cells in `fit`. Otherwise it is
  skipped, like a category never seen in `fit`: the row is read without this column. A number
  never seen in `fit` is read as a close one that was.

In training, each row reads its columns in a new random order. A prediction averages
the log-likelihood over `n_orders` fixed orders, each paired with its reverse, and
runs the network once per order and class. During `fit`, `eval_set` scores use
`n_fit_orders` orders to save time, so they differ slightly from the final model's.

An average of log-likelihoods is a geometric mean of the probabilities that the orders
give to a row. Unlike each of them, it sums to less than one over all possible rows where
the orders disagree, and nothing corrects for that: a class whose orders disagree more
scores lower for it. `sample` does not use the average. It draws each batch of rows from
the distribution of one random order.

The number of orders can change without a new fit, for a faster or a steadier prediction.
The same number always gives the same output. `save_model` does not keep it:

```python
for net in model.models_:
    net.n_orders = 2          # 1 or an even number
```

With `snapshots`, this reaches one network of each member, not the others in its mixture.

`log p(y)` comes from the weighted class frequencies of the training rows; a class without
any weight counts as half an average row, but `sample` never draws it. If the classes are
distributed differently at prediction time, adjust the probabilities. `class_weight` counts
here, but not in `sample`, which draws the classes as often as the rows had them.

## The label at any position

```python
from masamlp import MasaClassifier, gpt_params

params = gpt_params()
params["model_params"].update(label_position="any", exact_numbers=True)
params["model_params"].update(d_model=64, n_layers=3, n_heads=4)   # for up to about 20,000 rows
params.update(batch_size=64, n_epochs=20)
model = MasaClassifier(**params)
```

This is experimental, and not the way to the best score. On 30 public tables, with at most 10,000
rows to train on, the loss of this network was 15% above that of `realmlp_td_params` on average (5%
on the median table), in about five times the time. There it took about 1,000 updates within 10 to
60 epochs, with batches of 64 rows, or of 32 below 2,000 rows. Averaged with RealMLP it helped as
much as more seeds of RealMLP do in the same time, not more. What RealMLP cannot do is to
[draw rows](#rows-and-evidence) and [fill gaps](#filling-in-the-rest-of-a-row). How good the rows
are on real tables has not been measured. For gaps, chained forests are the better first choice.

`label_position="any"` in `model_params` makes the label one more column. It works with or
without [exact numbers](#exact-numbers), but with them the training gets going sooner: on 30,000
made-up rows it began to learn in the first epoch in 12 of 12 runs, and without them in the second
to fifth. Without them and with a constant learning rate, 3 of 24 runs had learned nothing after
10 epochs.

A training row reads its label last with probability `p_label_last`. Of the other rows, half
read it first and half at a random position, both ends included. So with the default 0.5, the
label comes last in 62.5% of the rows for a single column, and in close to 50% for many.
The loss is the label's own term plus `gen_weight` times the mean term of the columns. One
network then holds `p(y | x)`, `p(x | y)` and what lies between: an any-order
autoregressive model of the row and its label (Uria et al. 2014; Shih et al. 2022).

`read` chooses the prediction. `"last"` (default) takes `p(y | x)` directly where the
label is read last: one pass per order, whatever the number of classes. `"first"` is
Bayes' rule, as above. `"both"` averages the two log posteriors. `sample` and
`field_log_likelihood` always read the label first. A reading that no row was trained for
is an error: with `p_label_last=1` or `gen_weight=0`, no column learns to follow the
label. With `p_label_last=1`, a skipped column still takes its place before the label, as an
empty one: the network never learned to predict the label after some of the columns.

`MasaRegressor` learns a distribution over about 64 points of the label, fewer for a small
table, and predicts its mean. The points are the smallest and the largest label and the
means of the quantile bins between them. A label counts as the two points around it,
weighted so that they average to it. That needs `read="last"`; `sample` and
`field_log_likelihood` are for classifiers. With `init_model`, labels beyond the points of
the fitted model move its outer point out to them, so an outlier among the new labels
changes the predictions that the fit starts from.

## Exact numbers

`exact_numbers=True` in `model_params` changes how a numeric column with fewer than 20
rows per distinct value is read. It becomes one token, one of about 64 quantile bins,
and the network also sees smooth functions of the number itself. The bin is predicted
with weights that change smoothly from bin to bin, so neighbouring bins learn from each
other. A column with few distinct values keeps one token per value and gets the same
additions, if it has more than two values. Categories, and numbers that repeat but take
several tokens, stay as they are.

Bayes' rule sees the number of a bin only as that bin: the number itself helps to predict
the columns read after it, but does not enter its own likelihood. So `read="first"`,
`"both"` and `field_log_likelihood` can miss a difference between the classes inside a bin
that `read="last"` sees.

`sample` draws a bin and then a number from its range, as the values of `fit` are spread
there, but without the short decimal form the column may have had.

## Rows and evidence

```python
from masamlp.generative import field_log_likelihood, sample

sample(model, 1000)                    # DataFrame with the training columns
sample(model, 1000, label="yes")       # one class only
scores = field_log_likelihood(model, X_test)      # (rows, columns, classes)
evidence = scores[:, :, 1] - scores[:, :, 0]      # per column, for class 1
```

For a single model (`n_ens=1`, no `snapshots`), `evidence` summed over columns plus the log prior
odds is the model's logit (with `label_position="any"`, that of `read="first"`). The separate
columns can be useful features for a second-stage model. Compute them out of fold for the
rows the second stage trains on: a model has seen its own training rows with their labels
and scores them too well.

Generated categories come back as text, also those of numbers. A column of integers or
booleans keeps its dtype unless a generated cell of it is missing: then integers are whole
floats, such as 412.0, and booleans text. pandas' `boolean` type can hold missing cells and
stays. Generated rows are not anonymous: a model that has overfitted repeats its training rows.

## Filling in the rest of a row

`sample` can start from what is known about each row. It reads those cells first, keeps
them as they are, and draws the others from `p(others | given, label)`:

```python
given = X_test[["age", "city"]]
sample(model, len(given), given=given)                 # draws the other columns
filled = sample(model, len(X_test), given=X_test)      # draws the missing cells
```

A missing cell of `given` always gets a value, if the column had any in `fit`. A category that
is drawn into a column of numbers, booleans or dates is one too, not text. A column
that `given` does not have can come out missing, as often as the model finds likely. Without
`label`, each row first gets one from `p(label | given)`. Rows with known labels are better
filled one class at a time:

```python
parts = [sample(model, sum(y == c), label=c, given=X[y == c]) for c in model.classes_]
filled = pd.concat(parts).loc[X.index]
```

To fill gaps in a table, try chained forests first, such as scikit-learn's `IterativeImputer` with
`ExtraTreesRegressor`. On 12 public tables with 20% of the cells hidden at random, `sample` with
such a network was clearly better than the median or the most frequent value, but not shown to be
better than such forests. As a forecast, the mean or most frequent of 20 draws had an error about
7 to 8% larger than theirs, in about twice the time. As draws, its categories were as good as theirs
and its numbers 8% worse. The differences from the forests are within what chance can do.

A filled cell is one plausible value, not the most likely one. Results that depend on such
cells are best computed for several `random_state`s. The model fills a cell as if it were
missing by chance: values that are missing because of what they are, such as undisclosed
high incomes, come out like the ones that were seen.

## Settings

See [the parameter table](parameters.md#gpt--generative-classifier). The preset is a
starting point for large tables on a GPU. For a few thousand rows, use something
like `d_model=64`, `n_layers=3` and several times the epochs, for about 1,000 updates or more.
