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
built-in objective, and trains with `ens_mode="loop"`. Regression is not supported.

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
- Missing is a value like any other. A category never seen in `fit` is skipped, and a
  number never seen in `fit` is read as a close one that was.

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

With `snapshots`, this reaches the networks of the best epochs only.

`log p(y)` comes from the weighted class frequencies of the training rows; a class without
any weight counts as half an average row, but `sample` never draws it. If the classes are
distributed differently at prediction time, adjust the probabilities.

## Rows and evidence

```python
from masamlp.generative import field_log_likelihood, sample

sample(model, 1000)                    # DataFrame with the training columns
sample(model, 1000, label="yes")       # one class only
scores = field_log_likelihood(model, X_test)      # (rows, columns, classes)
evidence = scores[:, :, 1] - scores[:, :, 0]      # per column, for class 1
```

For a single model (`n_ens=1`, no `snapshots`), `evidence` summed over columns plus the log prior odds
is the model's logit. The separate columns can be useful features for a second-stage
model. Compute them out of fold for the rows the second stage trains on: a model has seen
its own training rows with their labels and scores them too well.

Generated categories come back as text, also those of numbers. A column of integers or
booleans keeps its dtype unless a generated cell of it is missing: then integers are floats
and booleans text. pandas' `boolean` type can hold missing cells and stays. Generated rows are not anonymous: a model that has
overfitted repeats its training rows.

## Filling in the rest of a row

`sample` can start from what is known about each row. It reads those cells first, keeps
them as they are, and draws the others from `p(others | given, label)`:

```python
given = X_test[["age", "city"]]
sample(model, len(given), given=given)                 # draws the other columns
filled = sample(model, len(X_test), given=X_test)      # draws the missing cells
```

A missing cell of `given` always gets a value, if the column had any in `fit`. A column
that `given` does not have can come out missing, as often as the model finds likely. Without `label`, each row first gets
one from `p(label | given)`. Rows with known labels are better filled one class at a time:

```python
parts = [sample(model, sum(y == c), label=c, given=X[y == c]) for c in model.classes_]
filled = pd.concat(parts).loc[X.index]
```

A filled cell is one plausible value, not the most likely one. Results that depend on such
cells are best computed for several `random_state`s. The model fills a cell as if it were
missing by chance: values that are missing because of what they are, such as undisclosed
high incomes, come out like the ones that were seen.

## Settings

See [the parameter table](parameters.md#gpt--generative-classifier). The preset is a
starting point for large tables on a GPU. For a few thousand rows, use something
like `d_model=64`, `n_layers=3` and several times the epochs.
