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

## How it reads a row

Columns become tokens directly from the raw values, so `numeric_scaler`,
`cat_encoding` and `num_embedding` have no effect or are rejected.

- Categories, and numbers with few distinct values, are one token each.
- Numbers with a short decimal form are split into digit groups: 37.4 may become
  `37 | 4`. Rows that share leading digits share what was learned about them.
- Other numbers become a quantile bin and a sub-bin inside it.
- Missing is a value like any other. A category never seen in `fit` is skipped, and a
  number never seen in `fit` is read as a close one that was.

In training, each row reads its columns in a new random order. A prediction averages
the log-likelihood over `n_orders` fixed orders, each paired with its reverse, and
runs the network once per order and class. During `fit`, `eval_set` scores use
`n_fit_orders` orders to save time, so they differ slightly from the final model's.

`log p(y)` comes from the weighted class frequencies of the training rows. If the
classes are distributed differently at prediction time, adjust the probabilities.

## The label at any position

```python
from masamlp import MasaClassifier, aoarm_params

model = MasaClassifier(**aoarm_params(n_rows=len(X_train)))
```

The preset sets `label_position="any"` in `model_params`, which makes the label one more
column, turns on [exact numbers](#exact-numbers), and scales the network and the number
of updates to the table.

A training row reads its label last with probability `p_label_last`, first with
`p_label_first`, and otherwise anywhere between the columns. The loss is the label's own
term plus `gen_weight` times the mean term of the columns. One network then holds
`p(y | x)`, `p(x | y)` and what lies between: an any-order autoregressive model of the
row and its label (Uria et al. 2014; Shih et al. 2022).

`read` chooses the prediction. `"last"` (default) takes `p(y | x)` directly where the
label is read last: one pass per order, whatever the number of classes. `"first"` is
Bayes' rule, as above. `"both"` averages the two log posteriors. `sample` and
`field_log_likelihood` always read the label first.

`MasaRegressor` cuts the label into about 64 quantile bins, fewer for a small table,
and trains on the bin like on a class. It predicts the average of the bins' mean labels,
weighted by `p(bin | x)`. That needs `read="last"`; `sample` and `field_log_likelihood`
are for classifiers.

## Exact numbers

`exact_numbers=True` in `model_params` changes how a numeric column with fewer than 20
rows per distinct value is read. It becomes one token, one of about 64 quantile bins,
and the network also sees smooth functions of the number itself. The bin is predicted
with weights that change smoothly from bin to bin, so neighbouring bins learn from each
other. Categories and numbers that repeat keep their tokens.

`sample` then draws such a number anywhere inside its bin, without the short decimal
form the column may have had.

## Rows and evidence

```python
from masamlp.generative import field_log_likelihood, sample

sample(model, 1000)                    # DataFrame with the training columns
sample(model, 1000, label="yes")       # one class only
scores = field_log_likelihood(model, X_test)      # (rows, columns, classes)
evidence = scores[:, :, 1] - scores[:, :, 0]      # per column, for class 1
```

For a single model (`n_ens=1`), `evidence` summed over columns plus the log prior odds
is the model's logit (with `label_position="any"`, that of `read="first"`). The separate
columns can be useful features for a second-stage model. Compute them out of fold for the
rows the second stage trains on: a model has seen its own training rows with their labels
and scores them too well.

Generated categories come back as text, and integer columns with missing values
as floats. Generated rows are not anonymous: a model that has overfitted repeats its
training rows.

## Settings

See [the parameter table](parameters.md#gpt--generative-classifier). The preset is a
starting point for large tables on a GPU. For a few thousand rows, use something
like `d_model=64`, `n_layers=3` and several times the epochs. `aoarm_params(n_rows)`
does that by itself, aiming at 1,000 updates or more within 60 epochs; it too is a
starting point.
