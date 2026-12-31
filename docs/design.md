# Design

## The one core idea

Everything extensible is a plugin with a minimal contract, and the trainer
owns the mechanics:

| plugin | contract | registry / wrapper |
|---|---|---|
| objective | `per_sample_loss(y_true, raw_pred) -> (n,) Tensor` (+ `transform`, `init_bias`, `prepare_target`, `out_dim`) | `get_objective` / `make_objective` |
| metric | `(y_true: np.ndarray, y_pred: np.ndarray, sample_weight=None) -> float` with `name`, `minimize`. Without the third argument it cannot score [validation rows with weights](parameters.md#weights-of-validation-rows) | `get_metric` / `make_metric` |
| model | `nn.Module(embedding, out_dim, **model_params)` with `forward(x_num, x_cat) -> (n, out_dim)` and an `output_layer` | `register_model` / `build_model` |

What a registered model needs in order to predict belongs into its `state_dict()`: parameters
and persistent buffers that `__init__` makes. Checkpoints and saved models hold nothing else.
The value that a model gets through `set_schedule_t(t)` is for the training, like a dropout
rate, and depends on `t` alone. Keep it in a buffer with `persistent=False`: members that
train together (`ens_mode="vectorized"`) share this buffer, but read neither an attribute nor
a persistent buffer that `set_schedule_t` changes. A persistent buffer that the training itself
changes, like the running mean of a batch norm, needs `ens_mode="loop"`: only there does the
best epoch, or a fit that goes on from a checkpoint, get its own value back.
`restore_best` puts the weights of the best epoch back into the network. So what the network makes
of its weights has to follow `load_state_dict`. A `copy.deepcopy` or a pickle of the estimator,
which joblib makes for its processes, parts what the network holds besides its weights: a view of a
weight becomes a tensor of its own, and a hook that remembers the network it was made for still
reads that one. So let a hook read weights from its argument `module`, take a view where you use
it, or save and load the estimator instead. `snapshots` makes such copies, one per epoch, and
therefore refuses a registered model and a registered part of one.
Name buffers that hold training rows in a class attribute `static_state_keys`: epochs and
checkpoints are then kept without them. This is only for what the training
never changes: all epochs, the best one too, would get the last value of a memory that it fills.

A model with a closed-form fit sets `solved = True` and implements
`solve(train, generator)`. The trainer calls it once, on the training device, instead of
running epochs, with `self.verbose` set if it should report its progress; evaluation,
checkpoints, callbacks and ensembles stay the same. The training loss for callbacks and
`verbose` is estimated on at most 10,000 rows.

Because objectives never reduce, the trainer's single weighted reduction
`(loss * w).sum() / w.sum()` gives every objective — built-in or custom —
correct `sample_weight` and `class_weight` semantics. This is the load-bearing
design decision; do not move the reduction into objectives.

## Layering

```
regressor.py / classifier.py /   target handling only
survival.py
        |
sklearn.py (BaseMasaModel)       fit flow: validate -> preprocess -> resolve
        |                        objective/metrics -> build_model -> Trainer
core/trainer.py                  devices, AMP, compile, batching, early stop
models/*                         pure nn.Modules
data/preprocessing.py            DataFrame -> float32/int64 arrays, stateful
core/serialization.py            directory format, weights_only load
```

## Prediction scale conventions

- Raw model outputs are `(n, out_dim)`; `objective.transform` maps to the
  prediction scale (identity/sigmoid/softmax/exp), identified by a string so
  loaded models predict without the objective object.
- Regression targets are standardized inside the estimator by default;
  metrics and `predict` always operate on the original scale
  (`_inverse_target` is applied to eval predictions before metrics).
- Classification metrics receive encoded integer labels and probability
  outputs — identical to repleafgbm.
- `MasaSurvival` averages members after turning their factors into survival curves. Its
  objective therefore gives the metrics probabilities per time interval, whose mean over
  members is that of the curves, and `_inverse_target` turns them into cumulative hazards.

## Why no DataLoader

Small/medium tabular tensors fit in device memory; worker processes,
collation, and per-batch host->device copies dominate the step time
otherwise. Index-slicing device-resident tensors makes CPU epochs and GPU
epochs alike allocation-light, and full-batch mode removes even the
slicing when the data is small.
