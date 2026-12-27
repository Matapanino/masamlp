# Roadmap

What is open. What has shipped is in the [changelog](../CHANGELOG.md).

## Fitting

- **Weighted eval sets**: accept `(X, y, w)` in `eval_set`, with metrics that take the
  weights.
- **Inner members for `resnet` and `realmlp`** (ADR 0005). `ft_transformer` got `k` in
  0.8.0; an ensemble of independent seeds stayed the stronger choice, so this has a low
  priority.
- **Presets for more models**, in the manner of `realmlp_td_params()` and `tabm_params()`.
- **A variant of GhostBatchNorm** that `ens_mode="vectorized"` can train, for `danet`.
- **Target encoding** as a preprocessing option.

## Performance

- One table for all categorical embeddings, for data with many categorical columns.
- Several GPUs with `ens_mode="vectorized"`: a group of members on each.
- Store the training rows of `tabr`, `modernnca` and `gnn` once per saved ensemble, not once per
  member.
- `torch.compile` modes, and CUDA graphs for the full-batch path.
- `danet`: fuse the masks for prediction, as in the paper.
- TPU: sharding members inside the library waits for a thread-safe executor (ADR 0004);
  a loop over steps inside the graph waits for `torch.func.grad` to work in `scan`; the
  attention of `tab_transformer` is slow there (KI-013).

## Models

- `lnn` that reads the columns as a sequence.
- A hybrid of `tabr` and RealMLP's training recipe.
