# Optional optimizers

The default is AdamW. Two alternatives work with every model, in both ensemble
modes and in RealPack.

**`optimizer="schedulefree_adamw"`** needs `pip install 'masamlp[optimizers]'` and
`lr_scheduler="none"`. The schedulefree package switches between its training and
evaluation weights; evaluation, checkpoints and the fitted model use the latter.
It already averages the weights, so `ema_decay` is rejected.

**`optimizer="muon"`** uses `torch.optim.Muon` and raises an error on PyTorch
versions without it. Only hidden weight matrices go through Muon, including the
matrices that `tabm` and `realm` share between inner members; a model without any is
an error. Embeddings, output
layers, biases and all other parameters use AdamW, which is what `optimizer_betas`
configures. Muon keeps PyTorch's momentum defaults.

Both reject coupled weight decay, and `optimizer_fused` does not apply to them.

References: [schedule-free AdamW](https://github.com/facebookresearch/schedule_free),
[PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html).
