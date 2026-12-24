# Attribution

masaMLP implements published architectures; the value it adds is the
extensibility layer (sample weights, custom objectives/metrics, early
stopping on any metric), not the model designs.

## Architectures

- **TabularResNet / FT-Transformer** — Gorishniy, Rubachev, Khrulkov,
  Babenko, *Revisiting Deep Learning Models for Tabular Data*, NeurIPS 2021
  (arXiv:2106.11959). Reference implementation: `rtdl_revisiting_models`
  (MIT); the FT-Transformer keeps its PreNorm details (first block skips the
  attention normalization; last block attends for [CLS] only) with
  torch-native attention.
- **TabTransformer** — Huang, Khetan, Cvitkovic, Karnin, *TabTransformer:
  Tabular Data Modeling Using Contextual Embeddings*, 2020
  (arXiv:2012.06678). Implemented from the paper (post-norm encoder over
  categorical tokens, LayerNorm bypass for numerics, (4l, 2l) MLP head).
- **ModernNCA** — Ye, Liu, Zhan, *Modern Neighborhood Component Analysis: A
  Deep Tabular Baseline Two Decades Later*, ICLR 2025 (arXiv:2407.03257).
  Clean-room reimplementation following the MIT-licensed official code in
  LAMDA-Tabular/TALENT (soft-nearest-neighbor aggregation, stochastic
  candidate sampling, diagonal self-exclusion).
- **TabM** — Gorishniy, Kotelnikov, Babenko, *TabM: Advancing Tabular Deep
  Learning with Parameter-Efficient Ensembling*, ICLR 2025
  (arXiv:2410.24210). Implemented from the paper; official repository:
  yandex-research/tabm (MIT). The `tabm` model has both variants.
  `variant="mini"`, the default, is the TabM-mini structure (shared backbone,
  per-member embedding adapter and output heads). Its adapter initialization
  `N(1, adapter_std)` is masaMLP's own — the paper's per-layer sign adapters
  measured worse than a single model here. `variant="full"` is the paper's
  TabM, **full** BatchEnsemble (per-layer `r`/`s` adapters, per-member biases
  and heads), with the official initialization. The `realm` model puts full
  BatchEnsemble over the RealMLP trunk below; the combination is masaMLP's,
  not either paper's.
- **Numeric embeddings (PLR / periodic)** — Gorishniy, Rubachev, Babenko,
  *On Embeddings for Numerical Features in Tabular Deep Learning*, NeurIPS
  2022 (arXiv:2203.05556). Reference: `rtdl_num_embeddings` (MIT).
- **DANet** — Chen, Liao, Chen, Wang, Wu, *DANets: Deep Abstract Networks
  for Tabular Data Classification and Regression*, AAAI 2022
  (arXiv:2112.02962). Clean-room reimplementation following the MIT-licensed
  official repository (github.com/WhatAShot/DANet).
- **RealMLP** — Holzmüller, Ludwig, Klein, *Better by Default: Strong
  Pre-Tuned MLPs and Boosted Trees on Tabular Data*, NeurIPS 2024
  (arXiv:2407.04491). The `realmlp` model and its preprocessing/training
  recipe follow the author's MIT-licensed standalone reference
  (dholzmueller/realmlp-td-s_standalone); the PBLD embedding variant follows
  the Apache-2.0 pytabkit implementation, rewritten in-house.
- **TabR** — Gorishniy, Rubachev, Kartashev, Shlenskii, Kotelnikov, Babenko,
  *TabR: Unlocking the Power of Retrieval-Augmented Tabular Deep Learning*,
  ICLR 2024 (arXiv:2307.14338). Clean-room reimplementation following the
  MIT-licensed official repository (yandex-research/tabular-dl-tabr), using
  torch-native search instead of faiss.
- **Column windows (`cnn`)** — masaMLP's own design. Convolving over neighbors taken from
  a graph of the inputs is the idea of Hechtlinger, Chakravarti & Qin 2017
  ([arXiv:1704.08165](https://arxiv.org/abs/1704.08165)); the choice of windows and the
  whitened contrasts are new here. No code was reused.
- **Row graph (`gnn`)** — masaMLP's own design, built on three published ideas:
  random effects around a network (Simchoni, Rosset, *Using Random Effects to Account
  for High-Cardinality Categorical Features and Repeated Measures in Deep Neural
  Networks*, NeurIPS 2021; arXiv:2206.03314), residual propagation (Jia, Benson, 2020,
  arXiv:2002.08274; Huang et al., *Correct and Smooth*, 2021, arXiv:2010.13993) and
  learned soft neighborhoods (ModernNCA). No code was reused.
- **GANDALF** — Joseph, Raj, *GANDALF: Gated Adaptive Network for Deep
  Automated Learning of Features*, 2022 (arXiv:2207.08548). Clean-room
  reimplementation following the MIT-licensed reference in pytorch_tabular
  (GFLU with t-softmax masks and R-softmax temperature initialization).
- **Gated Residual Network (used by GRNNet)** — Lim, Arik, Loeff, Pfister,
  *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series
  Forecasting*, 2021 (arXiv:1912.09363). The standalone tabular composition
  is masaMLP's own.
- **CfC cell (used by TabularLNN)** — Hasani, Lechner, Amini, et al.,
  *Closed-form Continuous-time Neural Networks*, Nature Machine
  Intelligence 2022. Reference implementation: `ncps` (Apache-2.0),
  reimplemented in-house. The static-tabular adaptation is ours and
  experimental — see lnn.md.
- **Autoregressive generative classifier (`gpt`)** — implemented in-house from
  published ideas: averaging over random column orders from Uria, Murray,
  Larochelle, *A Deep and Tractable Density Estimator*, ICML 2014
  (arXiv:1310.1757); Transformers over table columns with permuted orders and
  digit tokens from Borisov et al., *Language Models are Realistic Tabular Data
  Generators* (arXiv:2210.06280), and Solatorio, Dupriez, *REaLTabFormer*
  (arXiv:2302.02041); per-column discretization from Tiwald et al., *TabularARGN*
  (arXiv:2501.12012). Using the density for Bayes-rule classification, the
  coarse-to-fine tokenizer and the paired reverse orders are masaMLP's composition.
- **xRFM (`xrfm`)** — Beaglehole, Holzmüller, Radhakrishnan, Belkin, *xRFM:
  Accurate, scalable, and interpretable feature learning models for tabular data*, 2025
  (arXiv:2508.10053), built on the recursive feature machine of Radhakrishnan,
  Beaglehole, Pandit, Belkin, *Mechanism of feature learning in deep fully connected
  networks and kernel machines that recursively learn features*, 2022 (arXiv:2212.13881).
  Written for masaMLP, following the MIT-licensed `xrfm` package, whose metric updates
  and predictions a test repeats. Only one dense leaf, without the tree. The choice of the
  settings on held-out training rows, the median bandwidth, the landmarks and the map to
  probabilities are masaMLP's.
- **Ghost Batch Normalization** — Hoffer, Hubara, Soudry, *Train longer,
  generalize better*, NeurIPS 2017 (arXiv:1705.08741).
- **sparsemax** — Martins, Astudillo (ICML 2016); **1.5-entmax** — Peters,
  Niculae, Martins (ACL 2019). Both implemented in-house from the exact
  sorting-based algorithms.

## Libraries that informed the design

- **pytabkit** (Apache-2.0) — RealMLP/TabM and the benchmark-grade training
  recipes; masaMLP intentionally complements it with an extensibility-first
  API rather than competing on model zoo breadth.
- **repleafgbm** (MIT, same author) — the estimator surface, metric registry
  (`get_metric`/`make_metric`), and repository conventions are shared with
  it; masaMLP is its neural sibling.
- **LightGBM / pytorch-tabnet** — the `fit(..., eval_set=...)` +
  `evals_result_` interaction model.
