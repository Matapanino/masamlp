"""ModernNCA — Ye, Liu, Zhan 2024, "Modern Neighborhood Component Analysis:
A Deep Tabular Baseline Two Decades Later" (arXiv:2407.03257, ICLR 2025).

Clean-room reimplementation following the MIT-licensed official code in
LAMDA-Tabular/TALENT: rows are encoded (linear projection plus optional
non-residual MLP blocks with BatchNorm), and predictions are a
soft-nearest-neighbor aggregation over the training set — softmax of
negative Euclidean distances (scaled by ``temperature``) times the candidate
labels (one-hot for classification, raw targets for regression). During
training a random ``sample_rate`` fraction of non-batch candidates is used,
the batch itself is always included, and each row is excluded from its own
context (the official diagonal-inf trick), via the trainer's batch-index
protocol.

At inference the soft-nearest-neighbor aggregation runs against the whole
corpus, streamed over ``candidate_chunk_size`` blocks with a numerically
stable running softmax, so peak memory is B x chunk instead of B x N; the
encoded corpus is cached across query batches (see models/retrieval.py for
the invalidation rules).

The paper's strongest configuration uses PLR-lite numeric embeddings —
``num_embedding="plr-lite"`` here — and trains with lr 0.01, weight decay
2e-4. Classification outputs are log-probabilities, which plug into the
standard cross-entropy objectives unchanged. For a log link (``poisson``) the
output is the log of the weighted mean, so that the prediction is that mean.

A prediction for a training row counts the row itself, at distance zero and with
its label. Judge the model by other rows (out-of-fold predictions).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from masamlp.core.metrics import NonFiniteError
from masamlp.models.base import FeatureEmbedding
from masamlp.models.retrieval import RetrievalBase

_EPS = 1e-7
_MIN_MEAN = 1e-12  # of a log link, where the neighbors of a row may all have the target 0


def _aggregate_labels(weights: Tensor, labels: Tensor) -> Tensor:
    # Casting operands alone does not prevent autocast from rounding tiny weights.
    with torch.autocast(weights.device.type, enabled=False):
        return weights.float() @ labels.float()


class _MLPBlock(nn.Module):
    """The official (non-residual) block: BN -> Linear -> ReLU -> Dropout ->
    Linear back to width ``dim``."""

    def __init__(self, dim: int, d_block: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.Linear(dim, d_block),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_block, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ModernNCA(RetrievalBase):
    # Every eval chunk's graph streams the full corpus (B x chunk exp/softmax
    # intermediates per candidate block); fusing chunks multiplies the live
    # set — the 0.4.0 measurement hit 50.6 GiB of 16 GiB HBM at a 276k
    # corpus — so ModernNCA keeps the strict one-barrier-per-chunk policy.
    xla_eval_sync_chunks = 1
    transform_name = "identity"  # for models pickled before 0.17

    def __init__(
        self,
        embedding: FeatureEmbedding,
        out_dim: int,
        n_label_classes: int | None = None,
        dim: int = 128,
        d_block: int = 512,
        n_blocks: int = 0,
        dropout: float = 0.1,
        temperature: float = 1.0,
        sample_rate: float = 0.5,
        candidate_chunk_size: int = 8192,
        transform_name: str = "identity",
    ) -> None:
        super().__init__()
        if not 0.0 < sample_rate <= 1.0:
            raise ValueError("sample_rate must be in (0, 1]")
        if n_label_classes is None and transform_name not in ("identity", "exp"):
            raise ValueError(
                "model='modernnca' predicts a mean of training targets; a regression objective "
                f"needs transform 'identity' or 'exp' for that, not {transform_name!r}"
            )
        if n_label_classes is not None and transform_name == "sigmoid" and out_dim > 1:
            raise ValueError(
                "model='modernnca' returns one log-probability per class; an objective with "
                f"{out_dim} outputs needs transform 'softmax' for that, not 'sigmoid'"
            )
        self.embedding = embedding
        self.n_label_classes = n_label_classes
        self.out_dim = out_dim
        self.transform_name = transform_name
        self.temperature = temperature
        self.sample_rate = sample_rate
        self.candidate_chunk_size = candidate_chunk_size
        self.encoder = nn.Linear(embedding.d_out, dim)
        self.post_encoder = (
            nn.Sequential(
                *[_MLPBlock(dim, d_block, dropout) for _ in range(n_blocks)],
                nn.BatchNorm1d(dim),
            )
            if n_blocks > 0
            else None
        )

    def _encode(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        z = self.encoder(self.embedding(x_num, x_cat))
        return self.post_encoder(z) if self.post_encoder is not None else z

    def _candidate_indices(self, device: torch.device) -> Tensor:
        """Training: the batch itself plus a sample_rate fraction of the
        remaining rows (batch first, so self-pairs sit on the diagonal)."""
        n = self.cand_y.shape[0]
        batch_idx = self.current_batch_indices
        if not self.training or batch_idx is None:
            return torch.arange(n, device=device)
        # Sample k non-batch rows via random keys + smallest-k: every shape
        # here is a function of (n, batch size) only. Materializing the pool
        # with nonzero()/randperm(pool) has data-dependent sizes — a
        # recompile per batch on XLA. Batch rows get key 2.0, above any
        # rand() draw, so they can never be selected (k <= n - B).
        keys = torch.rand(n, device=device).index_fill(0, batch_idx, 2.0)
        k = int((n - batch_idx.shape[0]) * self.sample_rate)
        if batch_idx.shape[0] + k < 2:
            raise NonFiniteError(  # the loss would be nan
                f"sample_rate={self.sample_rate} of {n} training row(s) leaves a batch of one row "
                "nothing to retrieve; raise sample_rate or change batch_size"
            )
        sampled = keys.topk(k, largest=False).indices
        return torch.cat([batch_idx, sampled])

    def _label_repr(self, y: Tensor, dtype: torch.dtype) -> Tensor:
        if self.n_label_classes is not None:
            return F.one_hot(y.long(), self.n_label_classes).to(dtype)
        y_repr = y.to(dtype)
        return y_repr[:, None] if y_repr.ndim == 1 else y_repr

    def _encoded_candidates(self) -> tuple[Tensor, Tensor]:
        """(whole-corpus encodings, label representation), both chunked (eval
        BatchNorm uses running stats, so chunked encoding is exact) and cached
        across query batches. Built under no_grad — the cache gate only admits
        no-autograd contexts, and the cache must never carry a graph."""
        cached = self._eval_cache_get()
        if cached is None:
            with torch.no_grad():
                dtype = self.encoder.weight.dtype
                cached = (
                    torch.cat(
                        [
                            self._encode(
                                self.cand_x_num[start:stop], self.cand_x_cat[start:stop]
                            )
                            for start, stop in self._chunk_bounds(self.cand_y.shape[0])
                        ]
                    ),
                    self._label_repr(self.cand_y, dtype),
                )
                self._eval_cache_set(cached)
        return cached

    def _aggregate_streamed(self, z: Tensor) -> Tensor:
        """softmax(-cdist/T) @ y_repr over the whole corpus, streamed in
        ``candidate_chunk_size`` blocks with a running max so peak memory is
        B x chunk instead of the B x N matrix that OOMs at scale.

        The running softmax accumulates in fp32 regardless of the compute
        dtype: under bf16 prediction the distance matmul stays low-precision
        (the MXU win) but summing exp-weights over hundreds of chunks in
        bf16's 8-bit mantissa would visibly corrupt the aggregation. A no-op
        for the default fp32 path."""
        cand_z, y_repr = self._encoded_candidates()
        acc = torch.float32
        running_max = torch.full((z.shape[0],), -torch.inf, device=z.device, dtype=acc)
        num = torch.zeros(z.shape[0], y_repr.shape[1], device=z.device, dtype=acc)
        den = torch.zeros(z.shape[0], device=z.device, dtype=acc)
        log_weight = self._log_weight()
        for start, stop in self._chunk_bounds(cand_z.shape[0]):
            # No gradient passes here, so every step reuses the B x chunk matrix.
            scores = torch.cdist(z, cand_z[start:stop], p=2).div_(-self.temperature).to(acc)
            if log_weight is not None:
                scores.add_(log_weight[start:stop])
            if self.query_rows is not None:  # finite: a chunk may hold no other row
                self._hide_rows(scores, self.query_rows, start, -1e30)
            new_max = torch.maximum(running_max, scores.amax(dim=1))
            weights = scores.sub_(new_max[:, None]).exp_()
            rescale = torch.exp(running_max - new_max)  # 0 on the first chunk
            num = num * rescale[:, None] + _aggregate_labels(weights, y_repr[start:stop])
            den = den * rescale + weights.sum(dim=1)
            running_max = new_max
        return num / den[:, None]

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        if not self.has_candidates:
            raise RuntimeError("ModernNCA candidates are not set; call set_candidates first")
        self._require_batch_indices()
        z = self._encode(x_num, x_cat)

        if not self.training and self._eval_cache_usable():
            agg = self._aggregate_streamed(z)
        else:
            # Training (batch + sample_rate subsample) and the rare
            # grad-enabled eval forward keep the exact single-cdist path.
            idx = self._candidate_indices(z.device)
            if self.training and self.post_encoder is not None:
                # TALENT concatenates the already encoded query with non-batch
                # candidates, sharing the query's BN statistics and dropout mask.
                other = idx[z.shape[0]:]
                if other.numel():
                    # Training BN cannot encode a singleton. Only in that case,
                    # include the batch as statistical support, then discard its
                    # re-encodings so self candidates still reuse z exactly.
                    # TALENT has no singleton fallback; all support is train-only.
                    support = idx if other.numel() == 1 else other
                    other_z = self._encode(self.cand_x_num[support], self.cand_x_cat[support])
                    cand_z = torch.cat([z, other_z[-other.numel():]])
                else:
                    cand_z = z
            else:
                # Preserve the exact GEMM shapes of the deterministic legacy path.
                cand_z = self._encode(self.cand_x_num[idx], self.cand_x_cat[idx])
            distances = torch.cdist(z, cand_z, p=2) / self.temperature
            log_weight = self._log_weight()
            if log_weight is not None:
                distances = distances.float() - log_weight[idx]
            if self.training and self.current_batch_indices is not None:
                rows = torch.arange(z.shape[0], device=z.device)
                distances[rows, rows] = torch.inf  # batch rows lead `idx`
            elif self.query_rows is not None:
                self._hide_rows(distances, self.query_rows, 0, torch.inf)
            weights = F.softmax(-distances, dim=-1, dtype=torch.float32)
            agg = _aggregate_labels(weights, self._label_repr(self.cand_y[idx], torch.float32))

        if self.n_label_classes is None:  # (B, k) regression targets
            return agg.clamp_min(_MIN_MEAN).log() if self.transform_name == "exp" else agg
        log_p = torch.log(agg + _EPS)  # (B, K) class probabilities
        if self.out_dim == 1:
            # Binary heads are a single logit column.
            return (log_p[:, 1] - log_p[:, 0]).unsqueeze(1)
        return log_p
