"""Shared machinery for retrieval-based models (TabR, ModernNCA).

Both models keep the training set as a retrieval corpus in registered
buffers (``cand_x_num``/``cand_x_cat``/``cand_y``), so it moves with
``.to(device)`` and is saved/loaded through ``state_dict``, and both use the
trainer's batch-index protocol (``wants_batch_indices``) for self-exclusion.
``query_rows`` does the same when the training table itself is scored during a fit.
Rows with a ``sample_weight`` bring it along (``cand_w``): a weight of 2 counts
like two copies of the row, and a row without weight does not show its label.

``RetrievalBase`` also owns the eval-time encoding cache: in eval mode the
corpus encoding depends only on the parameters and the corpus, so it is
computed once and reused across query batches instead of being recomputed
for every batch (the KI-008 inference cost). The cache is a plain attribute
— never a buffer — so it stays out of ``state_dict``. It must be dropped
whenever parameters, corpus, or device can have changed:

1. ``train(True)`` — the optimizer is about to update the encoder;
2. ``set_candidates`` — the corpus changed;
3. ``_apply`` (``.to()``/``.cpu()``/``.half()``) — the cache tensor is not
   moved along with the module;
4. ``load_state_dict`` (post-hook) — covers the trainer's best-epoch restore
   and deserialization;
5. the trainer's EMA parameter swap (``_swap_in_params`` calls
   ``invalidate_eval_cache`` duck-typed) — parameters change in-place with
   no mode transition.

The cache is only built and used in no-autograd contexts (inference_mode or
grad disabled); a grad-enabled eval forward computes everything fresh so
autograd semantics are untouched.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor, nn

_NO_WEIGHT = -1e6  # log-weight of a row that must not count


def _ambient_autocast_dtype(device_type: str) -> torch.dtype | None:
    """The active autocast dtype for ``device_type``, or ``None`` outside an
    autocast region. Falls back to the pre-2.4 cuda/cpu-specific API."""
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        return None
    except TypeError:  # torch < 2.4: no device-typed overload
        if device_type == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        if device_type == "cpu" and torch.is_autocast_cpu_enabled():
            return torch.get_autocast_cpu_dtype()
        return None


def _drop_eval_cache(module: RetrievalBase, incompatible_keys: object) -> None:
    module.invalidate_eval_cache()  # a named function, so that a model can be pickled


def move_corpus(members: list[nn.Module], device: torch.device) -> None:
    """Move the training rows of an ensemble to ``device``. Members with the same rows share
    one copy there; ``model.to(device)`` alone would give each its own."""
    first = members[0]
    if not getattr(first, "has_candidates", False):
        return
    for name in first.static_state_keys:
        if name not in first._buffers:
            continue
        rows = first._buffers[name]
        moved = rows.to(device)
        for model in members:
            own = model._buffers.get(name)
            if own is not None and torch.equal(own.to(rows.device), rows):
                model._buffers[name] = moved


class RetrievalBase(nn.Module):
    wants_batch_indices = True
    # KI-010 is a CUDA finding: autocast around the cdist/topk search is
    # slower there and fp16 distances are accuracy-risky. On XLA the MXU is
    # bf16-native — measured on TPU v5e (cold compile cache): bf16 fits
    # ModernNCA 28% and TabR@345k 9% faster at equivalent rmse. Prediction
    # is unaffected either way (autocast wraps only the training step).
    amp_auto = {"cuda": False}
    # Buffers that never change during fit; the trainer skips them in
    # early-stopping snapshots and restores with strict=False.
    static_state_keys = ("cand_x_num", "cand_x_cat", "cand_y", "cand_w")
    # Outside training: the corpus row that each query is (-1: none), if the caller knows.
    # It does not retrieve itself then, as in training. ``predict`` never knows.
    query_rows: Tensor | None = None

    def __init__(self) -> None:
        super().__init__()
        self.current_batch_indices: Tensor | None = None
        self.trusted_batch_indices = False
        # Payload is subclass-defined (TabR: candidate keys; ModernNCA:
        # (encoded corpus, label representation)). The dtype key records the
        # autocast state the payload was encoded under — a cache built under
        # bf16 prediction must not serve an fp32 predict (and vice versa).
        self._eval_cache: Any = None
        self._eval_cache_dtype: torch.dtype | None = None
        self.register_load_state_dict_post_hook(_drop_eval_cache)

    def _chunk_bounds(self, n: int) -> Iterator[tuple[int, int]]:
        """(start, stop) pairs covering ``range(n)`` in
        ``candidate_chunk_size`` steps (subclasses set the attribute)."""
        for start in range(0, n, self.candidate_chunk_size):
            yield start, min(start + self.candidate_chunk_size, n)

    # ------------------------------------------------------------------ #
    # Candidates (the training set)
    # ------------------------------------------------------------------ #
    def set_candidates(
        self, x_num: Tensor, x_cat: Tensor, y: Tensor, weight: Tensor | None = None
    ) -> None:
        """Store the retrieval corpus. ``y`` is int64 class indices for
        classification, or float ``(n, 1)`` (training-scale) for regression."""
        for name, tensor in (("cand_x_num", x_num), ("cand_x_cat", x_cat), ("cand_y", y)):
            if name in self._buffers:
                setattr(self, name, tensor)
            else:
                self.register_buffer(name, tensor)
        self._buffers.pop("cand_w", None)
        if weight is not None:
            self.register_buffer("cand_w", weight.float().reshape(-1))
        self.invalidate_eval_cache()

    def _log_weight(self) -> Tensor | None:
        """What a row's weight adds to its similarity, before the softmax.
        Without weight that is hopeless but finite, so that a query which
        reaches no other row does not become NaN."""
        if "cand_w" not in self._buffers:
            return None
        return self.cand_w.float().log().clamp_min(_NO_WEIGHT)

    @staticmethod
    def _hide_rows(values: Tensor, rows: Tensor, start: int, fill: float) -> None:
        """Write ``fill`` where query ``i`` meets the candidate ``rows[i]``. The columns of
        ``values`` are the candidates from ``start`` on, which need not include it."""
        # Scatter into each row's column with static shapes; a nonzero() row
        # gather has a data-dependent size (recompile per batch on XLA, host
        # sync for the size on CUDA). Rows whose candidate lies outside this
        # chunk write their current value back.
        local = rows - start
        in_chunk = (local >= 0) & (local < values.shape[1])
        col = local.clamp(0, values.shape[1] - 1).unsqueeze(1)
        cur = values.gather(1, col)
        values.scatter_(1, col, torch.where(in_chunk.unsqueeze(1), fill, cur))

    @property
    def has_candidates(self) -> bool:
        return "cand_y" in self._buffers

    def _require_batch_indices(self) -> None:
        if self.training and self.current_batch_indices is None:
            raise ValueError("Training retrieval requires current_batch_indices for self-exclusion")
        if self.training and not self.trusted_batch_indices:
            # Reading the comparison back stalls the device on every step, so
            # the trainer, whose rows come from a permutation, opts out.
            ordered = self.current_batch_indices.sort().values
            if (ordered[1:] == ordered[:-1]).any():
                raise ValueError("Training retrieval requires unique current_batch_indices; "
                                 "duplicate row IDs allow self-label retrieval")

    # ------------------------------------------------------------------ #
    # Eval-time corpus-encoding cache
    # ------------------------------------------------------------------ #
    def invalidate_eval_cache(self) -> None:
        self._eval_cache = None
        self._eval_cache_dtype = None

    def __getstate__(self) -> dict[str, Any]:  # what is pickled encodes the rows again
        return {**self.__dict__, "_eval_cache": None, "_eval_cache_dtype": None}

    def _encode_dtype_now(self) -> torch.dtype:
        """The dtype the encoder produces under the ambient autocast state
        (bf16 inside an ``amp_predict`` region, the parameter dtype outside)."""
        param = next(self.parameters())
        ambient = _ambient_autocast_dtype(param.device.type)
        return ambient if ambient is not None else param.dtype

    def _eval_cache_get(self) -> Any:
        """The cached payload, dropping it first when the ambient autocast
        state no longer matches the one it was built under."""
        if self._eval_cache is not None and self._eval_cache_dtype != self._encode_dtype_now():
            self.invalidate_eval_cache()
        return self._eval_cache

    def _eval_cache_set(self, payload: Any) -> None:
        self._eval_cache = payload
        self._eval_cache_dtype = self._encode_dtype_now()

    def _eval_cache_usable(self) -> bool:
        """Cache only in eval mode and only where autograd cannot observe it
        (a cached tensor may be an inference tensor from a prior
        ``inference_mode`` pass; grad-enabled eval computes fresh instead)."""
        return not self.training and (
            torch.is_inference_mode_enabled() or not torch.is_grad_enabled()
        )

    def train(self, mode: bool = True) -> RetrievalBase:
        if mode:
            self.invalidate_eval_cache()
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self.invalidate_eval_cache()
        return super()._apply(fn, recurse)
