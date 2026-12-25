"""Opt-in optimizers; existing Adam/AdamW dispatch remains in trainer.py."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def muon_param_groups(model: nn.Module, groups: list[dict]) -> list[dict]:
    """Route only hidden Linear/NTP matrix weights to Muon, never embeddings/head."""
    from masamlp.models import realm, tabm
    from masamlp.models.realmlp import NTPLinear

    # BatchEnsembleLinear holds one matrix shared by its inner members.
    linear = (nn.Linear, NTPLinear, realm.BatchEnsembleLinear, tabm.BatchEnsembleLinear)
    excluded = set()
    for owner in model.modules():
        for attr in ('embedding', 'output_layer', 'remainder_layer', 'ordinal_head'):
            module = getattr(owner, attr, None)
            if isinstance(module, nn.Module):
                excluded.update(id(p) for p in module.parameters())
    eligible = {
        id(m.weight) for m in model.modules()
        if isinstance(m, linear) and m.weight.ndim == 2
        and id(m.weight) not in excluded
    }
    if not eligible:
        raise ValueError(
            f"optimizer='muon' found no hidden weight matrix in {type(model).__name__}"
        )
    result = []
    for group in groups:
        for use_muon in (True, False):
            params = [p for p in group['params'] if (id(p) in eligible) == use_muon]
            if params:
                result.append(dict(group, params=params, use_muon=use_muon))
    return result


class MuonAdamW(torch.optim.Optimizer):
    """One GradScaler-visible optimizer, with native Muon and AdamW updates.

    Both children share the parent's state and group dictionaries, including
    scheduler writes. GradScaler skips the entire step on nonfinite gradients.
    """

    def __init__(self, groups: list[dict], lr: float, weight_decay: float,
                 betas: tuple[float, float]) -> None:
        if not hasattr(torch.optim, 'Muon'):
            raise ImportError("optimizer='muon' requires PyTorch with torch.optim.Muon")
        super().__init__(groups, dict(lr=lr, weight_decay=weight_decay))
        self._children = []
        for flag, cls, kwargs in [
            (True, torch.optim.Muon, {}),
            (False, torch.optim.AdamW, dict(betas=betas)),
        ]:
            subset = [g for g in self.param_groups if g.get('use_muon', False) == flag]
            if subset:
                child = cls(subset, lr=lr, weight_decay=weight_decay, **kwargs)
                child.state = self.state
                self._children.append((flag, child))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for _, child in self._children:
            child.step()
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for flag, child in self._children:
            child.state = self.state
            child.param_groups = [g for g in self.param_groups
                                  if g.get('use_muon', False) == flag]


class StackedAdamW(torch.optim.Optimizer):
    """Adam/AdamW over parameters stacked on a leading member axis.

    Each member has its own learning rate and weight decay per parameter, held
    in ``(k, 1, ...)`` tensors, so one set of kernels updates the whole
    ensemble however many different settings it holds. The group's ``lr`` and
    ``weight_decay`` are common multipliers for schedules (both start at 1).
    """

    def __init__(
        self,
        params: list[Tensor],
        lrs: list[Tensor],
        weight_decays: list[Tensor],
        betas: tuple[float, float] | None = None,
        eps: float = 1e-8,
        decoupled: bool = True,
    ) -> None:
        super().__init__(
            [{"params": params, "lr_factor": 1.0, "wd_factor": 1.0, "steps": 0}],
            dict(lr=1.0, weight_decay=1.0, betas=betas or (0.9, 0.999), eps=eps),
        )
        self._lrs = lrs
        self._decays = weight_decays
        self._has_decay = any(bool(torch.any(wd != 0)) for wd in weight_decays)
        self._decoupled = decoupled
        for p in params:
            self.state[p] = {"exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        group = self.param_groups[0]
        live = [i for i, p in enumerate(group["params"]) if p.grad is not None]
        if not live:
            return loss
        beta1, beta2 = group["betas"]
        group["steps"] += 1
        params = [group["params"][i] for i in live]
        grads = [p.grad for p in params]
        lrs = [self._lrs[i] for i in live]
        avg = [self.state[p]["exp_avg"] for p in params]
        avg_sq = [self.state[p]["exp_avg_sq"] for p in params]
        if self._has_decay and group["weight_decay"] != 0:
            for i, p in enumerate(params):
                decay = self._decays[live[i]] * group["weight_decay"]
                if self._decoupled:
                    p.mul_(1 - group["lr"] * lrs[i] * decay)
                else:
                    grads[i] = grads[i] + decay * p
        torch._foreach_lerp_(avg, grads, 1 - beta1)
        torch._foreach_mul_(avg_sq, beta2)
        torch._foreach_addcmul_(avg_sq, grads, grads, value=1 - beta2)
        denom = torch._foreach_sqrt(avg_sq)
        torch._foreach_div_(denom, math.sqrt(1 - beta2 ** group["steps"]))
        torch._foreach_add_(denom, group["eps"])
        update = torch._foreach_div(avg, denom)
        scale = -group["lr"] / (1 - beta1 ** group["steps"])
        for p, delta, lr in zip(params, update, lrs, strict=True):
            p.addcmul_(delta, lr, value=scale)
        return loss


def load_optimizer_state(optimizer: torch.optim.Optimizer, state: dict) -> None:
    """Continue from a checkpoint, which another device may have written: whether one
    kernel updates all parameters stays as it was chosen for this one."""
    for own, saved in zip(optimizer.param_groups, state["param_groups"], strict=True):
        if "fused" in own:
            saved["fused"] = own["fused"]
    optimizer.load_state_dict(state)


def validate_optimizer_recipe(name: str, lr_scheduler: str, ema_decay: float | None) -> None:
    if name == 'schedulefree_adamw' and (lr_scheduler != 'none' or ema_decay is not None):
        raise ValueError("schedulefree_adamw requires lr_scheduler='none' and ema_decay=None")


def optimizer_train(optimizer: torch.optim.Optimizer) -> None:
    if hasattr(optimizer, 'train'):
        optimizer.train()


def optimizer_eval(optimizer: torch.optim.Optimizer) -> None:
    if hasattr(optimizer, 'eval'):
        optimizer.eval()
