"""A pull toward a reference checkpoint's weights (``--anchor-strength``, off by default).

The penalty is ``strength * sum over anchored parameters of ||p - p_init||^2``, summed over
every element. Its gradient, ``2 * strength * (p - p_init)``, is added to each anchored
parameter's gradient immediately before every optimizer step, after the task gradients have
been clipped (``safe_step`` clips, then steps), so the pull is never itself clipped away and
a step that moves a parameter far from its reference meets a restoring term that grows with
the distance. Adam then sees task plus pull as one gradient.

"Init" is the model right after ``--init-from`` has loaded: a parameter the init checkpoint
lacks (or holds at another shape) was left at its fresh value, has no reference, and is not
anchored. Only parameters that are trained (``requires_grad``) are touched.
"""

from __future__ import annotations

import torch
from torch import nn


def snapshot_anchor(
    model: nn.Module, skip: set[str] | frozenset[str] = frozenset(),
) -> dict[str, torch.Tensor]:
    """Copies of the model's parameters now, except those named in ``skip``."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if n not in skip}


def anchor_penalty(
    model: nn.Module, reference: dict[str, torch.Tensor], strength: float,
) -> torch.Tensor:
    """``strength * sum ||p - reference||^2`` over the anchored parameters (a scalar)."""
    total = None
    for n, p in model.named_parameters():
        ref = reference.get(n)
        if ref is None:
            continue
        term = (p - ref.to(p)).pow(2).sum()
        total = term if total is None else total + term
    return strength * (total if total is not None else torch.zeros(()))


def hold_anchor(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    reference: dict[str, torch.Tensor],
    strength: float,
) -> None:
    """Before every step of ``optimizer``, add the anchor's gradient to each of its parameters
    that has one and a reference. Registered anew on each optimizer a run builds."""
    pairs = [(p, reference[n]) for n, p in model.named_parameters() if n in reference]
    wanted = {id(p) for group in optimizer.param_groups for p in group["params"]}
    pairs = [(p, r) for p, r in pairs if id(p) in wanted]

    def _pull(*_args, **_kwargs) -> None:
        with torch.no_grad():
            for p, ref in pairs:
                if p.grad is not None and p.requires_grad:
                    p.grad.add_(p - ref.to(p), alpha=2.0 * strength)

    optimizer.register_step_pre_hook(_pull)
