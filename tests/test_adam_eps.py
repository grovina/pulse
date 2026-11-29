"""``--adam-eps``: Adam's denominator floor. At Adam's own 1e-8 every parameter with a nonzero
gradient moves about lr a step, whatever its size; with a large eps a parameter whose gradient is far
below eps moves in proportion to the gradient."""
from __future__ import annotations

import torch
from torch import nn

from pulse.train import _make_adam, build_arg_parser, resolved_train_config


def _first_step(eps: float) -> torch.Tensor:
    big, small = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
    opt = _make_adam([big, small], 0.01, None, eps)
    big.grad, small.grad = torch.tensor([1.0]), torch.tensor([1e-4])
    opt.step()
    return torch.cat([big.detach(), small.detach()]).abs()


def test_default_eps_is_a_sign_step_on_every_parameter():
    big, small = _first_step(1e-8)
    assert abs(big.item() - 0.01) < 1e-6
    assert abs(small.item() - 0.01) < 1e-5


def test_large_eps_makes_a_small_gradient_move_in_proportion():
    big, small = _first_step(0.1)
    assert abs(big.item() - 0.01 * 1.0 / 1.1) < 1e-6
    assert abs(small.item() - 0.01 * 1e-4 / 0.1001) < 1e-8  # about lr * g / eps = 1e-5, not lr


def test_argparse_default_and_resolved_config():
    parser = build_arg_parser()
    assert parser.parse_args([]).adam_eps == 1e-8
    assert resolved_train_config(parser.parse_args(["--adam-eps", "0.03"]))["adam_eps"] == 0.03


def test_groups_keep_eps():
    a, b = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
    opt = _make_adam([a, b], 0.01, [1.0, 3.0], 0.05)
    assert all(g["eps"] == 0.05 for g in opt.param_groups)
