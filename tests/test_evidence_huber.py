"""``--evidence-huber``: a bounded per-item evidence loss. Off is the plain Gaussian NLL."""
from __future__ import annotations

import math

import torch

from pulse.cohort_loss import statistic_nll
from pulse.train import build_arg_parser, resolved_train_config


def _grad(z: float, huber: float) -> float:
    z2 = torch.tensor(z * z, requires_grad=True)
    statistic_nll(z2, 1.0, huber).backward()
    return z2.grad.item()


def test_off_is_the_gaussian_nll_bit_for_bit():
    z2 = torch.tensor([0.0, 0.25, 9.0, 400.0])
    assert torch.equal(statistic_nll(z2, 2.0), 0.5 * z2 + 0.5 * math.log(2.0 * math.pi * 4.0))
    assert torch.equal(statistic_nll(z2, 2.0, 0.0), statistic_nll(z2, 2.0))


def test_inside_the_bound_it_is_the_quadratic():
    z2 = torch.tensor([0.0, 1.0, 9.0])
    assert torch.allclose(statistic_nll(z2, 1.0, 3.0), statistic_nll(z2, 1.0), atol=1e-6)


def test_beyond_the_bound_it_is_linear_and_the_gradient_in_z_stops_growing():
    c = 3.0
    z2 = torch.tensor([16.0, 400.0])
    got = statistic_nll(z2, 1.0, c) - 0.5 * math.log(2.0 * math.pi)
    assert torch.allclose(got, torch.tensor([c * 4 - 0.5 * c * c, c * 20 - 0.5 * c * c]), atol=1e-4)
    # d loss / d z = (d loss / d z2) * 2 z: z plain, c with the bound
    assert abs(_grad(20.0, 0.0) * 2 * 20.0 - 20.0) < 1e-3
    assert abs(_grad(20.0, c) * 2 * 20.0 - c) < 1e-3
    assert abs(_grad(2.0, c) * 2 * 2.0 - 2.0) < 1e-3


def test_finite_gradient_at_zero():
    z2 = torch.zeros((), requires_grad=True)
    statistic_nll(z2, 1.0, 3.0).backward()
    assert torch.isfinite(z2.grad)


def test_argparse_default_and_resolved_config():
    parser = build_arg_parser()
    assert parser.parse_args([]).evidence_huber == 3.0
    assert resolved_train_config(parser.parse_args(["--evidence-huber", "0"]))["evidence_huber"] == 0.0
