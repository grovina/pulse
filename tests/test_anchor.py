"""The anchor (``--anchor-strength``): an L2 pull toward the init checkpoint, in the gradient
before every optimizer step, over the parameters the init checkpoint has."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from pulse.anchor import anchor_penalty, hold_anchor, snapshot_anchor


def _net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))


def test_penalty_is_strength_times_summed_squares_and_zero_at_the_reference():
    m = _net()
    ref = snapshot_anchor(m)
    assert float(anchor_penalty(m, ref, 5.0)) == 0.0
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1)
    n = sum(p.numel() for p in m.parameters())
    assert float(anchor_penalty(m, ref, 5.0)) == pytest.approx(5.0 * n * 0.01, rel=1e-5)


def test_skipped_parameters_have_no_reference_and_no_pull():
    m = _net()
    ref = snapshot_anchor(m, skip={"1.weight", "1.bias"})
    assert set(ref) == {"0.weight", "0.bias"}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    expected = 2.0 * (m[0].weight.numel() + m[0].bias.numel())
    assert float(anchor_penalty(m, ref, 2.0)) == pytest.approx(expected)


def test_the_hook_adds_the_gradient_before_the_step():
    m = _net()
    ref = snapshot_anchor(m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.5)
    opt = torch.optim.SGD(m.parameters(), lr=1.0)
    hold_anchor(opt, m, ref, 0.25)
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    before = [p.detach().clone() for p in m.parameters()]
    opt.step()
    for b, p in zip(before, m.parameters()):
        # grad = 2 * 0.25 * 0.5 = 0.25; one SGD step at lr 1 moves each by -0.25
        assert torch.allclose(p, b - 0.25, atol=1e-6)


def test_a_parameter_without_a_gradient_and_a_frozen_one_are_untouched():
    m = _net()
    ref = snapshot_anchor(m)
    m[1].weight.requires_grad_(False)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
    hold_anchor(opt, m, ref, 1.0)
    m[0].weight.grad = None
    m[0].bias.grad = torch.zeros_like(m[0].bias)
    m[1].bias.grad = torch.zeros_like(m[1].bias)
    w0, w1 = m[0].weight.detach().clone(), m[1].weight.detach().clone()
    opt.step()
    assert torch.equal(m[0].weight, w0) and torch.equal(m[1].weight, w1)
    assert not torch.equal(m[0].bias, torch.ones_like(m[0].bias))


def test_argparse_default_off():
    from pulse.train import build_arg_parser, resolved_train_config
    parser = build_arg_parser()
    assert parser.parse_args([]).anchor_strength == 0.0
    args = parser.parse_args(["--anchor-strength", "0.5"])
    assert resolved_train_config(args)["anchor_strength"] == 0.5


def test_train_requires_init_from_and_records_strength(tmp_path):
    import pulse.train as train_mod
    kw = dict(n_patients=2, n_epochs=1, hidden_dim=8, windows_per_patient=1, n_days=1, seed=42,
              coupling_prior_weight=0.0, verifier_loss_weight=0.0, cohort_statistic_weight=0.0,
              setpoint_supervision_weight=0.5, embedding_prior_weight=0.001,
              contribution_weights={"full_body": 1.0}, scoreboard=False)
    with pytest.raises(ValueError, match="--init-from"):
        train_mod.train(output_path=str(tmp_path / "a.pt"), anchor_strength=1.0, **kw)
    prev = torch.get_num_threads()
    try:
        assert train_mod.train(output_path=str(tmp_path / "base.pt"), **kw) == 0
        assert train_mod.train(output_path=str(tmp_path / "anch.pt"), init_from=str(tmp_path / "base.pt"),
                               anchor_strength=1e6, **kw) == 0
    finally:
        torch.set_num_threads(prev)
    a = torch.load(tmp_path / "anch.pt", map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "base.pt", map_location="cpu", weights_only=False)
    assert a["anchor_strength"] == 1e6 and b["anchor_strength"] == 0.0
