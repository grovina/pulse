"""The soma-shaped incretin term: native in MetabolicModule, built at zero gain,
measured against the person's fasted incretin basals, and kept non-negative."""
from __future__ import annotations

import pytest
import torch

from pulse import incretin
from pulse.model import MealEvent, ModularPhysiologyNetwork, integrate
from pulse.types import MARKER_INDEX, NORM_CENTER

INS = MARKER_INDEX["insulin"]
N = 4
STEPS = 480


def _model() -> ModularPhysiologyNetwork:
    torch.manual_seed(3)
    m = ModularPhysiologyNetwork()
    m.eval()
    return m


def _people():
    torch.manual_seed(5)
    return torch.randn(N, 32) * 0.5


def _roll(m, gain: float, meal: bool) -> torch.Tensor:
    with torch.no_grad():
        m.metabolic.incretin_glu_gain.fill_(gain)
        init = torch.tensor(NORM_CENTER, dtype=torch.float32).expand(N, -1).contiguous()
        meals = [[MealEvent(time=30.0, carbs=60.0, fats=30.0, proteins=25.0)]] * N if meal else None
        return integrate(m, init, _people(), STEPS, meals=meals, start_time_minutes=420.0)


def test_the_term_is_built_at_zero_with_published_threshold_and_width():
    m = _model()
    assert float(m.metabolic.incretin_glu_gain.detach()) == 0.0
    assert float(m.metabolic.log_incretin_glu_thr.exp()) == pytest.approx(90.0, rel=1e-5)
    assert float(m.metabolic.log_incretin_glu_width.exp()) == pytest.approx(10.0, rel=1e-5)


def test_a_positive_gain_raises_late_meal_insulin_and_leaves_a_fast_alone():
    m = _model()
    off_meal, on_meal = _roll(m, 0.0, True), _roll(m, 5.0, True)
    off_fast, on_fast = _roll(m, 0.0, False), _roll(m, 5.0, False)
    late = slice(150, STEPS)
    meal_gain = float(on_meal[:, late, INS].mean() / off_meal[:, late, INS].mean()) - 1.0
    fast_gain = float(on_fast[:, :, INS].mean() / off_fast[:, :, INS].mean()) - 1.0
    assert meal_gain > 0.01
    assert abs(fast_gain) < 1e-4


def test_a_fasted_person_has_no_excess_over_their_own_fasted_factor():
    m = _model()
    glp1, gip = m.appetite.fasted_incretin_levels(
        m.embedding_projections["appetite"](_people()))
    assert glp1.shape == gip.shape == (N,) and not glp1.requires_grad
    isl = m.metabolic.islet()
    f = incretin.incretin_factor_t(
        torch.relu(glp1 - 10.0), torch.relu(gip - 10.0), isl)
    zero = incretin.incretin_at_glucose_t(
        f, f, torch.full((N,), 120.0), torch.tensor(1.0), torch.tensor(90.0), torch.tensor(10.0))
    assert torch.equal(zero, torch.zeros(N))


def test_gain_nonneg_clamps_after_every_step_and_zero_init_is_reachable():
    gain = torch.nn.Parameter(torch.zeros(()))
    other = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.Adam([gain, other], lr=0.1)
    incretin.hold_incretin_gain_nonneg(opt, gain)
    assert float(gain) == 0.0
    for _ in range(3):
        opt.zero_grad()
        (gain * 5.0 + other).backward()
        opt.step()
        assert float(gain) == 0.0
    assert float(other) < 1.0
    for _ in range(3):
        opt.zero_grad()
        (-gain * 5.0).backward()
        opt.step()
    assert float(gain) > 0.0
    with torch.no_grad():
        gain.fill_(-0.5)
    opt.zero_grad(); (gain * 0.0).backward(); opt.step()
    assert float(gain) >= 0.0
