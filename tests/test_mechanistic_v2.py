"""Architectural and physiological invariants of Mechanistic v2 (zero legacy MLPs)."""

from __future__ import annotations

import torch
import torch.nn as nn

from pulse.model import ModularPhysiologyNetwork, integrate
from pulse.types import EMBEDDING_DIM, MARKER_INDEX, NORM_CENTER


def test_zero_legacy_mlps_and_compact_parameter_budget() -> None:
    model = ModularPhysiologyNetwork()
    total = sum(p.numel() for p in model.parameters())
    assert total == 1012
    # Every embedding projection is a parameter-free _CodeMask.
    for name, proj in model.embedding_projections.items():
        assert sum(p.numel() for p in proj.parameters()) == 0, name
    # No multi-layer hidden Tanh/ReLU/GELU/SiLU MLPs exist anywhere in the model
    # (only 1-layer linear person heads, published scalars, and 2 tiny 1D Corrections).
    for name, mod in model.named_modules():
        assert not isinstance(mod, (nn.Tanh, nn.ReLU, nn.GELU, nn.SiLU)), f"legacy MLP activation in {name}"


def test_exercise_hr_scales_above_moderate_activity() -> None:
    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    with torch.no_grad():
        rest = integrate(model, init, emb, n_steps=30, start_time_minutes=480.0,
                         activity=torch.zeros(30), sleep_wake=torch.ones(30))
        mod = integrate(model, init, emb, n_steps=30, start_time_minutes=480.0,
                        activity=torch.full((30,), 0.4), sleep_wake=torch.ones(30))
        vig = integrate(model, init, emb, n_steps=30, start_time_minutes=480.0,
                        activity=torch.full((30,), 0.8), sleep_wake=torch.ones(30))
    hr_i = MARKER_INDEX["hr"]
    lac_i = MARKER_INDEX["lactate"]
    assert float(vig[-1, hr_i]) > float(mod[-1, hr_i]) + 20.0
    assert float(mod[-1, hr_i]) > float(rest[-1, hr_i]) + 20.0
    assert float(vig[-1, lac_i]) > float(rest[-1, lac_i]) + 1.0


def test_fasting_glp1_stays_at_basal_without_drift() -> None:
    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    with torch.no_grad():
        traj = integrate(model, init, emb, n_steps=180, start_time_minutes=480.0,
                         meals=[], activity=torch.zeros(180), sleep_wake=torch.ones(180))
    glp1 = traj[:, MARKER_INDEX["glp1"]]
    assert float(glp1.min()) > 0.0
    assert abs(float(glp1[-1]) - float(NORM_CENTER[MARKER_INDEX["glp1"]])) < 2.0
