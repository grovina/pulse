"""Tests for beta_rrp (first-phase granule release), postprandial triglycerides
(chylomicron_tg -> triglycerides), and respiratory ventilation observables
(minute_ventilation, tidal_volume)."""

from __future__ import annotations

import pytest
import torch

from pulse.knowledge.corpus_units import to_native
from pulse.model import MealEvent, ModularPhysiologyNetwork, integrate
from pulse.types import EMBEDDING_DIM, MARKER_INDEX, NORM_CENTER, SERIES_INDEX


def test_beta_rrp_produces_first_phase_peak_and_dip_on_8mM_clamp() -> None:
    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    pre, post = 60, 120
    n = pre + post
    clamp = torch.zeros(n)
    clamp[pre:] = 8.0 * 18.016  # 8 mM = 144.1 mg/dL
    with torch.no_grad():
        traj = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(n), sleep_wake=torch.ones(n),
            glucose_clamp=clamp, observe=True,
        )
    isr = traj[pre:, SERIES_INDEX["insulin_secretion_rate"]]
    rrp = traj[pre:, MARKER_INDEX["beta_rrp"]]

    # Genuine first-phase peak in the first 10 min, followed by a dip before second-phase rise.
    early = isr[:10]
    t_peak = int(early.argmax())
    early_peak = float(early.max())
    nadir = float(isr[t_peak + 1:35].min())
    late = float(isr[60:120].mean())

    assert t_peak <= 5
    assert early_peak > nadir * 1.15
    assert 1.05 < early_peak / late < 1.40
    # RRP depletes cleanly without going negative.
    assert float(rrp.min()) > 0.0
    assert float(rrp[-1]) < 0.4


def test_beta_rrp_stays_at_unity_when_fasted_and_survives_high_ivgtt_bolus() -> None:
    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    n = 120
    with torch.no_grad():
        fast = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(n), sleep_wake=torch.ones(n),
        )
    rrp_fast = fast[:, MARKER_INDEX["beta_rrp"]]
    assert float((rrp_fast - 1.0).abs().max()) < 0.02
    assert abs(float(rrp_fast[-1]) - 1.0) < 0.005

    # High-dose IVGTT bolus (0.3 g/kg over 1 min): RRP remains strictly positive and finite.
    infusion = torch.zeros(n)
    infusion[30] = 0.3 * 70.0 * (1000.0 / (70.0 * 1.85))  # ~162 mg/dL in 1 min
    with torch.no_grad():
        ivgtt = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(n), sleep_wake=torch.ones(n),
            glucose_infusion=infusion, observe=True,
        )
    assert torch.isfinite(ivgtt).all()
    assert float(ivgtt[:, MARKER_INDEX["beta_rrp"]].min()) > 0.0
    # Sharp acute insulin response right after the bolus.
    isr = ivgtt[:, SERIES_INDEX["insulin_secretion_rate"]]
    assert float(isr[31:38].max()) > float(isr[25]) * 4.0


def test_postprandial_triglycerides_peak_delayed_and_bile_dependent() -> None:
    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    n = 420
    meals = [MealEvent(time=30.0, carbs=20.0, fats=50.0, proteins=20.0)]
    with torch.no_grad():
        fast = integrate(
            model, init, emb, n_steps=180, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(180), sleep_wake=torch.ones(180),
        )
        fed = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=meals, activity=torch.zeros(n), sleep_wake=torch.ones(n),
        )
        fistula = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=meals, activity=torch.zeros(n), sleep_wake=torch.ones(n),
            bile_fistula=torch.ones(n),
        )
    tg_i = MARKER_INDEX["triglycerides"]
    assert abs(float(fast[-1, tg_i]) - 1.1) < 0.05

    tg_fed = fed[:, tg_i]
    t_peak = int(tg_fed.argmax()) - 30  # minutes after meal
    rise = float(tg_fed.max()) - 1.1
    # Healthy 50 g fat meal: +0.3 to +1.8 mmol/L peak around 1.5-5 h post-meal.
    assert 0.3 < rise < 1.8
    assert 90 <= t_peak <= 300
    # Bile diversion cuts fat absorption (~35% drop via Borgstrom floor), blunting the TG rise.
    rise_fistula = float(fistula[:, tg_i].max()) - 1.1
    assert rise_fistula < rise * 0.72


def test_respiratory_ventilation_observables_scale_with_exercise() -> None:
    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    n = 40
    with torch.no_grad():
        rest = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(n), sleep_wake=torch.ones(n),
            observe=True,
        )
        ex = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=[], activity=torch.full((n,), 0.7), sleep_wake=torch.ones(n),
            observe=True,
        )
    ve_i = SERIES_INDEX["minute_ventilation"]
    vt_i = SERIES_INDEX["tidal_volume"]
    rr_i = SERIES_INDEX["rr"]

    ve_rest, vt_rest, rr_rest = float(rest[-1, ve_i]), float(rest[-1, vt_i]), float(rest[-1, rr_i])
    ve_ex, vt_ex, rr_ex = float(ex[-1, ve_i]), float(ex[-1, vt_i]), float(ex[-1, rr_i])

    # Resting human VE ~5-10 L/min, VT ~0.4-0.7 L; exact identity VE = VT * RR.
    assert 4.5 < ve_rest < 10.5
    assert 0.35 < vt_rest < 0.75
    assert ve_rest == pytest.approx(vt_rest * rr_rest, rel=1e-5)

    # Hard exercise strongly increases both VE and VT.
    assert ve_ex > ve_rest * 4.0
    assert vt_ex > vt_rest * 1.8
    assert ve_ex == pytest.approx(vt_ex * rr_ex, rel=1e-5)

    # Unit conversions for triglycerides and ventilation observables.
    assert to_native("triglycerides", 88.543, "mg/dL") == pytest.approx(1.0, rel=1e-4)
    assert to_native("minute_ventilation", 7500.0, "mL/min") == pytest.approx(7.5)
    assert to_native("tidal_volume", 500.0, "mL") == pytest.approx(0.5)


def test_postprandial_triglycerides_positive_monotone_across_high_fat_meal_doses() -> None:
    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    tg_i = MARKER_INDEX["triglycerides"]

    iaucs = []
    with torch.no_grad():
        for carbs, fats, proteins in ((26.3, 34.0, 22.7), (53.25, 67.22, 45.5), (79.9, 100.8, 68.2)):
            traj = integrate(
                model, init, emb, n_steps=361, start_time_minutes=510.0,
                meals=[MealEvent(time=0.0, carbs=carbs, fats=fats, proteins=proteins)],
                activity=torch.zeros(361), sleep_wake=torch.ones(361),
            )
            tg = traj[:, tg_i]
            iaucs.append(float((tg - tg[0]).mean()))

    assert iaucs[0] > 0.25
    assert iaucs[0] < iaucs[1] < iaucs[2]
    assert iaucs[2] < 1.5


def test_respiratory_lactate_acidosis_compensation_drives_heavy_exercise_ve() -> None:
    model = ModularPhysiologyNetwork()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    n = 45
    traj = integrate(
        model, init, emb, n_steps=n, start_time_minutes=480.0,
        meals=[], activity=torch.full((n,), 0.95), sleep_wake=torch.ones(n),
        observe=True,
    )
    lac = float(traj[-1, MARKER_INDEX["lactate"]].detach())
    vco2 = float(traj[-1, SERIES_INDEX["vco2"]].detach())
    rr = float(traj[-1, SERIES_INDEX["rr"]].detach())
    ve = float(traj[-1, SERIES_INDEX["minute_ventilation"]].detach())
    ve_isocapnic = 0.863 * vco2 / 40.0 + 0.15 * rr

    assert lac > 4.0
    assert ve > ve_isocapnic * 1.25

    traj[-1, SERIES_INDEX["minute_ventilation"]].backward()
    for pname in ("log_lac_vent_thresh", "log_ve_lac_gain"):
        p = getattr(model.respiratory.respiratory_laws, pname)
        assert p.grad is not None and float(p.grad.abs()) > 0.0
