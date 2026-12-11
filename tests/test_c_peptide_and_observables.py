"""Tests for the C-peptide state and the 7 derived observables (ISR, insulin clearance,
total glucose appearance RaT, CHO/fat oxidation, MAP, pulse pressure)."""

from __future__ import annotations

import pytest
import torch

from pulse.knowledge.corpus_units import CONVERSIONS, normalise, to_native
from pulse.knowledge.full_body import PatientParams, simulate_full_body
from pulse.model import MealEvent, ModularPhysiologyNetwork, integrate
from pulse.types import (
    EMBEDDING_DIM,
    MARKER_INDEX,
    NORM_CENTER,
    SERIES_INDEX,
    STATE_DIM,
)


def _baseline_model() -> ModularPhysiologyNetwork:
    return ModularPhysiologyNetwork().eval()


def test_fasting_c_peptide_isr_and_clearance_are_physiological() -> None:
    model = _baseline_model()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    with torch.no_grad():
        traj = integrate(
            model, init, emb, n_steps=180, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(180), sleep_wake=torch.ones(180),
            observe=True,
        )
    cp = float(traj[-1, SERIES_INDEX["c_peptide"]])
    isr = float(traj[-1, SERIES_INDEX["insulin_secretion_rate"]])
    cl = float(traj[-1, SERIES_INDEX["insulin_clearance"]])
    # Van Cauter 1992 / Polonsky 1988 / Ferrannini & Cobelli 1987 healthy fasting ranges
    assert 350.0 < cp < 650.0
    assert 1.0 < isr < 2.2
    assert 10.0 < cl < 18.0


def test_c_peptide_rises_with_ogtt_and_clears_slower_than_insulin() -> None:
    model = _baseline_model()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    meals = [MealEvent(time=30.0, carbs=75.0, fats=0.0, proteins=0.0)]
    with torch.no_grad():
        traj = integrate(
            model, init, emb, n_steps=240, start_time_minutes=480.0,
            meals=meals, activity=torch.zeros(240), sleep_wake=torch.ones(240),
            observe=True,
        )
    ins = traj[:, SERIES_INDEX["insulin"]]
    cp = traj[:, SERIES_INDEX["c_peptide"]]
    isr = traj[:, SERIES_INDEX["insulin_secretion_rate"]]

    assert float(cp.max()) > float(cp[25]) * 1.8
    assert float(isr.max()) > float(isr[25]) * 2.5
    # C-peptide half-life (~23 min) > insulin half-life (~5 min): peaks later and stays
    # relatively more elevated above baseline during late recovery.
    assert int(cp.argmax()) > int(ins.argmax())


def test_exogenous_insulin_clamp_does_not_drive_c_peptide_or_isr() -> None:
    model = _baseline_model()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    n = 120
    with torch.no_grad():
        basal = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(n), sleep_wake=torch.ones(n),
            observe=True,
        )
        clamp = integrate(
            model, init, emb, n_steps=n, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(n), sleep_wake=torch.ones(n),
            glucose_clamp=torch.full((n,), 95.0),
            insulin_clamp=torch.full((n,), 80.0),
            observe=True,
        )
    ins_i = SERIES_INDEX["insulin"]
    cp_i = SERIES_INDEX["c_peptide"]
    isr_i = SERIES_INDEX["insulin_secretion_rate"]
    # Exogenous insulin raises plasma insulin > 8x, yet endogenous ISR and C-peptide do not spike.
    assert float(clamp[-1, ins_i]) > 65.0
    assert float(clamp[-1, cp_i]) <= float(basal[-1, cp_i]) * 1.15
    assert float(clamp[-1, isr_i]) <= float(basal[-1, isr_i]) * 1.15


def test_c_peptide_parameters_receive_finite_gradients_and_do_not_perturb_other_states() -> None:
    model = ModularPhysiologyNetwork()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    meals = [MealEvent(time=10.0, carbs=50.0, fats=10.0, proteins=15.0)]
    traj = integrate(
        model, init, emb, n_steps=60, start_time_minutes=480.0,
        meals=meals, activity=torch.zeros(60), sleep_wake=torch.ones(60),
    )
    cp_i = MARKER_INDEX["c_peptide"]
    loss = traj[:, cp_i].mean()
    loss.backward()
    for name, param in model.metabolic.c_peptide.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert float(param.grad.abs().sum()) > 0.0, name

    # Changing initial c_peptide does not alter any of the other 40 states.
    alt_init = init.clone()
    alt_init[cp_i] = 2000.0
    with torch.no_grad():
        base = integrate(
            model, init, emb, n_steps=45, start_time_minutes=480.0,
            meals=meals, activity=torch.zeros(45), sleep_wake=torch.ones(45),
        )
        alt = integrate(
            model, alt_init, emb, n_steps=45, start_time_minutes=480.0,
            meals=meals, activity=torch.zeros(45), sleep_wake=torch.ones(45),
        )
    torch.testing.assert_close(base[:, :cp_i], alt[:, :cp_i], atol=0.0, rtol=0.0)


def test_derived_observables_satisfy_exact_identities() -> None:
    model = _baseline_model()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    meals = [MealEvent(time=20.0, carbs=60.0, fats=15.0, proteins=20.0)]
    with torch.no_grad():
        traj = integrate(
            model, init, emb, n_steps=90, start_time_minutes=480.0,
            meals=meals, activity=torch.zeros(90), sleep_wake=torch.ones(90),
            observe=True,
        )
    # Cardiovascular identities: PP = SBP - DBP, MAP = DBP + PP/3.
    sbp = traj[:, SERIES_INDEX["sbp"]]
    dbp = traj[:, SERIES_INDEX["dbp"]]
    pp = traj[:, SERIES_INDEX["pulse_pressure"]]
    map_ = traj[:, SERIES_INDEX["mean_arterial_pressure"]]
    torch.testing.assert_close(pp, sbp - dbp, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(map_, dbp + (sbp - dbp) / 3.0, atol=1e-4, rtol=1e-5)

    # Total glucose appearance >= oral glucose appearance everywhere, and matches EGP once settled fasted.
    ra_t = traj[:, SERIES_INDEX["glucose_appearance"]]
    ra_o = traj[:, SERIES_INDEX["oral_glucose_appearance"]]
    assert bool((ra_t >= ra_o - 1e-6).all())
    with torch.no_grad():
        fast = integrate(
            model, init, emb, n_steps=120, start_time_minutes=480.0,
            meals=[], activity=torch.zeros(120), sleep_wake=torch.ones(120),
            observe=True,
        )
    assert float((fast[-1, SERIES_INDEX["glucose_appearance"]] - fast[-1, SERIES_INDEX["hepatic_output"]]).abs()) < 0.05

    # Frayn (1983) substrate oxidation matches vo2/vco2 stoichiometry and tracks EE.
    vo2 = traj[:, SERIES_INDEX["vo2"]]
    vco2 = traj[:, SERIES_INDEX["vco2"]]
    cho = traj[:, SERIES_INDEX["carbohydrate_oxidation_rate"]]
    fat = traj[:, SERIES_INDEX["fat_oxidation_rate"]]
    ee = traj[:, SERIES_INDEX["energy_expenditure"]]
    torch.testing.assert_close(cho, torch.relu(4.55 * vco2 - 3.21 * vo2) / 1000.0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fat, torch.relu(1.67 * (vo2 - vco2)) / 1000.0, atol=1e-5, rtol=1e-5)
    kcal_from_ox = 4.0 * cho + 9.0 * fat
    assert float((kcal_from_ox - ee).abs().mean()) < 0.15


def test_unit_conversions_and_teacher_c_peptide() -> None:
    # Every listed unit key is already in canonical normalise() spelling.
    for series, table in CONVERSIONS.items():
        for key in table:
            assert normalise(key) == key, (series, key)

    assert to_native("c_peptide", 1.5, "ng/mL") == pytest.approx(1.5 * 1000.0 / 3.0203, rel=1e-4)
    assert to_native("c_peptide", 0.5, "nmol/L") == pytest.approx(500.0)
    assert to_native("insulin_secretion_rate", 2.0, "pmol/min/kg") == pytest.approx(2.0)
    assert to_native("insulin_clearance", 900.0, "mL/h/kg") == pytest.approx(15.0)
    assert to_native("glucose_appearance", 10.0, "umol/kg/min") == pytest.approx(1.8016)
    assert to_native("carbohydrate_oxidation_rate", 250.0, "mg/min") == pytest.approx(0.25)
    assert to_native("fat_oxidation_rate", 6.0, "g/h") == pytest.approx(0.1)
    assert to_native("mean_arterial_pressure", 90.0, "mmHg") == pytest.approx(90.0)
    assert to_native("pulse_pressure", 40.0, "mmHg") == pytest.approx(40.0)

    # Teacher mirror writes a finite, physiological C-peptide trajectory.
    traj, _ = simulate_full_body(
        PatientParams(),
        meals=[(30.0, 60.0, 15.0, 20.0)],
        sleep_wake=torch.ones(180).numpy(),
        activity=torch.zeros(180).numpy(),
        duration_min=180,
        noise_scale=0.0,
    )
    assert traj.shape == (180, STATE_DIM)
    cp = traj[:, MARKER_INDEX["c_peptide"]]
    assert 350.0 < float(cp[0]) < 1000.0
    assert float(cp.max()) > float(cp[0]) * 1.5
