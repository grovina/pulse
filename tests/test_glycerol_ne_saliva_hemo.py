"""Tests for glycerol, norepinephrine, salivary_cortisol, stroke_volume, and cardiac_output."""

from __future__ import annotations

import torch

from pulse.knowledge.corpus_units import to_native
from pulse.model import MealEvent, ModularPhysiologyNetwork, integrate
from pulse.types import (
    EMBEDDING_DIM, MARKER_INDEX, NORM_CENTER, OBSERVABLE_DIM,
    SERIES_INDEX, STATE_DIM,
)


def _run(
    model: ModularPhysiologyNetwork,
    n_steps: int,
    *,
    meals: list[MealEvent] | None = None,
    activity: torch.Tensor | None = None,
    start_time_minutes: float = 480.0,
) -> torch.Tensor:
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    act = torch.zeros(n_steps) if activity is None else activity
    return integrate(
        model,
        init,
        emb,
        n_steps=n_steps,
        start_time_minutes=start_time_minutes,
        meals=meals or [],
        activity=act,
        sleep_wake=torch.ones(n_steps),
        observe=True,
    )


def test_shapes_and_series_registration() -> None:
    assert STATE_DIM == 46
    assert OBSERVABLE_DIM == 23
    for name in ("glycerol", "norepinephrine", "salivary_cortisol", "stroke_volume", "cardiac_output"):
        assert name in SERIES_INDEX


def test_glycerol_tracks_lipolysis_suppression_after_meal_and_rise_during_fast() -> None:
    model = ModularPhysiologyNetwork().eval()
    with torch.no_grad():
        fast = _run(model, 180)
        meal = _run(
            model,
            180,
            meals=[MealEvent(time=10.0, carbs=75.0, proteins=15.0, fats=10.0)],
        )
    gi = MARKER_INDEX["glycerol"]
    glyc_fast = fast[:, gi]
    glyc_meal = meal[:, gi]

    # Fasting glycerol stays in healthy human range (0.04–0.12 mmol/L).
    assert 0.04 <= float(glyc_fast[60]) <= 0.12
    # Postprandial insulin suppresses lipolysis and lowers plasma glycerol.
    assert float(glyc_meal[90]) < float(glyc_fast[90]) * 0.75


def test_norepinephrine_and_hemodynamics_rise_with_exercise() -> None:
    model = ModularPhysiologyNetwork().eval()
    act = torch.zeros(90)
    act[15:60] = 0.7
    with torch.no_grad():
        rest = _run(model, 90)
        ex = _run(model, 90, activity=act)

    nei = MARKER_INDEX["norepinephrine"]
    sv_idx = SERIES_INDEX["stroke_volume"]
    co_idx = SERIES_INDEX["cardiac_output"]

    ne_rest = float(rest[45, nei])
    ne_ex = float(ex[45, nei])
    sv_rest = float(rest[45, sv_idx])
    sv_ex = float(ex[45, sv_idx])
    co_rest = float(rest[45, co_idx])
    co_ex = float(ex[45, co_idx])

    assert 150.0 <= ne_rest <= 350.0
    assert ne_ex > ne_rest * 3.0
    assert 60.0 <= sv_rest <= 90.0
    assert sv_ex > sv_rest * 1.25
    assert 3.5 <= co_rest <= 6.5
    assert co_ex > co_rest * 2.0


def test_salivary_cortisol_coolens_binding_nonlinearity_and_units() -> None:
    from pulse.modules.stress import _salivary_cortisol_nmol_l

    model = ModularPhysiologyNetwork().eval()
    with torch.no_grad():
        c = model.stress.constants(torch.zeros(1, EMBEDDING_DIM))
        evening = _salivary_cortisol_nmol_l(torch.tensor(4.0), c)
        morning = _salivary_cortisol_nmol_l(torch.tensor(12.0), c)
        stress = _salivary_cortisol_nmol_l(torch.tensor(24.0), c)

    assert 1.0 <= float(evening) <= 3.0
    assert 5.0 <= float(morning) <= 12.0
    # CBG saturation makes salivary cortisol surge super-linearly (>2.5x for 2x total cortisol).
    assert float(stress) > 2.5 * float(morning)

    assert abs(to_native("glycerol", 70.0, "umol/l") - 0.07) < 1e-6
    assert abs(to_native("norepinephrine", 1.0, "nmol/l") - 169.18) < 1e-3
    assert abs(to_native("salivary_cortisol", 1.0, "ug/dl") - 10000.0 / 362.46) < 1e-3
    assert abs(to_native("cardiac_output", 5000.0, "ml/min") - 5.0) < 1e-6
    assert abs(to_native("stroke_volume", 0.075, "l") - 75.0) < 1e-6


def test_stroke_volume_scales_with_sex_and_fitness() -> None:
    from pulse.knowledge.cohort_types import factor_index

    model = ModularPhysiologyNetwork().eval()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    sex_i = factor_index("sex")

    def sv_for(sex: float, fit: float) -> float:
        emb = torch.zeros(EMBEDDING_DIM)
        emb[sex_i] = sex
        emb[-1] = fit
        with torch.no_grad():
            traj = integrate(
                model, init, emb, n_steps=15, start_time_minutes=480.0,
                meals=[], activity=torch.zeros(15), sleep_wake=torch.ones(15),
                observe=True,
            )
        return float(traj[-1, SERIES_INDEX["stroke_volume"]])

    sv_male = sv_for(+1.0, 0.0)
    sv_female = sv_for(-1.0, 0.0)
    sv_fit_male = sv_for(+1.0, +1.5)
    assert 1.25 < sv_male / sv_female < 1.45
    assert sv_fit_male > sv_male * 1.15


def test_new_published_tables_receive_gradients() -> None:
    from pulse.knowledge.cohort_types import factor_index

    model = ModularPhysiologyNetwork()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = torch.zeros(EMBEDDING_DIM)
    emb[factor_index("sex")] = 1.0
    emb[-1] = 0.5
    act = torch.zeros(45)
    act[10:35] = 0.6
    traj = integrate(
        model, init, emb, n_steps=45, start_time_minutes=480.0,
        meals=[], activity=act, sleep_wake=torch.ones(45), observe=True,
    )

    loss = (
        traj[:, MARKER_INDEX["glycerol"]].mean()
        + traj[:, MARKER_INDEX["norepinephrine"]].mean()
        + traj[:, SERIES_INDEX["stroke_volume"]].mean()
        + traj[:, SERIES_INDEX["cardiac_output"]].mean()
        + traj[:, SERIES_INDEX["salivary_cortisol"]].mean()
    )
    loss.backward()

    for table in (
        model.metabolic.glycerol,
        model.stress.norepinephrine,
        model.stress.salivary_cortisol,
        model.cardiovascular.hemodynamics,
    ):
        for p in table.parameters():
            assert p.grad is not None
            assert float(p.grad.abs().max()) > 0.0
