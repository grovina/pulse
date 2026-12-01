"""``oral_glucose_appearance`` is the tracer's RaO: ingested glucose reaching the plasma, mg/kg/min.

It is an observable of the metabolic law, read from the gut's glucose channel through the
same split that feeds the plasma glucose rate (the share the liver and muscle keep as
glycogen is not in it). Over a meal its area times the body mass is the grams that reached
the plasma.
"""

from __future__ import annotations

import pytest
import torch

from pulse.knowledge.corpus_units import plausible_range, to_native
from pulse.model import ModularPhysiologyNetwork, integrate, precompute_gut_outputs
from pulse.modules.gut import MealEvent
from pulse.types import (
    EMBEDDING_DIM, GUT_CHANNEL_INDEX, MG_DL_PER_G, NORM_CENTER, SERIES_INDEX, STATE_DIM,
)

_T = 360
_RAO = SERIES_INDEX["oral_glucose_appearance"]
_MEALS = [MealEvent(time=10.0, carbs=75.0, fats=0.0, proteins=0.0)]


def _model() -> ModularPhysiologyNetwork:
    torch.manual_seed(0)
    return ModularPhysiologyNetwork()


def test_it_is_the_gut_glucose_channel_in_mg_per_kg_per_min() -> None:
    model = _model()
    state = torch.tensor(NORM_CENTER, dtype=torch.float32).unsqueeze(0)
    emb = torch.zeros(1, EMBEDDING_DIM)
    with torch.no_grad():
        traj = integrate(model, state, emb, _T, meals=[_MEALS], observe=True)
        gut = precompute_gut_outputs(model, emb[0], _T, meals=_MEALS)
        mass = float(model.body_quantities(emb)["body_mass_kg"][0])
    assert traj.shape[-1] == len(SERIES_INDEX)
    rao = traj[0, :, _RAO]
    # The gut channel is in the 70 kg reference space; /MG_DL_PER_G is grams per minute.
    gut_mg_kg_min = gut[:, GUT_CHANNEL_INDEX["gut.glucose_appearance"]] / MG_DL_PER_G * 1000.0 / mass
    assert float(rao.min()) >= 0.0
    # What reaches the plasma is the gut's own rate less what the liver and muscle keep.
    assert torch.all(rao <= gut_mg_kg_min * 1.001 + 1e-6)
    gut_g = float(gut_mg_kg_min.sum()) * mass / 1000.0
    plasma_g = float(rao.sum()) * mass / 1000.0
    assert 40.0 < gut_g <= 75.0
    assert 0.3 < plasma_g / gut_g < 0.95
    assert rao[:10].abs().max() < 1e-6      # nothing before the meal


def test_the_series_has_the_glucose_rate_units() -> None:
    assert to_native("oral_glucose_appearance", 1.0, "mg/kg/min") == 1.0
    assert to_native("oral_glucose_appearance", 10.0, "umol/kg/min") == pytest.approx(1.8016)
    assert to_native("oral_glucose_appearance", 0.01, "mmol/kg/min") == pytest.approx(1.8016)
    assert plausible_range("oral_glucose_appearance") == (0.0, 20.0)
