"""The fitness-dependent gain and slow post-exercise state on the heart-rate path,
initialized at published values, plus the corpus `vo2max` field (always active)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pulse.knowledge.cohort_types import HR_FITNESS_COL, Population, factor_index
from pulse.knowledge.corpus import CorpusError, parse_finding
from pulse.knowledge.full_body import PatientParams, simulate_full_body
from pulse.model import ModularPhysiologyNetwork, integrate
from pulse.modules.base import inv_softplus
from pulse.training import factors
from pulse.types import MARKER_INDEX, NORM_CENTER, NORM_SCALE

HR = MARKER_INDEX["hr"]
SLOW = MARKER_INDEX["hr_slow"]
FIXTURE = Path(__file__).parent / "fixtures" / "corpus" / "findings" / "synthetic-test-2099.json"


def _model() -> ModularPhysiologyNetwork:
    torch.manual_seed(7)
    m = ModularPhysiologyNetwork()
    m.eval()
    return m


def _roll(m, emb, act, steps=180):
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    with torch.no_grad():
        return integrate(m, init, emb, steps, activity=act, sleep_wake=torch.ones(steps))


def _bout(level=0.9, start=20, end=70, steps=180):
    act = torch.zeros(steps)
    act[start:end] = level
    return act


def _person(fitness_z=0.0) -> torch.Tensor:
    torch.manual_seed(7)
    emb = torch.randn(32) * 0.6
    emb[HR_FITNESS_COL] = fitness_z
    return emb


def _set_gain(param: torch.Tensor, value: float) -> None:
    with torch.no_grad():
        param.fill_(-40.0 if value <= 0.0 else inv_softplus(value))


def test_published_defaults_and_non_saturating_exercise_hr():
    m = _model()
    assert float(torch.nn.functional.softplus(m.cardiovascular._hr_fit_raw).detach()) == pytest.approx(12.0)
    assert float(torch.nn.functional.softplus(m.cardiovascular._hr_slow_raw).detach()) == pytest.approx(30.0)
    hr_mod = _roll(m, _person(0.0), _bout(0.9))[:, HR]
    hr_hard = _roll(m, _person(0.0), _bout(2.5))[:, HR]
    assert float(hr_mod.max()) > 130.0
    assert float(hr_hard.max()) > float(hr_mod.max()) + 15.0


def test_the_slow_state_charges_in_a_bout_and_leaks_with_its_tau():
    m = _model()
    s = _roll(m, _person(), _bout(0.9, 20, 120, 400), 400)[:, SLOW]
    assert s[19] == 0.0
    assert 0.7 < float(s[119]) < 0.8            # (0.9 - 0.1) * (1 - exp(-100/30)) = 0.77
    assert float(s[149]) == pytest.approx(float(s[119]) * np.exp(-1.0), rel=0.05)
    assert float(s[399]) < 0.001


def test_a_rest_level_activity_does_not_charge_it():
    m = _model()
    s = _roll(m, _person(), torch.full((180,), 0.05))[:, SLOW]
    assert float(s.max()) == 0.0


def test_a_positive_slow_gain_holds_heart_rate_up_after_the_bout():
    m = _model()
    _set_gain(m.cardiovascular._hr_slow_raw, 0.0)
    base = _roll(m, _person(), _bout())[:, HR]
    _set_gain(m.cardiovascular._hr_slow_raw, 30.0)
    hr = _roll(m, _person(), _bout())[:, HR]
    assert float(hr[10]) == pytest.approx(float(base[10]), abs=1e-3)
    assert float(hr[69] - base[69]) > 8.0
    tail = hr - base
    assert float(tail[100]) > 3.0 > 0.0
    assert float(tail[100]) < float(tail[69])
    assert float(tail[179]) < 1.0


def test_a_positive_fit_gain_lowers_heart_rate_of_the_fitter_person_at_the_same_work():
    m = _model()
    low, mid, high = (_roll(m, _person(z), _bout())[:, HR] for z in (-1.5, 0.0, 1.5))
    assert float(high[69]) < float(mid[69]) < float(low[69])
    assert float(low[69] - high[69]) > 15.0
    zero_gain = _model()
    _set_gain(zero_gain.cardiovascular._hr_fit_raw, 0.0)
    for z in (-1.5, 1.5):
        r_gain = _roll(m, _person(z), torch.zeros(180))[:, HR]
        r_zero = _roll(zero_gain, _person(z), torch.zeros(180))[:, HR]
        assert torch.allclose(r_gain, r_zero, atol=1e-4)


def test_the_planned_and_the_stepwise_rollouts_agree():
    m = _model()
    init = torch.tensor(NORM_CENTER, dtype=torch.float32)
    emb = _person(-1.0)
    with torch.no_grad():
        a = integrate(m, init, emb, 120, activity=_bout(0.9, 20, 70, 120), sleep_wake=torch.ones(120), planned=True)
        b = integrate(m, init, emb, 120, activity=_bout(0.9, 20, 70, 120), sleep_wake=torch.ones(120), planned=False)
    assert torch.allclose(a, b, atol=1e-3)


def test_a_checkpoint_round_trips():
    m = _model()
    _set_gain(m.cardiovascular._hr_slow_raw, 5.0)
    other = ModularPhysiologyNetwork()
    other.load_model_state(m.state_dict())
    assert float(torch.nn.functional.softplus(other.cardiovascular._hr_slow_raw).detach()) == pytest.approx(5.0, rel=1e-5)


# -- the corpus field and the fitness code -------------------------------------------------

def _data() -> dict:
    return copy.deepcopy(json.loads(FIXTURE.read_text(encoding="utf-8")))


def test_vo2max_is_read_like_age_and_reaches_the_arms_population():
    data = _data()
    data["population"]["vo2max"] = {"mean": 50.0, "sd": 5.0, "min": None, "max": None}
    pop = parse_finding(data).protocols["ogtt"].population
    assert pop.vo2max == (40.0, 60.0) and pop.name.endswith("_vo2" + "40-60")
    data["population"]["vo2max"] = {"mean": 50.0, "sd": 5.0, "min": 41.0, "max": 63.0}
    assert parse_finding(data).protocols["ogtt"].population.vo2max == (41.0, 63.0)
    data["protocols"][1]["population"] = {"vo2max": {"mean": 30.0, "sd": 3.0, "min": None, "max": None}}
    assert parse_finding(data).protocols["fasting"].population.vo2max == (24.0, 36.0)


def test_vo2max_in_l_per_min_or_with_nothing_stated_is_refused():
    data = _data()
    data["population"]["vo2max"] = {"mean": 3.4, "sd": 0.4, "min": None, "max": None}
    with pytest.raises(CorpusError, match="mL/kg/min"):
        parse_finding(data)
    data["population"]["vo2max"] = {"mean": None, "sd": None, "min": None, "max": None}
    with pytest.raises(CorpusError):
        parse_finding(data)


def test_a_population_without_vo2max_is_what_it_was():
    pop = parse_finding(_data()).protocols["ogtt"].population
    assert pop.vo2max is None and "_vo2" not in pop.name


def _draw(pop, seed=3, n=6):
    return factors.draw_factor_codes(n, np.random.default_rng(seed), "cpu", pop)


def test_vo2max_sets_the_heart_rate_coordinate_and_moves_no_other_coordinate():
    plain = Population(name="a", sex="male", age=(20.0, 30.0))
    fit = Population(name="b", sex="male", age=(20.0, 30.0), vo2max=(47.0, 56.0))
    a, b = _draw(plain), _draw(fit)
    col = HR_FITNESS_COL
    others = [i for i in range(a.shape[1]) if i != col]
    assert torch.equal(a[:, others], b[:, others])
    assert torch.equal(a[:, col], a[:, factor_index("fitness")])
    z = b[:, col]
    assert float(z.min()) >= (47.0 - factors.VO2MAX_CENTER) / factors.VO2MAX_SCALE - 1e-6
    assert float(z.max()) <= (56.0 - factors.VO2MAX_CENTER) / factors.VO2MAX_SCALE + 1e-6
    point = Population(name="c", vo2max=(38.0, 38.0))
    assert torch.allclose(_draw(point)[:, col], torch.zeros(6))


def test_a_nonzero_gain_moves_heart_rate_and_nothing_else():
    m = _model()
    fit = Population(name="b", sex="male", age=(20.0, 30.0), vo2max=(50.0, 58.0))
    people = _draw(fit, n=4)
    _set_gain(m.cardiovascular._hr_fit_raw, 0.0)
    base = torch.stack([_roll(m, c, _bout()) for c in people])
    _set_gain(m.cardiovascular._hr_fit_raw, 8.0)
    moved = torch.stack([_roll(m, c, _bout()) for c in people])
    d = (moved - base).abs().amax(dim=(0, 1))
    assert float(d[HR]) > 5.0
    for name in ("glucose", "insulin", "glucagon", "ffa", "bhb", "lactate", "liver_glycogen",
                 "muscle_glycogen", "cortisol", "rr", "spo2", "temp", "hr_slow"):
        i = MARKER_INDEX[name]
        assert float(d[i]) < 1e-3 * float(NORM_SCALE[i]), name


def test_the_heart_rate_coordinate_is_invisible_to_every_other_layer():
    m = _model()
    x = torch.randn(3, 32)
    y = x.clone()
    y[:, HR_FITNESS_COL] += 5.0
    for proj in m.embedding_projections.values():
        assert torch.equal(proj(x), proj(y))
    t = torch.randn(3, 4)
    assert torch.equal(m.default_inputs_net(torch.cat([x, t], -1)), m.default_inputs_net(torch.cat([y, t], -1)))


def test_teacher_patients_do_not_read_the_person_code():
    assert PatientParams().fitness_z == 0.0


def _teacher_hr(**kw):
    p = PatientParams(**kw)
    act = np.zeros(240, dtype=np.float32)
    act[20:80] = 0.8
    traj, _ = simulate_full_body(p, [], np.ones(240, dtype=np.float32), act, 240, 8.0)
    return traj[:, MARKER_INDEX["hr"]], traj[:, SLOW]


def test_the_teacher_holds_heart_rate_up_for_tens_of_minutes_and_a_fitter_patient_runs_lower():
    hr, slow = _teacher_hr()
    hr0, _ = _teacher_hr(hr_slow_gain=0.0, hr_fit_gain=0.0)
    assert slow[19] == 0.0 and slow[79] > 0.5 and slow[159] < slow[79] * 0.25
    assert hr[110] - hr0[110] > 5.0
    assert abs(hr[239] - hr0[239]) < 2.0
    fit, _ = _teacher_hr(fitness_z=1.5)
    unfit, _ = _teacher_hr(fitness_z=-1.5)
    assert fit[79] < hr[79] < unfit[79]
    assert 15.0 < unfit[79] - fit[79] < 40.0
