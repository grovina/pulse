"""The opt-in intensity term on heart rate (``hr_act_gain``): zero until a run trains it."""
from __future__ import annotations

import torch

from pulse.train import build_arg_parser, resolved_train_config
from tests.test_hr_fitness_slow import GOLDEN_HR, HR, _bout, _golden_person, _model, _person, _roll


def _set(m, bpm: float) -> None:
    with torch.no_grad():
        m.cardiovascular.hr_act_gain_raw.fill_(bpm / 10.0)


def test_zero_gain_is_bit_for_bit_the_model_of_before():
    m = _model()
    assert float(m.cardiovascular.hr_act_gain_raw.detach()) == 0.0
    a = _roll(m, _golden_person(), _bout())
    assert a[::15, HR].tolist() == __import__("pytest").approx(GOLDEN_HR, abs=1e-3)
    # and a model that never had the parameter's value touched equals one set to exactly zero
    _set(m, 0.0)
    assert torch.equal(a, _roll(m, _golden_person(), _bout()))


def test_rest_is_unaffected():
    m = _model()
    base = _roll(m, _person(), torch.zeros(180))
    _set(m, 30.0)
    assert torch.equal(base, _roll(m, _person(), torch.zeros(180)))


def test_bout_heart_rate_rises_with_the_gain_and_with_intensity():
    m = _model()
    at = lambda lvl: float(_roll(m, _person(), _bout(lvl))[69, HR])
    levels = (0.2, 0.5, 0.9, 1.5)
    base = [at(l) for l in levels]
    _set(m, 20.0)
    on = [at(l) for l in levels]
    lift = [b - a for a, b in zip(base, on)]
    assert all(x > 0 for x in lift)
    assert lift == sorted(lift)          # the term is increasing in level


def test_flag_is_off_by_default_and_recorded():
    p = build_arg_parser()
    assert p.parse_args([]).hr_act_gain is False
    assert p.parse_args(["--hr-act-gain"]).hr_act_gain is True
