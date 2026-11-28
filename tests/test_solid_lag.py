"""The solid-meal lag (``--solid-lag``): off by default and bit for bit the old stomach, a lag
then a steady rate for solid and mixed meals, liquids and unstated forms untouched, and a switch
the checkpoint carries to every loader. See ``pulse.gastric`` and STATE.md."""
from __future__ import annotations

import pytest
import torch

from pulse import gastric
from pulse.gastric import apply_solid_lag, simulate, simulate_meals, solid_lag_record
from pulse.knowledge.cohort_types import MealDetails
from pulse.modules.gut import MealEvent


@pytest.fixture(autouse=True)
def _restored(monkeypatch):
    monkeypatch.setattr(gastric, "SOLID_LAG", False)
    monkeypatch.setattr(gastric, "SOLID_LAG_MIN", 20)
    monkeypatch.setattr(gastric, "SOLID_RATE_FACTOR", 3.0)


def _meal(form, t=10.0, c=82.5, f=20.0, p=22.5):
    return MealEvent(time=t, carbs=c, fats=f, proteins=p, details=MealDetails(form=form) if form else None)


def _run(form, n=400):
    return simulate_meals(n, [[_meal(form)]], 2.27, torch.device("cpu"))


def test_off_is_the_shared_stomach_bit_for_bit_whatever_the_form():
    for form in (None, "liquid", "solid", "mixed"):
        out, full = _run(form)
        swallow = gastric.swallow_from_member_meals(400, [[_meal(form)]], torch.device("cpu"))
        want_out, want_full = simulate(swallow, 2.27)
        assert torch.equal(out, want_out) and torch.equal(full, want_full)


def test_on_leaves_liquid_and_unstated_forms_alone():
    gastric.set_solid_lag(True)
    base = {f: _run(f) for f in (None, "liquid")}
    gastric.set_solid_lag(False)
    for f, (out, full) in base.items():
        w_out, w_full = _run(f)
        assert torch.equal(out, w_out) and torch.equal(full, w_full)


@pytest.mark.parametrize("form", ["solid", "mixed"])
def test_solid_waits_then_empties_steadily_and_conserves_mass(form):
    gastric.set_solid_lag(True)
    out, full = _run(form)
    out = out[0]
    t0 = 10
    assert float(out[: t0 + 20].sum()) == 0.0                 # nothing leaves in the lag (minutes 10..29)
    assert float(out[t0 + 20 :].sum(-1).max()) > 0.0
    kcal = (out * torch.tensor(gastric.KCAL_PER_G)).sum(-1)
    step = kcal[t0 + 22 : t0 + 60]
    assert torch.allclose(step, torch.full_like(step, 2.27 * 3.0), rtol=1e-5)      # steady
    total = torch.tensor([82.5, 22.5, 20.0])                  # carbohydrate, protein, fat
    assert torch.allclose(out.sum(0), total, rtol=1e-4)       # what entered leaves
    assert float(full[0, t0 + 5].sum()) == pytest.approx(82.5 + 22.5 + 20.0)       # held in the lag counts as present


def test_checkpoint_record_and_loader():
    gastric.set_solid_lag(True)
    rec = solid_lag_record()
    assert rec == {"solid_lag": True, "solid_lag_params": [20, 3.0]}
    gastric.set_solid_lag(False)
    gastric.SOLID_LAG_MIN, gastric.SOLID_RATE_FACTOR = 5, 1.0
    apply_solid_lag(rec)
    assert gastric.SOLID_LAG is True and gastric.SOLID_LAG_MIN == 20 and gastric.SOLID_RATE_FACTOR == 3.0
    apply_solid_lag({})                                        # an older checkpoint: off
    assert gastric.SOLID_LAG is False


def test_argparse_default_off_and_resolved_config():
    from pulse.train import build_arg_parser, resolved_train_config
    parser = build_arg_parser()
    assert parser.parse_args([]).solid_lag is False
    args = parser.parse_args(["--solid-lag"])
    assert args.solid_lag is True and resolved_train_config(args)["solid_lag"] is True


def test_solid_lag_reaches_the_model_window():
    """The gut window the integrator uses sees the lag, and is the old one with it off."""
    from pulse.model import ModularPhysiologyNetwork, precompute_gut_outputs
    torch.manual_seed(1)
    m = ModularPhysiologyNetwork()
    m.eval()
    emb = torch.zeros(1, 32)
    meals = [_meal("solid", t=0.0)]
    with torch.no_grad():
        off = precompute_gut_outputs(m, emb, 120, meals=meals)
        gastric.set_solid_lag(True)
        on = precompute_gut_outputs(m, emb, 120, meals=meals)
    assert float(off[..., 0][..., :20].abs().sum()) > 0.0
    assert float(on[..., 0][..., :20].abs().sum()) == 0.0
