"""A parameter added after a checkpoint was trained loads at its initial value, and the
incretin-at-glucose gain, which starts at exactly 0, receives a gradient."""
import copy

import pytest
import torch

from pulse.incretin import incretin_at_glucose_t
from pulse.model import ModularPhysiologyNetwork


def test_a_missing_key_starts_at_its_initial_value_and_warns():
    torch.manual_seed(0)
    model = ModularPhysiologyNetwork()
    state = copy.deepcopy(model.state_dict())
    key = "metabolic.log_k_lac"
    del state[key]
    fresh = ModularPhysiologyNetwork()
    initial = fresh.state_dict()[key].clone()
    with pytest.warns(UserWarning, match="checkpoint lacks 1 key"):
        fresh.load_model_state(state)
    assert torch.equal(fresh.state_dict()[key], initial)
    assert torch.equal(initial, model.state_dict()[key])


def test_an_unexpected_key_or_wrong_shape_still_raises():
    model = ModularPhysiologyNetwork()
    state = copy.deepcopy(model.state_dict())
    state["metabolic.not_a_parameter"] = torch.zeros(1)
    with pytest.raises(RuntimeError):
        ModularPhysiologyNetwork().load_model_state(state)
    state = copy.deepcopy(model.state_dict())
    state["metabolic.log_k_lac"] = torch.zeros(3)
    with pytest.raises(RuntimeError):
        ModularPhysiologyNetwork().load_model_state(state)


def test_the_incretin_gain_at_zero_gets_a_gradient():
    gain = torch.zeros((), requires_grad=True)
    out = incretin_at_glucose_t(
        torch.tensor(2.0), torch.tensor(1.0), torch.tensor(150.0),
        gain, torch.tensor(100.0), torch.tensor(20.0),
    )
    out.backward()
    assert gain.grad is not None and float(gain.grad) > 0.0
    assert float(out.detach()) == 0.0  # still no incretin drive at gain 0
