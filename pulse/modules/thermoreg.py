"""Thermoregulation module — explicit core temperature dynamics.

Core temperature relaxes toward a per-patient setpoint shifted by circadian
rhythm (peak 16:00), sleep cooling, and sympathetic exercise heat, plus
bile-gated diet-induced thermogenesis (DIT) and a small cortisol drive.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .base import (
    PhysiologyModule,
    hour_from_time_features,
    inv_sigmoid_band,
    inv_softplus,
)
from ..bile import ABSORPTION, fat_bile_factor_t
from ..expenditure import THERMIC, dit_kcal_t
from ..published import Published, PublishedNumbers
from ..sympathoadrenal import SNS_ACT, SNS_B
from ..types import MARKER_INDEX, MG_DL_PER_G, MODULE_COUPLING_CHANNELS, NORM_CENTER, NORM_SCALE

_CHANNELS = MODULE_COUPLING_CHANNELS["thermoreg"]
_N_COUPLING = len(_CHANNELS)
_CORT_COUPLING_IDX = _CHANNELS.index("cortisol")
_BILE_COUPLING_IDX = _CHANNELS.index("intestinal_bile")
_SNS_COUPLING_IDX = _CHANNELS.index("sns_tone")
_PHASE_COUPLING_IDX = _CHANNELS.index("circ_phase_offset")

_TEMP_CENTER = float(NORM_CENTER[MARKER_INDEX["temp"]])
_TEMP_NORM_SCALE = float(NORM_SCALE[MARKER_INDEX["temp"]])
_CORT_CENTER = float(NORM_CENTER[MARKER_INDEX["cortisol"]])
_CORT_SCALE = float(NORM_SCALE[MARKER_INDEX["cortisol"]])
_INT_BILE_CENTER = float(NORM_CENTER[MARKER_INDEX["intestinal_bile"]])
_INT_BILE_SCALE = float(NORM_SCALE[MARKER_INDEX["intestinal_bile"]])
_SNS_CENTER = float(NORM_CENTER[MARKER_INDEX["sns_tone"]])
_SNS_SCALE = float(NORM_SCALE[MARKER_INDEX["sns_tone"]])
_PHASE_CENTER = float(NORM_CENTER[MARKER_INDEX["circ_phase_offset"]])
_PHASE_SCALE = float(NORM_SCALE[MARKER_INDEX["circ_phase_offset"]])

_TEMP_SETPOINT_MAX_Z = 1.5
_TEMP_K_MIN = 0.005
_TEMP_K_RANGE = 0.095
_TEMP_K_INIT = 0.025

_TEMP_CIRC_AMP = 0.25
_SLEEP_TEMP_DROP = 0.12
_TEMP_EXERCISE_GAIN = 0.8
_TEMP_DIT_GAIN = 0.017
_CORT_TEMP = 0.002
_TEMP_ACROPHASE_H = 16.0

THERMOREG_LAWS: dict[str, Published] = {
    "temp_acrophase_h": Published(
        _TEMP_ACROPHASE_H, "hand-set (the module's docstring says the peak is 16:00); "
        "identified by the hour of the core temperature's daily maximum"),
}
_LIPID_UNITS_PER_G = 3.0
_METABOLIC_NUMBERS = (*ABSORPTION, *THERMIC)


class ThermoregModule(PhysiologyModule):
    external_inputs = ("activity", "sleep_wake")

    def __init__(self, embedding_dim: int, hidden_dim: int = 24):
        super().__init__()
        self.n_state = 1
        self.n_coupling = _N_COUPLING
        self.embedding_dim = embedding_dim

        self.setpoint_net = nn.Sequential(nn.Linear(embedding_dim, 1))
        with torch.no_grad():
            self.setpoint_net[0].weight.zero_()
            self.setpoint_net[0].bias.zero_()

        self.log_k = nn.Parameter(torch.tensor(
            inv_sigmoid_band(_TEMP_K_INIT, _TEMP_K_MIN, _TEMP_K_RANGE),
            dtype=torch.float32,
        ))
        self._circ_amp_raw = nn.Parameter(torch.tensor(inv_softplus(_TEMP_CIRC_AMP)))
        self._sleep_drop_raw = nn.Parameter(torch.tensor(inv_softplus(_SLEEP_TEMP_DROP)))
        self._ex_gain_raw = nn.Parameter(torch.tensor(inv_softplus(_TEMP_EXERCISE_GAIN)))
        self._dit_gain_raw = nn.Parameter(torch.tensor(inv_softplus(_TEMP_DIT_GAIN)))
        self._cort_temp_raw = nn.Parameter(torch.tensor(inv_softplus(_CORT_TEMP)))
        self.thermoreg_laws = PublishedNumbers(THERMOREG_LAWS)

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        sp = nn.functional.softplus
        return {
            "setpoint": _TEMP_SETPOINT_MAX_Z * torch.tanh(self.setpoint_net(embedding)),
            "k": _TEMP_K_MIN + _TEMP_K_RANGE * torch.sigmoid(self.log_k),
            "circ_amp": sp(self._circ_amp_raw),
            "sleep_drop": sp(self._sleep_drop_raw),
            "ex_gain": sp(self._ex_gain_raw),
            "dit_gain": sp(self._dit_gain_raw),
            "cort_temp": sp(self._cort_temp_raw),
            **self.thermoreg_laws(),
        }

    def bind_body(self, const, body):
        """Fat absorption and thermic fractions come from the metabolic module."""
        if body is None or any(k not in body for k in _METABOLIC_NUMBERS):
            raise RuntimeError(
                "thermoreg reads the metabolic module's absorption and thermic numbers "
                "and holds no copy of its own"
            )
        return {**const, **{k: body[k].unsqueeze(-1) for k in _METABOLIC_NUMBERS}}

    def drives(
        self,
        external: torch.Tensor,
        coupling: torch.Tensor,
        time_features: torch.Tensor,
        const: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        carb_g = coupling[..., 0:1].clamp(min=0.0) / MG_DL_PER_G
        fat_g = coupling[..., 1:2].clamp(min=0.0) / _LIPID_UNITS_PER_G
        prot_g = coupling[..., 2:3].clamp(min=0.0) / _LIPID_UNITS_PER_G
        sleep_depth = (1.0 - external[..., 1:2]).clamp(0.0, 1.0)
        return {
            "dit": const["dit_gain"] * dit_kcal_t(carb_g, fat_g, prot_g, const),
            "sleep_depth": sleep_depth,
            "hour": hour_from_time_features(time_features).unsqueeze(-1),
        }

    def step(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
    ) -> torch.Tensor:
        int_bile = (
            _INT_BILE_CENTER + _INT_BILE_SCALE * coupling[..., _BILE_COUPLING_IDX:_BILE_COUPLING_IDX + 1]
        ).clamp(min=0.0)
        bile = fat_bile_factor_t(int_bile, const)
        fat_g = coupling[..., 1:2].clamp(min=0.0) / _LIPID_UNITS_PER_G
        fat_dit = const["dit_gain"] * dit_kcal_t(
            torch.zeros_like(fat_g), fat_g, torch.zeros_like(fat_g), const)
        dit = drv["dit"] + fat_dit * (bile - 1.0)

        cort_dev = _CORT_SCALE * coupling[..., _CORT_COUPLING_IDX:_CORT_COUPLING_IDX + 1]
        sns = (_SNS_CENTER + _SNS_SCALE * coupling[..., _SNS_COUPLING_IDX:_SNS_COUPLING_IDX + 1]).clamp(0.0, 1.0)
        sns_ex = torch.relu(sns - SNS_B) / SNS_ACT
        offset = _PHASE_CENTER + _PHASE_SCALE * coupling[..., _PHASE_COUPLING_IDX:_PHASE_COUPLING_IDX + 1]
        hour = torch.remainder(drv["hour"] - offset, 24.0)

        circ_temp = const["circ_amp"] * torch.cos(2.0 * math.pi * (hour - const["temp_acrophase_h"]) / 24.0)
        sleep_temp = -const["sleep_drop"] * drv["sleep_depth"]
        ex_temp = const["ex_gain"] * sns_ex
        cort_temp = const["cort_temp"] * cort_dev
        target_shift = circ_temp + sleep_temp + ex_temp + cort_temp

        return (
            -const["k"] * ((state - const["setpoint"]) * _TEMP_NORM_SCALE - target_shift)
            + dit
        )
