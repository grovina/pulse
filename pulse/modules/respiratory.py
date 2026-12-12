"""Respiratory module — explicit ventilatory and saturation dynamics.

Respiratory rate relaxes toward the person's resting setpoint minus sleep
slowing plus the ventilatory CO₂ rise published by the metabolic gas ledger.
SpO₂ relaxes toward its setpoint (stepped in logit coordinates of (70, 100) by
the integrator) with a supra-threshold exercise dip.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import PhysiologyModule, inv_sigmoid_band, inv_softplus
from ..published import Published, PublishedNumbers
from ..types import (
    MODULE_COUPLING_CHANNELS,
    MODULE_MARKER_INDICES,
    NORM_CENTER,
    NORM_SCALE,
    OBSERVABLES,
)

_N_COUPLING = len(MODULE_COUPLING_CHANNELS["respiratory"])
_N_STATE = 2
_RR = 0
_SPO2 = 1

_RSP_CENTER = [NORM_CENTER[i] for i in MODULE_MARKER_INDICES["respiratory"]]
_RSP_SCALE = [NORM_SCALE[i] for i in MODULE_MARKER_INDICES["respiratory"]]

_RR_LOG_SP_MAX = 0.52
_SPO2_MAX_Z = 1.0

_K_MIN, _K_RANGE = 0.02, 0.78
_K_RR_INIT = 0.10
_K_SPO2_INIT = 0.50

_SLEEP_RR_DROP = 3.0
_SPO2_EXERCISE_DIP = 1.5
_SPO2_ACT_THRESH = 0.5

RESPIRATORY_LAWS: dict[str, Published] = {
    "spo2_dip_act": Published(
        _SPO2_ACT_THRESH, "hand-set; identified by the activity level where SpO2 "
        "starts to fall below its resting value"),
    "paco2_mmhg": Published(
        40.0, "West Respiratory Physiology Ch. 2: arterial PCO2 setpoint (mmHg) linking "
        "metabolic VCO2 to alveolar ventilation (VA = 0.863 * VCO2 / PaCO2); identified by "
        "resting and exercise minute ventilation"),
    "dead_space_l": Published(
        0.15, "West Respiratory Physiology Ch. 2: anatomical dead space volume (L); "
        "identified by minute ventilation and tidal volume across rest and exercise"),
    "lac_vent_thresh": Published(
        2.0, "Wasserman 1973 (J Appl Physiol 35:236): blood lactate threshold (mmol/L) "
        "above which lactic acidosis drives carotid-body respiratory compensation "
        "(PaCO2 drop); identified by exercise minute ventilation across the lactate threshold"),
    "ve_lac_gain": Published(
        0.085, "Wasserman 1973 / Whipp & Ward 1998: fractional respiratory compensation "
        "ventilatory drive per mmol/L of blood lactate above threshold (lowering effective "
        "PaCO2 from 40 to ~25-32 mmHg during heavy exercise); identified by MLSS and "
        "maximal exercise minute ventilation"),
}


class RespiratoryModule(PhysiologyModule):
    external_inputs = ("activity", "sleep_wake")
    observables = tuple(o.id for o in OBSERVABLES if o.module == "respiratory")

    def __init__(self, embedding_dim: int, hidden_dim: int = 24):
        super().__init__()
        self.n_state = _N_STATE
        self.n_coupling = _N_COUPLING
        self.embedding_dim = embedding_dim

        # Single linear per-person setpoint map: [log RR offset, additive SpO2 offset (z)].
        self.setpoint_net = nn.Sequential(nn.Linear(embedding_dim, _N_STATE))
        with torch.no_grad():
            self.setpoint_net[0].weight.zero_()
            self.setpoint_net[0].bias.zero_()

        self.log_k = nn.Parameter(torch.tensor(
            [
                inv_sigmoid_band(_K_RR_INIT, _K_MIN, _K_RANGE),
                inv_sigmoid_band(_K_SPO2_INIT, _K_MIN, _K_RANGE),
            ],
            dtype=torch.float32,
        ))
        self._sleep_rr_raw = nn.Parameter(torch.tensor(inv_softplus(_SLEEP_RR_DROP)))
        self._spo2_dip_raw = nn.Parameter(torch.tensor(inv_softplus(_SPO2_EXERCISE_DIP)))
        self.respiratory_laws = PublishedNumbers(RESPIRATORY_LAWS)
        self.register_buffer("rsp_center", torch.tensor(_RSP_CENTER, dtype=torch.float32))
        self.register_buffer("rsp_scale", torch.tensor(_RSP_SCALE, dtype=torch.float32))

    def setpoints_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        """Resting ``[RR, SpO2]`` in raw units."""
        o = self.setpoint_net(embedding)
        rr = self.rsp_center[_RR] * torch.exp(_RR_LOG_SP_MAX * torch.tanh(o[..., 0]))
        spo2 = self.rsp_center[_SPO2] + _SPO2_MAX_Z * self.rsp_scale[_SPO2] * torch.tanh(o[..., 1])
        return torch.stack([rr, spo2], dim=-1)

    def setpoints_z(self, embedding: torch.Tensor) -> torch.Tensor:
        """Resting ``[RR, SpO2]`` as z-scores."""
        return (self.setpoints_raw(embedding) - self.rsp_center) / self.rsp_scale

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        sp = nn.functional.softplus
        return {
            "k": _K_MIN + _K_RANGE * torch.sigmoid(self.log_k),
            "setpoint": self.setpoints_raw(embedding),
            "sleep_rr_drop": sp(self._sleep_rr_raw),
            "spo2_dip": sp(self._spo2_dip_raw),
            **self.respiratory_laws(),
        }

    def drives(
        self,
        external: torch.Tensor,
        coupling: torch.Tensor,
        time_features: torch.Tensor,
        const: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        act = external[..., 0]
        sleep_depth = (1.0 - external[..., 1]).clamp(0.0, 1.0)
        return {
            "sleep_rr_shift": -const["sleep_rr_drop"] * sleep_depth,
            "spo2_exercise": const["spo2_dip"] * torch.relu(act - const["spo2_dip_act"]),
        }

    def step(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
    ) -> torch.Tensor:
        if "rr_rise" not in drv:
            raise RuntimeError(
                "respiratory adds the ventilatory rise published by the gas ledger"
            )
        raw_s = self.rsp_center + self.rsp_scale * state
        rate_rr = -const["k"][..., _RR] * (
            raw_s[..., _RR] - const["setpoint"][..., _RR] - drv["sleep_rr_shift"] - drv["rr_rise"]
        )
        rate_spo2 = (
            -const["k"][..., _SPO2] * (raw_s[..., _SPO2] - const["setpoint"][..., _SPO2])
            - drv["spo2_exercise"]
        )
        return torch.stack([rate_rr, rate_spo2], dim=-1)

    def step_published(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
        observe: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rate = self.step(state, coupling, const, drv, raw)
        if not observe:
            return rate, {}
        raw_s = self.rsp_center + self.rsp_scale * state
        rr = raw_s[..., _RR].clamp(min=1.0)
        # West Ch. 2 & Wasserman 1973: VA (L/min BTPS) = 0.863 * VCO2 / PaCO2_eff, with
        # carotid-body respiratory compensation lowering PaCO2 above the lactate threshold.
        lac = drv.get("lactate")
        if lac is not None:
            acidosis_mult = 1.0 + const["ve_lac_gain"] * torch.relu(lac - const["lac_vent_thresh"])
        else:
            acidosis_mult = 1.0
        va = (0.863 * drv["vco2"] / const["paco2_mmhg"]) * acidosis_mult
        ve = va + const["dead_space_l"] * rr
        vt = ve / rr
        return rate, {"minute_ventilation": ve, "tidal_volume": vt}
