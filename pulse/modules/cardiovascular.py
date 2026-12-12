"""Cardiovascular module — explicit autonomic vital-sign dynamics.

Heart rate, HRV, systolic BP, diastolic BP, and the slow post-exercise heart-rate
drive (``hr_slow``). Receives cortisol, core temperature, glucose, insulin, gut
glucose appearance, sympathetic tone, and circadian phase offset.

Architectural invariants:
  - ``SBP > DBP > 0`` and ``HRV > 0`` by construction (log-space pulse-pressure
    and HRV setpoints + log-space relaxation + multiplicative integrator step).
  - Non-saturating exercise heart-rate response driven by sympathetic tone plus
    high-intensity work above tone saturation, modulated by fitness (``hr_fit_gain``)
    and post-exercise cardiac drift (``hr_slow_gain``).
  - Resting fixed point at ``setpoints_raw`` for every person code when awake at rest
    with basal cortisol/temperature and no meal.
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
from ..published import Published, PublishedNumbers
from ..sympathoadrenal import SNS_ACT, SNS_B
from ..types import (
    MARKER_INDEX,
    MODULE_COUPLING_CHANNELS,
    MODULE_MARKER_INDICES,
    NORM_CENTER,
    NORM_SCALE,
    OBSERVABLES,
)

_CVS_NORM_CENTER = [NORM_CENTER[i] for i in MODULE_MARKER_INDICES["cardiovascular"][:4]]
_CVS_NORM_SCALE = [NORM_SCALE[i] for i in MODULE_MARKER_INDICES["cardiovascular"][:4]]
_SLOW_CENTER = float(NORM_CENTER[MARKER_INDEX["hr_slow"]])
_SLOW_SCALE = float(NORM_SCALE[MARKER_INDEX["hr_slow"]])

_CORT_CENTER = float(NORM_CENTER[MARKER_INDEX["cortisol"]])
_CORT_SCALE = float(NORM_SCALE[MARKER_INDEX["cortisol"]])
_TEMP_CENTER = float(NORM_CENTER[MARKER_INDEX["temp"]])
_TEMP_SCALE = float(NORM_SCALE[MARKER_INDEX["temp"]])
_SNS_CENTER = float(NORM_CENTER[MARKER_INDEX["sns_tone"]])
_SNS_SCALE = float(NORM_SCALE[MARKER_INDEX["sns_tone"]])
_PHASE_CENTER = float(NORM_CENTER[MARKER_INDEX["circ_phase_offset"]])
_PHASE_SCALE = float(NORM_SCALE[MARKER_INDEX["circ_phase_offset"]])

_CHANNELS = MODULE_COUPLING_CHANNELS["cardiovascular"]
_N_COUPLING = len(_CHANNELS)
_CORT_COUPLING_IDX = _CHANNELS.index("cortisol")
_TEMP_COUPLING_IDX = _CHANNELS.index("temp")
_APPEARANCE_COUPLING_IDX = _CHANNELS.index("gut.glucose_appearance")
_SNS_COUPLING_IDX = _CHANNELS.index("sns_tone")
_PHASE_COUPLING_IDX = _CHANNELS.index("circ_phase_offset")

_N_STATE = 4
_N_OWN = 5
_HR = 0
_HRV = 1
_SBP = 2
_DBP = 3
_SLOW = 4

# Log-space setpoint bounds: center·exp(L·tanh(head)).
_HR_LOG_SP_MAX = 0.56
_DBP_LOG_SP_MAX = 0.36
_HRV_LOG_SP_MAX = 1.1
_PP_LOG_SP_MAX = 0.7
_HRV_CENTER = float(NORM_CENTER[MARKER_INDEX["hrv"]])
_PP_CENTER = float(NORM_CENTER[MARKER_INDEX["sbp"]] - NORM_CENTER[MARKER_INDEX["dbp"]])
_LOG_EPS = 1e-6

# Restoring rates [hr, hrv, pp, dbp] in [0.02, 0.80] /min.
_CVS_K_MIN = 0.02
_CVS_K_RANGE = 0.78
_CVS_K_INIT = (0.30, 0.10, 0.20, 0.20)

# Slow post-exercise heart-rate state ``hr_slow``.
_SLOW_REST = 0.1
_SLOW_TAU_MIN = 5.0
_SLOW_TAU_RANGE = 235.0
_SLOW_TAU_INIT = 30.0

# Published physiological defaults (full_body.py PatientParams).
_HR_CIRC_AMP = 2.5
_SLEEP_HR_FRAC = 0.09
_ACT_HR_GAIN = 25.0
_CORT_HR = 0.045
_TEMP_HR = 1.0
_MEAL_HR_GAIN = 3.0
_K_RA_NORM = 1.06
_HR_FIT_GAIN = 12.0
_HR_SLOW_GAIN = 30.0
_SLEEP_HRV_GAIN = 1.08
_CORT_HRV = 0.053
_SLEEP_BP_FRAC = 0.12
_CORT_BP = 0.021
_ACT_PP_GAIN = 10.0   # act_sbp_gain (8.0) - act_dbp_gain (-2.0)
_ACT_DBP_GAIN = -2.0
_HR_ACROPHASE_H = 14.0
_HRV_HR_FLOOR = 40.0

# Hand-set numbers of the heart-rate laws, learned from the values they were set at.
# Each was chosen by hand when the law was written; none cites a study.
HEART_RATE_LAWS: dict[str, Published] = {
    "slow_rest_act": Published(
        _SLOW_REST, "hand-set with the slow post-exercise heart-rate state (Nov 2026), no study; "
        "identified by the heart rate an hour after light activity against after rest"),
    "meal_hr_half_sat": Published(
        _K_RA_NORM, "hand-set (re-fitted to the teacher's mass-conserving kernel in iter 97, "
        "no study); identified by heart rate after meals of different size"),
    "hr_acrophase_h": Published(
        _HR_ACROPHASE_H, "hand-set, no study; identified by the hour of the heart rate's daily peak "
        "across 24 h of ambulatory recording"),
    "hrv_hr_floor": Published(
        _HRV_HR_FLOOR, "hand-set, no study; identified by HRV against heart rate in athletes "
        "with a resting rate below 50"),
}
HEMODYNAMICS: dict[str, Published] = {
    "sv_rest_ml": Published(
        70.0,
        "Guyton & Hall / Salton 2002 (Framingham CMR): sex-averaged resting adult stroke "
        "volume at 70 kg (mL; ~81 mL male, ~60 mL female); identified by resting stroke "
        "volume and cardiac output"),
    "sv_ex_gain": Published(
        0.45,
        "Astrand 1964 (J Appl Physiol 19:268): fractional stroke volume plateau rise during "
        "aerobic exercise via Frank-Starling venous return and sympathetic inotropy"),
    "sv_act_k": Published(
        0.25,
        "Astrand 1964: half-saturation activity level at which stroke volume reaches half "
        "its exercise plateau (near-plateau by ~40-50% VO2max)"),
    "sv_sex_log": Published(
        0.15,
        "Salton 2002 (JACC 39:1055, Framingham Heart Study CMR): log-scale sex difference "
        "in resting stroke volume (male +1, female -1 -> ~1.35x male/female SV ratio); "
        "identified by sex-stratified stroke volume and cardiac output"),
    "sv_fit_log": Published(
        0.12,
        "Levine 2008 (J Physiol 586:25) / Astrand 1964: log-scale stroke volume increase "
        "per SD of aerobic fitness (VO2max) via eccentric ventricular remodeling; "
        "identified by athlete and active-cohort stroke volume"),
}


class CardiovascularModule(PhysiologyModule):
    external_inputs = ("activity", "sleep_wake")
    observables = tuple(o.id for o in OBSERVABLES if o.module == "cardiovascular")

    def __init__(self, embedding_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.n_state = _N_OWN
        self.n_coupling = _N_COUPLING
        self.embedding_dim = embedding_dim

        # Single linear per-person setpoint map: [log HR, log HRV, log PP, log DBP].
        self.setpoint_net = nn.Sequential(nn.Linear(embedding_dim, _N_STATE))
        with torch.no_grad():
            self.setpoint_net[0].weight.zero_()
            self.setpoint_net[0].bias.zero_()

        # Restoring rates [k_hr, k_hrv, k_pp, k_dbp].
        self.log_k = nn.Parameter(torch.tensor(
            [inv_sigmoid_band(k, _CVS_K_MIN, _CVS_K_RANGE) for k in _CVS_K_INIT],
            dtype=torch.float32,
        ))
        self.slow_tau_raw = nn.Parameter(torch.tensor(
            inv_sigmoid_band(_SLOW_TAU_INIT, _SLOW_TAU_MIN, _SLOW_TAU_RANGE),
            dtype=torch.float32,
        ))

        # Learnable physiological autonomic gains.
        self._hr_circ_raw = nn.Parameter(torch.tensor(inv_softplus(_HR_CIRC_AMP)))
        self._sleep_hr_raw = nn.Parameter(torch.tensor(inv_sigmoid_band(_SLEEP_HR_FRAC, 0.0, 0.5)))
        self._act_hr_raw = nn.Parameter(torch.tensor(inv_softplus(_ACT_HR_GAIN)))
        self._cort_hr_raw = nn.Parameter(torch.tensor(inv_softplus(_CORT_HR)))
        self._temp_hr_raw = nn.Parameter(torch.tensor(inv_softplus(_TEMP_HR)))
        self._meal_hr_raw = nn.Parameter(torch.tensor(inv_softplus(_MEAL_HR_GAIN)))
        self._hr_fit_raw = nn.Parameter(torch.tensor(inv_softplus(_HR_FIT_GAIN)))
        self._hr_slow_raw = nn.Parameter(torch.tensor(inv_softplus(_HR_SLOW_GAIN)))
        self._sleep_hrv_raw = nn.Parameter(torch.tensor(inv_softplus(_SLEEP_HRV_GAIN - 1.0)))
        self._cort_hrv_raw = nn.Parameter(torch.tensor(inv_softplus(_CORT_HRV)))
        self._sleep_bp_raw = nn.Parameter(torch.tensor(inv_sigmoid_band(_SLEEP_BP_FRAC, 0.0, 0.5)))
        self._cort_bp_raw = nn.Parameter(torch.tensor(inv_softplus(_CORT_BP)))
        self._act_pp_raw = nn.Parameter(torch.tensor(inv_softplus(_ACT_PP_GAIN)))
        self.act_dbp_gain = nn.Parameter(torch.tensor(_ACT_DBP_GAIN, dtype=torch.float32))
        self.heart_rate_laws = PublishedNumbers(HEART_RATE_LAWS)
        self.hemodynamics = PublishedNumbers(HEMODYNAMICS)

        self.register_buffer("cvs_norm_center", torch.tensor(_CVS_NORM_CENTER, dtype=torch.float32))
        self.register_buffer("cvs_norm_scale", torch.tensor(_CVS_NORM_SCALE, dtype=torch.float32))

    def bind_body(self, const, body):
        """Body-level coordinates held once for the person (fitness, sex, body mass)."""
        if body is None:
            return const
        extra = {k: body[k] for k in ("fitness_z", "sex_code", "body_mass_kg") if k in body}
        return {**const, **extra} if extra else const

    # ---- setpoints ------------------------------------------------------------

    def setpoints_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        """Resting ``[HR, HRV, SBP, DBP]`` in raw units for ``embedding[..., E]``."""
        o = self.setpoint_net(embedding)
        hr = self.cvs_norm_center[_HR] * torch.exp(_HR_LOG_SP_MAX * torch.tanh(o[..., 0]))
        hrv = _HRV_CENTER * torch.exp(_HRV_LOG_SP_MAX * torch.tanh(o[..., 1]))
        pp = _PP_CENTER * torch.exp(_PP_LOG_SP_MAX * torch.tanh(o[..., 2]))
        dbp = self.cvs_norm_center[_DBP] * torch.exp(_DBP_LOG_SP_MAX * torch.tanh(o[..., 3]))
        return torch.stack([hr, hrv, dbp + pp, dbp], dim=-1)

    def setpoints_z(self, embedding: torch.Tensor) -> torch.Tensor:
        """Resting ``[HR, HRV, SBP, DBP]`` as z-scores."""
        return (self.setpoints_raw(embedding) - self.cvs_norm_center) / self.cvs_norm_scale

    # ---- dynamics -------------------------------------------------------------

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        sp_fn = nn.functional.softplus
        k = _CVS_K_MIN + _CVS_K_RANGE * torch.sigmoid(self.log_k)
        sp = self.setpoints_raw(embedding)
        hr_sp, hrv_sp, sbp_sp, dbp_sp = sp[..., 0], sp[..., 1], sp[..., 2], sp[..., 3]
        pp_sp = sbp_sp - dbp_sp
        return {
            "k_hr": k[_HR], "k_hrv": k[_HRV], "k_pp": k[_SBP], "k_dbp": k[_DBP],
            "hr_sp": hr_sp, "hrv_sp": hrv_sp, "dbp_sp": dbp_sp, "pp_sp": pp_sp,
            "slow_tau": _SLOW_TAU_MIN + _SLOW_TAU_RANGE * torch.sigmoid(self.slow_tau_raw),
            "hr_circ_amp": sp_fn(self._hr_circ_raw),
            "sleep_hr_frac": 0.5 * torch.sigmoid(self._sleep_hr_raw),
            "act_hr_gain": sp_fn(self._act_hr_raw),
            "cort_hr": sp_fn(self._cort_hr_raw),
            "temp_hr": sp_fn(self._temp_hr_raw),
            "meal_hr_gain": sp_fn(self._meal_hr_raw),
            "hr_fit_gain": sp_fn(self._hr_fit_raw),
            "hr_slow_gain": sp_fn(self._hr_slow_raw),
            "sleep_hrv_gain": 1.0 + sp_fn(self._sleep_hrv_raw),
            "cort_hrv": sp_fn(self._cort_hrv_raw),
            "sleep_bp_frac": 0.5 * torch.sigmoid(self._sleep_bp_raw),
            "cort_bp": sp_fn(self._cort_bp_raw),
            "act_pp_gain": sp_fn(self._act_pp_raw),
            "act_dbp_gain": self.act_dbp_gain,
            **self.heart_rate_laws(),
            **self.hemodynamics(),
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
        ra = coupling[..., _APPEARANCE_COUPLING_IDX].clamp(min=0.0)
        return {
            "activity": act,
            "sleep_depth": sleep_depth,
            "meal_hr": const["meal_hr_gain"] * ra / (ra + const["meal_hr_half_sat"]),
            "hour": hour_from_time_features(time_features),
        }

    def step(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
    ) -> torch.Tensor:
        raw_s = self.cvs_norm_center + self.cvs_norm_scale * state[..., :_N_STATE]
        hr, hrv, sbp, dbp = raw_s[..., _HR], raw_s[..., _HRV], raw_s[..., _SBP], raw_s[..., _DBP]
        pp = sbp - dbp
        slow = _SLOW_CENTER + _SLOW_SCALE * state[..., _SLOW]

        cort = (_CORT_CENTER + _CORT_SCALE * coupling[..., _CORT_COUPLING_IDX]).clamp(min=0.05)
        cort_dev = cort - _CORT_CENTER
        temp_dev = _TEMP_SCALE * coupling[..., _TEMP_COUPLING_IDX]
        sns = (_SNS_CENTER + _SNS_SCALE * coupling[..., _SNS_COUPLING_IDX]).clamp(0.0, 1.0)
        sns_ex = torch.relu(sns - SNS_B) / SNS_ACT
        offset = _PHASE_CENTER + _PHASE_SCALE * coupling[..., _PHASE_COUPLING_IDX]
        hour = torch.remainder(drv["hour"] - offset, 24.0)

        act = drv["activity"]
        sleep_depth = drv["sleep_depth"]
        hr_sp = const["hr_sp"]

        # Heart rate: circadian + sleep dip + slow cardiac drift + fitness modulation
        # + non-saturating sympathetic/activity drive + cortisol + temperature + meal.
        circ_hr = const["hr_circ_amp"] * torch.cos(2.0 * math.pi * (hour - const["hr_acrophase_h"]) / 24.0)
        sleep_hr = -const["sleep_hr_frac"] * hr_sp * sleep_depth
        shift = circ_hr + sleep_hr + const["hr_slow_gain"] * slow
        if "fitness_z" in const:
            shift = shift - const["hr_fit_gain"] * const["fitness_z"] * act.clamp(min=0.0)
        work_hr = sns_ex + torch.relu(act - 1.0)
        rate_hr = (
            -const["k_hr"] * ((hr - hr_sp) - shift)
            + const["act_hr_gain"] * work_hr
            + const["cort_hr"] * cort_dev
            + const["temp_hr"] * temp_dev
            + drv["meal_hr"]
        )

        # Slow post-exercise cardiac drift state.
        rate_slow = (torch.relu(act - const["slow_rest_act"]) - slow) / const["slow_tau"]

        # HRV: log-space relaxation inversely coupled to HR and lifted in sleep.
        hrv_sleep_mult = 1.0 + (const["sleep_hrv_gain"] - 1.0) * sleep_depth
        hrv_target = const["hrv_sp"] * hr_sp / hr.clamp(min=const["hrv_hr_floor"]) * hrv_sleep_mult
        dlog_hrv = (
            -const["cort_hrv"] * cort_dev / _HRV_CENTER
            - const["k_hrv"] * (torch.log(hrv.clamp(min=_LOG_EPS)) - torch.log(hrv_target.clamp(min=_LOG_EPS)))
        )
        rate_hrv = hrv * dlog_hrv

        # DBP & pulse pressure (SBP = DBP + PP > DBP by construction).
        bp_sleep_mult = (1.0 - const["sleep_bp_frac"] * sleep_depth).clamp(min=0.5)
        dbp_target = const["dbp_sp"] * bp_sleep_mult
        rate_dbp = (
            -const["k_dbp"] * (dbp - dbp_target)
            + 0.5 * const["cort_bp"] * cort_dev
            + const["act_dbp_gain"] * sns_ex
        )
        pp_target = const["pp_sp"] * bp_sleep_mult
        dlog_pp = (
            (0.5 * const["cort_bp"] * cort_dev + const["act_pp_gain"] * sns_ex) / _PP_CENTER
            - const["k_pp"] * (torch.log(pp.clamp(min=_LOG_EPS)) - torch.log(pp_target.clamp(min=_LOG_EPS)))
        )
        rate_sbp = rate_dbp + pp * dlog_pp

        return torch.stack([rate_hr, rate_hrv, rate_sbp, rate_dbp, rate_slow], dim=-1)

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
        raw_s = self.cvs_norm_center + self.cvs_norm_scale * state[..., :_N_STATE]
        hr, sbp, dbp = raw_s[..., _HR], raw_s[..., _SBP], raw_s[..., _DBP]
        pp = sbp - dbp
        act = drv["activity"].clamp(min=0.0)
        sv_base = const["sv_rest_ml"]
        if "sex_code" in const:
            sv_base = sv_base * torch.exp(const["sv_sex_log"] * const["sex_code"].clamp(-1.0, 1.0))
        if "body_mass_kg" in const:
            sv_base = sv_base * (const["body_mass_kg"] / 70.0).clamp(min=0.4).pow(0.75)
        if "fitness_z" in const:
            sv_base = sv_base * torch.exp(const["sv_fit_log"] * const["fitness_z"].clamp(-2.5, 2.5))
        sv = sv_base * (
            1.0 + const["sv_ex_gain"] * act / (act + const["sv_act_k"])
        )
        co = hr * sv / 1000.0
        return rate, {
            "mean_arterial_pressure": dbp + pp / 3.0,
            "pulse_pressure": pp,
            "stroke_volume": sv,
            "cardiac_output": co,
        }
