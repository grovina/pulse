"""Appetite & Satiety module — explicit ghrelin, leptin, GLP-1, insulin_slow, and GIP dynamics.

Ghrelin is suppressed by duodenal nutrient (Williams 2003) and by a signed
insulin term centred at basal, with an entrained pre-meal anticipatory rise.
Leptin clears in ~30 min toward a target set by fat mass, nocturnal circadian
rhythm, and 4 h lagged insulin (Saad 1998). GLP-1 and GIP both follow
first-order clearance plus nutrient-driven secretion (``pulse.incretin``), so
their fasted fixed points sit identically at ``glp1_b`` and ``gip_b`` with zero
clock or fasting drift.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .base import PhysiologyModule, hour_from_time_features, inv_sigmoid_band, inv_softplus
from ..incretin import GIP_KINETICS, GLP1_KINETICS, gip_rate_t, glp1_rate_t
from ..published import Published, PublishedNumbers
from ..types import (
    MARKER_INDEX,
    MODULE_COUPLING_CHANNELS,
    MODULE_MARKER_INDICES,
    NORM_CENTER,
    NORM_SCALE,
)

_N_COUPLING = len(MODULE_COUPLING_CHANNELS["appetite"])

_TYPICALS = [NORM_CENTER[i] for i in MODULE_MARKER_INDICES["appetite"]]
_NORM_SCALES = [NORM_SCALE[i] for i in MODULE_MARKER_INDICES["appetite"]]

_GHRELIN_IDX = 0
_LEPTIN_IDX = 1
_GLP1_IDX = 2
_INSULIN_SLOW_IDX = 3
_GIP_IDX = 4
_N_SPECIES = len(_TYPICALS)

# Coupling: insulin, duodenal.fat, duodenal.protein, duodenal.carb, fat_mass,
# gut.glucose_appearance, circ_phase_offset.
_INS_COUPLING = 0
_DUO_FAT = 1
_DUO_PROT = 2
_DUO_CARB = 3
_FAT_MASS_COUPLING = 4
_GUT_GLUCOSE = 5
_PHASE_COUPLING = 6

_INSULIN_CENTER = float(NORM_CENTER[MARKER_INDEX["insulin"]])
_INSULIN_SCALE = float(NORM_SCALE[MARKER_INDEX["insulin"]])
_FAT_CENTER = float(NORM_CENTER[MARKER_INDEX["fat_mass"]])
_FAT_SCALE = float(NORM_SCALE[MARKER_INDEX["fat_mass"]])
_PHASE_CENTER = float(NORM_CENTER[MARKER_INDEX["circ_phase_offset"]])
_PHASE_SCALE = float(NORM_SCALE[MARKER_INDEX["circ_phase_offset"]])

_GHR_SUPP_MAX = 0.60
_LEP_CIRC_AMP = 2.0
_LEP_INS_GAIN_FED = 0.25
_LEP_INS_GAIN_FAST = 0.8
_K_LEP = 0.025
_K_GHR = 0.02

# Hand-set numbers of the appetite laws, learned from these values. Each study names
# the protocol that would identify the number; none is a published measurement.
GHRELIN_LAW: dict[str, Published] = {
    "k_meal_ghr": Published(
        0.9, "hand-set in the appetite module: duodenal nutrient delivery (g/min) at half "
             "the nutrient suppression of ghrelin; identified by the ghrelin fall after meals of known load"),
    "ghr_ins_n": Published(
        1.0, "hand-set in the appetite module: steepness of ghrelin's insulin term; identified "
             "by ghrelin under a clamp or after a meal that raises insulin to different heights"),
    "ghr_antic_amp": Published(
        0.55, "hand-set in the appetite module: the entrained pre-meal rise of ghrelin production; "
              "identified by ghrelin time courses across habitual meal hours"),
}
LEPTIN_LAW: dict[str, Published] = {
    "lep_fat_gain": Published(
        1.0, "hand-set in the appetite module: power of fat mass in the leptin level; "
             "identified by leptin across fat mass"),
    "k_ins_slow": Published(
        1.0 / 240.0, "hand-set in the appetite module: rate (per min) of the 4 h lag of insulin "
                     "that leptin follows; identified by the leptin time course after meals and fasting"),
    "lep_peak_hour": Published(
        2.0, "hand-set in the appetite module: clock hour of the leptin circadian peak; "
             "identified by the 24 h leptin profile"),
}
MEAL_CLOCK: dict[str, Published] = {
    "breakfast_h": Published(
        9.0, "hand-set in the appetite module: habitual breakfast hour of the ghrelin anticipation; "
             "identified by ghrelin time courses"),
    "lunch_h": Published(
        13.0, "hand-set in the appetite module: habitual lunch hour of the ghrelin anticipation; "
              "identified by ghrelin time courses"),
    "dinner_h": Published(
        20.0, "hand-set in the appetite module: habitual dinner hour of the ghrelin anticipation; "
              "identified by ghrelin time courses"),
    "ramp_h": Published(
        2.0, "hand-set in the appetite module: hours the ghrelin anticipation rises before a meal; "
             "identified by ghrelin time courses"),
    "decay_h": Published(
        1.0, "hand-set in the appetite module: hours the ghrelin anticipation falls after the meal hour; "
             "identified by ghrelin time courses"),
}


def _anticipation_drive(hour: torch.Tensor, clock: dict[str, torch.Tensor]) -> torch.Tensor:
    """Entrained pre-meal drive in ``[0, 1]`` at the habitual meal hours (``MEAL_CLOCK``,
    read from the module's constants)."""
    best = torch.zeros_like(hour)
    ramp_h, decay_h = clock["ramp_h"], clock["decay_h"]
    for hm in (clock["breakfast_h"], clock["lunch_h"], clock["dinner_h"]):
        dt = (hour - hm + 12.0) % 24.0 - 12.0
        ramp = 0.5 * (1.0 - torch.cos(math.pi * (dt + ramp_h) / ramp_h))
        decay = 0.5 * (1.0 + torch.cos(math.pi * dt / decay_h))
        v = torch.where(
            (dt >= -ramp_h) & (dt <= 0.0), ramp,
            torch.where((dt > 0.0) & (dt <= decay_h), decay, torch.zeros_like(dt)),
        )
        best = torch.maximum(best, v)
    return best


class AppetiteModule(PhysiologyModule):
    external_inputs = ("sleep_wake",)

    def __init__(self, embedding_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.n_state = _N_SPECIES
        self.n_species = _N_SPECIES
        self.n_coupling = _N_COUPLING
        self.embedding_dim = embedding_dim
        self._register_species_scale(_TYPICALS, _NORM_SCALES)

        self.glp1_kinetics = PublishedNumbers(GLP1_KINETICS)
        self.gip_kinetics = PublishedNumbers(GIP_KINETICS)
        self.ghrelin_law = PublishedNumbers(GHRELIN_LAW)
        self.leptin_law = PublishedNumbers(LEPTIN_LAW)
        self.meal_clock = PublishedNumbers(MEAL_CLOCK)

        # Learnable ghrelin & leptin population rates/gains.
        self._k_ghr_raw = nn.Parameter(torch.tensor(inv_softplus(_K_GHR)))
        self._ghr_supp_raw = nn.Parameter(torch.tensor(inv_sigmoid_band(_GHR_SUPP_MAX, 0.0, 0.95)))
        self._k_lep_raw = nn.Parameter(torch.tensor(inv_softplus(_K_LEP)))
        self._lep_circ_raw = nn.Parameter(torch.tensor(inv_softplus(_LEP_CIRC_AMP)))
        self._lep_ins_fed_raw = nn.Parameter(torch.tensor(inv_softplus(_LEP_INS_GAIN_FED)))
        self._lep_ins_fast_raw = nn.Parameter(torch.tensor(inv_softplus(_LEP_INS_GAIN_FAST)))

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        sp = nn.functional.softplus
        return {
            "k_ghr": sp(self._k_ghr_raw),
            "ghr_supp_max": 0.95 * torch.sigmoid(self._ghr_supp_raw),
            "k_lep": sp(self._k_lep_raw),
            "lep_circ_amp": sp(self._lep_circ_raw),
            "lep_ins_fed": sp(self._lep_ins_fed_raw),
            "lep_ins_fast": sp(self._lep_ins_fast_raw),
            **self.glp1_kinetics(),
            **self.gip_kinetics(),
            **self.ghrelin_law(),
            **self.leptin_law(),
            **self.meal_clock(),
        }

    def fasted_incretin_levels(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(GLP-1, GIP)`` fasted basals, each ``[B]`` in pmol/L."""
        batch = embedding.shape[0]
        glp1 = self.glp1_kinetics()["glp1_b"].detach().expand(batch)
        gip = self.gip_kinetics()["gip_b"].detach().expand(batch)
        return glp1, gip

    def bind_body(self, const, body):
        """Basal insulin is the metabolic module's decode."""
        if body is None or "ib" not in body:
            raise RuntimeError(
                "appetite reads the metabolic basal insulin and has no decode of its own"
            )
        return {**const, "ib": body["ib"]}

    def drives(
        self,
        external: torch.Tensor,
        coupling: torch.Tensor,
        time_features: torch.Tensor,
        const: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        duo = (
            coupling[..., _DUO_FAT] + coupling[..., _DUO_PROT] + coupling[..., _DUO_CARB]
        ).clamp(min=0.0)
        return {
            "ra_norm": duo / (duo + const["k_meal_ghr"]),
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
        raw_s = self.raw_state(state)
        ghr, lep, glp1, ins_slow, gip = (
            raw_s[..., _GHRELIN_IDX], raw_s[..., _LEPTIN_IDX],
            raw_s[..., _GLP1_IDX], raw_s[..., _INSULIN_SLOW_IDX],
            raw_s[..., _GIP_IDX],
        )
        ins = (_INSULIN_CENTER + _INSULIN_SCALE * coupling[..., _INS_COUPLING]).clamp(min=1e-3)
        ib = const["ib"]
        fat = (_FAT_CENTER + _FAT_SCALE * coupling[..., _FAT_MASS_COUPLING]).clamp(min=1.0)
        offset = _PHASE_CENTER + _PHASE_SCALE * coupling[..., _PHASE_COUPLING]
        hour = torch.remainder(drv["hour"] - offset, 24.0)
        antic = _anticipation_drive(hour, const)
        lep_circ = const["lep_circ_amp"] * torch.cos(2.0 * math.pi * (hour - const["lep_peak_hour"]) / 24.0)

        # Ghrelin: duodenal nutrient ∪ signed insulin, plus anticipatory rise.
        ins_ratio_n = (ins / ib) ** const["ghr_ins_n"]
        insulin_supp = (ins_ratio_n - 1.0) / (ins_ratio_n + 1.0)
        meal_supp = 1.0 - (1.0 - insulin_supp) * (1.0 - drv["ra_norm"])
        k_ghr = const["k_ghr"]
        ghr_drive = _TYPICALS[_GHRELIN_IDX] * k_ghr * (1.0 + const["ghr_antic_amp"] * antic)
        ghr_prod = ghr_drive * (1.0 - const["ghr_supp_max"] * meal_supp)
        d_ghr = ghr_prod - k_ghr * ghr

        # insulin_slow: 4 h lag of plasma insulin.
        d_slow = -const["k_ins_slow"] * (ins_slow - ins)

        # Leptin: fat-set level x lagged-insulin factor, plus circadian.
        lep_fat = _TYPICALS[_LEPTIN_IDX] * (fat / _FAT_CENTER) ** const["lep_fat_gain"]
        r = ins_slow / ib - 1.0
        lep_ins = (1.0 + torch.where(r >= 0, const["lep_ins_fed"], const["lep_ins_fast"]) * r).clamp(min=0.05)
        lep_target = lep_fat * lep_ins + lep_circ
        d_lep = -const["k_lep"] * (lep - lep_target)

        # GLP-1 & GIP: clean structural mass-action kinetics (zero fasting drift).
        d_glp1 = glp1_rate_t(
            glp1,
            coupling[..., _GUT_GLUCOSE],
            coupling[..., _DUO_FAT],
            coupling[..., _DUO_PROT],
            const,
        )
        d_gip = gip_rate_t(gip, coupling[..., _DUO_CARB], coupling[..., _DUO_FAT], const)
        return torch.stack([d_ghr, d_lep, d_glp1, d_slow, d_gip], dim=-1)
