"""
Stress / HPA Axis module.

The cascade is CRH → ACTH → cortisol. Circadian drive, sleep suppression,
hypoglycaemia and activity enter at CRH; ACTH tracks CRH; cortisol tracks ACTH.
Sympathetic tone and epinephrine are the fast arm: activity, sleep and
glucose below 69 mg/dL set the tone, and epinephrine follows it. Cortisol's
hypoglycaemic drive starts at 58 mg/dL, so it is not the first response.
The metabolic module reads epinephrine.
Cortisol's negative feedback on CRH is one-sided saturating about the
patient's basal: high cortisol suppresses CRH; the nocturnal nadir is
sleep's. A rectifier at 12 µg/dL would leave the whole overnight range
inert.

The clock is not a person. The drive is one function of the hour for every
embedding. The teacher's ``randomize_params`` varies the circadian amplitude, the
basals and the gains, but never ``hpa_rise_start_h`` / ``hpa_peak_h`` /
``hpa_fall_tau_h``, so no patient has a phase for a head to recover. Through
iter 109 a ``phase_proj`` head shifted the drive by up to ±2 h per embedding
anyway. That is free authority, iter 109's failure in another organ (the
glucagon-basal head took the prior person from 70 to 98 pg/mL while liver,
ketones and glucose were unchanged when it was zeroed, because every downstream
gate is normalized to the person's OWN level). A phase that varies by person
comes back as a state that person's sleep timing entrains, which is evidence; it
does not come back as an offset head.

Two qualifications, because the first version of this paragraph overstated both.
*It was not quite unsupervised:* the ``cortisol_morning_peak`` rule hinges the
cortisol argmax into 06:00-09:00 and the rules signal does NOT detach its
embeddings, so a gradient path existed. It could not IDENTIFY a phase — the hinge
is a fence, zero inside the band — and it was inactive at init. But the fence is
now load-bearing in a thinner way: on the unshifted clock cortisol peaks at
**08:44** (ACTH 07:56, CRH 07:27) in a 24 h no-meal run waking at 07:00, which is
16 min inside the 09:00 edge, and only ``k_crh`` / ``k_acth`` / ``k_cort`` can
move it now. If a retrain walks that peak past 09:00 there is less machinery to
pull it back, so it is worth watching.
*And its effect on the taped vitals is not one number:* at random init a ±1 h
shift moves hr/sbp/dbp/temp by exactly 0, because their driver MLPs are zero-init
and literally cannot respond; on a model with every weight nudged by N(0, 0.02)
it is small but non-zero (glucose 0.009σ mean, 0.033σ max; cortisol itself 0.13σ
mean, 0.57σ max). Neither is a trained model, and no trained artifact was
reachable to measure the one that matters. The argument for deleting the head
rests on the teacher drawing no phase at all, which is structural and checked in
``tests/test_no_unsupervised_person_heads.py`` — not on a magnitude.
"""

import math

import torch
import torch.nn as nn

from .base import PhysiologyModule, hour_from_time_features
from ..published import Published, PublishedNumbers
from ..sympathoadrenal import ADRENAL, K_EPI, K_SNS, SNS_ACT, SNS_B
from ..types import (
    MARKER_INDEX, MARKERS, MODULE_COUPLING_CHANNELS, MODULE_MARKER_INDICES,
    NORM_CENTER, NORM_SCALE, OBSERVABLES,
)

_N_COUPLING = len(MODULE_COUPLING_CHANNELS["stress"])
_N_EXTERNAL = 2

_CORTISOL_IDX = 0
_ACTH_IDX = 1
_CRH_IDX = 2
_SNS_IDX = 3
_EPI_IDX = 4
_NE_IDX = 5

_STRESS_IDS = tuple(MARKERS[i].id for i in MODULE_MARKER_INDICES["stress"])
if _STRESS_IDS != ("cortisol", "acth", "crh", "sns_tone", "epinephrine", "norepinephrine"):
    raise RuntimeError(f"stress marker order changed: {_STRESS_IDS}")

_TYPICALS = [NORM_CENTER[i] for i in MODULE_MARKER_INDICES["stress"]]
_NORM_SCALES = [NORM_SCALE[i] for i in MODULE_MARKER_INDICES["stress"]]
_CONS_SCALES = [0.02, 0.04, 0.08, K_SNS, K_EPI, 0.25]
_NMOL_L_PER_UG_DL_CORT = 10000.0 / 362.46  # cortisol molar mass 362.46 g/mol

_CORT_B = float(_TYPICALS[_CORTISOL_IDX])
_ACTH_B = float(_TYPICALS[_ACTH_IDX])
_CRH_B = float(_TYPICALS[_CRH_IDX])

_GLUCOSE_CENTER = NORM_CENTER[MARKER_INDEX["glucose"]]
_GLUCOSE_SCALE = NORM_SCALE[MARKER_INDEX["glucose"]]
_PHASE_COUPLING = 2
_PHASE_CENTER = NORM_CENTER[MARKER_INDEX["circ_phase_offset"]]
_PHASE_SCALE = NORM_SCALE[MARKER_INDEX["circ_phase_offset"]]

_K_CORT = 0.02
_K_ACTH = 0.04
_K_CRH = 0.08
_ACTH_PER_CRH = _ACTH_B / _CRH_B
_CORT_PER_ACTH = 0.45
_CRH_CIRC_AMP = 18.0 / _ACTH_PER_CRH   # same ACTH swing as the teacher
_HPA_SLEEP_SUPP = 0.35
_HPA_RISE_START_H = 2.0
_HPA_PEAK_H = 6.5
_HPA_FALL_TAU_H = 6.0
_FB_AMP = 0.35
_CORT_LOG_MAX = 0.5
_HYPO_GAIN = 0.025 * _K_CRH / (_K_ACTH * _ACTH_PER_CRH)
_ACT_GAIN = 0.35 * _K_CRH / (_K_ACTH * _ACTH_PER_CRH)

# The population's HPA day, learned from these values. One schedule for every
# embedding: a number the cohorts move, not a per-person phase.
_WEITZMAN = "Weitzman 1971, 24 h plasma cortisol"
HPA_RHYTHM: dict[str, Published] = {
    "hpa_rise_start_h": Published(_HPA_RISE_START_H, f"{_WEITZMAN}: the hour secretion starts to rise"),
    "hpa_peak_h": Published(_HPA_PEAK_H, f"{_WEITZMAN}: the hour of the peak"),
    "hpa_fall_tau_h": Published(_HPA_FALL_TAU_H, f"{_WEITZMAN}: the decline across the day"),
    "crh_circ_amp": Published(_CRH_CIRC_AMP, f"{_WEITZMAN}: the rhythm's amplitude"),
    "hpa_sleep_supp": Published(
        _HPA_SLEEP_SUPP, "Cortisol across a night asleep against a night awake", fraction=True),
    "cort_per_acth": Published(_CORT_PER_ACTH, "Plasma cortisol against ACTH at steady state"),
}

_EPI_FLOOR_FRAC = 0.5

# Lowest level epinephrine reaches, as a share of its resting level. Hand-set, learned from the
# value it was set at. (The CRH target's floor of 20 pg/mL stays a constant: the circadian
# target's minimum is 40, so the floor never binds and no rollout could move a parameter there.)
STRESS_FLOORS: dict[str, Published] = {
    "epi_floor_frac": Published(
        _EPI_FLOOR_FRAC, "hand-set; identified by plasma epinephrine asleep as a share of "
        "its resting level", fraction=True),
}
NOREPINEPHRINE: dict[str, Published] = {
    "ne_b": Published(
        250.0,
        "Cryer 1980 / Christensen 1983: resting supine/seated plasma norepinephrine "
        "(pg/mL, ~1.5 nmol/L); identified by resting catecholamine cohorts"),
    "ne_sns_span": Published(
        1800.0,
        "Christensen 1983 / Esler 1990: plasma norepinephrine spillover rise per unit "
        "sympathetic tone excess (pg/mL); identified by exercise and orthostatic stress"),
    "k_ne": Published(
        0.25,
        "Esler 1990: plasma norepinephrine clearance rate (1/min, t1/2 ~2.5-3 min); "
        "identified by post-exercise and post-infusion norepinephrine decay"),
}
SALIVARY_CORTISOL: dict[str, Published] = {
    "cbg_capacity_nmol_l": Published(
        650.0,
        "Coolens, Van Baelen & Heyns 1987 (J Steroid Biochem 26:197): corticosteroid-"
        "binding globulin (CBG) binding capacity in plasma (nmol/L)"),
    "cbg_kd_nmol_l": Published(
        30.0,
        "Coolens 1987: cortisol-CBG equilibrium dissociation constant (nmol/L); sets "
        "the nonlinear free-cortisol surge when total cortisol exceeds CBG saturation"),
    "cbg_alb_ratio": Published(
        1.74,
        "Coolens, Van Baelen & Heyns 1987 (J Steroid Biochem 26:197, Table 1): non-specific "
        "albumin-bound to unbound plasma cortisol ratio N = K_alb * [Alb]"),
    "saliva_cort_frac": Published(
        0.30,
        "Perogamvros 2010 (JCEM 95:4951) / Miller 2016: salivary-to-unbound-plasma cortisol "
        "ratio after parotid 11beta-HSD2 oxidation of ~70% of free cortisol to cortisone",
        fraction=True),
}


def _open_loop(
    hour: torch.Tensor, sleep_suppression: torch.Tensor, c: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Circadian CRH target under sleep suppression (``1 − hpa_sleep_supp·sleep_depth``),
    before cortisol feedback."""
    drive = _hpa_drive(hour, c)
    crh_target = (_CRH_B + c["crh_circ_amp"] * (2.0 * drive - 1.0)).clamp(min=20.0)
    return crh_target * sleep_suppression


def _hpa_drive(hour: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
    """Asymmetric 24 h HPA drive in [0, 1] (Weitzman 1971), matching the teacher."""
    start, tau = c["hpa_rise_start_h"], c["hpa_fall_tau_h"]
    rise, e_end = c["hpa_rise_len_h"], c["hpa_fall_end"]
    since_start = torch.remainder(hour - start, 24.0)
    rising = since_start < rise
    rise_val = 0.5 * (1.0 - torch.cos(math.pi * since_start / rise))
    x = since_start - rise
    fall_val = (torch.exp(-x / tau) - e_end) / c["hpa_fall_span"]
    return torch.where(rising, rise_val, fall_val)


def _sns_target(
    protocol_drive: torch.Tensor, g: torch.Tensor, c: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Sympathetic tone target: the protocol's ``SNS_B + SNS_ACT·act − sns_sleep·sleep_depth``
    plus the hypoglycaemic push."""
    raw = protocol_drive + c["sns_hypo"] * torch.relu(c["hypo_epi"] - g)
    return raw.clamp(min=0.0, max=1.0)


def _epi_target(sns: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
    raw = c["epi_b"] + c["epi_span"] * (sns - SNS_B) / SNS_ACT
    return torch.maximum(raw, c["epi_floor"])


def _ne_target(sns: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
    raw = c["ne_b"] + c["ne_sns_span"] * (sns - SNS_B) / SNS_ACT
    return torch.maximum(raw, 0.3 * c["ne_b"])


def _salivary_cortisol_nmol_l(
    cort_ug_dl: torch.Tensor, c: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Coolens (1987) CBG + albumin mass-action equilibrium for unbound free cortisol in saliva."""
    total = cort_ug_dl.clamp(min=0.0) * _NMOL_L_PER_UG_DL_CORT
    kd = c["cbg_kd_nmol_l"]
    a = 1.0 + c["cbg_alb_ratio"]
    b = a * kd + c["cbg_capacity_nmol_l"] - total
    free = (-b + torch.sqrt((b * b + 4.0 * a * kd * total).clamp(min=1e-12))) / (2.0 * a)
    return c["saliva_cort_frac"] * free.clamp(min=0.0)


class StressModule(PhysiologyModule):
    external_inputs = ("sleep_wake", "activity")
    observables = tuple(o.id for o in OBSERVABLES if o.module == "stress")

    def __init__(self, embedding_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.n_state = 6
        self.n_species = 6
        self.n_coupling = _N_COUPLING
        self.embedding_dim = embedding_dim
        self._register_species_scale(_TYPICALS, _NORM_SCALES)

        self.log_k_crh = nn.Parameter(torch.tensor(math.log(_K_CRH)))
        self.log_k_acth = nn.Parameter(torch.tensor(math.log(_K_ACTH)))
        self.log_k_cort = nn.Parameter(torch.tensor(math.log(_K_CORT)))
        self._fb_raw = nn.Parameter(torch.tensor(math.log(math.expm1(_FB_AMP))))
        self._hypo_raw = nn.Parameter(torch.tensor(math.log(math.expm1(_HYPO_GAIN))))
        self._act_raw = nn.Parameter(torch.tensor(math.log(math.expm1(_ACT_GAIN))))
        self.adrenal = PublishedNumbers(ADRENAL)
        self.hpa_rhythm = PublishedNumbers(HPA_RHYTHM)
        self.stress_floors = PublishedNumbers(STRESS_FLOORS)
        self.norepinephrine = PublishedNumbers(NOREPINEPHRINE)
        self.salivary_cortisol = PublishedNumbers(SALIVARY_CORTISOL)
        self.cort_baseline_net = nn.Sequential(nn.Linear(embedding_dim, 1))
        with torch.no_grad():
            self.cort_baseline_net[0].weight.zero_()
            self.cort_baseline_net[0].bias.zero_()

    def cort_setpoint_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        return _CORT_B * torch.exp(
            _CORT_LOG_MAX * torch.tanh(self.cort_baseline_net(embedding).squeeze(-1)))

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        consts = {
            "cort_b": self.cort_setpoint_raw(embedding),
            "fb_amp": nn.functional.softplus(self._fb_raw),
            "k_crh": torch.exp(self.log_k_crh),
            "k_acth": torch.exp(self.log_k_acth),
            "k_cort": torch.exp(self.log_k_cort),
            "hypo_gain": nn.functional.softplus(self._hypo_raw),
            "act_gain": nn.functional.softplus(self._act_raw),
            **self.adrenal(),
            **self.hpa_rhythm(),
            **self.stress_floors(),
            **self.norepinephrine(),
            **self.salivary_cortisol(),
        }
        # The asymmetric HPA drive's rise length and the end of its decline.
        rise = torch.remainder(consts["hpa_peak_h"] - consts["hpa_rise_start_h"], 24.0)
        e_end = torch.exp(-(24.0 - rise) / consts["hpa_fall_tau_h"])
        consts["hpa_rise_len_h"], consts["hpa_fall_end"] = rise, e_end
        consts["hpa_fall_span"] = 1.0 - e_end
        consts["epi_floor"] = consts["epi_floor_frac"] * consts["epi_b"]
        return consts

    def drives(
        self,
        external: torch.Tensor,
        coupling: torch.Tensor,
        time_features: torch.Tensor,
        const: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """The circadian CRH target under sleep suppression, the sleep suppression itself,
        the activity drive and the protocol's share of sympathetic tone."""
        sw = external[..., 0]
        act = external[..., 1]
        sleep_depth = 1.0 - sw
        sleep_suppression = 1.0 - const["hpa_sleep_supp"] * sleep_depth
        hour = hour_from_time_features(time_features)
        return {
            # Wall-clock drive. The step reads the phase state and recomputes
            # this on hour − offset; at offset 0 the two are the same function.
            "crh_target_open_loop": _open_loop(hour, sleep_suppression, const),
            "hour": hour,
            "act_drive": const["act_gain"] * act,
            "sleep_suppression": sleep_suppression,
            "sns_drive": SNS_B + SNS_ACT * act - const["sns_sleep"] * sleep_depth,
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
        cort = raw_s[..., _CORTISOL_IDX]
        acth = raw_s[..., _ACTH_IDX]
        crh = raw_s[..., _CRH_IDX]
        sns = raw_s[..., _SNS_IDX]
        epi = raw_s[..., _EPI_IDX]
        ne = raw_s[..., _NE_IDX]
        g = (_GLUCOSE_CENTER + _GLUCOSE_SCALE * coupling[..., 0]).clamp(min=1.0)
        offset = _PHASE_CENTER + _PHASE_SCALE * coupling[..., _PHASE_COUPLING]
        hour = torch.remainder(drv["hour"] - offset, 24.0)

        fb = torch.tanh(torch.log((cort.clamp(min=0.05)) / const["cort_b"]))
        fb = torch.relu(fb)
        crh_target = _open_loop(hour, drv["sleep_suppression"], const) * (1.0 - const["fb_amp"] * fb)
        hypo = const["hypo_gain"] * torch.relu(const["hypo_cort"] - g)

        d_crh = const["k_crh"] * (crh_target - crh) + hypo + drv["act_drive"]
        d_acth = const["k_acth"] * (_ACTH_PER_CRH * crh - acth)
        cort_target = (const["cort_per_acth"] * acth.clamp(min=0.0)).clamp(min=0.5)
        d_cort = const["k_cort"] * (cort_target - cort)
        sns_target = _sns_target(drv["sns_drive"], g, const)
        d_sns = const["k_sns"] * (sns_target - sns)
        d_epi = const["k_epi"] * (_epi_target(sns, const) - epi)
        d_ne = const["k_ne"] * (_ne_target(sns, const) - ne)
        return torch.stack([d_cort, d_acth, d_crh, d_sns, d_epi, d_ne], dim=-1)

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
        cort = self.raw_state(state)[..., _CORTISOL_IDX]
        return rate, {"salivary_cortisol": _salivary_cortisol_nmol_l(cort, const)}
