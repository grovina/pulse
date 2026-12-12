"""
Metabolic / Energy module.

Blood chemistry homeostasis: glucose, insulin, glucagon, FFA, BHB, lactate,
hepatic glucose output, the two glycogen pools, mitochondrial capacity and the
remote-insulin latent. Mass-action kinetics where the state IS a species in
equilibrium; explicit structural forms where it is not (glucose, the pools,
hepatic output, insulin, insulin action — the PRD's "relaxation (c)"). Receives nutrient
appearance from Gut, cortisol, epinephrine and sleep debt from the other
modules, and GLP-1 and GIP from Appetite. Lipid appearance is an FFA
source. Duodenal protein is an insulin source and a glucagon source.

ITER 97 — Gb IS A DERIVED FIXED POINT, AND THE CARBON BUDGET CLOSES IN ONE UNIT
(review 2026-09-04, items 2.2, 2.6, 3.3, 3.4, 3.10, 3.11; mirrors the teacher's
iter-97 ``glucose_fluxes`` / ``resolve_derived_params``).

What was wrong, measured on the iter-96 artifact: glycogen was a shadow pool
(synthesis took ``relu(appearance)`` without debiting glucose; breakdown reached
blood only by moving the setpoint), muscle glycogen was spent at rest (400 ->
184 g in a resting fast), every glucose gate was a POPULATION threshold while
the setpoints were per patient (Gb = 120 fasted with insulin 23.75; Gb = 75 to
54 mg/dL), ``-(Sg + X)(G - Gb)`` made insulin action a glucose SOURCE below the
setpoint, ``mitochondrial_capacity`` fed all 11 heads, and BHB had no substrate
term. And once the units became mass-conserving, a restoring term
``-Sg(G - Gb_fasted)`` plus an absolute hepatic source could not have Gb as a
fixed point at all: the standing glycogenolysis credit had no counterpart at
rest and glucose sat at Gb + credit/Sg (Gb 75 -> 87.6).

The balance now, in ONE unit (mg/dL of the patient's glucose space per minute;
grams for the pools via ``mg = 1000/(mass·VG_DL_PER_KG)``). The gut kernel
emits appearance in the 70 kg reference space; grams are recovered with the
population ``MG_DL_PER_G``, then converted into this patient's mg/dL:

    dG    = app·f_plasma                          meal appearance not stored
            + glyco + gng_released                 hepatic release (two fluxes, below)
            − k_ii·G − X·G − uptake_ex             obligatory, insulin-dependent, exercise
    dLGly = f_liver·app_g + gng_divert/mg − glyco/mg
    f_liver = 0.30·(0.5 + 0.5·ins_drive)·fill      direct pathway, not a head
    gng_divert = gng · ins_drive^0.25               indirect pathway, insulin above basal
    gng_released = gng − gng_divert                 what actually reaches plasma
    ins_drive = relu(I − Ib) / (relu(I − Ib) + Ib)
    dMGly = f_muscle·app_g + store·relu(X·G)/mg − brk_M
    dHep  = k·((glyco + gng_released)·VG_DL_PER_KG − Hep)  a lagged mg/kg/min readout

    EGP_b   = k_ii · Gb_emb                          per patient (basal EGP scales with Gb)
    GNG_b   = f_gng·EGP_typical + relu(EGP_b − EGP_typical)
    GNG_b   = min(GNG_b, 0.85·EGP_b)                 glycogenolysis stays ≥ 15% of EGP
    glyco_b = EGP_b − GNG_b                          the deficit is glycogenolytic
    glyco   = glyco_b · (LGly/LGly_b) · g_ins_glyco · g_gn · g_G
    gng     = GNG_b · g_cort·√g_gn·g_ffa·g_ins_gng·g_G

``k_ii`` (obligatory uptake per mg/dL) and ``f_gng`` are the teacher's
population constants. ``k_ii = 2 / (VG_DL_PER_KG · 95)`` is the uptake that
puts a typical person at 2 mg/kg/min. ``f_gng`` is one half of that typical
output (Landau's post-absorptive share), which is the teacher's share at
Gb 95. On the iter-107
weights both had walked, uptake from 0.0114 to 0.0083 per minute and the
share from 0.50 to 0.37. Uptake cancels at the glucose fixed point, so the
loss does not defend it, and the smaller turnover is fewer grams of
glycogenolysis per hour. The share then fell to keep a fed night spending
liver, which drops a long fast through 60 mg/dL. Restoring both on those
frozen weights returns the fed night to the teacher and the 48 h fast to
69.9 mg/dL, with both basals above 60.

Every structural gate is normalized to exactly 1 at the patient's basal
state (``g_ins`` at I = Ib, ``g_gn`` at Gn = Gnb, ``g_cort`` at Cort_b, ``g_ffa``
at FFA_b, ``g_G`` at G ≤ Gb), so at the fasted reference ``dG = EGP_b − k_ii·Gb
= 0`` exactly: Gb is the fixed point, not an attractor. The liver head's
breakdown output and the hepatic head's production output do not multiply
these fluxes. A learned gain there cancelled the first-order pool on the
iter-104 weights: the same checkpoint with those gains at 1 holds a 48 h fast.
Liver storage is the same kind of constant. The direct pathway takes 30 % of
appearance, half of it before insulin rises (the portal signal; Taylor 1996
lands near 19 % once insulin is averaged in). While insulin is above basal the
indirect pathway books gluconeogenic carbon into glycogen instead of blood
(Katz & McGarry 1984; the teacher's ``ins_drive^0.25``). At I ≤ Ib that share
is zero, so the fasted fixed point is unchanged. On the iter-106 weights the
store logit had gone to zero: a day of meals synthesized 0 g and glycogenolysis
removed 61 g, and the second morning was a fast.
The fasting fall emerges from pool depletion — glycogenolysis is first order
in ``LGly``, so EGP falls toward gluconeogenesis alone and glucose settles
where obligatory uptake balances it (item 3.3). ``GNG_b`` is ``f_gng`` of the
population-typical output for a person at or below it, so that floor does not
fall with a low Gb, and the excess above the typical output is gluconeogenic,
so a high Gb carries a higher floor. At Gb 95 the split is half and half.
``Gb_fasted``, the drop and the floor are gone.

Carbon: ``d(G/mg) + dLGly + dMGly = app_g − brk_M − (k_ii·G + X·G +
uptake_ex − gng − store·relu(X·G))/mg`` identically. A heavier person
converts a gram of carbohydrate into fewer mg/dL. There is no ``ra`` factor:
A10 deleted it, so ``app_g`` is the gut kernel's bioavailable mass and nothing
rescales it on the way in (the A10 note among the constants below says why).

A11: ``hepatic_output`` is the two fluxes that REACH PLASMA — glycogenolysis
plus ``gng_released`` — not ``glyco + gng``. The diverted gluconeogenic carbon
is on the liver-glycogen ledger, and the HGO cohort's Rizza-1981 / Basu-2000
tracer EGP does not count it. At the fasted reference ``ins_drive = 0``, so the
basal readout is unchanged.

``Ib = 10·exp(±0.9·tanh(head))`` is a zero-init per-patient head, and since A1
so is ``Gb = 95·exp(±0.45·tanh(head))`` — both decoded in the lognormal family
the teacher draws them from, so zero is the median person and the population
mean sits above it (PLAN §1).

B1 (PLAN §3) — THE INSULIN-SENSITIVITY FAMILY IS PER PERSON, AND MUSCLE IS NOT
LIVER. Five quantities now decode from the embedding as
``population_scalar · exp(L·tanh(head))`` with a zero-init head, the same
lognormal family as Gb and Ib and for the same reason — the teacher DRAWS all
five lognormally, so a zero-mean code must decode to the MEDIAN and the
population mean must sit above it, which Jensen gives for free and an additive
decode cannot give at all:

    si            peripheral (muscle) Si   teacher Si               σ0.5   L 1.25
    hep_ins_k     hepatic gate IC50        teacher glyc_ins_K       σ0.25  L 0.75
    gamma         β-cell gain              teacher gamma            σ0.3   L 0.75
    k_ins         insulin clearance        teacher n                σ0.3   L 0.75
    act_ins_sens  exercise sensitisation   teacher act_insulin_sens σ0.3   L 0.75

L is 2.5σ of the teacher's own draw, except the hepatic gate's 3σ, which covers
its clip ([12, 50] around 25) end to end. Measured over 4,000
``randomize_params`` draws the teacher's ±2σ log-ratios are Si [−1.00, +0.98],
glyc_ins_K [−0.49, +0.50], gamma [−0.61, +0.60], n [−0.60, +0.60] and
act_insulin_sens [−0.59, +0.60] against the reachable ±1.25 / ±0.75, so no
sampled patient sits on a bound. A zero embedding decodes to the population
scalar exactly, so the cold start is bit-identical to iter 109.

This is the item the plan is about. The PRD's own example of individual
variation is "exact insulin sensitivity", and through iter 109 all four of the
student's copies were ONE population scalar. Measured over 150 sampled teacher
patients after a 75 g mixed meal, incremental AUC over the 240 min after the
meal: corr(log Si, glucose iAUC) = −0.48, i.e. Si alone explains 22.5 % of
between-person glucose iAUC and 20.7 % of insulin iAUC, and the bottom-vs-top Si
decile is 6114 vs 3215 = 1.90× on glucose and 6491 vs 2990 = 2.17× on insulin.
(PLAN's headline 34 % / 31 % is the same quantity measured on TOTAL post-meal
AUC — corr −0.58, R² 33.8 % — which also carries the fasting level, and Gb loads
+0.50 on the same insulin-resistance latent that Si loads −0.70 on, so part of
that share is Gb. The direction, the decile ratio and the conclusion are
unchanged: it is the largest single axis by a wide margin.) The student could
imitate that only through meal amplitude, so glucose and insulin both moved for
the wrong reason, and no insulin-sensitising intervention (training, metformin,
weight loss, sleep) had a lever to act on. It now realizes 1.77× between those
same two Si deciles, against 1.81× on the teacher's own pure-Si sweep.

Muscle and liver are SEPARATE quantities, not one "insulin sensitivity": ``si``
multiplies ``xa`` into ``uptake_id`` (peripheral disposal) while the hepatic
factor moves the IC50 of both hepatic gates (``g_ins_glyco``, ``g_ins_gng``).
Donga 2010's clamp after sleep restriction is peripheral −29 % with hepatic
essentially unchanged, which is not expressible at all if the two are one
number — PLAN §3 records that as the reason the carve is exactly here, and C3's
sleep debt is the consumer. ONE factor moves BOTH hepatic gates: the teacher
varies only ``glyc_ins_K`` (``gng_ins_K`` is 80 for every patient), so a second
per-person decode on the GNG gate would be a head no ground truth can reach —
the iter-109 glucagon-basal failure mode — whereas one liver with one insulin
sensitivity costs one degree of freedom that ``glyc_ins_k`` supervises.

``act_ins_sens`` is not a re-parameterization: the teacher's ``si_effective =
Si·(1 + act_insulin_sens·act)`` had NO counterpart here, so acute exercise
reached glucose only through the insulin-INDEPENDENT ``exercise_uptake`` and did
not sensitise insulin action at all. It enters where the teacher puts it, INSIDE
the remote-insulin lag (``xa_rate``), not at the uptake site: the teacher's tape
writes ``insulin_action`` as ``X/(Si·10)``, which is exactly this product with
Si divided out, and ``cold_model_distillation_signal`` scores the student's
column against it — a gain applied after the lag would leave the student short
by ``(1 + act_ins_sens·act)`` for every minute of every bout, and would
sensitise instantly where the teacher ramps with τ = 1/p2 = 50 min. At the
median 0.3 a moderate bout (act 0.5) raises insulin-dependent uptake 15 % and a
maximal one 30 %.

All five are supervised against the teacher's own draw by
``SetpointSupervisionSignal`` (PLAN A4), in log-ratio-to-default units; without
that they would be five free per-person heads, which is the disease PLAN is
about.
Insulin is not mass-action. A learned basal × Hill could sit above Ib in a
fast (iter 100: 48 h ended at 12.2 µU/mL against the teacher's 3.8). The
rate is the teacher's restoring law:

    effective_Ib = Ib · max((min(G, Gb)/Gb)^5, 0.25)
    dPot         = −k_pot · (Pot − relu(G − Gb))
    stim         = (1 − w) · relu(G − Gb) + w · Pot
    dI           = −k_ins · (I − effective_Ib) + γ · mod · stim · incretin

``k_pot`` is 0.025 and ``w`` is 0.3, the teacher's constants (τ = 40 min,
Toffolo & Cobelli). At a constant glucose, Pot sits at relu(G − Gb) and
stim collapses to that same value, so the steady secretion is unchanged.
While glucose is falling, Pot is still the glucose of the previous half
hour and secretion stays up. GSIR is identically 0 at G ≤ Gb with Pot at 0;
fasting insulin is attracted to the glucose-gated basal, not a learned floor. ``k_ins`` and ``γ`` are per-person
about a population scalar (centre 0.15 / 0.05, the teacher's ``n`` / ``gamma``;
B1 above); ``mod`` is a learned state-dependent gain. The thresholds that leaked (glycogen catabolic
gates) are DELETED, not clamped: muscle breakdown is ``relu(act − 0.10)``,
liver breakdown is the insulin gate above. ``mitochondrial_capacity`` has
ONE role — a scale on the clearance of lactate — and no other
head sees it. ``insulin_action`` is lagged ``(1 + act_ins_sens·act)·(I − Ib)/10``,
signed; it is not a concentration, so ``raw_state`` does not floor it at 0. The
only bound on how negative it can drive glucose is
``x_eff = max(Si·X, −0.05·k_ii)``.
BHB is the teacher's ketogenesis, not a mass-action head plus a rectifier
on FFA excess (iter 101: insulin tracked the 48 h teacher at 3.15 vs 3.83
and BHB still ended at 0.23 vs 3.14):

    ketogenesis = k_keto · FFA / (1 + I/IC50) · (1 + 13 · relu(1 − LGly/(KT·LGly_b)))   KT = 0.7
    k_bhb       = (k_keto · FFA_b / (1 + Ib/IC50)) / BHB_b
    dBHB        = ketogenesis − k_bhb · BHB

``k_bhb`` is derived so BHB_b is the fed fixed point. Sub-basal insulin
raises production; an empty liver multiplies it by 14. ``k_keto`` and
``IC50`` are population scalars (init 0.005 / 15, the teacher's
``keto_max`` / ``IC50_keto``). The glycogen gain is a constant.

FFA is the teacher's lipolysis, not a gated peak on ``I − Ib`` (iter 102:
k_keto unmoved, 48 h BHB 1.24 vs 3.14, and FFA crashed to 0.14 at 16 h
while insulin was already 5.7 matching the teacher):

    lip_max   = FFA_b · k_ffa · (1 + Ib/IC50)
    lipolysis = lip_max / (1 + I/IC50)
    dFFA      = lipolysis − k_ffa · FFA + 0.01 · Ra_fat

``lip_max`` is derived so FFA_b is the fed fixed point, and ``k_ffa``
cancels at every equilibrium. It is the teacher's clearance, 0.20
(τ ≈ 5 min; Eaton 1969), not a parameter: a free copy walked from 0.20
to 0.038 and the sealed fast was unchanged when it was forced back.
``IC50`` stays a population scalar (init 5 µU/mL) — adipose
antilipolysis is the most insulin-sensitive action in the body.
Sub-basal insulin raises FFA; the gated peak could not be stopped from
crashing it.

Glucagon is the teacher's alpha-cell law, not a gated peak on
``(G − Gb)/30`` (iter 102 graft: at 16 h glucose was already 84 and
insulin 6.4, and glucagon sat at 54 against a basal of 65 — the peak
turns off whenever glucose returns to Gb, so insulin below basal cannot
keep the alpha cell on):

    stim = α · relu(Gb − G) / Gb
    supp = β · (I − Ib) / (Ib + 10)
    dGn  = −k_gn · (Gn − Gnb − span · epi_drive) + stim − supp + 0.02 · Ra_protein

At G = Gb and I = Ib both extras are zero, so Gnb is the fed fixed
point with nothing left to derive. Gnb is the marker's typical, 70 pg/mL,
not a head. The hepatic gates are centered on whatever basal the patient
declares, so a free head moves only the glucagon level. On the iter-108
weights that head took the prior person from 70 to 98, and the fed-day
trace sat near 101 against the teacher's 73, while liver, ketones and
glucose were unchanged when the head was put back at zero. ``α`` is
the teacher's 3.5, not a parameter. A free copy walked 3.5 → 0.31, and
on the iter-109 weights the 48 h rise was 8 pg/mL against a bar of 10.
Forcing 3.5 leaves a fed day where it is, because the stimulus is zero
while glucose sits on its basal, and lifts the fast to glucagon 99 and
glucose 71. ``k_gn`` and ``β`` stay population scalars (init 0.03 /
0.4). ``β`` stays positive, so the sign lives in ``(I − Ib)``: insulin
below basal disinhibits the alpha cell even when glucose is back at Gb.
"""

import math
from typing import Mapping

import torch
import torch.nn as nn

from .base import PhysiologyModule
from ..bile import ABSORPTION, fat_bile_factor_t
from ..circadian import (
    HEPATIC_K, LIPOLYSIS_K, PERIPHERAL_K,
    lipolysis_scale_t, peripheral_factor_t, retain_basal_t,
)
from ..correction import Correction, apply_correction, corrected_mass_action
from ..incretin import (
    INSULIN_SETPOINT_SCALE, ISLET, glp1_glucagon_rate_t, glucagon_from_protein_t,
    nutrient_glucagon_rate_t, nutrient_insulin_rate_t,
    INC_GLU_THRESHOLD, INC_GLU_WIDTH, incretin_at_glucose_t, incretin_factor_t,
)
from ..published import Published, PublishedNumbers
from ..sympathoadrenal import (
    EPINEPHRINE_ACTION, EXERCISE_UPTAKE_K, HEP_EPI_GAIN, LIP_EPI_GAIN,
)
from ..renal import KIDNEY, clearance_t, excretion_mg_per_min_t, urinary_rate_t
from ..expenditure import (
    GAS, KCAL_CARB, KCAL_FAT, KCAL_PER_G_GLYCOGEN, KCAL_PER_KG_FAT, KCAL_PROT, THERMIC,
    WEIR_VCO2, WEIR_VO2, frequency_rise_t, frequency_span_t, meal_gas_t, work_gas_t,
)
from ..types import (
    BODY_MASS_KG, GUT_OUTPUT_DIM, MARKER_INDEX, MG_DL_PER_G, MODULE_COUPLING_CHANNELS,
    MODULE_MARKER_INDICES, NORM_CENTER, NORM_SCALE, OBSERVABLES, VG_DL_PER_KG,
)

_GLUCOSE_NORM_SCALE = NORM_SCALE[MARKER_INDEX["glucose"]]
_GLUCOSE_CENTER = NORM_CENTER[MARKER_INDEX["glucose"]]
_INSULIN_NORM_SCALE = NORM_SCALE[MARKER_INDEX["insulin"]]
_INSULIN_CENTER = NORM_CENTER[MARKER_INDEX["insulin"]]
_CORT_NORM_SCALE = NORM_SCALE[MARKER_INDEX["cortisol"]]
_CORT_CENTER = NORM_CENTER[MARKER_INDEX["cortisol"]]
_GN_CENTER = NORM_CENTER[MARKER_INDEX["glucagon"]]
_GN_SCALE = NORM_SCALE[MARKER_INDEX["glucagon"]]
_FFA_CENTER = NORM_CENTER[MARKER_INDEX["ffa"]]
_FFA_SCALE = NORM_SCALE[MARKER_INDEX["ffa"]]
_GLP1_CENTER = NORM_CENTER[MARKER_INDEX["glp1"]]
_GLP1_SCALE = NORM_SCALE[MARKER_INDEX["glp1"]]
_EPI_CENTER = NORM_CENTER[MARKER_INDEX["epinephrine"]]
_EPI_SCALE = NORM_SCALE[MARKER_INDEX["epinephrine"]]

# Coupling: gut(4) + cortisol + glp1 + epinephrine, from MODULE_COUPLING_CHANNELS.
_N_COUPLING = len(MODULE_COUPLING_CHANNELS["metabolic"])

# External inputs: activity (1) + sleep_wake (1) = 2
_N_EXTERNAL = 2
_PROTOCOL_INPUTS = (
    "activity", "sleep_wake", "sglt2", "glucose_infusion", "glucose_clamp", "insulin_clamp",
    "bile_fistula",
)
# Inputs that reach the rate through ``drives`` only; the learned heads never see them.
_DRIVE_ONLY_INPUTS = (
    "sglt2", "glucose_infusion", "glucose_clamp", "insulin_clamp", "bile_fistula",
)

# Closed-loop glucose clamp: infusion = relu(Kp · (target − G)), in mg/dL/min of this
# patient's glucose space. Kp is 1/min, so one Euler minute closes the whole gap
# the other fluxes leave and the held glucose sits at the target to within the net
# uptake it must offset divided by Kp. Euler-stable for dt·Kp < 2.
GLUCOSE_CLAMP_KP: float = 1.0


def clamp_infusion_t(
    glucose: torch.Tensor, target: torch.Tensor, active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Proportional clamp infusion (mg/dL/min). A target of 0 or below is no clamp.
    ``active`` is ``(target > 0)`` as a float, for a caller that has it already."""
    if active is None:
        active = (target > 0.0).to(glucose.dtype)
    return torch.relu(GLUCOSE_CLAMP_KP * (target - glucose)) * active


def insulin_clamp_infusion_t(
    target: torch.Tensor, basal: torch.Tensor, k_ins: torch.Tensor,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """The insulin arm of a clamp (µU/mL/min). A target of 0 or below is no clamp.

    A hyperinsulinaemic clamp runs insulin at a CONSTANT rate, so this is a constant
    and not a second proportional controller: ``k_ins·(target − Ib)`` is exactly the
    rate whose fixed point against the person's own clearance is     ``target`` (``basal`` is the setpoint the clearance restores toward). The paper
    reports the plateau it reached, and the plateau is what the protocol declares.
    Glucose-stimulated release adds to it, and is zero at or below the person's Gb —
    which is where a euglycaemic clamp holds glucose. ``active`` is ``(target > 0)`` as a
    float, for a caller that has it already.
    """
    if active is None:
        active = (target > 0.0).to(target.dtype)
    return k_ins * torch.relu(target - basal) * active

# Species order matches MODULE_MARKER_INDICES["metabolic"]:
# 0: glucose, 1: insulin, 2: glucagon, 3: ffa, 4: bhb, 5: lactate,
# 6: hepatic_output, 7: liver_glycogen, 8: muscle_glycogen,
# 9: mitochondrial_capacity, 10: insulin_action, 11: fat_mass,
# 12: insulin_potentiator, 13: c_peptide, 14: chylomicron_tg,
# 15: triglycerides, 16: beta_rrp.
_TYPICALS = [
    95.0, 10.0, 70.0, 0.5, 0.1, 1.0, 2.0, 100.0, 400.0, 1.0, 0.0, 18.0,
    0.0, 500.0, 0.0, 1.1, 1.0, 0.07,
]
# NORM_SCALE per species, in the same order, so the module can rebuild the RAW
# concentration for the mass-action consumption term (iter 95).
_NORM_SCALES = [NORM_SCALE[i] for i in MODULE_MARKER_INDICES["metabolic"]]
# cons_scale = 1/τ in the mass-action rate equation (glycogen and glucose no longer use
# theirs — they have explicit flux forms — but the slots keep the protocol uniform).
_CONS_SCALES = [
    0.02, 0.1, 0.03, 0.04, 0.03, 0.02, 0.04, 7e-4, 3.3e-5, 2.5e-5, 0.02,
    0.0, 0.0, 0.03, 0.011, 0.08, 0.05, 0.035,
]

_GLUCOSE_IDX = 0
_INSULIN_IDX = 1
_GLUCAGON_IDX = 2
_FFA_IDX = 3
_BHB_IDX = 4
_LACTATE_IDX = 5
_HEPATIC_IDX = 6
_LIVER_GLYCOGEN_IDX = 7
_MUSCLE_GLYCOGEN_IDX = 8
_MITO_IDX = 9
_INSULIN_ACTION_IDX = 10
_FAT_MASS_IDX = 11
_POT_IDX = 12
_C_PEPTIDE_IDX = 13
_CHYLO_IDX = 14
_TG_IDX = 15
_RRP_IDX = 16
_GLYCEROL_IDX = 17
_N_SPECIES = 18
_PMOL_PER_UU_ML = 6.0          # SI/IUPAC insulin conversion: 1 µU/mL = 6.0 pmol/L
_MMOL_PER_G_TG = 1000.0 / 885.43  # triolein molar mass 885.43 g/mol -> mmol per gram
# Teacher PatientParams.k_pot / ins_phase2_frac. Population constants: a learned
# w without the 120-minute insulin anchor walks the first-phase gain instead.
_K_POT = 0.025
_PHASE2_FRAC = 0.3
# Absorbed protein plus fat (g/min) at which a meal halves the muscle share of its
# glucose: a mixed meal sends less of it to muscle glycogen than a plain drink.
_MEAL_GATE_NUT = 0.025

# Index of the gut glucose-appearance channel within the `coupling` tensor.
_GUT_GLUCOSE_COUPLING_IDX = 0
# cortisol is metabolic coupling[GUT_OUTPUT_DIM]; activity is external[0].
_CORTISOL_COUPLING_IDX = GUT_OUTPUT_DIM
_GLP1_COUPLING_IDX = GUT_OUTPUT_DIM + 1
_EPI_COUPLING_IDX = GUT_OUTPUT_DIM + 2
_DEBT_COUPLING_IDX = GUT_OUTPUT_DIM + 3
_GIP_COUPLING_IDX = GUT_OUTPUT_DIM + 4
_DUO_PROT_COUPLING_IDX = GUT_OUTPUT_DIM + 5
_INT_BILE_COUPLING_IDX = GUT_OUTPUT_DIM + 6
_DEBT_CENTER = NORM_CENTER[MARKER_INDEX["sleep_debt"]]
_DEBT_SCALE = NORM_SCALE[MARKER_INDEX["sleep_debt"]]
_GIP_CENTER = NORM_CENTER[MARKER_INDEX["gip"]]
_GIP_SCALE = NORM_SCALE[MARKER_INDEX["gip"]]
_INT_BILE_CENTER = NORM_CENTER[MARKER_INDEX["intestinal_bile"]]
_INT_BILE_SCALE = NORM_SCALE[MARKER_INDEX["intestinal_bile"]]
_LIPID_COUPLING_IDX = 1
_AMINO_COUPLING_IDX = 2
_ACTIVITY_EXTERNAL_IDX = 0
_SLEEP_EXTERNAL_IDX = 1
_SGLT2_EXTERNAL_IDX = 2
_GLU_INF_EXTERNAL_IDX = 3
_GLU_CLAMP_EXTERNAL_IDX = 4
_INS_CLAMP_EXTERNAL_IDX = 5
_BILE_FISTULA_EXTERNAL_IDX = 6

# Lag rate p2 = 1/τ for insulin action, bounded so τ ∈ [4, 100] min (teacher p2 = 0.02,
# τ = 50 min). Floored so the state can't freeze; capped so it can't collapse to the
# old instantaneous behaviour. Euler-stable (p2·dt ≤ 0.25 ≪ 2).
_P2_MIN = 0.01
_P2_RANGE = 0.24
_P2_INIT = 0.02  # teacher full_body.py PatientParams.p2
# A1 (PLAN §1/§3) — Gb IS DECODED IN LOG SPACE, like Ib above and for the same
# reason: the teacher DRAWS it lognormally (`full_body.py`
# `clip(vary(p.Gb, 0.25, ir=0.50), 70, 130)`), and "the decoder family must
# match the generative family". The additive decode it replaces
# (`95 + 30·2.2·tanh`) has E[Gb] = 95 for a zero-mean code, i.e. the mean of a
# right-skewed population equal to its median — it cannot be right at both, and
# zero is defined to be the MEDIAN person (PLAN §2). `95·exp(L·tanh)` makes
# both true by Jensen with no loss term. L = 0.45 spans Gb ∈ [60.6, 148.9]
# mg/dL (z ∈ [−1.15, +1.80]), which covers the teacher's clipped [70, 130] with
# 9.4 mg/dL of margin below and 19.0 above. The old ±2.2 z reached [29, 161]:
# half of that span was glucose no living patient defends, and iter 96 had
# already had to clip the TEACHER at 70 for exactly that reason. The floor is
# 0.6 mg/dL above the 60 the benchmark's observed fasting glucose reaches, which
# is not a gap — Gb is the setpoint and a drawn-down liver settles BELOW it, at
# the absolute `gng/k_ii` floor that is the same for every Gb.
_GB_LOG_MAX = 0.45
# Iter 97: per-patient basal insulin in LOG space so it is positive by construction:
# Ib = 10·exp(±0.9·tanh) ∈ [4.1, 24.6] µU/mL — the teacher varies Ib with σ = 0.4
# lognormal loaded on insulin resistance, i.e. roughly this span at ±2σ.
_IB_LOG_MAX = 0.9
# A10 (PLAN §3): there is no `Ra` here any more. Through iter 109 meal amplitude
# carried THREE multiplying per-person gains — the gut kernel's `f_bio`, this
# module's `ra` (`log_ra` + `ra_baseline_net`, iter 80/88) and `1/V_G` via body
# mass — and glucose data identifies only their product (measured: scaling Ra and
# body mass together by 1.2 moves glucose 0.18 mg/dL, i.e. the pair is flat).
# The gain now lives once, as the gut kernel's bioavailable FRACTION, which is
# also the only one of the three that is bounded by a conservation law; V_G stays
# a known scale. `Ra_init = 0.8` moved into `GutModuleBase.F_BIO_INIT_FRACTION`,
# so the cold start is unchanged.

# Obligatory (insulin-independent) glucose uptake per mg/dL of glucose space —
# brain, blood cells, renal medulla. The teacher's uptake_ii: 2.0 mg/kg/min
# at Gb 95, so a typical person rests at the typical EGP of 2.0 mg/kg/min.
# The mode of a log-normal prior (teacher ``vary(uptake_ii, 0.06)``). A free
# copy with no prior walked 0.0114 → 0.0083, because the glucose fixed point
# cancels it. The prior is what holds an unidentified direction.
_K_II = 2.0 / (VG_DL_PER_KG * 95.0)
_K_II_LOG_SIGMA = 0.06
# Si: RAW per-minute per normalized-insulin-unit; X = Si·Xa with Xa the lagged
# signed (I − Ib)/10. Band brackets the Bergman literature range with margin —
# the band bounds the POPULATION centre; B1's per-person factor multiplies it.
_SI_MIN = 0.0005
_SI_RANGE = 0.0195
_SI_INIT = 0.004  # = 10 × teacher Si (insulin normalization)
# Exercise uptake, mg/dL/min per unit activity per mg/dL. The teacher's
# coefficient. The range reaches four times that.
_KEX_MIN, _KEX_RANGE, _KEX_INIT = 0.0, 0.06, EXERCISE_UPTAKE_K
# Gluconeogenic fraction of the population-typical EGP. Landau 1996: about
# half after an overnight fast. The fasting trajectory is what holds it;
# there is no prior pulling it back to this init.
_F_GNG = 0.5
# Teacher ``_F_GNG_MAX``: glycogenolysis keeps a basal outflow, so the pool
# stays first-order in its own level. Binds only below the student's reachable
# Gb (the log decode floors near 61 mg/dL; the cap binds near 56 at f_gng 0.5).
_GNG_SHARE_CAP = 0.85


def basal_hepatic_split(
    egp_b: torch.Tensor, f_gng: torch.Tensor | float = _F_GNG,
    gng_share_cap: torch.Tensor | float = _GNG_SHARE_CAP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Basal ``(glycogenolysis, gluconeogenesis)`` in mg/dL/min.

    The teacher's ``resolve_derived_params`` split. ``EGP_typical`` is
    ``_K_II * 95`` (2 mg/kg/min). Gluconeogenesis takes ``f_gng`` of that
    typical output plus whatever this person's EGP has above it; glycogenolysis
    is the remainder and absorbs the deficit. The cap keeps glycogenolysis at
    least 15% of EGP (``gng_share_cap`` is that 85%, a learned number of the
    student; the default is its initial value). At the median person both fluxes
    are half of EGP.
    """
    typical = torch.as_tensor(_K_II * 95.0, dtype=egp_b.dtype, device=egp_b.device)
    gng = f_gng * typical + torch.relu(egp_b - typical)
    gng = torch.minimum(gng, gng_share_cap * egp_b)
    return egp_b - gng, gng
# Structural gate constants (teacher iter 97). K's are learnable (softplus, init here);
# the Hill exponents are shapes and stay fixed.
_GLYC_INS_K_INIT, _GLYC_INS_N = 25.0, 2.0     # glycogenolysis insulin gate
_GNG_INS_K_INIT, _GNG_INS_N = 80.0, 1.0       # gluconeogenesis insulin gate
_HGO_GN_N = 2.0                               # glucagon Hill exponent on hepatic output
_GNG_CORT_AMP = 0.2                           # ±20 % GNG per e-fold of cortisol
_GNG_FFA_EXP = 0.2                            # (FFA/FFA_b)^0.2 substrate push on GNG
_HEP_AUTOREG_M = 0.6                          # (Gb/G)^m suppression above Gb, one-sided
# Withdrawable share of obligatory uptake at sub-basal insulin (teacher 0.05; Landau
# 1996). Floors signed X so remote insulin cannot reverse obligatory (brain) uptake.
_INS_DEP_BASAL_FRAC = 0.05
_ID_STORE_FRAC = 0.25
_LAC_GLYCO_GAIN = 0.02
_LIPID_UNITS_PER_G = 3.0
# Gluconeogenic carbon of absorbed protein, as grams of glucose released into plasma
# per gram of protein leaving the stomach. Without it 50 g of protein alone took
# glucose from 92 to 53 mg/dL (insulin and glucagon up, hepatic output flat) where
# Westphal 1990 and Oberoi 2022 saw none. Jungas, Halperin, Brosnan 1992 (Physiol
# Rev 72:419): most of the carbon of absorbed amino acids can leave the liver as
# glucose; Nuttall 1984 and Westphal 1990 measure it as a flat glucose over 4 to 5 h.
_AA_GLUCOSE_FRAC = 0.4
# Teacher full_body.py: dFFA += 0.01 * Ra_fat. Protein reaches glucagon and
# insulin through duodenal grams (pulse.incretin), not through this appearance.
_FFA_FROM_LIPID = 0.01
_K_MITO = 1.0 / (14.0 * 1440.0)
_MITO_TRAIN_GAIN = 2.0e-5
_MITO_LOG_MAX = 0.4
# Body mass: 70·exp(±0.45·tanh) ∈ [44.6, 109.8] kg. A4/B1 — 0.25 reached only
# [54.5, 89.9], and the teacher clips mass at [52, 110] with 1.7 % of 4,000 draws
# ABOVE 89.9 (max 110.0): those patients sat on a saturated tanh, where the head has
# no gradient and the decoded mass is simply wrong. 0.45 leaves 0.025 % outside.
# Widening it is only safe now: A10 deleted the `Ra` gain mass was confounded with
# (×1.2 on both moved glucose 0.18 mg/dL, i.e. the pair was flat), and this iteration
# supervises mass against the teacher's own kg, so the span is identified rather than
# free. Zero still decodes to 70 kg, so no default person moves.
_MASS_LOG_MAX = 0.45
_FFA_LOG_MAX = 0.5
# Fasting insulin: the teacher's restoring law (Polonsky 1988; PatientParams.n / gamma /
# fast_ins_exp / fast_ins_floor). Not a learned Hill on a mass-action basal.
_FAST_INS_EXP = 5.0
_FAST_INS_FLOOR = 0.25
_K_INS_INIT = 0.15
_GAMMA_INIT = 0.05
# B1 (PLAN §3) — the per-person log HALF-WIDTHS of the insulin-sensitivity family.
# Each decode is `population_scalar · exp(L·tanh(head))`, so the reachable factor is
# [e^−L, e^+L] about whatever the scalar holds and the zero code decodes to the
# scalar exactly. L = 2.5σ of the teacher's own draw; realized σ(log) over 4,000
# `randomize_params` draws is 0.499 / 0.247 / 0.301 / 0.303 / 0.297 against the
# declared 0.5 / 0.25 / 0.3 / 0.3 / 0.3, and the teacher's ±2σ log-ratios measured
# on the same draws are:
#   si            L 1.25 → ×[0.287, 3.490]   [−1.00, +0.98]
#   hep_ins_k     L 0.75 → ×[0.472, 2.117]   [−0.49, +0.50] — 3σ, chosen so the span
#                   also covers the teacher's CLIP [12, 50] = [−0.73, +0.69] end to
#                   end: 0 of 4,000 draws is unreachable
#   gamma         L 0.75 → ×[0.472, 2.117]   [−0.61, +0.60]
#   k_ins         L 0.75 → ×[0.472, 2.117]   [−0.60, +0.60]
#   act_ins_sens  L 0.75 → ×[0.472, 2.117]   [−0.59, +0.60] — here the clip's FLOOR
#                   (0.1, i.e. −1.10 = 3.7σ) is below the span's 0.142, which bounds
#                   the 0.5 % of draws the clip's own lower tail produces
# so every span contains ±2σ with margin — the tightest is gamma's lower edge at 0.46σ
# (0.137 in log units), the loosest the hepatic gate's 1.0σ — and no sampled patient
# saturates a tanh. Wider is not free: the span IS the per-person authority, and PLAN
# §3's rule is that authority needs the evidence that identifies it
# (`SetpointSupervisionSignal`).
_SI_LOG_MAX = 1.25
_HEP_INS_K_LOG_MAX = 0.75
_GAMMA_LOG_MAX = 0.75
_K_INS_LOG_MAX = 0.75
_ACT_INS_SENS_LOG_MAX = 0.75
# Teacher `si_effective = Si·(1 + act_insulin_sens·act)` (full_body.py). The student
# had NO activity term on insulin action at all, so this population scalar is new
# rather than moved; 0.3 is the teacher's default (clip [0.1, 0.6], loading fit +0.35,
# i.e. exercise sensitisation is itself a trainable adaptation).
_ACT_INS_SENS_INIT = 0.3
# --- glycogen pools --------------------------------------------------------------------
_LIVER_GLY_CENTER = NORM_CENTER[MARKER_INDEX["liver_glycogen"]]      # 100 g
_MUSCLE_GLY_CENTER = NORM_CENTER[MARKER_INDEX["muscle_glycogen"]]    # 400 g
# Store capacity as a multiple of typical (supercompensation, Bergstrom & Hultman 1966 —
# a real ~20-40 % overshoot) and the WIDTH over which synthesis closes as the store nears
# capacity: `sigmoid((cap − pool)/width)` — 0.95 at typical, 0.5 at the cap.
_GLY_CAPACITY_FRAC = 1.3
_GLY_FILL_WIDTH_FRAC = 0.1
# Muscle breakdown availability: Michaelis in the pool, zero at zero by construction.
_MUSCLE_GLY_K = 150.0  # teacher glyc_K_M (g)
# Muscle breakdown flux scale (g/min per unit of the head's softplus drive, ≈0.7 at
# init): 3.0·0.7·0.73·relu(1 − 0.1) ≈ 1.4 g/min at a maximal bout, i.e. the −150 g / 2 h
# cohort target (teacher k = 3.5).
_MUSCLE_GLY_FLUX = 3.0
# Activity at or below this is rest for muscle glycogen: `relu(act − a_rest)` is zero by
# construction there (Coppack 1989; teacher act_rest_M). A CONSTANT, not a learned
# threshold — iter 96's S1 lesson is that a learnable threshold cannot be stopped from
# leaking (the previous gate learned its way to 40 % open at activity 0).
_MUSCLE_ACT_REST = 0.10
# Direct pathway into liver glycogen (teacher glyc_syn_frac_L). Half of the
# fraction is taken as absorption starts, before insulin has risen; the rest
# scales with ins_drive. Taylor 1996: 19 % of the meal by 5 h once that drive
# is averaged in. Muscle cold-start logit is its old 15 % share of the remainder.
_LIVER_DIRECT_FRAC = 0.30
_GNG_DIVERT_EXP = 0.25            # teacher gng_divert_exp
# x^0.25 is the teacher's shape and its derivative blows up at x = 0, which
# is exactly where a fast sits. x / (x + eps)^(1 − exp) matches it for any
# drive that is not tiny and is finite at zero.
_GNG_DIVERT_EPS = 1e-3
_MUSCLE_STORE_FRAC_INIT = 0.15
_PLASMA_FRAC_INIT = 1.0 - _LIVER_DIRECT_FRAC - _MUSCLE_STORE_FRAC_INIT

# --- ketogenesis -----------------------------------------------------------------------
# Teacher full_body.ketogenesis (Cahill 2006; iter 80/93/97). Production on
# FFA as a concentration, insulin in the denominator as a concentration (not a
# rectifier on I−Ib), times a linear liver-emptying gain. Clearance is
# derived so BHB_b is the fed fixed point — the same construction as EGP_b.
_K_KETO_INIT = 0.005          # teacher keto_max
_KETO_INS_SUPP_INIT = 15.0    # teacher IC50_keto
_KETO_GLYC_GAIN = 13.0        # teacher keto_glyc_gain
# The glycogen term starts only when the liver is below this fraction of its
# fed baseline. Starting at 1.0 gave 0.4-0.9 mM BHB at a 10-12 h fast; the
# corpus reads 0.05-0.30 mM there (dai-2024, dai-2022, bak-2018,
# rossmeislova-2024). Teacher: keto_glyc_thresh.
_KETO_GLYC_THRESH = 0.7
_RQ_INS_FASTED = 0.54
_RQ_INS_LOW = 0.2
_RQ_INS_HIGH = 0.014
_RQ_SHIFT_MAX = 0.12


def rq_fuel_shift_t(ins_over_ib: torch.Tensor, c: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Respiratory quotient shift from the fuel mix, zero at the 12 h fasted insulin.

    Insulin below that burns more fat (0.74 at 72 h: Bak 2018, Gillberg 2019); high
    insulin burns glucose (0.87 to 0.89 at the end of a clamp: Hoeg 2011). The four
    numbers are ``RQ_SHIFT``'s, read from ``c``; the piecewise form is fixed.
    """
    x = ins_over_ib - c["rq_ins_fasted"]
    return torch.where(
        x < 0, c["rq_slope_low"] * x, torch.minimum(c["rq_slope_high"] * x, c["rq_shift_max"]))
_BHB_CENTER = NORM_CENTER[MARKER_INDEX["bhb"]]  # teacher BHB_b / typical

# --- lipolysis -----------------------------------------------------------------
# Teacher full_body.dFFA (Nurjhan 1986; Jensen 1989; Eaton 1969; iter 93).
# lip_max is derived so FFA_b is the fed fixed point. Clearance cancels
# there, so the level does not identify it. The prior does: median is the
# teacher's 0.20 (τ = 5 min, half-time 3.5 min). Eaton 1969's 2–4 min
# half-time is a factor of two in the rate; the log-sigma is half of that.
_K_FFA = 0.20                 # teacher k_ffa (τ ≈ 5 min)
_K_FFA_LOG_SIGMA = 0.5 * math.log(2.0)
_LIP_IC50_INIT = 5.0          # teacher IC50_lip

# --- glucagon ----------------------------------------------------------------------
# Teacher full_body.dGn (Unger & Orci 1981; Marliss 1970). Restoring to the
# patient's Gnb, glucose below Gb stimulates, insulin signed about Ib
# suppresses. At G = Gb and I = Ib the two extras are zero, so Gnb is the
# fed fixed point. The insulin offset in the denominator is the teacher's
# constant (Ib + 10), not a learned scale.
_K_GN_INIT = 0.03             # teacher k_gn (τ ≈ 33 min)
_ALPHA_GN = 3.5               # teacher alpha_gn. A free copy walked 3.5 → 0.31.
_GN_INS_INIT = 0.4            # teacher coefficient on (I − Ib) / (Ib + 10)
_GN_INS_OFFSET = 10.0
# Glucagon basal. The marker typical is 70 pg/mL. Log-sigma is the teacher's
# ``vary(Gnb)`` default, the between-person spread, used here as the prior on
# the single population value. Not a per-person head: one of those walked the
# prior person from 70 to 98 while every gate, being centred on the person's
# own basal, stayed still.
_GN_LOG_SIGMA = 0.30

# Names a queue item can point at. The prior is the surface these citations land on.
POPULATION_PRIOR_NAMES = ("k_ii", "k_ffa", "gn_b")


# B1/A4 — the student's MEDIAN PERSON for every quantity `person_params` decodes, i.e.
# the value a zero embedding gets. `SetpointSupervisionSignal` compares the decode
# against the teacher's draw as a log-ratio to each side's own default, and this is the
# student's half of that frame: it is what makes `si` (per normalized insulin unit) and
# the teacher's `Si` (per µU/mL) the same quantity despite the 10× normalization.
PERSON_PARAM_CENTERS: dict[str, float] = {
    "body_mass_kg": BODY_MASS_KG,
    "si": _SI_INIT,
    "glyc_ins_k": _GLYC_INS_K_INIT,
    "gamma": _GAMMA_INIT,
    "k_ins": _K_INS_INIT,
    "act_insulin_sens": _ACT_INS_SENS_INIT,
}
# The log half-width of each decode above, for whoever needs to know what is reachable
# (the span tests, and a calibration that wants to know when a target is out of range).
PERSON_PARAM_LOG_MAX: dict[str, float] = {
    "body_mass_kg": _MASS_LOG_MAX,
    "si": _SI_LOG_MAX,
    "glyc_ins_k": _HEP_INS_K_LOG_MAX,
    "gamma": _GAMMA_LOG_MAX,
    "k_ins": _K_INS_LOG_MAX,
    "act_insulin_sens": _ACT_INS_SENS_LOG_MAX,
}


def _logit(p: float) -> float:
    """Inverse sigmoid — init a sigmoid-bounded parameter at a target value."""
    return math.log(p / (1.0 - p))


def _inverse_softplus(y: float) -> float:
    return math.log(math.expm1(y))


def _epi_drive(epi: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
    """Saturating excess of epinephrine above the level where its metabolic action
    starts. Zero below it; that level starts at the resting one."""
    excess = torch.relu(epi / c["epi_threshold"] - 1.0)
    return excess / (excess + c["epi_drive_k"])


def _ins_gate_basal(ib: torch.Tensor, k: torch.Tensor, n: float) -> torch.Tensor:
    """The gate's value at zero insulin, ``1 + (Ib/K)^n``: the person's, not the minute's."""
    return 1.0 + (ib / k) ** n


def _ins_gate(i: torch.Tensor, basal_gate: torch.Tensor, k: torch.Tensor, n: float) -> torch.Tensor:
    """IC50 suppression normalized at basal insulin: 1 at I = Ib, → 0 at high insulin,
    → 1 + (Ib/K)^n (``basal_gate``) as insulin falls to zero (signed, saturating).
    Teacher `_glyc_ins_gate`."""
    return basal_gate / (1.0 + (i / k) ** n)


def _hill_centred(
    x: torch.Tensor, x_b: float, n: float, correction: torch.Tensor | None = None,
) -> torch.Tensor:
    """2/(1 + (x_b/x)^n): 1 at basal, → 2 above, → 0 below. Teacher `_hill_centred`.

    ``correction`` replaces the exponent ``n`` with ``n·(1 + correction)``.
    Zero leaves the teacher's curve. At ``x = x_b`` the value is 1 for every
    correction, which is where basal hepatic output is defined.
    """
    ratio = x_b / x.clamp(min=1e-6)
    powered = ratio ** n
    if correction is not None:
        feature = n * torch.log(ratio.clamp(min=1e-12))
        powered = apply_correction(powered, correction, feature)
    return 2.0 / (1.0 + powered)


_LAC_B_INIT = 1.0
_K_LAC_INIT = 0.02
_LAC_THRESH_MIN, _LAC_THRESH_RANGE, _LAC_THRESH_INIT = 0.10, 0.70, 0.45
_LAC_ACT_GAIN_INIT = 0.7
_K_HEP_INIT = 0.04
_K_MUSCLE_BRK_INIT = 3.5

# --- hand-set numbers of the metabolic laws, learned from today's values ----------------
# PLAN section 2: each is a population parameter that starts at the value it was set to
# and has nothing pulling it back. ``study`` says where the value came from and which
# measurement would move it. The plain module constants above keep the initial values.
KETOGENESIS: dict[str, Published] = {
    "keto_glyc_thresh": Published(
        _KETO_GLYC_THRESH,
        "hand-set (teacher keto_glyc_thresh), lowered from 1.0 because a 10 to 12 h fast reads "
        "0.05 to 0.30 mM BHB (dai-2024, dai-2022, bak-2018, rossmeislova-2024); identified by "
        "BHB on 24 to 72 h fasts", fraction=True),
    "keto_glyc_gain": Published(
        _KETO_GLYC_GAIN,
        "hand-set (teacher keto_glyc_gain): the rise of ketogenesis as the liver empties; "
        "identified by BHB on 24 to 72 h fasts"),
}
RQ_SHIFT: dict[str, Published] = {
    "rq_ins_fasted": Published(
        _RQ_INS_FASTED,
        "hand-set (commit 2e5ee62): insulin over Ib at which the fuel mix is the 12 h fasted one; "
        "identified by RQ across a fast and a clamp"),
    "rq_slope_low": Published(
        _RQ_INS_LOW,
        "hand-set (commit 2e5ee62): RQ 0.74 at 72 h (Bak 2018, Gillberg 2019); identified by "
        "RQ on 24 to 72 h fasts"),
    "rq_slope_high": Published(
        _RQ_INS_HIGH,
        "hand-set (commit 2e5ee62): RQ 0.87 to 0.89 at the end of a clamp (Hoeg 2011); "
        "identified by RQ under a hyperinsulinaemic clamp"),
    "rq_shift_max": Published(
        _RQ_SHIFT_MAX,
        "hand-set (commit 2e5ee62): ceiling of the glucose-burning RQ shift; identified by RQ "
        "under a hyperinsulinaemic clamp"),
}
GLUCAGON_DRIVE: dict[str, Published] = {
    "alpha_gn": Published(
        _ALPHA_GN,
        "hand-set (teacher alpha_gn); a free copy once walked 3.5 to 0.31; identified by "
        "glucagon after insulin-induced or fasting hypoglycaemia"),
}
AMINO_CARBON: dict[str, Published] = {
    "aa_glucose_frac": Published(
        _AA_GLUCOSE_FRAC,
        "hand-set below the 57 % ceiling of Jungas, Halperin, Brosnan 1992; glucose stays flat "
        "over 4 to 5 h after protein alone (Nuttall 1984, Westphal 1990, Oberoi 2022); "
        "identified by glucose after a protein-only meal", fraction=True),
}
GLYCOGEN_ROUTING: dict[str, Published] = {
    "liver_direct_frac": Published(
        _LIVER_DIRECT_FRAC,
        "hand-set (teacher glyc_syn_frac_L); Taylor 1996: 19 % of a meal in liver glycogen by "
        "5 h; identified by liver glycogen after a mixed meal", fraction=True),
    "liver_direct_early": Published(
        0.5,
        "hand-set literal: the share of the direct liver pathway open as absorption starts, "
        "before insulin has risen; identified by liver glycogen after a meal", fraction=True),
    "gng_divert_exp": Published(
        _GNG_DIVERT_EXP,
        "hand-set (teacher gng_divert_exp): the share of gluconeogenesis routed to glycogen "
        "goes as insulin drive to this power; identified by liver glycogen across fed and "
        "fasted states", fraction=True),
    "id_store_frac": Published(
        _ID_STORE_FRAC,
        "hand-set: the share of insulin-dependent uptake stored as muscle glycogen; identified "
        "by muscle glycogen under a clamp", fraction=True),
    "meal_gate_nut": Published(
        _MEAL_GATE_NUT,
        "hand-set: absorbed protein plus fat (g/min) at which a meal halves the muscle share "
        "of its glucose; identified by glucose after a mixed meal against a plain drink"),
}
GLYCOGEN_STORE: dict[str, Published] = {
    "gly_capacity_frac": Published(
        _GLY_CAPACITY_FRAC,
        "hand-set from the 20 to 40 % supercompensation of Bergstrom & Hultman 1966; identified "
        "by glycogen after carbohydrate loading"),
    "gly_fill_width_frac": Published(
        _GLY_FILL_WIDTH_FRAC,
        "hand-set: the width over which synthesis closes as a store nears capacity, as a "
        "share of the typical pool; identified by glycogen after carbohydrate loading"),
    "muscle_gly_k": Published(
        _MUSCLE_GLY_K,
        "hand-set (teacher glyc_K_M, g): the pool at which muscle breakdown is half available; "
        "identified by muscle glycogen over a long exercise bout"),
}
INSULIN_ACTION: dict[str, Published] = {
    "ins_dep_basal_frac": Published(
        _INS_DEP_BASAL_FRAC,
        "hand-set (teacher 0.05; Landau 1996): the withdrawable share of obligatory uptake at "
        "sub-basal insulin; identified by glucose across a long fast", fraction=True),
}
FASTING_INSULIN: dict[str, Published] = {
    "fast_ins_exp": Published(
        _FAST_INS_EXP,
        "hand-set (teacher fast_ins_exp; Polonsky 1988): how steeply the insulin setpoint "
        "falls with glucose; identified by insulin on 24 to 72 h fasts"),
    "fast_ins_floor": Published(
        _FAST_INS_FLOOR,
        "hand-set (teacher fast_ins_floor; Polonsky 1988): the share of Ib that insulin keeps "
        "at low glucose; identified by insulin on 24 to 72 h fasts", fraction=True),
}
POTENTIATOR: dict[str, Published] = {
    "k_pot": Published(
        _K_POT,
        "hand-set (teacher PatientParams.k_pot, per minute): the potentiation of insulin "
        "secretion by glucose; identified by the second phase of insulin in a hyperglycaemic "
        "clamp"),
    "phase2_frac": Published(
        _PHASE2_FRAC,
        "hand-set (teacher ins_phase2_frac): the potentiated share of the stimulus; identified "
        "by the second phase of insulin in a hyperglycaemic clamp", fraction=True),
}
GNG: dict[str, Published] = {
    "gng_cort_amp": Published(
        _GNG_CORT_AMP,
        "hand-set (teacher iter 97): the change of gluconeogenesis per e-fold of cortisol; "
        "identified by glucose output under cortisol infusion", fraction=True),
    "gng_ffa_exp": Published(
        _GNG_FFA_EXP,
        "hand-set (teacher iter 97): the substrate push of FFA on gluconeogenesis; identified "
        "by glucose output with FFA clamped"),
    "hep_autoreg_m": Published(
        _HEP_AUTOREG_M,
        "hand-set (teacher iter 97): the suppression of hepatic output by glucose above Gb; "
        "identified by glucose output in a hyperglycaemic clamp"),
    "gng_share_cap": Published(
        _GNG_SHARE_CAP,
        "hand-set (teacher _F_GNG_MAX): the ceiling of gluconeogenesis in basal output, "
        "so glycogenolysis keeps 15 %; identified by the glucose output split on long fasts",
        fraction=True),
}
LIPID_APPEARANCE: dict[str, Published] = {
    "lipid_to_ffa": Published(
        _FFA_FROM_LIPID,
        "hand-set (teacher dFFA += 0.01 * Ra_fat): FFA appearance per unit of absorbed lipid; "
        "identified by FFA after a fat meal"),
}
MITOCHONDRIA: dict[str, Published] = {
    "k_mito": Published(
        _K_MITO,
        "hand-set: a 14 day time constant for mitochondrial capacity to return to its setpoint; "
        "identified by lactate clearance across training and detraining"),
    "mito_train_gain": Published(
        _MITO_TRAIN_GAIN,
        "hand-set: capacity gained per minute per unit of activity above the training "
        "threshold; identified by lactate clearance across training"),
    "mito_train_threshold": Published(
        0.2,
        "hand-set literal: the activity above which training adds capacity; identified by "
        "lactate clearance across training"),
}
INSULIN_SETPOINT: dict[str, Published] = {
    "insulin_setpoint_scale": Published(
        INSULIN_SETPOINT_SCALE,
        "hand-set (pulse.incretin.INSULIN_SETPOINT_SCALE): basal insulin as a share of the "
        "normative centre; identified by fasting insulin"),
}
C_PEPTIDE: dict[str, Published] = {
    "insulin_vol_l_per_kg": Published(
        0.095,
        "Ferrannini & Cobelli 1987 (Diabetes Metab Rev 3:335-363): effective single-compartment "
        "distribution volume of systemic insulin (L/kg), giving fasting clearance k_ins*V_I "
        "~13.3 mL/kg/min; identified by systemic insulin clearance and C-peptide/insulin ratio"),
    "hep_ins_extraction": Published(
        0.65,
        "Polonsky 1988 / Meier 2005 (Diabetes 54:1649-1656): first-pass hepatic insulin "
        "extraction fraction; identified by C-peptide to insulin molar ratio across meals and "
        "clamps", fraction=True),
    "c_peptide_vol_l_per_kg": Published(
        0.100,
        "Van Cauter 1992 (Diabetes 41:368-377): steady-state distribution volume of C-peptide "
        "(L/kg); identified by C-peptide excursions during OGTT and hyperglycaemic clamps"),
    "k_c_peptide": Published(
        0.030,
        "Van Cauter 1992 (Diabetes 41:368-377): effective renal clearance rate constant of "
        "C-peptide (1/min, t1/2 ~23 min); identified by fasting C-peptide and postprandial "
        "decay"),
}
TRIGLYCERIDES: dict[str, Published] = {
    "tg_b": Published(
        1.1,
        "Karpe 1999 / Lopez-Miranda 2011: healthy adult fasting plasma triacylglycerol "
        "setpoint (mmol/L, ~97 mg/dL); identified by fasting plasma triglycerides"),
    "k_chylo": Published(
        0.011,
        "Fielding 1996 / Karpe 1999: lymphatic chylomicron transit rate constant (1/min, "
        "tau ~90 min) putting the postprandial triglyceride peak at 3-4 h after a fat meal; "
        "identified by postprandial triglyceride time-to-peak"),
    "k_tg": Published(
        0.080,
        "Harris 1997 / Karpe 1999: low-concentration endothelial lipoprotein lipase (LPL) "
        "clearance rate of circulating chylomicron/VLDL triglycerides (1/min); identified by "
        "postprandial triglyceride amplitude and clearance tail"),
    "tg_km": Published(
        3.0,
        "Brunzell 1973 (JCI 52:1578) / Karpe & Hultin 1995: Michaelis-Menten half-saturation "
        "plasma triglyceride concentration (mmol/L) for endothelial LPL clearance where "
        "chylomicrons and VLDL compete; identified by dose-response postprandial lipemia"),
    "tg_ins_lpl": Published(
        0.15,
        "Sadur & Eckel 1982 / Farese 1991: saturating net whole-body insulin modulation of "
        "LPL triglyceride clearance above fasting insulin (adipose LPL upregulation partially "
        "offset by skeletal-muscle LPL downregulation); identified by mixed-meal vs pure-fat "
        "postprandial triglycerides"),
    "plasma_vol_l_per_kg": Published(
        0.045,
        "Guyton & Hall: adult plasma volume per kg body mass (L/kg, ~3.15 L at 70 kg); "
        "identified by postprandial triglyceride excursion per gram of ingested fat"),
}
BETA_RRP: dict[str, Published] = {
    "k_rrp_refill": Published(
        0.050,
        "Cerasi 1967 / Alcazar 2019: beta-cell readily releasable granule pool priming "
        "rate (1/min, tau ~20 min); identified by recovery of first-phase insulin release "
        "between repeated glucose stimuli"),
    "k_rrp_release": Published(
        0.012,
        "Cerasi 1967 / Mari 2002: glucose-stimulated depletion rate of the readily "
        "releasable granule pool (1/(mg/dL*min), tau ~2.5 min at 8 mM clamp); identified "
        "by first-phase insulin peak timing during IVGTT and hyperglycaemic clamps"),
    "rrp_km": Published(
        100.0,
        "Half-saturation glucose excess above Gb (mg/dL) for exocytotic granule release "
        "from the readily releasable pool; bounds depletion smoothly during high-dose IVGTT "
        "boluses"),
    "rrp_gain": Published(
        0.90,
        "Alcazar 2019 / soma human_8mM (early/late ~1.20): dimensionless first-phase "
        "granule release gain relative to gamma; identified by acute insulin response "
        "(AIRg) and 8 mM clamp early-to-late ratio"),
}
GLYCEROL: dict[str, Published] = {
    "k_glycerol": Published(
        0.095,
        "Bortz 1972 / Beylot 1987: plasma glycerol clearance rate (1/min, t1/2 ~7-8 min "
        "from 8-10 mL/kg/min clearance over extracellular glycerol space); identified by "
        "fasting and post-exercise glycerol decay"),
    "glycerol_vol_scale": Published(
        0.20,
        "Coppack 1999 / Bortz 1972: V_plasma / V_ECF distribution-volume ratio (~45 / "
        "225 mL/kg) scaling the 1:3 triglyceride lipolysis glycerol-to-FFA molar "
        "stoichiometry into plasma glycerol concentration"),
}
_LAW_TABLES = (
    "ketogenesis", "rq_shift", "glucagon_drive", "amino_carbon", "glycogen_routing",
    "glycogen_store", "insulin_action", "fasting_insulin", "potentiator", "gng",
    "lipid_appearance", "mitochondria", "setpoint", "c_peptide", "triglycerides",
    "beta_rrp", "glycerol",
)

class MetabolicModule(PhysiologyModule):
    observables = tuple(o.id for o in OBSERVABLES if o.module == "metabolic")
    identified_by = {
        "logit_f_gng": "Landau 1996 deuterated water: gluconeogenesis' share of fasting production",
        "log_k_ii": "Landau 1996 deuterated water: fasting glucose production across the fast",
        "log_k_ffa": "Eaton 1969: plasma FFA clearance",
        "_hep_epi_raw": "Wahren 1971: splanchnic glucose output after 40 min at 800 kg-m/min",
        "log_k_ex": "Wahren 1971: leg glucose uptake during exercise",
        "log_hepatic_k": "Donga 2010 clamp after one 4 h night: endogenous glucose production",
        "log_lipolysis_k": "Donga 2010 clamp after one 4 h night: NEFA",
        "log_peripheral_k": "Donga 2010 clamp after one 4 h night: glucose disposal",
    }

    def __init__(self, embedding_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.n_state = _N_SPECIES
        self.n_species = _N_SPECIES
        self.n_coupling = _N_COUPLING
        self.embedding_dim = embedding_dim
        self.external_inputs = _PROTOCOL_INPUTS
        self._register_species_scale(
            _TYPICALS,
            _NORM_SCALES,
            raw_floors=[0.0 if i != _INSULIN_ACTION_IDX else float("-inf")
                        for i in range(_N_SPECIES)],
        )

        # Population scalars of the glucose balance (see the module docstring).
        # The four that used to be pins are parameters at the prior mode.
        self.log_k_ii = nn.Parameter(torch.tensor(math.log(_K_II)))
        self.logit_f_gng = nn.Parameter(torch.zeros(()))
        self.log_k_ffa = nn.Parameter(torch.tensor(math.log(_K_FFA)))
        self.log_gn_b = nn.Parameter(torch.tensor(math.log(_GN_CENTER)))
        self._hep_epi_raw = nn.Parameter(torch.tensor(_inverse_softplus(HEP_EPI_GAIN)))
        self._lip_epi_raw = nn.Parameter(torch.tensor(_inverse_softplus(LIP_EPI_GAIN)))
        self.log_glyc_ins_k = nn.Parameter(torch.tensor(_inverse_softplus(_GLYC_INS_K_INIT)))
        self.log_gng_ins_k = nn.Parameter(torch.tensor(_inverse_softplus(_GNG_INS_K_INIT)))
        self.log_k_ins = nn.Parameter(torch.tensor(_inverse_softplus(_K_INS_INIT)))
        self.log_gamma = nn.Parameter(torch.tensor(_inverse_softplus(_GAMMA_INIT)))
        self.log_si = nn.Parameter(torch.tensor(_logit((_SI_INIT - _SI_MIN) / _SI_RANGE)))
        self.log_act_ins_sens = nn.Parameter(torch.tensor(_inverse_softplus(_ACT_INS_SENS_INIT)))
        self.log_p2 = nn.Parameter(torch.tensor(_logit((_P2_INIT - _P2_MIN) / _P2_RANGE)))
        self.log_k_ex = nn.Parameter(torch.tensor(_logit((_KEX_INIT - _KEX_MIN) / _KEX_RANGE)))
        self.log_keto_ins_supp = nn.Parameter(torch.tensor(_inverse_softplus(_KETO_INS_SUPP_INIT)))
        self.log_k_keto = nn.Parameter(torch.tensor(_inverse_softplus(_K_KETO_INIT)))
        self.log_lip_ic50 = nn.Parameter(torch.tensor(_inverse_softplus(_LIP_IC50_INIT)))
        self.log_k_gn = nn.Parameter(torch.tensor(_inverse_softplus(_K_GN_INIT)))
        self.log_gn_ins = nn.Parameter(torch.tensor(_inverse_softplus(_GN_INS_INIT)))
        self.log_hepatic_k = nn.Parameter(torch.tensor(math.log(HEPATIC_K)))
        self.log_lipolysis_k = nn.Parameter(torch.tensor(math.log(LIPOLYSIS_K)))
        self.log_peripheral_k = nn.Parameter(torch.tensor(math.log(PERIPHERAL_K)))

        # Structural lactate, hepatic-output lag, and muscle-glycogen scalars
        # (replace the four legacy metabolic MLPs).
        self.log_lac_b = nn.Parameter(torch.tensor(math.log(_LAC_B_INIT)))
        self.log_k_lac = nn.Parameter(torch.tensor(_inverse_softplus(_K_LAC_INIT)))
        self.lac_thresh_raw = nn.Parameter(torch.tensor(
            _logit((_LAC_THRESH_INIT - _LAC_THRESH_MIN) / _LAC_THRESH_RANGE)))
        self.log_lac_act_gain = nn.Parameter(torch.tensor(_inverse_softplus(_LAC_ACT_GAIN_INIT)))
        self.log_lac_glyco_gain = nn.Parameter(torch.tensor(_inverse_softplus(_LAC_GLYCO_GAIN)))
        self.log_k_hep = nn.Parameter(torch.tensor(_inverse_softplus(_K_HEP_INIT)))
        self.logit_muscle_store = nn.Parameter(torch.tensor(
            math.log(_MUSCLE_STORE_FRAC_INIT / _PLASMA_FRAC_INIT)))
        self.log_k_muscle_brk = nn.Parameter(torch.tensor(_inverse_softplus(_K_MUSCLE_BRK_INIT)))

        self.kidney = PublishedNumbers(KIDNEY)
        self.islet = PublishedNumbers(ISLET)
        self.epinephrine_action = PublishedNumbers(EPINEPHRINE_ACTION)
        self.gas = PublishedNumbers(GAS)
        self.thermic = PublishedNumbers(THERMIC)
        self.absorption = PublishedNumbers(ABSORPTION)
        self.ketogenesis = PublishedNumbers(KETOGENESIS)
        self.rq_shift = PublishedNumbers(RQ_SHIFT)
        self.glucagon_drive = PublishedNumbers(GLUCAGON_DRIVE)
        self.amino_carbon = PublishedNumbers(AMINO_CARBON)
        self.glycogen_routing = PublishedNumbers(GLYCOGEN_ROUTING)
        self.glycogen_store = PublishedNumbers(GLYCOGEN_STORE)
        self.insulin_action = PublishedNumbers(INSULIN_ACTION)
        self.fasting_insulin = PublishedNumbers(FASTING_INSULIN)
        self.potentiator = PublishedNumbers(POTENTIATOR)
        self.gng = PublishedNumbers(GNG)
        self.lipid_appearance = PublishedNumbers(LIPID_APPEARANCE)
        self.mitochondria = PublishedNumbers(MITOCHONDRIA)
        self.setpoint = PublishedNumbers(INSULIN_SETPOINT)
        self.c_peptide = PublishedNumbers(C_PEPTIDE)
        self.triglycerides = PublishedNumbers(TRIGLYCERIDES)
        self.beta_rrp = PublishedNumbers(BETA_RRP)
        self.glycerol = PublishedNumbers(GLYCEROL)

        # Single linear per-person setpoint & sensitivity maps (zero-init => median person).
        def _zero_head() -> nn.Sequential:
            net = nn.Sequential(nn.Linear(embedding_dim, 1))
            with torch.no_grad():
                net[0].weight.zero_()
                net[0].bias.zero_()
            return net

        self.glucose_baseline_net = _zero_head()   # Gb
        self.insulin_baseline_net = _zero_head()   # Ib
        self.body_mass_net = _zero_head()          # kg; 70 at zero embedding
        self.ffa_baseline_net = _zero_head()
        self.mito_setpoint_net = _zero_head()
        self.insulin_sens_net = _zero_head()         # si, peripheral
        self.hepatic_ins_k_net = _zero_head()        # glyc_ins_K and gng_ins_K
        self.beta_cell_gain_net = _zero_head()       # γ
        self.insulin_clearance_net = _zero_head()    # k_ins
        self.act_insulin_sens_net = _zero_head()     # act_insulin_sens
        self.hill_correction = Correction()
        self.uptake_correction = Correction()
        # Secretion to the incretins at ordinary glucose (native, non-negative gain).
        self.incretin_glu_gain = nn.Parameter(torch.zeros(()))
        self.log_incretin_glu_thr = nn.Parameter(torch.tensor(math.log(INC_GLU_THRESHOLD)))
        self.log_incretin_glu_width = nn.Parameter(torch.tensor(math.log(INC_GLU_WIDTH)))

    # ---- per-patient setpoints -------------------------------------------------------

    def glucose_setpoint_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        """Gb in mg/dL, decoded in LOG space: ``95·exp(0.45·tanh(head))`` ∈ [60.6, 148.9].

        A1: the teacher draws Gb lognormally, so this decoder's family is the
        generative family (PLAN §1) and E[Gb] > Gb(0) by Jensen — the zero code is
        the MEDIAN person and the population mean sits above it, both without a
        loss term. The additive form it replaces forced E[Gb] = median = 95.
        """
        return _GLUCOSE_CENTER * torch.exp(
            _GB_LOG_MAX * torch.tanh(self.glucose_baseline_net(embedding).squeeze(-1)))

    def glucose_setpoint_z(self, embedding: torch.Tensor) -> torch.Tensor:
        """Gb as a glucose z-score, for whoever needs to compare against a target.

        The decode's SHAPE is this module's business: `SetpointSupervisionSignal`
        used to rebuild `_GLUCOSE_BASELINE_MAX_Z · tanh(head)` itself, which was
        the same z only while the decode stayed additive. Going through here, a
        later change of family moves one line instead of every consumer.
        """
        return (self.glucose_setpoint_raw(embedding) - _GLUCOSE_CENTER) / _GLUCOSE_NORM_SCALE

    def insulin_setpoint_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.setpoint()["insulin_setpoint_scale"] * _INSULIN_CENTER * torch.exp(
            _IB_LOG_MAX * torch.tanh(self.insulin_baseline_net(embedding).squeeze(-1)))

    def body_mass_kg(self, embedding: torch.Tensor) -> torch.Tensor:
        return BODY_MASS_KG * torch.exp(
            _MASS_LOG_MAX * torch.tanh(self.body_mass_net(embedding).squeeze(-1)))

    def mg_dl_per_g(self, embedding: torch.Tensor) -> torch.Tensor:
        return 1000.0 / (self.body_mass_kg(embedding) * VG_DL_PER_KG)

    def ffa_setpoint_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        return _FFA_CENTER * torch.exp(
            _FFA_LOG_MAX * torch.tanh(self.ffa_baseline_net(embedding).squeeze(-1)))

    def gn_setpoint_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.log_gn_b.exp().expand(embedding.shape[:-1])

    def mito_setpoint_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        return torch.exp(
            _MITO_LOG_MAX * torch.tanh(self.mito_setpoint_net(embedding).squeeze(-1)))

    @staticmethod
    def _person_factor(net: nn.Module, log_max: float, embedding: torch.Tensor) -> torch.Tensor:
        """``exp(L·tanh(head(e)))`` — the per-person log factor every B1 decode shares.

        Positive for every embedding including the ‖e‖ = 8 calibration clamp, bounded
        by ``[e^−L, e^+L]`` because tanh saturates, and exactly 1 at a zero-init head.
        """
        return torch.exp(log_max * torch.tanh(net(embedding).squeeze(-1)))

    def person_params(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        """The per-person quantities under the teacher's OWN keys (B1 + A4).

        These are the keys of ``Episode.patient_params``, so
        ``SetpointSupervisionSignal`` can compare the decode against the teacher's
        draw without a translation table on the model side. ``si`` is in the
        student's frame (per NORMALIZED insulin unit, hence 10× the teacher's ``Si``);
        the supervision compares log-ratios to each side's own median person, which
        is the only frame in which the two are the same quantity.

        ``hep_ins_k_factor`` is dimensionless and multiplies BOTH hepatic gate IC50s
        (see the module docstring on why one factor, not two heads).
        """
        hep = self._person_factor(self.hepatic_ins_k_net, _HEP_INS_K_LOG_MAX, embedding)
        glyc_k = nn.functional.softplus(self.log_glyc_ins_k) * hep
        return {
            "body_mass_kg": self.body_mass_kg(embedding),
            "si": ((_SI_MIN + _SI_RANGE * torch.sigmoid(self.log_si))
                   * self._person_factor(self.insulin_sens_net, _SI_LOG_MAX, embedding)),
            "glyc_ins_k": glyc_k,
            "gng_ins_k": nn.functional.softplus(self.log_gng_ins_k) * hep,
            "hep_ins_k_factor": hep,
            "gamma": (nn.functional.softplus(self.log_gamma)
                      * self._person_factor(self.beta_cell_gain_net, _GAMMA_LOG_MAX, embedding)),
            "k_ins": (nn.functional.softplus(self.log_k_ins)
                      * self._person_factor(self.insulin_clearance_net, _K_INS_LOG_MAX, embedding)),
            "act_insulin_sens": (
                nn.functional.softplus(self.log_act_ins_sens)
                * self._person_factor(self.act_insulin_sens_net, _ACT_INS_SENS_LOG_MAX, embedding)),
        }

    def law_numbers(self) -> dict[str, torch.Tensor]:
        """The learned numbers of this module's own laws, by name."""
        out: dict[str, torch.Tensor] = {}
        for table in _LAW_TABLES:
            out.update(getattr(self, table)())
        return out

    def body_numbers(self) -> dict[str, torch.Tensor]:
        """The numbers of this module's laws that another organ also reads."""
        return {**self.absorption(), **self.thermic()}

    def k_ii(self) -> torch.Tensor:
        return self.log_k_ii.exp()

    def f_gng_value(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_f_gng)

    def k_ffa_value(self) -> torch.Tensor:
        return self.log_k_ffa.exp()

    # ---- the rate, split by what it depends on (see base.PhysiologyModule) ------------

    def bind_body(self, const, body):
        """The person's fasted GLP-1 and GIP, which only the incretin-at-glucose term reads."""
        if body is not None and "glp1_fasted" in body:
            return {**const, "glp1_fasted": body["glp1_fasted"], "gip_fasted": body["gip_fasted"]}
        return const

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-patient setpoints and the population scalars of the balance."""
        gb = self.glucose_setpoint_raw(embedding)
        ib = self.insulin_setpoint_raw(embedding)
        pp = self.person_params(embedding)
        mass_kg = pp["body_mass_kg"]
        mg = 1000.0 / (mass_kg * VG_DL_PER_KG)
        ffa_b = self.ffa_setpoint_raw(embedding)
        gn_b = self.gn_setpoint_raw(embedding)
        mito_sp = self.mito_setpoint_raw(embedding)
        k_ii = self.k_ii()
        egp_b = k_ii * gb
        f_gng = self.f_gng_value()
        numbers = self.law_numbers()
        glyco_b, gng_b = basal_hepatic_split(egp_b, f_gng, numbers["gng_share_cap"])
        ic50_keto = nn.functional.softplus(self.log_keto_ins_supp)
        k_keto = nn.functional.softplus(self.log_k_keto)
        k_ffa = self.k_ffa_value()
        ic50_lip = nn.functional.softplus(self.log_lip_ic50)
        consts = {
            "gb": gb, "ib": ib, "mg_dl_per_g": mg, "body_mass_kg": mass_kg,
            # What the step floors, offsets or exponentiates of the person alone.
            "gb_pos": gb.clamp(min=1.0), "ib_pos": ib.clamp(min=1e-3), "ib_gn": ib + _GN_INS_OFFSET,
            "hepatic_k": self.log_hepatic_k.exp(),
            "peripheral_k": self.log_peripheral_k.exp(),
            "lipolysis_k": self.log_lipolysis_k.exp(),
            "x_floor": -numbers["ins_dep_basal_frac"] * k_ii,
            "glyc_gate_basal": _ins_gate_basal(ib, pp["glyc_ins_k"], _GLYC_INS_N),
            "gng_gate_basal": _ins_gate_basal(ib, pp["gng_ins_k"], _GNG_INS_N),
            "ffa_b": ffa_b, "gn_b": gn_b, "mito_sp": mito_sp,
            "k_ii": k_ii, "egp_b": egp_b, "f_gng": f_gng,
            "glyco_b": glyco_b, "gng_b": gng_b,
            # B1: four of these are per-person factors on their population scalar,
            # decoded once in `person_params` so nothing recomputes a head.
            "glyc_k": pp["glyc_ins_k"],
            "gng_k": pp["gng_ins_k"],
            "si": pp["si"],
            "k_ex": _KEX_MIN + _KEX_RANGE * torch.sigmoid(self.log_k_ex),
            "k_ins": pp["k_ins"],
            "gamma": pp["gamma"],
            "act_ins_sens": pp["act_insulin_sens"],
            "p2": _P2_MIN + _P2_RANGE * torch.sigmoid(self.log_p2),
            "ic50_keto": ic50_keto, "k_keto": k_keto,
            "k_bhb": (k_keto * ffa_b / (1.0 + ib / ic50_keto)) / _BHB_CENTER,
            "k_gn": nn.functional.softplus(self.log_k_gn),
            "gn_ins": nn.functional.softplus(self.log_gn_ins),
            "k_ffa": k_ffa, "ic50_lip": ic50_lip,
            "lip_max": ffa_b * k_ffa * (1.0 + ib / ic50_lip),
            "hep_epi": nn.functional.softplus(self._hep_epi_raw),
            "lip_epi": nn.functional.softplus(self._lip_epi_raw),
            "lac_b": self.log_lac_b.exp(),
            "k_lac": nn.functional.softplus(self.log_k_lac),
            "lac_thresh": _LAC_THRESH_MIN + _LAC_THRESH_RANGE * torch.sigmoid(self.lac_thresh_raw),
            "lac_act_gain": nn.functional.softplus(self.log_lac_act_gain),
            "lac_glyco_gain": nn.functional.softplus(self.log_lac_glyco_gain),
            "k_hep": nn.functional.softplus(self.log_k_hep),
            "muscle_store_logit": self.logit_muscle_store,
            "k_muscle_brk": nn.functional.softplus(self.log_k_muscle_brk),
            **self.kidney(), **self.islet(), **self.epinephrine_action(),
            **self.gas(), **self.body_numbers(), **numbers,
        }
        rest, span = frequency_span_t(mass_kg, consts)
        consts["rr_rest"], consts["rr_span"] = rest, span
        return consts

    def drives(
        self,
        external: torch.Tensor,
        coupling: torch.Tensor,
        time_features: torch.Tensor,
        const: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Meal appearance, the energy ledger and the activity terms — the protocol."""
        relu = nn.functional.relu
        act = external[..., _ACTIVITY_EXTERNAL_IDX]
        # Gut glucose appearance is in the 70 kg reference space, and it is ALREADY
        # the bioavailable mass (the kernel's f_bio ≤ MG_DL_PER_G per gram). Grams
        # are that density / MG_DL_PER_G; this patient's mg/dL uses their own V_G.
        # A10: no `ra` factor here — a second gain on the same mass is what made
        # absorbed-vs-ingested unidentifiable, and it is the gut's number to own.
        app_g = coupling[..., _GUT_GLUCOSE_COUPLING_IDX] / MG_DL_PER_G
        # Gut lipid and amino appearance in grams. Whether the lipid is absorbed is
        # the intestinal bile's say, an ODE marker, so `state_fluxes` scales it.
        lipid_g = coupling[..., _LIPID_COUPLING_IDX].clamp(min=0.0) / _LIPID_UNITS_PER_G
        amino_g = coupling[..., _AMINO_COUPLING_IDX].clamp(min=0.0) / _LIPID_UNITS_PER_G
        work_vo2, work_vco2 = work_gas_t(const["body_mass_kg"], act, const)
        glucose_clamp = external[..., _GLU_CLAMP_EXTERNAL_IDX]
        insulin_clamp = external[..., _INS_CLAMP_EXTERNAL_IDX]
        sglt2 = external[..., _SGLT2_EXTERNAL_IDX]
        rtg, gfr = clearance_t(sglt2, const)
        return {
            "app_g": app_g,
            "app_eff": app_g * const["mg_dl_per_g"],
            "act_above_rest": relu(act - _MUSCLE_ACT_REST),
            "exercise_gain": const["k_ex"] * act,
            # B1: the teacher's `si_effective = Si·(1 + act_insulin_sens·act)`. `act`
            # is an external input and the sensitivity is a per-person constant, so
            # the product is a drive and `state_fluxes` reads it rather than reaching
            # for `external` again. `relu` on `act`, not on the product: a malformed
            # negative activity would otherwise be able to INVERT insulin action,
            # which is the catastrophe wall `x_eff`'s floor exists to keep away from.
            "ins_sens_act_gain": 1.0 + const["act_ins_sens"] * relu(act),
            "act": act,
            "sglt2": sglt2,
            "rtg": rtg,
            "gfr": gfr,
            "glucose_infusion": external[..., _GLU_INF_EXTERNAL_IDX],
            "glucose_clamp": glucose_clamp,
            "glucose_clamp_on": (glucose_clamp > 0.0).to(glucose_clamp.dtype),
            "insulin_clamp": insulin_clamp,
            "insulin_clamp_on": (insulin_clamp > 0.0).to(insulin_clamp.dtype),
            # A fistula drains the intestine; the share of bile left to the fat.
            "bile_open": 1.0 - external[..., _BILE_FISTULA_EXTERNAL_IDX].clamp(0.0, 1.0),
            "kcal_carb_in": KCAL_CARB * app_g,
            "lipid_g": lipid_g,
            "amino_g": amino_g,
            "work_vo2": work_vo2,
            "work_vco2": work_vco2,
            "glucagon_from_protein": glucagon_from_protein_t(
                coupling[..., _DUO_PROT_COUPLING_IDX], const),
            "mito_training": const["mito_train_gain"] * relu(act - const["mito_train_threshold"]),
        }

    def state_fluxes(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        c: dict[str, torch.Tensor],
        d: dict[str, torch.Tensor],
        raw_heads: dict[object, torch.Tensor],
        full: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Every state-dependent term of the metabolic ODE, in raw units (mg/dL/min of
        glucose space; g/min for the pools).

        ``full`` adds the terms nothing in the rates reads: the glucose and insulin
        deviations and the observables a study measures (``types.OBSERVABLES``). A
        rollout asks for them only when it is observing."""
        relu = torch.relu
        (g, ins, gn, ffa, bhb, lac, hep, lgly, mgly, mito, xa, _fat, pot, cp, chylo, tg, rrp, glyc) = (
            self.raw_state(state).unbind(-1))
        cort = (_CORT_CENTER + _CORT_NORM_SCALE * coupling[..., _CORTISOL_COUPLING_IDX]).clamp(min=0.05)
        glp1 = (_GLP1_CENTER + _GLP1_SCALE * coupling[..., _GLP1_COUPLING_IDX]).clamp(min=0.1)
        gip = (_GIP_CENTER + _GIP_SCALE * coupling[..., _GIP_COUPLING_IDX]).clamp(min=0.1)
        gb, ib, mg = c["gb"], c["ib"], c["mg_dl_per_g"]
        k_ii = c["k_ii"]
        app_g = d["app_g"]

        gsir_mod = torch.ones_like(g)
        store_logit = c["muscle_store_logit"]

        insulin_dev = (ins - ib) / _INSULIN_NORM_SCALE

        fill_l = torch.sigmoid(
            (c["gly_capacity_frac"] * _LIVER_GLY_CENTER - lgly)
            / (c["gly_fill_width_frac"] * _LIVER_GLY_CENTER))
        fill_m = torch.sigmoid(
            (c["gly_capacity_frac"] * _MUSCLE_GLY_CENTER - mgly)
            / (c["gly_fill_width_frac"] * _MUSCLE_GLY_CENTER))
        ins_excess = relu(ins - ib)
        ins_drive = ins_excess / (ins_excess + c["ib_pos"])
        f_liver = (c["liver_direct_frac"] * (c["liver_direct_early"]
                   + (1.0 - c["liver_direct_early"]) * ins_drive) * fill_l)
        muscle_share = torch.sigmoid(store_logit) * fill_m
        f_muscle = muscle_share * (1.0 - f_liver)
        nut = d["amino_g"] + d["lipid_g"]
        f_muscle = f_muscle * (1.0 - nut / (nut + c["meal_gate_nut"]))
        f_plasma = 1.0 - f_liver - f_muscle
        syn_liver = f_liver * app_g
        syn_muscle_oral = f_muscle * app_g
        appearance_plasma = d["app_eff"] * f_plasma

        debt = _DEBT_CENTER + _DEBT_SCALE * coupling[..., _DEBT_COUPLING_IDX]
        hepatic_k = c["hepatic_k"]
        periph = peripheral_factor_t(debt, c["peripheral_k"])
        g_ins_glyco = retain_basal_t(
            _ins_gate(ins, c["glyc_gate_basal"], c["glyc_k"], _GLYC_INS_N), debt, hepatic_k)
        g_ins_gng = retain_basal_t(
            _ins_gate(ins, c["gng_gate_basal"], c["gng_k"], _GNG_INS_N), debt, hepatic_k)
        g_gn = _hill_centred(gn, c["gn_b"], _HGO_GN_N, self.hill_correction())
        g_cort = 1.0 + c["gng_cort_amp"] * torch.tanh(torch.log(cort / _CORT_CENTER))
        g_ffa = (ffa.clamp(min=1e-3) / c["ffa_b"]) ** c["gng_ffa_exp"]
        g_g = (gb / torch.maximum(g, gb)) ** c["hep_autoreg_m"]
        glycogenolysis_plasma = (c["glyco_b"] * (lgly / _LIVER_GLY_CENTER)
                                 * g_ins_glyco * g_gn * g_g)
        epi = (_EPI_CENTER + _EPI_SCALE * coupling[..., _EPI_COUPLING_IDX]).clamp(min=1.0)
        epi_drive = _epi_drive(epi, c)
        glycogenolysis_plasma = glycogenolysis_plasma * (1.0 + c["hep_epi"] * epi_drive)
        gng_plasma = c["gng_b"] * g_cort * torch.sqrt(g_gn) * g_ffa * g_ins_gng * g_g
        gng_divert = gng_plasma * ins_drive / (
            ins_drive + _GNG_DIVERT_EPS).pow(1.0 - c["gng_divert_exp"])
        gng_released = gng_plasma - gng_divert
        brk_liver = glycogenolysis_plasma / mg

        avail_m = mgly / (mgly + c["muscle_gly_k"])
        brk_muscle = c["k_muscle_brk"] * d["act_above_rest"] * avail_m

        uptake_ii = corrected_mass_action(k_ii, g, gb, self.uptake_correction())
        x_eff = torch.maximum(c["si"] * xa, c["x_floor"])
        uptake_id = x_eff * g
        exercise_uptake = d["exercise_gain"] * relu(g)
        syn_muscle_id = c["id_store_frac"] * relu(uptake_id) / mg * fill_m
        syn_muscle = syn_muscle_oral + syn_muscle_id

        glp1_excess = relu(glp1 - _GLP1_CENTER)
        gip_excess = relu(gip - _GIP_CENTER)
        incretin = incretin_factor_t(glp1_excess, gip_excess, c)
        glucose_ratio = torch.minimum(g / c["gb_pos"], torch.ones_like(g))
        effective_ib = ib * torch.maximum(
            glucose_ratio ** c["fast_ins_exp"], c["fast_ins_floor"].expand_as(glucose_ratio))
        g_above = relu(g - gb)
        pot_rate = -c["k_pot"] * (pot - g_above)
        phase2_stim = (1.0 - c["phase2_frac"]) * g_above + c["phase2_frac"] * pot
        alpha2 = 1.0 / (1.0 + c["ins_epi_gain"] * epi_drive)
        # First-phase release from the beta-cell readily releasable granule pool (RRP).
        rrp_sat = g_above / (1.0 + g_above / c["rrp_km"])
        rrp_release = c["k_rrp_release"] * rrp_sat * rrp
        rrp_rate = c["k_rrp_refill"] * (1.0 - rrp) - rrp_release
        ins_phase1 = c["rrp_gain"] * c["gamma"] * rrp_sat * rrp * incretin * alpha2
        ins_gsir = c["gamma"] * phase2_stim * incretin * alpha2
        ins_restoring = c["k_ins"] * (effective_ib * alpha2 - ins)
        ins_clamp = insulin_clamp_infusion_t(
            d["insulin_clamp"], effective_ib, c["k_ins"], d["insulin_clamp_on"])
        ins_nutrient = nutrient_insulin_rate_t(d["amino_g"], d["lipid_g"], incretin, c)
        ins_incretin_glu = torch.zeros_like(g)
        if "glp1_fasted" in c:
            fasted = incretin_factor_t(
                relu(c["glp1_fasted"] - _GLP1_CENTER), relu(c["gip_fasted"] - _GIP_CENTER), c)
            drive = incretin_at_glucose_t(
                incretin, fasted, g, self.incretin_glu_gain,
                self.log_incretin_glu_thr.exp(), self.log_incretin_glu_width.exp())
            ins_incretin_glu = c["gamma"] * drive * alpha2
        # Endogenous post-hepatic insulin appearance (µU/mL/min), excluding exogenous clamp.
        ins_endo = (
            c["k_ins"] * effective_ib * alpha2
            + ins_gsir + ins_phase1 + ins_nutrient + ins_incretin_glu
        ).clamp(min=0.0)
        ins_rate = ins_restoring + ins_gsir + ins_phase1 + ins_nutrient + ins_clamp + ins_incretin_glu
        # Pre-hepatic molar beta-cell secretion rate (pmol/kg/min), equimolar with C-peptide.
        isr = (
            _PMOL_PER_UU_ML * c["insulin_vol_l_per_kg"]
            / (1.0 - c["hep_ins_extraction"]).clamp(min=0.05)
            * ins_endo
        )
        cp_rate = isr / c["c_peptide_vol_l_per_kg"] - c["k_c_peptide"] * cp
        xa_rate = c["p2"] * (insulin_dev * d["ins_sens_act_gain"] * periph - xa)

        hep_target = (glycogenolysis_plasma + gng_released) * VG_DL_PER_KG
        hep_rate = c["k_hep"] * (hep_target - hep)

        glyco_depletion = relu(1.0 - lgly / (c["keto_glyc_thresh"] * _LIVER_GLY_CENTER))
        ketogenesis = (c["k_keto"] * ffa / (1.0 + ins / c["ic50_keto"])
                       * (1.0 + c["keto_glyc_gain"] * glyco_depletion))
        bhb_rate = ketogenesis - c["k_bhb"] * bhb

        glucagon_stim = c["alpha_gn"] * relu(gb - g) / c["gb_pos"]
        glucagon_supp = c["gn_ins"] * (ins - ib) / c["ib_gn"]
        glucagon_restoring = c["k_gn"] * ((c["gn_b"] + c["gn_epi_span"] * epi_drive) - gn)
        gn_rate = (glucagon_restoring + glucagon_stim - glucagon_supp
                   + d["glucagon_from_protein"]
                   + nutrient_glucagon_rate_t(d["amino_g"], c)
                   - glp1_glucagon_rate_t(glp1_excess, c["k_gn"], c))
        lipolysis = (c["lip_max"] / (1.0 + ins / c["ic50_lip"])
                     * lipolysis_scale_t(ins, ib, c["ic50_lip"], debt, c["lipolysis_k"])
                     * (1.0 + c["lip_epi"] * epi_drive))
        int_bile = (
            _INT_BILE_CENTER + _INT_BILE_SCALE * coupling[..., _INT_BILE_COUPLING_IDX]
        ).clamp(min=0.0)
        int_bile = int_bile * d["bile_open"]
        bile = fat_bile_factor_t(int_bile, c)
        amino_g = d["amino_g"]
        absorbed_g = d["lipid_g"] * bile
        ffa_from_lipid = c["lipid_to_ffa"] * absorbed_g * _LIPID_UNITS_PER_G
        # Chylomicron lymphatic transit (g) -> plasma triglyceride (mmol/L) with saturable LPL clearance.
        chylo_out_g = c["k_chylo"] * chylo
        chylo_rate = absorbed_g - chylo_out_g
        plasma_vol_l = (c["plasma_vol_l_per_kg"] * c["body_mass_kg"]).clamp(min=1.0)
        tg_in_chylo = (_MMOL_PER_G_TG / plasma_vol_l) * chylo_out_g
        tg_v_prod = c["k_tg"] * c["tg_b"] / (1.0 + c["tg_b"] / c["tg_km"])
        ins_ex_tg = relu(ins / ib - 1.0)
        tg_lpl_ins = 1.0 + c["tg_ins_lpl"] * ins_ex_tg / (1.0 + ins_ex_tg)
        tg_clear = c["k_tg"] * tg_lpl_ins * tg / (1.0 + tg / c["tg_km"])
        tg_rate = tg_v_prod + tg_in_chylo - tg_clear
        kcal_in = d["kcal_carb_in"] + KCAL_FAT * absorbed_g + KCAL_PROT * amino_g
        kcal_out, vo2, vco2, rq = meal_gas_t(
            d["work_vo2"], d["work_vco2"], d["app_g"], absorbed_g, amino_g, c)
        rr_rise = frequency_rise_t(vco2, c["rr_rest"], c["rr_span"], c)
        vco2 = vco2 + rq_fuel_shift_t(ins / ib, c) * vo2
        rq = vco2 / vo2
        kcal_out = (WEIR_VO2 * vo2 + WEIR_VCO2 * vco2) / 1000.0
        ffa_rate = lipolysis - c["k_ffa"] * ffa + ffa_from_lipid
        # Triglyceride hydrolysis yields 1 mol glycerol per 3 mol FFA.
        glycerol_rate = (1.0 / 3.0) * c["glycerol_vol_scale"] * lipolysis - c["k_glycerol"] * glyc

        mito_rate = -c["k_mito"] * (mito - c["mito_sp"]) + d["mito_training"]
        lac_supra = relu(d["act"] - c["lac_thresh"])
        lactate_from_glyco = c["lac_glyco_gain"] * brk_muscle
        lac_rate = (c["k_lac"] * c["lac_b"]
                    - c["k_lac"] * mito * lac
                    + c["lac_act_gain"] * lac_supra * lac_supra
                    + lactate_from_glyco)
        urinary = urinary_rate_t(g, c["mg_dl_per_g"], d["rtg"], d["gfr"])
        # Exogenous IV glucose: the open-loop rate plus the clamp's proportional
        # infusion, both straight into plasma in mg/dL/min of this patient's space.
        infusion = d["glucose_infusion"] + clamp_infusion_t(g, d["glucose_clamp"], d["glucose_clamp_on"])
        aa_glucose = c["aa_glucose_frac"] * d["amino_g"] * mg
        glucose_rate = (appearance_plasma + glycogenolysis_plasma + gng_released + aa_glucose
                        - uptake_ii - uptake_id - exercise_uptake - urinary + infusion)
        liver_rate = syn_liver + gng_divert / mg - brk_liver
        muscle_rate = syn_muscle - brk_muscle

        fluxes = {
            "insulin_dev": insulin_dev,
            "effective_ib": effective_ib, "incretin": incretin,
            "mito": mito, "gsir_mod": gsir_mod, "muscle_store_logit": store_logit,
            "f_liver": f_liver, "f_muscle": f_muscle, "f_plasma": f_plasma,
            "ins_drive": ins_drive,
            "syn_liver": syn_liver, "syn_muscle": syn_muscle, "syn_muscle_id": syn_muscle_id,
            "syn_muscle_oral": syn_muscle_oral,
            "brk_liver": brk_liver, "brk_muscle": brk_muscle,
            "appearance_plasma": appearance_plasma, "aa_glucose": aa_glucose,
            "glycogenolysis_plasma": glycogenolysis_plasma, "gng_plasma": gng_plasma,
            "gng_divert": gng_divert, "gng_released": gng_released,
            "g_ins_glyco": g_ins_glyco, "g_ins_gng": g_ins_gng, "g_gn": g_gn,
            "g_cort": g_cort, "g_ffa": g_ffa, "g_g": g_g,
            "uptake_ii": uptake_ii, "uptake_id": uptake_id, "exercise_uptake": exercise_uptake,
            "ins_gsir": ins_gsir, "ins_phase1": ins_phase1,
            "ins_restoring": ins_restoring, "ins_rate": ins_rate,
            "isr": isr, "c_peptide_rate": cp_rate,
            "chylo_rate": chylo_rate, "tg_rate": tg_rate, "rrp_rate": rrp_rate,
            "g_above": g_above, "pot": pot, "pot_rate": pot_rate, "phase2_stim": phase2_stim,
            "xa": xa, "xa_rate": xa_rate,
            "hep_target": hep_target, "hep_rate": hep_rate,
            "ketogenesis": ketogenesis, "glyco_depletion": glyco_depletion,
            "bhb_rate": bhb_rate, "mito_rate": mito_rate,
            "lactate": lac,
            "lactate_from_glyco": lactate_from_glyco, "lactate_rate": lac_rate,
            "glucagon_stim": glucagon_stim, "glucagon_supp": glucagon_supp,
            "glucagon_restoring": glucagon_restoring, "gn_rate": gn_rate,
            "lipolysis": lipolysis, "ffa_from_lipid": ffa_from_lipid, "ffa_rate": ffa_rate,
            "glycerol_rate": glycerol_rate,
            "kcal_in": kcal_in, "kcal_out": kcal_out, "rr_rise": rr_rise,
            "urinary": urinary,
            "fat_absorption": bile,
            "vo2": vo2, "vco2": vco2, "rq": rq, "energy_expenditure": kcal_out,
            "glucose_rate": glucose_rate, "liver_glycogen_rate": liver_rate,
            "muscle_glycogen_rate": muscle_rate,
            # A gram that entered glycogen is not also adipose. Breakdown
            # covers part of the expenditure, so fat is spared by the same term.
            "fat_rate": (kcal_in - kcal_out
                         - KCAL_PER_G_GLYCOGEN * (liver_rate + muscle_rate)) / KCAL_PER_KG_FAT,
        }
        if full:
            fluxes.update({
                "glucose_dev": (g - gb) / _GLUCOSE_NORM_SCALE,
                "xa_drive": insulin_dev * d["ins_sens_act_gain"],
                # What a study measures that the body does not integrate (types.OBSERVABLES).
                # Whole-body rates are per kg, the unit the tracer literature reports;
                # the urine is the mg a collection weighs, per minute.
                "glucose_infusion_rate": infusion * VG_DL_PER_KG,
                "oral_glucose_appearance": appearance_plasma * VG_DL_PER_KG,
                "glucose_appearance": (
                    appearance_plasma + glycogenolysis_plasma + gng_released + aa_glucose
                ) * VG_DL_PER_KG,
                "glucose_disposal": (uptake_ii + uptake_id + exercise_uptake) * VG_DL_PER_KG,
                "gng_fraction": gng_released / (glycogenolysis_plasma + gng_released).clamp(min=1e-8),
                "urinary_glucose": excretion_mg_per_min_t(g, d["rtg"], d["gfr"]),
                "insulin_secretion_rate": isr,
                "insulin_clearance": 1000.0 * c["k_ins"] * c["insulin_vol_l_per_kg"],
                # Frayn (1983) non-protein indirect calorimetry stoichiometry (vo2, vco2 in mL/min).
                "carbohydrate_oxidation_rate": relu(4.55 * vco2 - 3.21 * vo2) / 1000.0,
                "fat_oxidation_rate": relu(1.67 * (vo2 - vco2)) / 1000.0,
            })
        return fluxes

    def step_published(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
        observe: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        f = self.state_fluxes(state, coupling, const, drv, raw, full=observe)
        rate = torch.stack([
            f["glucose_rate"], f["ins_rate"], f["gn_rate"], f["ffa_rate"], f["bhb_rate"],
            f["lactate_rate"], f["hep_rate"], f["liver_glycogen_rate"],
            f["muscle_glycogen_rate"], f["mito_rate"], f["xa_rate"], f["fat_rate"],
            f["pot_rate"], f["c_peptide_rate"], f["chylo_rate"], f["tg_rate"],
            f["rrp_rate"], f["glycerol_rate"],
        ], dim=-1)
        published = {"rr_rise": f["rr_rise"], "vco2": f["vco2"], "lactate": f["lactate"]}
        if observe:
            published.update({k: f[k] for k in self.observables})
        return rate, published

    def step(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
    ) -> torch.Tensor:
        rate, _published = self.step_published(state, coupling, const, drv, raw)
        return rate

    def fluxes(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        external: torch.Tensor,
        embedding: torch.Tensor,
        time_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Every named term of the metabolic ODE at one time point — the patient's
        constants, the protocol's drives and the state's fluxes in one dict. ``step``
        assembles the rates from the same terms; the carbon-budget test and the
        probes read them directly."""
        c = self.constants(embedding)
        d = self.drives(external, coupling, time_features, c)
        return {**c, **d, **self.state_fluxes(state, coupling, c, d, {})}
