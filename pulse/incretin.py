"""GIP, the amino-acid path into insulin, and GLP-1's hold on glucagon.

Shared by the teacher and the student. Vilsbøll, Krarup, Madsbad and Holst,
Diabetologia 2003;46:183: at ordinary glucose the two incretins contribute
about equally, and GLP-1, not GIP, suppresses glucagon further. Vollmer et
al., Diabetes 2008;57:678: after 240 min, integrated GIP was 186 ± 17% higher
following an 820 kcal breakfast than following 75 g of glucose. Salehi, Vahl
and D'Alessio, J Clin Endocrinol Metab 2008;93:4909, Table: with glucose
clamped, exendin-(9-39) raised the incremental glucagon area from 221 ± 353
to 1657 ± 699 pg/mL·min over the 175 min after 75 g of oral glucose.
Westphal, Gannon and Nuttall, Am J Clin Nutr 1990;52:267: 50 g of protein
alone did not change the serum glucose.

The student learns every number below from these values — GIP's kinetics on
the appetite module that holds GIP (``GIP_KINETICS``), the islet gains on the
metabolic module (``ISLET``). The teacher keeps them.
"""

from __future__ import annotations

from typing import Mapping

import torch

from .gastric import EMPTY_KCAL_PER_MIN, delivered_kcal
from .published import Published
from .types import MG_DL_PER_G

GLP1_B = 10.0
K_GLP1 = 0.2
GLP1_MEAL_GAIN = 0.7
GLP1_DUO_GAIN = 0.15

GIP_B = 10.0
K_GIP = 0.2  # same clearance as GLP-1; both are gone in minutes
K_INCRETIN = 10.0
# Half of the factor that used to sit on GLP-1 alone. When the two excesses
# are equal the sum is the old factor, so a meal that raises them together
# does not grow a second copy of the incretin effect.
INCRETIN_HALF = 2.0

# Vollmer breakfast: 360 kcal carbohydrate, 353 fat, 107 protein.
_MEAL_KCAL = 820.0
_CARB_G = 360.0 / 4.0
_FAT_G = 353.0 / 9.0
_WINDOW_MIN = 240.0
_OGTT_G = 75.0
VOLLMER_RATIO = 1.0 + 1.86
VOLLMER_RATIO_SE = 0.17

# One compartment empties at 2.13 kcal/min (faster while it holds more than
# 300 kcal, ``gastric.load_factor``), mixed in the proportion swallowed. The
# breakfast is still emptying at 240 min, so the ratio is of what has left by
# then, not of the plate. Everything derived from it here (``GIP_FAT_WEIGHT``,
# ``GIP_GAIN``) is only the starting value of a learned number (``GIP_KINETICS``) and
# is computed from the load law's constants, so it does not follow the student's
# learned load law (``gastric.LOAD``).
_DELIVERED = delivered_kcal(_MEAL_KCAL, int(_WINDOW_MIN)) / _MEAL_KCAL
# Its mean rate over that window, which is what its incretin excess is set at.
_BREAKFAST_KCAL_PER_MIN = _DELIVERED * _MEAL_KCAL / _WINDOW_MIN
_CARB_DELIVERED = _DELIVERED * _CARB_G
_FAT_DELIVERED = _DELIVERED * _FAT_G
# (carb + weight * fat) / 75 g = 2.86, and the glucose load is all carb.
GIP_FAT_WEIGHT = (VOLLMER_RATIO * _OGTT_G - _CARB_DELIVERED) / _FAT_DELIVERED

# Teacher GLP-1 secretion (PatientParams.glp1_meal_gain / k_glp1). While the
# Vollmer breakfast is emptying, GIP's excess is set equal to GLP-1's, which
# is the "nearly equally" operating point.
_GLP1_MEAL_GAIN = 0.7
_K_GLP1 = 0.2
_D_CARB = _BREAKFAST_KCAL_PER_MIN * (360.0 / _MEAL_KCAL) / 4.0
_D_FAT = _BREAKFAST_KCAL_PER_MIN * (353.0 / _MEAL_KCAL) / 9.0
_STIM = _D_CARB + GIP_FAT_WEIGHT * _D_FAT
_GLP1_EXCESS = (_GLP1_MEAL_GAIN / _K_GLP1) * _D_CARB * MG_DL_PER_G
GIP_GAIN = _GLP1_EXCESS * K_GIP / _STIM

# Salehi table, (1657 − 221) / 175 min.
GLP1_GN_PG = (1657.0 - 221.0) / 175.0
# Excess while 75 g of glucose (300 kcal) is leaving at 2.13 kcal/min.
SALEHI_GLP1_EXCESS = (
    (_GLP1_MEAL_GAIN / _K_GLP1) * (EMPTY_KCAL_PER_MIN / 4.0) * MG_DL_PER_G
)
_SAT_REF = SALEHI_GLP1_EXCESS / (SALEHI_GLP1_EXCESS + K_INCRETIN)

# µU/mL per minute, and pg/mL per minute, per gram of protein leaving the
# stomach. Both are zero when no protein is leaving, so fasting levels stay
# put. The pair is sized on Westphal's 50 g protein meal: insulin rises, and
# the 4 h glucose difference stays inside the fasting uncertainty of
# 0.1 mmol/L.
# Per gram per minute leaving the stomach. 1.0 µU/mL/min raises insulin by
# about 1 µU/mL while 50 g of protein is emptying. 3.5 pg/mL/min is the
# glucagon rise that puts the mixed meal's suppression back on its published
# −10 pg/mL once GLP-1 is holding glucagon down; a smaller rise lets that
# meal's glucose-and-insulin suppression win, and the protein meal's glucose
# then falls.
AMINO_INS_GAIN = 1.0
PROTEIN_GN_GAIN = 3.5

# Insulin secretion driven by absorbed nutrients, not by glucose above basal
# (which a mixed meal barely raises): µU/mL per minute per weighted gram
# leaving the stomach, times the incretin factor. Carbohydrate is not in the
# drive; glucose already secretes through ``gamma``. ``AMINO_INS_GAIN`` stays
# for the teacher (``knowledge/full_body.py``); the student's old protein-only
# term is replaced by this.
INS_NUT_GAIN = 4.0
INS_NUT_W_P = 2.0
INS_NUT_W_F = 0.5
# pg/mL per minute of glucagon per gram of absorbed amino acids: 3 x 2 x the
# protein-triggered rate above, so the drive that lifts insulin does not
# leave a mixed meal's glucagon suppressed.
GN_NUT_GAIN = 3.0 * 2.0 * PROTEIN_GN_GAIN
# Setpoint of basal insulin as a share of the normative centre.
INSULIN_SETPOINT_SCALE = 0.65

GLP1_KINETICS: dict[str, Published] = {
    "glp1_b": Published(GLP1_B, "Fasting plasma GLP-1 in healthy adults"),
    "k_glp1": Published(K_GLP1, "Plasma GLP-1 clearance"),
    "glp1_meal_gain": Published(
        GLP1_MEAL_GAIN, "Postprandial GLP-1 rise on carbohydrate appearance"),
    "glp1_duo_gain": Published(
        GLP1_DUO_GAIN, "L-cell GLP-1 release from duodenal fat and protein"),
}
GIP_KINETICS: dict[str, Published] = {
    "gip_b": Published(GIP_B, "Fasting plasma GIP in healthy adults"),
    "k_gip": Published(K_GIP, "Plasma GIP decay after an intravenous bolus"),
    "gip_gain": Published(
        GIP_GAIN, "Vilsbøll 2003: GIP beside GLP-1 after a meal at ordinary glucose"),
    "gip_fat_weight": Published(
        GIP_FAT_WEIGHT, "Vollmer 2008: integrated GIP after an 820 kcal breakfast against 75 g glucose"),
}
ISLET: dict[str, Published] = {
    "k_incretin": Published(
        K_INCRETIN, "Vilsbøll 2003: the insulin response to each incretin as its level rises"),
    "incretin_half": Published(
        INCRETIN_HALF, "Vilsbøll 2003: the incretins' share of the meal insulin response"),
    "glp1_gn_pg": Published(
        GLP1_GN_PG, "Salehi 2008: glucagon area with exendin-(9-39) after 75 g, glucose clamped"),
    "ins_nut_gain": Published(
        INS_NUT_GAIN, "Westphal 1990 and the mixed-meal insulin curves: secretion driven by absorbed amino acids and fat, scaled by the incretin factor"),
    "ins_nut_w_p": Published(INS_NUT_W_P, "Weight of an absorbed gram of protein in that drive"),
    "ins_nut_w_f": Published(INS_NUT_W_F, "Weight of an absorbed gram of fat in that drive"),
    "gn_nut_gain": Published(
        GN_NUT_GAIN, "Westphal 1990: glucagon after protein alone, with the mixed meal's glucagon kept"),
    "protein_gn_gain": Published(
        PROTEIN_GN_GAIN, "Westphal 1990: glucagon after 50 g of protein alone, glucose unchanged"),
}


def glucagon_from_protein(protein_g: float) -> float:
    return PROTEIN_GN_GAIN * max(protein_g, 0.0)


def glucagon_from_protein_t(protein_g: torch.Tensor, islet: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return islet["protein_gn_gain"] * torch.clamp(protein_g, min=0.0)


def _sat(excess: float) -> float:
    e = excess if excess > 0.0 else 0.0
    return e / (e + K_INCRETIN)


def incretin_factor(glp1_excess: float, gip_excess: float) -> float:
    """1 at basal GLP-1 and basal GIP."""
    return 1.0 + INCRETIN_HALF * (_sat(glp1_excess) + _sat(gip_excess))


def gip_rate(gip: float, carb_g: float, fat_g: float) -> float:
    stim = max(carb_g, 0.0) + GIP_FAT_WEIGHT * max(fat_g, 0.0)
    return -K_GIP * (gip - GIP_B) + GIP_GAIN * stim


def glp1_glucagon_rate(glp1_excess: float, k_gn: float) -> float:
    """pg/mL per minute. Zero at basal GLP-1.

    At ``SALEHI_GLP1_EXCESS`` the glucagon equilibrium is ``GLP1_GN_PG`` lower
    than it is with GLP-1 at basal. ``k_gn`` cancels in that equilibrium.
    """
    drop = GLP1_GN_PG * _sat(glp1_excess) / _SAT_REF
    return drop * k_gn


def amino_insulin_rate(protein_g: float) -> float:
    """µU/mL per minute. Zero when no protein is leaving the stomach."""
    return AMINO_INS_GAIN * max(protein_g, 0.0)


def _sat_t(excess: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    e = torch.clamp(excess, min=0.0)
    return e / (e + k)


def incretin_factor_t(
    glp1_excess: torch.Tensor, gip_excess: torch.Tensor, islet: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    k = islet["k_incretin"]
    return 1.0 + islet["incretin_half"] * (_sat_t(glp1_excess, k) + _sat_t(gip_excess, k))


# --- Incretin at ordinary glucose (soma's GLP-1 result; see ../soma/STATE.md) -----------
# Soma's beta-cell secretes to GLP-1 at ordinary glucose, not only above the fasting
# setpoint. With structural GLP-1 and GIP kinetics, fasted levels sit identically at
# glp1_b / gip_b (zero fasting drift), so no deadband or global switch is needed.
# The gain starts at zero and is kept non-negative.
INC_GLU_THRESHOLD = 90.0      # mg/dL: where the sigmoid of G is one half (initial value)
INC_GLU_WIDTH = 10.0          # mg/dL: its width (initial value)
INC_GLU_STIM_FLOOR = 20.0     # mg/dL of stimulus the term stands for at full gate


def hold_incretin_gain_nonneg(optimizer: torch.optim.Optimizer, gain: torch.nn.Parameter) -> None:
    """After every step of ``optimizer``, clamp ``gain`` to at least 0."""
    def _clamp(*_args, **_kwargs) -> None:
        with torch.no_grad():
            gain.clamp_(min=0.0)
    optimizer.register_step_post_hook(_clamp)
    _clamp()


def incretin_at_glucose_t(
    incretin: torch.Tensor, fasted_incretin: torch.Tensor, glucose: torch.Tensor,
    gain: torch.Tensor, threshold: torch.Tensor, width: torch.Tensor,
) -> torch.Tensor:
    """The dimensionless drive (a stimulus in mg/dL): zero when the incretin factor is at or
    below the person's fasted one, so a fasted person gets none of it."""
    excess = torch.relu(incretin - fasted_incretin)
    return gain * INC_GLU_STIM_FLOOR * excess * torch.sigmoid((glucose - threshold) / width)


def glp1_rate_t(
    glp1: torch.Tensor, ra_carb: torch.Tensor, duo_fat: torch.Tensor, duo_prot: torch.Tensor,
    kinetics: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Structural GLP-1 rate (pmol/L/min). Resting fixed point is identically ``glp1_b``."""
    return (
        -kinetics["k_glp1"] * (glp1 - kinetics["glp1_b"])
        + kinetics["glp1_meal_gain"] * torch.clamp(ra_carb, min=0.0)
        + kinetics["glp1_duo_gain"] * (torch.clamp(duo_fat, min=0.0) + torch.clamp(duo_prot, min=0.0))
    )


def gip_rate_t(
    gip: torch.Tensor, carb_g: torch.Tensor, fat_g: torch.Tensor,
    kinetics: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    stim = torch.clamp(carb_g, min=0.0) + kinetics["gip_fat_weight"] * torch.clamp(fat_g, min=0.0)
    return -kinetics["k_gip"] * (gip - kinetics["gip_b"]) + kinetics["gip_gain"] * stim


def glp1_glucagon_rate_t(
    glp1_excess: torch.Tensor, k_gn: torch.Tensor, islet: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """At ``SALEHI_GLP1_EXCESS`` the drop is ``glp1_gn_pg``, whatever the saturation."""
    k = islet["k_incretin"]
    salehi = glp1_excess.new_tensor(SALEHI_GLP1_EXCESS)
    drop = islet["glp1_gn_pg"] * _sat_t(glp1_excess, k) / _sat_t(salehi, k)
    return drop * k_gn


def nutrient_insulin_rate_t(
    protein_g: torch.Tensor, fat_g: torch.Tensor, incretin: torch.Tensor,
    islet: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """µU/mL per minute. Zero when no protein or fat is leaving the stomach."""
    drive = (islet["ins_nut_w_p"] * torch.clamp(protein_g, min=0.0)
             + islet["ins_nut_w_f"] * torch.clamp(fat_g, min=0.0))
    return islet["ins_nut_gain"] * incretin * drive


def nutrient_glucagon_rate_t(protein_g: torch.Tensor, islet: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """pg/mL per minute. Zero when no protein is leaving the stomach."""
    return islet["gn_nut_gain"] * torch.clamp(protein_g, min=0.0)
