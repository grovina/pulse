"""
Hepatobiliary module — the enterohepatic circulation of bile acids.

Four states in series, mirroring the teacher (`knowledge/full_body.py`, iter 95):

    meal lipid/protein ──> [cck] ──gate──> [gallbladder_bile] ──> [intestinal_bile]
                                  ^                                       │
                          canalicular export                   ileal reabsorption ~95%
                                  │                                       v
                            hepatocyte <──────── portal return ───────────┘
                                  │
                         first-pass extraction ──> spillover ──> [bile_acids]

Sourced anchors and the design rationale: `docs/iter95-biliary-anchors.md`. In short:
the axis is entered at the MEDIATOR (bile acids) rather than at the damage readouts
(ALP/GGT/ALT/bilirubin), because those have no driver in this state vector and would
ship as constants — and the iter-94 ruler finding is that the gate cannot tell a
constant from a simulator. Cholestasis IS failure of canalicular export, so modelling
that step explicitly means the enzymes later hang off impairment of a step that
already exists.

WHICH STATES GET WHICH SHAPE. The iter-95 lesson (see `modules/base.py`) is that the
shape must match what the state physically IS:

  cck               a secreted, fast-cleared hormone — mass action at the population
                    rate (basal production and clearance are the same constant, so
                    the resting level is the typical for every person) plus a
                    structural meal-driven secretion term.
  gallbladder_bile  a POOL. Explicit flux balance with a headroom bracket, filled by
                    HEPATIC EXPORT (portal return + synthesis), emptied by a CCK gate
                    at the structural ejection rate.
  intestinal_bile   a transit compartment. Receives what the gallbladder ejects plus
                    the export that bypasses a full/contracting gallbladder; drains at
                    the ileal-uptake rate — pure transport.
  bile_acids        serum concentration. Spillover of unextracted portal return is the
                    source; clearance returns to hepatic secretion.
                    Lowering canalicular extraction raises serum (cholestasis).

Portal return is partitioned: extraction·portal is re-secreted, (1−extraction)·portal
spills to serum, serum clearance returns to bile. Conservation:
d(GB + INT) + dBA/spill_gain = synthesis − faecal loss.

Hepatic export is extracted portal return + the serum clearance that returns to bile +
synthesis, so the loop is closed and the mmol pool is conserved by construction. CCK and
bile acids relax as `prod·prod_scale + source − cons·cons_scale·raw`, so a below-typical
fasting level is representable.

ALL FOUR HEADS ARE ConstantFluxHead. They take their slot in the (prod, cons) protocol
and carry no parameters: production and clearance are the population constants
(`prod_scale`, `cons_scale`), the same for every person. What a loss can move is the
structural rates declared below (`log_cck_*_gain`, `log_k_eject`, `log_k_ileal`,
`log_k_ba`, `log_ba_spill_gain`, `log_k_canalicular`, `log_k_gb_basal`).

THE CCK REFERENCE IS A CONSTANT, NOT A HEAD. ``cck_b`` is the level the gallbladder
gate (``relu(cck − cck_b)``) is measured from: the marker's typical, 1.0 pmol/L, for
every person, which is the teacher's ``CCK_b`` (``randomize_params`` never draws it).
Iter 98 gave it a ``cck_baseline_net`` (×0.5 to ×2.0 per embedding) that nothing could
identify: no patient has a CCK basal to recover; the only signals that score this
module's states take DETACHED embeddings (the cohort statistics are population targets,
the cold-distill references are the typical person's); and no module reads a
hepatobiliary state, so its effect on the taped vitals is exactly 0. A per-person head
with no supervision path is free authority, and iter 109 measured what that does: the
glucagon-basal head took the prior person from 70 to 98 pg/mL while liver, ketones and
glucose were unchanged when it was zeroed, because every gate downstream is normalized
to the person's OWN basal. The person's CCK LEVEL is still representable: it is the
fixed point of the ``cck`` head's production and clearance, read against this one
reference.
"""

import math

import torch
import torch.nn as nn

from .base import PhysiologyModule
from ..gastric import EMPTY_KCAL_PER_MIN, simulate_meals
from ..published import Published, PublishedNumbers
from ..types import DUODENAL_DIM, MODULE_COUPLING_CHANNELS, MODULE_MARKER_INDICES, NORM_CENTER, NORM_SCALE

# Species order matches MODULE_MARKER_INDICES["hepatobiliary"]:
#   0: cck, 1: gallbladder_bile, 2: intestinal_bile, 3: bile_acids
_CCK_IDX = 0
_GB_IDX = 1
_INT_IDX = 2
_BA_IDX = 3

_TYPICALS = [NORM_CENTER[i] for i in MODULE_MARKER_INDICES["hepatobiliary"]]
_NORM_SCALES = [NORM_SCALE[i] for i in MODULE_MARKER_INDICES["hepatobiliary"]]
_CONS_SCALES = [0.35, 0.02, 0.02, 0.03]

# Coupling: duodenal fat, protein (carbohydrate is delivered but I-cells ignore it).
_N_COUPLING = len(MODULE_COUPLING_CHANNELS["hepatobiliary"])
_FAT_DUO_IDX = 0
_PROT_DUO_IDX = 1

# External inputs: activity (1) + sleep_wake (1) = 2, matching every other module.
_N_EXTERNAL = 2

# --- structural constants, all mirroring the teacher's calibrated values -----------
# Bounded learned rates. Bands are wide enough to contain the teacher's value with
# margin; they exist because these are physical rate constants with known units, not
# to force any particular behaviour.
_K_EJECT_MIN, _K_EJECT_RANGE, _K_EJECT_INIT = 0.005, 0.075, 0.030   # /min, teacher 0.030
_K_ILEAL_MIN, _K_ILEAL_RANGE, _K_ILEAL_INIT = 0.004, 0.036, 0.013   # /min, teacher 0.013
# Hepatic de-novo synthesis scale (mmol/min per unit of the head's learned gain). At the
# init gain (softplus(0) ≈ 0.69) this is 0.7e-3 mmol/min, which at typical intestinal
# content (1 mmol, k_ileal 0.013) replaces the faecal loss (0.05·0.013·1 = 0.65e-3), so
# the loop is stationary at typical from the start.
_SYNTH_SCALE = 1.0e-3
_K_BASAL_MIN, _K_BASAL_RANGE, _K_BASAL_INIT = 0.0004, 0.008, 0.0026
# µmol/L per mmol/min of unextracted portal return. Teacher derives this so BA_b
# is the mass-action fixed point; 145.7 is that derived default.
_BA_SPILL_GAIN_INIT = 145.7

# Hand-set numbers of the enterohepatic loop, learned from these values. Each study names
# the protocol that would identify the number; none is a published measurement.
BILE_LOOP: dict[str, Published] = {
    "k_cck_gb": Published(
        2.5, "hand-set in the hepatobiliary module (the teacher's K_cck_gb): CCK excess "
             "(pmol/L above basal) at half-maximal gallbladder contraction; identified by "
             "gallbladder emptying against plasma CCK"),
    "f_ileal": Published(
        0.95, "hand-set in the hepatobiliary module: share of the bile acid taken up in the "
              "ileum that returns to the portal vein, the rest is faecal loss; identified by "
              "faecal bile acid loss",
        fraction=True),
    "hep_extraction": Published(
        0.90, "hand-set in the hepatobiliary module: first-pass hepatic extraction of portal "
              "bile acid at a healthy canalicular rate; identified by serum bile acids after a meal",
        fraction=True),
    "canalicular_offset": Published(
        0.15, "hand-set in the hepatobiliary module: canalicular rate at half the healthy "
              "extraction; identified by serum bile acids across impaired canalicular export"),
    "k_mmc_fed": Published(
        0.05, "hand-set in the hepatobiliary module: duodenal delivery (g/min) at half the "
              "fed gate that stops basal gallbladder emptying; identified by gallbladder "
              "volume across fasting and feeding"),
    "gb_capacity_frac": Published(
        1.5, "hand-set in the hepatobiliary module: gallbladder bile capacity as a multiple of "
             "the typical content, so the store fills between meals and the first meal of the "
             "day gives the largest bile acid excursion; identified by gallbladder filling "
             "between meals"),
}


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class DuodenalDeliveryKernel(nn.Module):
    """Nutrient delivery INTO THE DUODENUM (g/min) — the gastric compartment.

    The same calorie rate as the teacher (``pulse.gastric``). Fat, protein and
    carbohydrate leave in proportion to the calories still in the stomach.
    This is not the gut module's systemic appearance: that multiplies the same
    grams by the bioavailable fraction. Duodenal I-cells see the grams.

    It takes no embedding. The rate is the population constant unless the caller
    passes the gastric module's parameter.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("_anchor", torch.zeros(()), persistent=False)

    def forward_window(
        self,
        times: torch.Tensor,
        meals: list,
        kcal_per_min: torch.Tensor | float = EMPTY_KCAL_PER_MIN,
    ) -> torch.Tensor:
        """Delivery at every time in ``times`` -> ``[T, 3]`` (fat, protein, carb)."""
        device = self._anchor.device
        queried = int(times.shape[0])
        if not meals:
            return torch.zeros(queried, DUODENAL_DIM, dtype=torch.float32, device=device)
        times = times.to(device)
        last = int(times.detach().amax().item())
        horizon = max(last + 1, queried)
        left = simulate_meals(horizon, [meals], kcal_per_min, device)[0][0]
        idx = times.round().to(torch.long).clamp(0, horizon - 1)
        return self.delivery(left.index_select(0, idx))

    @staticmethod
    def delivery(grams: torch.Tensor) -> torch.Tensor:
        """Duodenal (fat, protein, carb) delivery from the stomach's outflow
        (carb, protein, fat) in the last dimension, whatever leads it."""
        return torch.stack([grams[..., 2], grams[..., 1], grams[..., 0]], dim=-1)

    def forward(
        self,
        t_minutes: torch.Tensor,
        meals: list,
        kcal_per_min: torch.Tensor | float = EMPTY_KCAL_PER_MIN,
    ) -> torch.Tensor:
        t = float(t_minutes) if not torch.is_tensor(t_minutes) else float(t_minutes.item())
        times = torch.tensor([t], dtype=torch.float32, device=self._anchor.device)
        return self.forward_window(times, meals, kcal_per_min).squeeze(0)


class HepatobiliaryModule(PhysiologyModule):
    """The enterohepatic loop. Every rate is structural."""

    identified_by = {
        "log_cck_fat_gain": (
            "Plasma CCK while duodenal fat arrives at a steady rate. "
            "Liddle 1985's spike is the early emptying this stomach does not have"
        ),
        "log_cck_prot_gain": (
            "Plasma CCK while duodenal protein arrives at a steady rate. "
            "Liddle 1985's spike is the early emptying this stomach does not have"
        ),
    }

    def __init__(self, embedding_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.n_state = 4
        self.n_species = 4
        self.n_coupling = _N_COUPLING
        self.embedding_dim = embedding_dim
        self._register_species_scale(_TYPICALS, _NORM_SCALES)
        prod_scales = [c * t for c, t in zip(_CONS_SCALES, _TYPICALS)]
        self.register_buffer("prod_scale", torch.tensor(prod_scales, dtype=torch.float32))
        self.register_buffer("cons_scale", torch.tensor(_CONS_SCALES, dtype=torch.float32))

        # CCK secretion gains, per (g/min) of duodenal delivery. Structural rather than
        # buried in the head's MLP so meal→CCK amplitude stays reachable by gradient —
        # the same reason glucose carries an explicit Ra (PRD, mass-action relaxations).
        self.log_cck_fat_gain = nn.Parameter(torch.tensor(math.log(2.25)))
        self.log_cck_prot_gain = nn.Parameter(torch.tensor(math.log(0.79)))
        self.log_k_eject = nn.Parameter(
            torch.tensor(_logit((_K_EJECT_INIT - _K_EJECT_MIN) / _K_EJECT_RANGE)))
        self.log_k_ileal = nn.Parameter(
            torch.tensor(_logit((_K_ILEAL_INIT - _K_ILEAL_MIN) / _K_ILEAL_RANGE)))
        self.log_ba_spill_gain = nn.Parameter(
            torch.tensor(math.log(_BA_SPILL_GAIN_INIT)))
        self.log_k_ba = nn.Parameter(torch.tensor(math.log(0.03)))
        self.log_k_canalicular = nn.Parameter(torch.tensor(0.0))  # exp(0) = 1, healthy
        self.log_k_gb_basal = nn.Parameter(
            torch.tensor(_logit((_K_BASAL_INIT - _K_BASAL_MIN) / _K_BASAL_RANGE)))
        self.loop = PublishedNumbers(BILE_LOOP)

    def cck_setpoint_raw(self, embedding: torch.Tensor) -> torch.Tensor:
        """One value for every person: a head here has nothing that could identify it
        (module docstring)."""
        return self.log_cck_fat_gain.new_full(embedding.shape[:-1], _TYPICALS[_CCK_IDX])

    # ---- the loop, split by what it depends on (see base.PhysiologyModule) ---------

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        k_can = torch.exp(self.log_k_canalicular)
        loop = self.loop()
        offset = loop["canalicular_offset"]
        extraction = (loop["hep_extraction"] * (k_can / (k_can + offset))
                      / (1.0 / (1.0 + offset)))
        return {
            **loop,
            "cck_b": self.cck_setpoint_raw(embedding),
            "cck_fat_gain": torch.exp(self.log_cck_fat_gain),
            "cck_prot_gain": torch.exp(self.log_cck_prot_gain),
            "k_eject": _K_EJECT_MIN + _K_EJECT_RANGE * torch.sigmoid(self.log_k_eject),
            "k_basal": _K_BASAL_MIN + _K_BASAL_RANGE * torch.sigmoid(self.log_k_gb_basal),
            "k_ileal": _K_ILEAL_MIN + _K_ILEAL_RANGE * torch.sigmoid(self.log_k_ileal),
            "extraction": extraction.clamp(0.0, 0.995),
            "unextracted": 1.0 - extraction.clamp(0.0, 0.995),
            "spill_gain": torch.exp(self.log_ba_spill_gain),
            "k_ba": torch.exp(self.log_k_ba),
            "cck_prod_scale": self.prod_scale[_CCK_IDX],
            "cck_cons_scale": self.cons_scale[_CCK_IDX],
        }

    def drives(
        self,
        external: torch.Tensor,
        coupling: torch.Tensor,
        time_features: torch.Tensor,
        const: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Meal-driven CCK secretion and the fed gate on the migrating motor complex."""
        fat_duo = coupling[..., _FAT_DUO_IDX]
        prot_duo = coupling[..., _PROT_DUO_IDX]
        duo_total = fat_duo + prot_duo
        fed_gate = duo_total / (duo_total + const["k_mmc_fed"])
        return {
            "cck_secretion": const["cck_fat_gain"] * fat_duo + const["cck_prot_gain"] * prot_duo,
            "gb_basal_empty": const["k_basal"] * (1.0 - fed_gate),
        }

    def state_fluxes(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        c: dict[str, torch.Tensor],
        d: dict[str, torch.Tensor],
        raw_heads: dict[object, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Every state-dependent flux of the loop (mmol/min unless noted)."""
        relu = nn.functional.relu
        raw = self.raw_state(state)
        cck_raw = raw[..., _CCK_IDX]
        gb_raw = raw[..., _GB_IDX]
        int_raw = raw[..., _INT_IDX]
        ba_raw = raw[..., _BA_IDX]

        cck_basal = c["cck_prod_scale"]
        cck_clearance = c["cck_cons_scale"] * cck_raw

        cck_excess = relu(cck_raw - c["cck_b"])
        contraction = cck_excess / (cck_excess + c["k_cck_gb"])
        gb_empty = (
            c["k_eject"] * contraction * gb_raw
            + d["gb_basal_empty"] * gb_raw
        )

        ileal_uptake = c["k_ileal"] * int_raw
        portal_return = c["f_ileal"] * ileal_uptake
        fecal_loss = ileal_uptake - portal_return

        extraction = c["extraction"]
        spillover = c["unextracted"] * portal_return
        extracted = extraction * portal_return

        spill_gain = c["spill_gain"]
        ba_clearance = c["k_ba"] * ba_raw
        serum_return = ba_clearance / spill_gain
        ba_spill = spill_gain * spillover
        synthesis = _SYNTH_SCALE
        export = extracted + serum_return + synthesis
        capacity = c["gb_capacity_frac"] * _TYPICALS[_GB_IDX]
        headroom = relu(1.0 - gb_raw / capacity)
        to_gallbladder = export * headroom * (1.0 - contraction)
        to_intestine = export - to_gallbladder

        return {
            "cck_basal": cck_basal, "cck_clearance": cck_clearance,
            "contraction": contraction, "gb_empty": gb_empty,
            "ileal_uptake": ileal_uptake, "portal_return": portal_return,
            "fecal_loss": fecal_loss, "spillover": spillover, "extracted": extracted,
            "synthesis": synthesis, "export": export, "serum_return": serum_return,
            "to_gallbladder": to_gallbladder, "to_intestine": to_intestine,
            "ba_spill": ba_spill, "ba_clearance": ba_clearance,
        }

    def step(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
    ) -> torch.Tensor:
        f = self.state_fluxes(state, coupling, const, drv, raw)
        return torch.stack([
            f["cck_basal"] + drv["cck_secretion"] - f["cck_clearance"],
            f["to_gallbladder"] - f["gb_empty"],
            f["gb_empty"] + f["to_intestine"] - f["ileal_uptake"],
            f["ba_spill"] - f["ba_clearance"],
        ], dim=-1)

    def fluxes(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        external: torch.Tensor,
        embedding: torch.Tensor,
        time_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Every named flux of the loop at one time point (mmol/min unless noted);
        ``step`` assembles the rates from the same terms, tests and probes read them."""
        c = self.constants(embedding)
        d = self.drives(external, coupling, time_features, c)
        return {**c, **d, **self.state_fluxes(state, coupling, c, d, {})}
