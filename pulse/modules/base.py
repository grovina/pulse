"""Base module classes for the modular physiology architecture.

Every organ module inherits from ``PhysiologyModule`` and implements
explicit, structurally grounded physiological dynamics with learnable
population parameters and linear per-person factor maps.

THE RATE IS SPLIT BY WHAT IT DEPENDS ON:
  - ``constants(embedding)``: per-person setpoints and population constants
    (computed once per rollout).
  - ``bind_body(const, body)``: cross-organ quantities held once for the body.
  - ``drives(external, coupling, time_features, const)``: protocol-only terms
    (computed once across the rollout window).
  - ``step(state, coupling, const, drv, raw)``: state-dependent rate per minute.

``forward`` composes the same pieces for a single time point, so there is one
implementation of the physiology, not two.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from ..types import MG_DL_PER_G, TIME_FEATURES_DIM


def inv_softplus(y: float) -> float:
    """Inverse of ``F.softplus`` for positive ``y``."""
    return math.log(math.expm1(float(y)))


def inv_sigmoid_band(val: float, lo: float, span: float) -> float:
    """Inverse of ``lo + span * sigmoid(x)``."""
    p = (float(val) - float(lo)) / float(span)
    return math.log(p / (1.0 - p))


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def compute_time_features(t_minutes: torch.Tensor) -> torch.Tensor:
    """Cyclic time encoding: first and second harmonic of the 24 h clock.

    ``[sin θ, cos θ, sin 2θ, cos 2θ]`` with ``θ = 2π·hour/24``. Continuous and
    periodic by construction.
    """
    theta = 2 * math.pi * (t_minutes / 60.0) / 24.0
    return torch.stack([
        torch.sin(theta),
        torch.cos(theta),
        torch.sin(2 * theta),
        torch.cos(2 * theta),
    ], dim=-1)


def hour_from_time_features(time_features: torch.Tensor) -> torch.Tensor:
    """Hour of day in ``[0, 24)`` from ``[sin θ, cos θ, ...]``."""
    theta = torch.atan2(time_features[..., 0], time_features[..., 1])
    return (theta / (2.0 * math.pi) * 24.0) % 24.0


class PhysiologyModule(nn.Module):
    """Contract shared by every organ module."""

    #: Names of the external channels this module reads, in input order.
    external_inputs: tuple[str, ...] = ("activity", "sleep_wake")

    #: ``types.OBSERVABLES`` this module's law computes, returned by ``step_published``.
    observables: tuple[str, ...] = ()

    #: For a learnable population parameter of this module (local name), the study
    #: whose protocol would identify it.
    identified_by: dict[str, str] = {}

    n_state: int
    n_coupling: int
    embedding_dim: int

    def _register_species_scale(
        self,
        typicals: list[float],
        norm_scales: list[float],
        raw_floors: Optional[list[float]] = None,
    ) -> None:
        if raw_floors is None:
            raw_floors = [0.0] * len(typicals)
        self.register_buffer("typical_val", torch.tensor(typicals, dtype=torch.float32))
        self.register_buffer("norm_scale_val", torch.tensor(norm_scales, dtype=torch.float32))
        self.register_buffer("raw_floor", torch.tensor(raw_floors, dtype=torch.float32))

    def raw_state(self, state: torch.Tensor) -> torch.Tensor:
        """Rebuild raw concentrations from normalized state, floored at ``raw_floor``."""
        return torch.maximum(self.typical_val + self.norm_scale_val * state, self.raw_floor)

    def constants(self, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        return {}

    def bind_body(
        self,
        const: dict[str, torch.Tensor],
        body: dict[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor]:
        return const

    def drives(
        self,
        external: torch.Tensor,
        coupling: torch.Tensor,
        time_features: torch.Tensor,
        const: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {}

    def step(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
    ) -> torch.Tensor:
        raise NotImplementedError

    def step_published(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        const: dict[str, torch.Tensor],
        drv: dict[str, torch.Tensor],
        raw: dict[object, torch.Tensor],
        observe: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.step(state, coupling, const, drv, raw), {}

    def forward_published(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        external: torch.Tensor,
        embedding: torch.Tensor,
        time_features: torch.Tensor,
        body: dict[str, torch.Tensor] | None = None,
        extra_drives: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        const = self.bind_body(self.constants(embedding), body)
        drv = self.drives(external, coupling, time_features, const)
        if extra_drives:
            drv = {**drv, **extra_drives}
        return self.step_published(state, coupling, const, drv, {})

    def forward(
        self,
        state: torch.Tensor,
        coupling: torch.Tensor,
        external: torch.Tensor,
        embedding: torch.Tensor,
        time_features: torch.Tensor,
        body: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        rate, _published = self.forward_published(
            state, coupling, external, embedding, time_features, body)
        return rate


class GutModuleBase(nn.Module):
    """Per-person macronutrient bioavailability for gut absorption.

    The time course is the shared gastric emptying compartment (``pulse.gastric``).
    This module holds only the per-person absorbed fraction for each macro
    (glucose, lipid, amino), bounded in ``(0, 1)`` via sigmoid so the gut cannot
    absorb more mass than was ingested (A9 mass-conservation bound).
    """

    N_MACROS: int = 3
    N_APPEARANCE: int = 3
    APPEARANCE_UNITS_PER_G: tuple[float, float, float] = (MG_DL_PER_G, 3.0, 3.0)
    F_BIO_INIT_FRACTION: float = 0.8
    FLAG_GATE_SCALE_G: float = 20.0

    def __init__(self, embedding_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.register_buffer(
            "appearance_units_per_g",
            torch.tensor(self.APPEARANCE_UNITS_PER_G, dtype=torch.float32),
        )
        # Single linear map from person code to the 3 bioavailability logits.
        # Small weight init keeps the zero embedding at exact F_BIO_INIT_FRACTION
        # while giving d(appearance)/d(embedding) a live signal from step 0.
        self.bio_head = nn.Linear(embedding_dim, self.N_MACROS)
        with torch.no_grad():
            nn.init.normal_(self.bio_head.weight, std=0.01)
            self.bio_head.bias.fill_(_logit(self.F_BIO_INIT_FRACTION))

    def bioavailable_logit(self, embedding: torch.Tensor) -> torch.Tensor:
        """``[..., 3]`` — logit of ``bioavailable_fraction`` for (glucose, lipid, amino)."""
        return self.bio_head(embedding)

    def bioavailable_fraction(self, embedding: torch.Tensor) -> torch.Tensor:
        """``[..., 3]`` — absorbed share of each ingested macro, in ``(0, 1)``."""
        return torch.sigmoid(self.bio_head(embedding))

    def f_bio(self, embedding: torch.Tensor) -> torch.Tensor:
        """``[..., 3]`` — appearance units per ingested gram."""
        return self.appearance_units_per_g * self.bioavailable_fraction(embedding)
