"""Gut bioavailability and gastric-emptying appearance properties.

``GutModule`` combines the shared gastric emptying compartment (``pulse.gastric``)
with per-person macronutrient bioavailability ``f_bio = APPEARANCE_UNITS_PER_G · σ(bio_head(emb))``.
Absorbed mass never exceeds ingested mass (A9 conservation bound), and a fresh module
starts at ``F_BIO_INIT_FRACTION = 0.8`` on all three macronutrients.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pulse.knowledge.full_body import PatientParams, compute_absorption_profile
from pulse.modules.base import GutModuleBase
from pulse.modules.gut import GutModule, MEAL_ACTIVE_WINDOW_MIN, MealEvent

_MEAL = [MealEvent(time=0.0, carbs=60.0, fats=20.0, proteins=25.0)]
_MACROS = torch.tensor([60.0, 20.0, 25.0])


def _perturbed_gut(seed: int, std: float = 0.7) -> GutModule:
    torch.manual_seed(seed)
    gut = GutModule(embedding_dim=8, hidden_dim=16)
    with torch.no_grad():
        w = gut.kernel.bio_head.weight
        w.add_(std * torch.randn_like(w))
    gut.eval()
    return gut


class TestGutConservationAndDecay(unittest.TestCase):
    def test_integral_equals_f_bio_times_ingested_mass(self) -> None:
        """∫ appearance_j dt = macros_j · f_bio_j (diagonal: carbs do not appear as lipid)."""
        gut = _perturbed_gut(1)
        times = torch.arange(0, 1200, dtype=torch.float32)
        for _ in range(6):
            emb = 2.0 * torch.randn(8)
            with torch.no_grad():
                curve = gut.forward_window(times, _MEAL, emb)
                f_bio = gut.kernel.f_bio(emb)
            auc = curve[:, :3].sum(dim=0)
            expected = _MACROS * f_bio
            torch.testing.assert_close(auc, expected, rtol=2e-3, atol=1e-3)

    def test_kernel_decays_monotonically_after_its_peak(self) -> None:
        gut = _perturbed_gut(3)
        times = torch.arange(0, 600, dtype=torch.float32)
        for _ in range(4):
            emb = 2.0 * torch.randn(8)
            with torch.no_grad():
                out = gut.forward_window(times, _MEAL, emb)[:, 0]
            self.assertGreaterEqual(float(out[0]), float(out.max()) * (1 - 1e-5))
            self.assertTrue(bool((out[1:] <= out[:-1] + 1e-5).all()))

    def test_kernel_is_diagonal(self) -> None:
        """Carbohydrate does not appear on the lipid or amino channel."""
        gut = GutModule(embedding_dim=8, hidden_dim=16)
        gut.eval()
        meal = [MealEvent(time=0.0, carbs=60.0, fats=0.0, proteins=0.0)]
        times = torch.arange(0, 400, dtype=torch.float32)
        with torch.no_grad():
            out = gut.forward_window(times, meal, torch.zeros(8))
        self.assertGreater(float(out[:, 0].max()), 0.1)
        self.assertLess(float(out[:, 1].abs().max()), 1e-6)
        self.assertLess(float(out[:, 2].abs().max()), 1e-6)


class TestFreshKernelIsPhysiological(unittest.TestCase):
    """A freshly built gut (zero embedding, no training) against the teacher's
    absorption profile for a 60/20/25 g meal."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.gut = GutModule(embedding_dim=16, hidden_dim=32)
        self.gut.eval()
        times = torch.arange(0, 600, dtype=torch.float32)
        with torch.no_grad():
            self.student = self.gut.forward_window(times, _MEAL, torch.zeros(16)).numpy()
        p = PatientParams()
        self.teacher = np.array(
            [compute_absorption_profile(float(t), [(0.0, 60.0, 20.0, 25.0)], p) for t in range(600)])

    def test_appearance_is_at_the_cap_from_the_first_minute(self) -> None:
        self.assertGreaterEqual(float(self.student[0, 0]), float(self.student[:, 0].max()) * (1 - 1e-5))
        early = self.student[:30, 0]
        self.assertTrue(bool((early[1:] <= early[:-1] * (1 + 1e-6)).all()))
        self.assertLess(float(early.max() - early.min()) / float(early.max()), 0.15)

    def test_fat_in_the_same_meal_slows_the_carbohydrate(self) -> None:
        carb_only = [MealEvent(time=0.0, carbs=60.0, fats=0.0, proteins=0.0)]
        with_fat = [MealEvent(time=0.0, carbs=60.0, fats=20.0, proteins=25.0)]
        times = torch.arange(0, 600, dtype=torch.float32)
        with torch.no_grad():
            plain = self.gut.forward_window(times, carb_only, torch.zeros(16))
            mixed = self.gut.forward_window(times, with_fat, torch.zeros(16))
        self.assertLess(float(mixed[0, 0]), 0.6 * float(plain[0, 0]))
        self.assertGreater(int((mixed[:, 0] > 1e-3).sum()), int((plain[:, 0] > 1e-3).sum()))

    def test_auc_is_the_init_fraction_of_the_teacher_within_10_percent(self) -> None:
        frac = GutModuleBase.F_BIO_INIT_FRACTION
        for ch in range(3):
            s = self.student[:, ch].sum()
            t = frac * self.teacher[:, ch].sum()
            self.assertLess(abs(s - t) / t, 0.10, msg=f"channel {ch}: student {s:.1f} target {t:.1f}")

    def test_peak_is_the_init_fraction_of_the_teacher_within_20_percent(self) -> None:
        frac = GutModuleBase.F_BIO_INIT_FRACTION
        for ch in range(3):
            s = self.student[:, ch].max()
            t = frac * self.teacher[:, ch].max()
            self.assertLess(abs(s - t) / t, 0.20, msg=f"channel {ch}: student {s:.3f} target {t:.3f}")

    def test_the_shape_is_the_teacher_shape_up_to_that_one_scalar(self) -> None:
        frac = GutModuleBase.F_BIO_INIT_FRACTION
        for ch in range(3):
            t = self.teacher[:, ch]
            s = self.student[:, ch] / frac
            peak = float(t.max())
            self.assertLess(float(np.abs(s - t).max()) / peak, 0.15, msg=f"channel {ch}")

    def test_no_nan_anywhere(self) -> None:
        self.assertFalse(np.isnan(self.student).any())


class TestBioavailabilityIsBounded(unittest.TestCase):
    """PLAN A9: ``f_bio = APPEARANCE_UNITS_PER_G · σ(bio_head(emb))``, so ABSORBED ≤ INGESTED."""

    def test_fraction_is_in_the_unit_interval_for_any_embedding(self) -> None:
        units = torch.tensor(GutModuleBase.APPEARANCE_UNITS_PER_G)
        for seed in range(4):
            gut = _perturbed_gut(seed, std=0.5)
            g = torch.Generator().manual_seed(seed)
            for scale in (0.0, 1.0, 3.0, 8.0):
                emb = scale * torch.randn(16, 8, generator=g)
                with torch.no_grad():
                    frac = gut.kernel.bioavailable_fraction(emb)
                    f_bio = gut.kernel.f_bio(emb)
                where = f"seed {seed} scale {scale:g}"
                self.assertEqual(frac.shape, (16, 3))
                self.assertTrue(bool((frac >= 0.0).all()), msg=where)
                self.assertTrue(bool((frac <= 1.0).all()), msg=where)
                torch.testing.assert_close(f_bio, frac * units, atol=1e-6, rtol=1e-6)
                self.assertTrue(bool((f_bio <= units + 1e-6).all()), msg=where)

    def test_absorbed_mass_never_exceeds_ingested_mass(self) -> None:
        from pulse.types import MG_DL_PER_G
        times = torch.arange(0, 1200, dtype=torch.float32)
        for seed in range(3):
            gut = _perturbed_gut(seed, std=0.5)
            for scale in (0.0, 3.0, 8.0):
                emb = scale * torch.randn(8, generator=torch.Generator().manual_seed(seed))
                with torch.no_grad():
                    curve = gut.forward_window(times, _MEAL, emb)
                absorbed_g = float(curve[:, 0].sum()) / MG_DL_PER_G
                self.assertLessEqual(absorbed_g, float(_MACROS[0]) + 1e-3,
                                     msg=f"seed {seed} scale {scale}: {absorbed_g:.2f} g absorbed")
                self.assertGreater(absorbed_g, 0.0)

    def test_a_fresh_kernel_starts_at_the_init_fraction_on_every_channel(self) -> None:
        gut = GutModule(embedding_dim=16, hidden_dim=32)
        gut.eval()
        with torch.no_grad():
            frac = gut.kernel.bioavailable_fraction(torch.zeros(16))
        for ch in range(3):
            self.assertAlmostEqual(float(frac[ch]), GutModuleBase.F_BIO_INIT_FRACTION, places=2)

    def test_the_fraction_is_learnable_in_both_directions(self) -> None:
        gut = GutModule(embedding_dim=8, hidden_dim=16)
        emb = torch.zeros(8, requires_grad=True)
        frac = gut.kernel.bioavailable_fraction(emb)
        frac.sum().backward()
        bias = gut.kernel.bio_head.bias
        self.assertIsNotNone(bias.grad)
        self.assertTrue(bool((bias.grad.abs() > 0.05).all()), msg=str(bias.grad))


if __name__ == "__main__":
    unittest.main()
