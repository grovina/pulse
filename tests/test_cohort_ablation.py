"""Tests for the per-spec cohort ablation diagnostic."""
from __future__ import annotations

import unittest

from pulse.diagnostics.cohort_ablation import cohort_ablation, render
from pulse.knowledge import ALL_COHORT_STATISTICS
from pulse.model import ModularPhysiologyNetwork


# The first five specs of the registry are the heaviest kind (day-long cold fasts, a clamp that runs to
# minute 1920): the three tests below peaked at 8.7 GiB of the 16 GiB box. These five are short protocols of
# different kinds (delta means, mean in window, delta peaks), each a cold or centre start under 5 h.
_CHEAP = (
    "westphal_1990_protein_glucose",
    "ogtt_75g_insulin_120min",
    "wahren_800_splanchnic_glucose",
    "postprandial_hr_rise",
    "cryer_1987_fasting_glucose",
)
_SPECS = [next(s for s in ALL_COHORT_STATISTICS if s.name == n) for n in _CHEAP]


def _tiny_model() -> ModularPhysiologyNetwork:
    return ModularPhysiologyNetwork(
        metabolic_hidden=16,
        appetite_hidden=24,
        stress_hidden=24,
        cardiovascular_hidden=16,
        thermoreg_hidden=16,
        respiratory_hidden=16,
    )


class TestCohortAblation(unittest.TestCase):
    def test_one_row_per_spec(self) -> None:
        model = _tiny_model()
        rows = cohort_ablation(model, sample_patients=2, specs=_SPECS[:3])
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertIn("gut", r.grad_norms)
            self.assertIn("metabolic", r.grad_norms)

    def test_at_least_one_module_receives_gradient(self) -> None:
        """Every spec should land *some* gradient — a fully-zero row would
        indicate the spec is structurally disconnected from the model."""
        model = _tiny_model()
        rows = cohort_ablation(model, sample_patients=2, specs=_SPECS)
        for r in rows:
            total = sum(r.grad_norms.values())
            self.assertGreater(total, 0.0, f"spec {r.name} landed no gradient on any module")

    def test_render_produces_table(self) -> None:
        model = _tiny_model()
        rows = cohort_ablation(model, sample_patients=2, specs=_SPECS[:2])
        from pulse.diagnostics.cohort_ablation import CohortAblationReport
        report = CohortAblationReport(checkpoint="<test>", n_sample_patients=2, rows=rows)
        text = render(report)
        self.assertIn("cohort-ablation", text)
        self.assertIn("||g_met||", text)


if __name__ == "__main__":
    unittest.main()
