"""A group's trait is named, not refused: findings with an unread trait are filed and held at weight 0."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pulse.knowledge import traits as traits_registry
from pulse.knowledge.corpus import CorpusError, count_pending_traits, load_corpus, parse_finding
from pulse.admit import format_traits

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"
FINDING = FIXTURES / "findings" / "synthetic-test-2099.json"
LOC = {"where": "Methods, Participants", "quote": "born with very low birth weight (<1500 g)"}
VLBW = {"name": "birth_weight_class", "what": "born under 1500 g", "location": LOC}
T2D = {"name": "type_2_diabetes", "what": "type 2 diabetes", "location": {"where": "Table 1", "quote": "patients with type 2 diabetes"}}


def _data() -> dict:
    return copy.deepcopy(json.loads(FINDING.read_text(encoding="utf-8")))


def _users(data: dict, protocol: str) -> set[str]:
    return {f["id"] for f in data["findings"] if protocol in json.dumps(f)}


def test_a_trait_quote_needs_no_number():
    data = _data()
    data["population"]["traits"] = [{"name": "gestational_diabetes", "what": "gestational diabetes",
                                     "location": {"where": "Methods", "quote": "people with diabetes"}}]
    assert parse_finding(data).pending_traits == ("gestational_diabetes",)


def test_a_finding_without_traits_is_unchanged():
    f = parse_finding(_data())
    assert f.traits == () and f.pending_traits == ()


def test_a_population_trait_is_carried_and_never_changes_status():
    data = _data()
    data["population"]["traits"] = [VLBW]
    data["population"]["status"] = "unselected"
    f = parse_finding(data)
    assert [t.name for t in f.traits] == ["birth_weight_class"]
    assert f.traits[0].what == "born under 1500 g" and f.traits[0].location.quote == LOC["quote"]
    assert not f.protocols["ogtt"].population.healthy
    assert f.pending_traits == ("birth_weight_class",)


@pytest.mark.parametrize("bad, why", [
    ({"name": "Birth Weight", "what": "x", "location": LOC}, "lowercase"),
    ({"name": "birth_weight_class", "what": "x"}, "location"),
    ({"name": "birth_weight_class", "what": "x", "location": LOC, "status": "healthy"}, "unknown fields"),
    ({"name": "birth_weight_class", "what": "", "location": LOC}, "empty"),
])
def test_a_malformed_trait_is_an_error(bad, why):
    data = _data()
    data["population"]["traits"] = [bad]
    with pytest.raises(CorpusError) as err:
        parse_finding(data)
    assert why in "; ".join(p.message for p in err.value.problems)


def test_a_trait_name_is_used_once_and_traits_is_a_list():
    data = _data()
    data["population"]["traits"] = [VLBW, VLBW]
    with pytest.raises(CorpusError):
        parse_finding(data)
    data["population"]["traits"] = VLBW
    with pytest.raises(CorpusError):
        parse_finding(data)


def test_an_arm_trait_holds_back_only_the_items_on_that_arm():
    data = _data()
    data["protocols"][1]["population"] = {"traits": [VLBW]}  # fasting: the patients
    f = parse_finding(data)
    held = {i.id for i in f.items if f.pending_traits_of(i)}
    assert held and held == {i.id for i in f.items if "fasting" in i.protocols}
    assert "ogtt_glucose_peak" not in held
    assert f.pending_traits == ("birth_weight_class",)


def test_an_arm_can_state_no_trait_over_the_populations():
    data = _data()
    data["population"]["traits"] = [VLBW]
    data["protocols"][1]["population"] = {"traits": []}
    f = parse_finding(data)
    assert "fasting" not in f.arm_traits and "ogtt" in f.arm_traits
    assert not any(f.pending_traits_of(i) for i in f.items if i.protocols == ("fasting",))


def _corpus_with(tmp_path: Path, data: dict) -> Path:
    (tmp_path / "findings").mkdir(parents=True)
    (tmp_path / "findings" / f"{data['paper']}.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def test_a_pending_finding_is_loaded_but_not_trained_or_scored(tmp_path):
    plain = load_corpus(FIXTURES)
    data = _data()
    data["population"]["traits"] = [VLBW]
    corpus = load_corpus(_corpus_with(tmp_path, data))
    assert corpus.findings and corpus.specs == () and len(corpus.pending_specs) == len(plain.specs)
    assert count_pending_traits(corpus) == {"birth_weight_class": {"papers": 1, "items": len(corpus.pending_specs)}}


def test_a_registry_line_switches_the_finding_on_without_rereading(tmp_path, monkeypatch):
    data = _data()
    data["population"]["traits"] = [VLBW]
    root = _corpus_with(tmp_path, data)
    assert load_corpus(root).specs == ()
    monkeypatch.setattr(traits_registry, "READ_TRAITS", frozenset({"birth_weight_class"}))
    on = load_corpus(root)
    assert len(on.specs) == len(parse_finding(data).items) and on.pending_specs == ()
    assert count_pending_traits(on) == {}


def test_type_2_diabetes_is_read():
    assert "type_2_diabetes" in traits_registry.READ_TRAITS
    assert not traits_registry.is_pending("type_2_diabetes")


def test_the_traits_report_lists_what_waits(tmp_path):
    data = _data()
    data["population"]["traits"] = [VLBW]
    out = format_traits(_corpus_with(tmp_path, data))
    assert "type_2_diabetes" in out and "birth_weight_class" in out


# --- ancestry: recorded, trains as-is -----------------------------------------------------

AMISH = {"name": "old_order_amish", "what": "Old Order Amish volunteers",
         "location": {"where": "Methods", "quote": "Old Order Amish volunteers"}}


def test_a_recorded_trait_never_holds_an_item(tmp_path):
    from pulse.knowledge.traits import is_pending, is_recorded

    assert is_recorded("old_order_amish") and not is_pending("old_order_amish")
    assert is_recorded("ancestry_japanese_national_cohort") and not is_pending("ancestry_japanese_national_cohort")
    assert is_pending("birth_weight_class") and not is_recorded("birth_weight_class")
    data = _data()
    data["population"]["traits"] = [AMISH]
    f = parse_finding(data)
    assert [t.name for t in f.traits] == ["old_order_amish"] and f.pending_traits == ()
    corpus = load_corpus(_corpus_with(tmp_path, data))
    assert len(corpus.specs) == len(load_corpus(FIXTURES).specs) and corpus.pending_specs == ()


def test_a_waiting_trait_next_to_a_recorded_one_still_waits(tmp_path):
    data = _data()
    data["population"]["traits"] = [AMISH, VLBW]
    f = parse_finding(data)
    assert f.pending_traits == ("birth_weight_class",)
    corpus = load_corpus(_corpus_with(tmp_path, data))
    assert corpus.specs == () and corpus.pending_specs


def test_the_traits_report_separates_recorded_from_waiting(tmp_path):
    from pulse.admit import format_traits

    data = _data()
    data["protocols"][1]["population"] = {"traits": [VLBW]}
    data["population"]["traits"] = [AMISH]
    out = format_traits(_corpus_with(tmp_path, data))
    recorded_part, waiting_part = out.split("waiting on a trait")
    assert "old_order_amish" in recorded_part and "recorded and training as-is" in recorded_part
    assert "birth_weight_class" in waiting_part and "old_order_amish" not in waiting_part.split("\n", 1)[1]


# --- one name per descent ------------------------------------------------------------------

def _ancestry(name: str) -> dict:
    return {"name": name, "what": "the group as the paper words it",
            "location": {"where": "Methods", "quote": "healthy Caucasian men"}}


@pytest.mark.parametrize("variant, name", [
    ("ancestry_caucasian", "ancestry_white"), ("ancestry_caucasian_american", "ancestry_white"),
    ("ancestry_european", "ancestry_white"), ("ancestry_european_american", "ancestry_white"),
    ("ancestry_african_american_and_european_american", "ancestry_african_american_and_white"),
    ("ancestry_black_and_white_american", "ancestry_african_american_and_white"),
])
def test_a_synonym_of_a_descent_is_refused_with_the_name_to_use(variant, name):
    data = _data()
    data["population"]["traits"] = [_ancestry(variant)]
    with pytest.raises(CorpusError) as err:
        parse_finding(data)
    assert variant in str(err.value) and name in str(err.value)


def test_the_name_for_the_descent_is_recorded_and_trains_as_is():
    data = _data()
    data["population"]["traits"] = [_ancestry("ancestry_white")]
    f = parse_finding(data)
    assert [t.name for t in f.traits] == ["ancestry_white"] and f.pending_traits == ()


def test_a_name_that_describes_a_mix_or_a_new_group_is_still_allowed():
    for name in ("ancestry_african_american_and_white", "ancestry_non_hispanic_white", "ancestry_a_new_group"):
        data = _data()
        data["population"]["traits"] = [_ancestry(name)]
        assert [t.name for t in parse_finding(data).traits] == [name]


def test_every_synonym_points_at_a_name_the_readme_lists():
    readme = (Path(__file__).parent.parent / "corpus" / "README.md").read_text(encoding="utf-8")
    for variant, name in traits_registry.ANCESTRY_SYNONYMS.items():
        assert variant.startswith("ancestry_") and name.startswith("ancestry_") and variant != name
        assert f"`{name}`" in readme and f"`{variant}`" in readme


def test_no_filed_finding_uses_a_synonym():
    root = Path(__file__).parent.parent / "corpus" / "findings"
    used = {}
    for path in sorted(root.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        for variant in traits_registry.ANCESTRY_SYNONYMS:
            if f'"{variant}"' in text:
                used.setdefault(path.stem, []).append(variant)
    assert not used, used


# --- one name per property ------------------------------------------------------------------

def _trait(name: str) -> dict:
    return {"name": name, "what": "the property as the paper words it",
            "location": {"where": "Methods", "quote": "women with polycystic ovary syndrome"}}


@pytest.mark.parametrize("variant, name", [
    ("pcos", "polycystic_ovary_syndrome"),
    ("first_degree_relative_of_type_2_diabetes", "first_degree_relative_type_2_diabetes"),
    ("prior_gestational_diabetes", "gestational_diabetes_history"),
    ("previous_gestational_diabetes", "gestational_diabetes_history"),
    ("history_of_gestational_diabetes", "gestational_diabetes_history"),
    ("recent_gestational_diabetes", "gestational_diabetes_history"),
    ("oral_antidiabetic_treatment", "oral_antidiabetic_medication"),
    ("diabetes_medication", "glucose_lowering_medication"),
    ("type_2_diabetes_risk", "increased_type_2_diabetes_risk"),
    ("insulin_resistant", "insulin_resistance"),
    ("physically_inactive", "sedentary"),
])
def test_a_synonym_of_a_trait_is_refused_with_the_name_to_use(variant, name):
    data = _data()
    data["population"]["traits"] = [_trait(variant)]
    with pytest.raises(CorpusError) as err:
        parse_finding(data)
    assert variant in str(err.value) and name in str(err.value)


def test_the_name_for_the_property_is_kept():
    for name in set(traits_registry.TRAIT_SYNONYMS.values()):
        data = _data()
        data["population"]["traits"] = [_trait(name)]
        assert [t.name for t in parse_finding(data).traits] == [name]


def test_a_narrower_or_different_property_is_still_allowed():
    for name in (
        "gestational_diabetes", "positive_gestational_diabetes_screen",
        "prediabetes", "impaired_glucose_tolerance", "impaired_fasting_glucose",
        "family_history_type_2_diabetes", "parental_type_2_diabetes",
        "diabetes", "type_2_diabetes", "metformin",
        "hepatic_steatosis", "nafld", "masld",
        "physically_active", "suspected_insulin_resistance",
    ):
        data = _data()
        data["population"]["traits"] = [_trait(name)]
        assert [t.name for t in parse_finding(data).traits] == [name]


def test_every_trait_synonym_points_at_a_name_the_readme_lists():
    readme = (Path(__file__).parent.parent / "corpus" / "README.md").read_text(encoding="utf-8")
    for variant, name in traits_registry.TRAIT_SYNONYMS.items():
        assert not variant.startswith("ancestry_") and not name.startswith("ancestry_")
        assert variant != name and name not in traits_registry.TRAIT_SYNONYMS
        assert variant not in traits_registry.ANCESTRY_SYNONYMS
        assert f"`{name}`" in readme and f"`{variant}`" in readme


def test_no_filed_finding_uses_a_trait_synonym():
    root = Path(__file__).parent.parent / "corpus" / "findings"
    used = {}
    for path in sorted(root.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        for variant in traits_registry.TRAIT_SYNONYMS:
            if f'"{variant}"' in text:
                used.setdefault(path.stem, []).append(variant)
    assert not used, used


# --- composite populations & learnable T2D trait shift ------------------------------------

def test_composite_population_subgroups_and_stratified_sampling():
    import numpy as np
    import torch

    from pulse.knowledge.cohort_types import T2D_COL, factor_index
    from pulse.training.factors import draw_factor_codes

    gbl = Path(__file__).resolve().parents[1] / "corpus" / "findings" / "gbl-2022.json"
    f = parse_finding(json.loads(gbl.read_text(encoding="utf-8")))
    assert f.pending_traits == ()
    pop = f.protocols["mixed_meal"].population
    assert pop is not None and len(pop.components) == 2
    weights = [w for w, _ in pop.components]
    assert weights == pytest.approx([0.5, 0.5])
    assert pop.components[0][1].healthy and pop.components[0][1].traits == ()
    assert not pop.components[1][1].healthy and pop.components[1][1].traits == ("type_2_diabetes",)

    codes = draw_factor_codes(8, np.random.default_rng(0), "cpu", pop)
    assert tuple(codes.shape) == (8, 32)
    # Exact 4 NGT (T2D_COL=0, IR<=0, beta>=0) + 4 T2D (T2D_COL=1)
    assert torch.equal(codes[:4, T2D_COL], torch.zeros(4))
    assert torch.equal(codes[4:, T2D_COL], torch.ones(4))
    assert bool((codes[:4, factor_index("insulin_resistance")] <= 0).all())
    assert bool((codes[:4, factor_index("beta_cell")] >= 0).all())


def test_composite_subgroup_pending_trait_holds_finding():
    data = _data()
    data["population"]["n"] = 20
    data["population"]["subgroups"] = [
        {"n": 10, "sex": "mixed", "age_years": {"mean": 40, "sd": 5, "min": None, "max": None},
         "bmi": {"mean": 24, "sd": 2, "min": None, "max": None}, "status": "healthy", "description": "control", "traits": []},
        {"n": 10, "sex": "mixed", "age_years": {"mean": 40, "sd": 5, "min": None, "max": None},
         "bmi": {"mean": 26, "sd": 3, "min": None, "max": None}, "status": "unselected", "description": "case", "traits": [VLBW]},
    ]
    f = parse_finding(data)
    assert f.pending_traits == ("birth_weight_class",)


def test_t2d_shift_is_masked_idempotent_and_receives_gradients():
    import torch

    from pulse.knowledge.cohort_types import T2D_COL, TRAIT_COLS, factor_index
    from pulse.model import ModularPhysiologyNetwork, integrate
    from pulse.types import EMBEDDING_DIM, NORM_CENTER

    m = ModularPhysiologyNetwork()
    # Non-zero metabolic IR/beta/fitness weights so d(loss)/d(trait_shifts) is active
    with torch.no_grad():
        m.metabolic.glucose_baseline_net[0].weight[0, factor_index("insulin_resistance")] = 0.25
        m.metabolic.beta_cell_gain_net[0].weight[0, factor_index("beta_cell")] = 0.25
        m.metabolic.glucose_baseline_net[0].weight[0, factor_index("fitness")] = 0.25

    # Plain embedding is untouched by resolve_traits
    plain = torch.zeros(2, EMBEDDING_DIM)
    assert m.resolve_traits(plain) is plain

    # T2D embedding shifts IR (+), beta (-), consumes T2D_COL, and is idempotent
    t2d_emb = torch.zeros(2, EMBEDDING_DIM)
    t2d_emb[1, T2D_COL] = 1.0
    resolved = m.resolve_traits(t2d_emb)
    assert float(resolved[0, factor_index("insulin_resistance")].detach()) == 0.0
    assert float(resolved[1, factor_index("insulin_resistance")].detach()) == pytest.approx(2.0, abs=1e-5)
    assert float(resolved[1, factor_index("beta_cell")].detach()) == pytest.approx(-2.0, abs=1e-5)
    assert float(resolved[1, T2D_COL].detach()) == 0.0
    assert torch.equal(m.resolve_traits(resolved), resolved)

    # Every read trait slot is consumed by resolve_traits and masked by _CodeMask
    all_traits_emb = torch.zeros(len(TRAIT_COLS), EMBEDDING_DIM)
    for row_idx, col in enumerate(TRAIT_COLS.values()):
        all_traits_emb[row_idx, col] = 1.0
    resolved_all = m.resolve_traits(all_traits_emb)
    for col in TRAIT_COLS.values():
        assert bool((resolved_all[:, col] == 0.0).all())
    assert torch.equal(m.resolve_traits(resolved_all), resolved_all)
    for proj in m.embedding_projections.values():
        projected = proj(all_traits_emb)
        for col in TRAIT_COLS.values():
            assert bool((projected[:, col] == 0.0).all())

    # End-to-end postprandial rollout flows gradients into every learned trait shift
    from pulse.modules.gut import MealEvent

    init = torch.tensor(NORM_CENTER, dtype=torch.float32).unsqueeze(0).expand(len(TRAIT_COLS), -1)
    traj = integrate(
        m, init, all_traits_emb, n_steps=45, start_time_minutes=480.0,
        meals=[MealEvent(time=0.0, carbs=75.0, fats=0.0, proteins=0.0)],
    )
    traj.sum().backward()
    for pname, param in m.trait_shifts.named_parameters():
        assert param.grad is not None and float(param.grad.abs()) > 0.0, pname
