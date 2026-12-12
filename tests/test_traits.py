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
    data["population"]["traits"] = [{"name": "type_2_diabetes", "what": "type 2 diabetes",
                                     "location": {"where": "Methods", "quote": "people with diabetes"}}]
    assert parse_finding(data).pending_traits == ("type_2_diabetes",)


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
    data["protocols"][1]["population"] = {"traits": [T2D]}  # fasting: the patients
    f = parse_finding(data)
    held = {i.id for i in f.items if f.pending_traits_of(i)}
    assert held and held == {i.id for i in f.items if "fasting" in i.protocols}
    assert "ogtt_glucose_peak" not in held
    assert f.pending_traits == ("type_2_diabetes",)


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


def test_the_registry_is_empty_today():
    assert traits_registry.READ_TRAITS == frozenset()


def test_the_traits_report_lists_what_waits(tmp_path):
    data = _data()
    data["population"]["traits"] = [VLBW]
    out = format_traits(_corpus_with(tmp_path, data))
    assert "none yet" in out and "birth_weight_class" in out


# --- ancestry: recorded, trains as-is -----------------------------------------------------

AMISH = {"name": "old_order_amish", "what": "Old Order Amish volunteers",
         "location": {"where": "Methods", "quote": "Old Order Amish volunteers"}}


def test_a_recorded_trait_never_holds_an_item(tmp_path):
    from pulse.knowledge.traits import is_pending, is_recorded

    assert is_recorded("old_order_amish") and not is_pending("old_order_amish")
    assert is_recorded("ancestry_japanese_national_cohort") and not is_pending("ancestry_japanese_national_cohort")
    assert is_pending("type_2_diabetes") and not is_recorded("type_2_diabetes")
    data = _data()
    data["population"]["traits"] = [AMISH]
    f = parse_finding(data)
    assert [t.name for t in f.traits] == ["old_order_amish"] and f.pending_traits == ()
    corpus = load_corpus(_corpus_with(tmp_path, data))
    assert len(corpus.specs) == len(load_corpus(FIXTURES).specs) and corpus.pending_specs == ()


def test_a_waiting_trait_next_to_a_recorded_one_still_waits(tmp_path):
    data = _data()
    data["population"]["traits"] = [AMISH, T2D]
    f = parse_finding(data)
    assert f.pending_traits == ("type_2_diabetes",)
    corpus = load_corpus(_corpus_with(tmp_path, data))
    assert corpus.specs == () and corpus.pending_specs


def test_the_traits_report_separates_recorded_from_waiting(tmp_path):
    from pulse.admit import format_traits

    data = _data()
    data["protocols"][1]["population"] = {"traits": [T2D]}
    data["population"]["traits"] = [AMISH]
    out = format_traits(_corpus_with(tmp_path, data))
    recorded_part, waiting_part = out.split("waiting on a trait")
    assert "old_order_amish" in recorded_part and "recorded and training as-is" in recorded_part
    assert "type_2_diabetes" in waiting_part and "old_order_amish" not in waiting_part.split("\n", 1)[1]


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
