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
