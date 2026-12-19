"""The PLAN section 4 board: item residuals, the three lines, conflicts and breaks."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from pulse.knowledge.cohort_types import (
    CohortArmSpec, CohortStatisticSpec, InitMode, Population, StatisticKind, StatisticWindow,
    TargetShape,
)
from pulse.knowledge.physiology_rules import PHYSIOLOGY_RULES
from pulse.knowledge.sealing import paper_is_sealed
from pulse.model import ModularPhysiologyNetwork
from pulse.scoreboard import (
    ItemResidual,
    attach_individual_skill,
    breaks,
    cohort_people,
    fit_summary,
    population_members,
    render,
    score_cohorts,
    scoreboard,
    scoreboard_object,
    scoreboard_path,
    target_conflicts,
)
from pulse.types import EMBEDDING_DIM, NORM_CENTER, STATE_DIM

_ARM = CohortArmSpec(label="rest", duration_min=60, start_hour=8.0, meals=())
_MEAL = CohortArmSpec(label="meal", duration_min=90, start_hour=8.0, meals=((0.0, 50.0, 0.0, 0.0),))


# A paper the registry would seal, and one it grandfathers.
_SEALED_PAPER = next(p for p in (f"paper-{i}" for i in range(100)) if paper_is_sealed(p))
_TRAINED_PAPER = "wahren-1971"


def _spec(
    name: str, *, target: float = 95.0, sigma: float = 10.0, arm=_ARM, sealed=False,
    paper: str = _TRAINED_PAPER, **kw,
):
    return CohortStatisticSpec(
        name=name, source="test", paper=paper, description="", arms=(arm,), marker_id=kw.pop("marker_id", "glucose"),
        kind=StatisticKind.MEAN_IN_WINDOW, window=StatisticWindow(30, 60), target=target,
        sigma=sigma, init_mode=InitMode.NORM_CENTER, sealed=sealed, **kw,
    )


def _row(
    name: str, z: float, family: str = "resting", sealed: bool = True, paper: str | None = None,
) -> ItemResidual:
    return ItemResidual(
        name=name, source="", paper=paper or name, family=family, operator="window_mean", marker_id="glucose",
        sealed=sealed, predicted=0.0, target=0.0, sigma=1.0, z=z,
    )


_WOMEN = Population(name="women", sex="female", age=(18.0, 28.0), bmi=(18.0, 25.0), healthy=True)
_OBESE = Population(name="obese", bmi=(32.0, 45.0))


def test_an_arm_is_scored_on_people_of_its_own_population():
    people = cohort_people(4, seed=0)
    reference, women, obese = people(None), people(_WOMEN), people(_OBESE)
    assert reference.shape == women.shape == obese.shape == (4, EMBEDDING_DIM)
    assert not torch.equal(reference, women) and not torch.equal(women, obese)
    assert people(_WOMEN) is women                  # the same people for every arm that names them
    assert torch.equal(cohort_people(4, seed=0)(_OBESE), obese)
    assert not torch.equal(cohort_people(4, seed=1)(_OBESE), obese)
    # No draws: the median person alone, whatever the population.
    assert torch.equal(cohort_people(0, seed=0)(_OBESE), torch.zeros(1, EMBEDDING_DIM))


def test_the_board_gives_an_item_its_own_people_each_from_their_own_fed_day(monkeypatch):
    import pulse.scoreboard as board_module

    torch.manual_seed(0)
    model = ModularPhysiologyNetwork()
    women = replace(_ARM, label="women", population=_WOMEN, prefast_hours=10.0)
    obese = replace(_ARM, label="obese", population=_OBESE, prefast_hours=10.0)
    specs = [
        replace(_spec("women_glucose", arm=women), init_mode=InitMode.COLD),
        replace(_spec("women_insulin", arm=women, marker_id="insulin"), init_mode=InitMode.COLD),
        replace(_spec("obese_glucose", arm=obese), init_mode=InitMode.COLD),
        _spec("anyone_from_typical_values"),
    ]
    spun, rolled = [], []
    real_spin, real_roll = board_module.student_initial_states_for_rows, board_module.rollout_arms

    def spin(model, rows, **kw):
        spun.extend(rows)
        return real_spin(model, rows, **kw)

    def roll(model, arm_rows, **kw):
        rolled.extend(arm_rows)
        return real_roll(model, arm_rows, **kw)

    monkeypatch.setattr(board_module, "student_initial_states_for_rows", spin)
    monkeypatch.setattr(board_module, "rollout_arms", roll)
    rows = score_cohorts(model, specs, 3, seed=0)

    assert [r.name for r in rows] == [s.name for s in specs]
    people = cohort_people(3, seed=0)
    # One spin-up per population, hour and fast, for its three people; none for the typical start.
    assert sorted(arm.label for _codes, arm in spun) == ["obese", "women"]
    assert all(torch.equal(codes, people(arm.population)) for codes, arm in spun)
    # Each arm is rolled once, however many items read it, on its own people.
    assert sorted(arm.label for arm, _codes, _state in rolled) == ["obese", "rest", "women"]
    typical = torch.tensor(NORM_CENTER, dtype=torch.float32)
    for arm, codes, state in rolled:
        assert torch.equal(codes, people(arm.population)) and state.shape == (3, STATE_DIM)
        if arm.label == "rest":
            assert all(torch.equal(row, typical) for row in state)
        else:  # each person starts where their own day left them
            assert not torch.equal(state[0], state[1]) and not torch.equal(state[0], typical)


def test_with_no_draws_an_item_is_the_median_person_from_the_typical_state():
    from pulse.cohort_loss import cohort_statistic_loss_group

    torch.manual_seed(0)
    model = ModularPhysiologyNetwork().eval()
    spec = _spec("fasting_glucose")
    [row] = score_cohorts(model, [spec], 0)
    with torch.no_grad():
        _loss, predicted, z = cohort_statistic_loss_group(
            model, [torch.zeros(EMBEDDING_DIM)], [spec],
            [torch.tensor(NORM_CENTER, dtype=torch.float32)], n_population=0,
        )[spec.name]
    assert row.predicted == pytest.approx(predicted) and row.z == pytest.approx(z)


def test_the_population_is_the_draws_then_the_median_person():
    members, n = population_members(0, seed=0)
    assert n == 0 and len(members) == 1 and torch.equal(members[0], torch.zeros(EMBEDDING_DIM))
    members, n = population_members(4, seed=0)
    assert n == 4 and len(members) == 5
    assert torch.equal(members[-1], torch.zeros(EMBEDDING_DIM))
    again, _ = population_members(4, seed=0)
    assert all(torch.equal(a, b) for a, b in zip(members, again))
    other, _ = population_members(4, seed=1)
    assert not all(torch.equal(a, b) for a, b in zip(members, other))


def test_fit_summary_reads_in_units_of_each_items_sigma():
    rows = [_row("a", 0.5), _row("b", -1.5), _row("c", 3.0, family="clamp"), _row("d", 0.0)]
    s = fit_summary(rows)
    assert s["n"] == 4
    assert s["median_abs_z"] == pytest.approx(1.0)
    assert s["within_1sigma"] == pytest.approx(0.5)
    assert s["within_2sigma"] == pytest.approx(0.75)
    assert set(s["by_family"]) == {"clamp", "resting"}
    assert s["by_family"]["clamp"]["n"] == 1
    assert fit_summary([])["n"] == 0
    empty = fit_summary([])
    assert empty["n_papers"] == 0 and empty["median_abs_z"] is None and empty["median_abs_z_90"] is None


def test_the_interval_resamples_papers_not_points():
    # One paper with a hundred good points and one with two bad ones: resampling
    # points would almost never see the median move; resampling papers does.
    rows = [_row(f"good{i}", 0.1, paper="good") for i in range(100)]
    rows += [_row(f"bad{i}", 9.0, paper="bad") for i in range(2)]
    s = fit_summary(rows)
    assert s["n"] == 102 and s["n_papers"] == 2
    lo, hi = s["median_abs_z_90"]
    assert lo == pytest.approx(0.1) and hi == pytest.approx(9.0)
    assert fit_summary(rows)["median_abs_z_90"] == s["median_abs_z_90"]


def test_one_paper_has_no_interval():
    s = fit_summary([_row("a", 1.0, paper="only"), _row("b", 2.0, paper="only")])
    assert s["n"] == 2 and s["n_papers"] == 1 and s["median_abs_z_90"] is None


def test_the_interval_contains_the_median_of_many_papers():
    rows = [_row(f"r{i}", float(i % 7) - 3.0, paper=f"p{i // 3}") for i in range(60)]
    s = fit_summary(rows)
    lo, hi = s["median_abs_z_90"]
    assert lo <= s["median_abs_z"] <= hi and s["n_papers"] == 20


def test_targets_that_disagree_beyond_their_sigmas_are_a_conflict():
    a = _spec("a", target=90.0, sigma=3.0)
    b = _spec("b", target=110.0, sigma=4.0)
    near = _spec("near", target=95.0, sigma=3.0)
    elsewhere = _spec("elsewhere", target=200.0, arm=_MEAL)
    out = target_conflicts([a, b, near, elsewhere])
    assert [c["items"] for c in out] == [["a", "b"], ["b", "near"]]
    assert out[0]["gap_sigma"] == pytest.approx((110.0 - 4.0 - 93.0) / 5.0)
    ceiling = _spec("ceiling", target=100.0, sigma=2.0, shape=TargetShape.AT_MOST)
    floor = _spec("floor", target=90.0, sigma=2.0, shape=TargetShape.AT_LEAST)
    assert target_conflicts([ceiling, floor]) == []


def test_a_break_is_inside_one_sigma_then_beyond_two():
    previous = [{"name": "held", "z": 0.4}, {"name": "drifted", "z": 0.8}, {"name": "was_bad", "z": 3.0}]
    now = [_row("held", 0.9), _row("drifted", -2.5), _row("was_bad", 4.0), _row("new", 9.0)]
    assert [b["name"] for b in breaks(previous, now)] == ["drifted"]


def test_individual_skill_is_read_against_both_baselines_on_measured_people():
    from pulse.benchmark import _episode_marker_stats, individual_skill

    def episode(source: str, pred: float, median: float, running: float) -> dict:
        pts = [
            {"marker_id": "glucose", "time": t, "truth": 100.0, "pred": pred, "baseline": 100.0,
             "median_person": median, "running_mean": running}
            for t in range(3)
        ]
        return {"source": source, "markers": _episode_marker_stats(pts)}

    results = {"per_episode": [
        episode("cgmacros", pred=104.0, median=130.0, running=110.0),
        episode("cgmacros", pred=96.0, median=70.0, running=90.0),
        episode("teacher_dynamic", pred=0.0, median=0.0, running=0.0),
    ]}
    skill = individual_skill(results)["by_source"]
    assert set(skill) == {"cgmacros"}
    g = skill["cgmacros"]["glucose"]
    assert g["n_episodes"] == 2
    assert g["mae"] == pytest.approx(4.0)
    assert g["vs_median_person"] == pytest.approx(1.0 - 4.0 / 30.0)
    assert g["vs_running_mean"] == pytest.approx(1.0 - 4.0 / 10.0)


def test_scoreboard_path_sits_beside_the_checkpoint(tmp_path):
    assert scoreboard_path(tmp_path / "run.pt") == tmp_path / "run.scoreboard.json"


@pytest.fixture(scope="module")
def board():
    torch.manual_seed(0)
    model = ModularPhysiologyNetwork()
    rules = [r for r in PHYSIOLOGY_RULES if r.init_mode is InitMode.NORM_CENTER][:1]
    return scoreboard(
        model,
        n_draws=2,
        sealed_specs=[
            _spec("from_sealed_paper", sealed=True, paper=_SEALED_PAPER),
            _spec("wahren_1971_resting_splanchnic_glucose", sealed=True, target=100.0),
        ],
        sealed_rules=[],
        training_specs=[_spec("fasting_glucose"), _spec("a_far_target", target=300.0)],
        training_rules=rules,
        identifiability=True,
        baseline=True,
    )


def test_the_board_scores_the_sealed_set_apart_from_training(board):
    assert board["n_population"] == 2
    fit = board["literature_fit"]
    assert fit["sealed"]["n"] == 1 and fit["sealed"]["n_papers"] == 1
    assert fit["held_out_items"]["n"] == 1
    assert fit["training"]["n"] == 2 + sum(
        1 for i in board["items"] if not i["sealed"] and i["operator"] == "hinge"
    )
    items = {i["name"]: i for i in board["items"]}
    assert items["from_sealed_paper"]["sealed"] and not items["fasting_glucose"]["sealed"]
    assert items["a_far_target"]["z"] < -5.0
    assert board["individual_skill"] is None
    json.dumps(board)


def test_a_held_out_item_is_reported_with_what_it_shares_with_training(board):
    (detail,) = board["held_out_items"]
    assert detail["item"] == "wahren_1971_resting_splanchnic_glucose"
    assert detail["paper"] == "wahren-1971" and detail["n_points"] == 1
    kinds = {s["kind"]: s for s in detail["shares_with_training"]}
    assert kinds["paper"]["n_training_rows"] == 2
    assert kinds["arm"]["with"] == ["wahren_800_splanchnic_glucose", "wahren_800_arterial_glucose"]


def test_the_baseline_scores_every_line_on_the_same_items(board):
    start = board["baseline"]
    assert {i["name"] for i in start["items"]} == {i["name"] for i in board["items"]}
    for line in ("sealed", "held_out_items", "training"):
        assert start["literature_fit"][line]["n"] == board["literature_fit"][line]["n"]


def test_the_baseline_is_off_by_default_and_the_board_has_no_sealed_papers_when_none_is_given():
    torch.manual_seed(0)
    plain = scoreboard(
        ModularPhysiologyNetwork(), n_draws=0, identifiability=False,
        sealed_specs=[], sealed_rules=[], training_specs=[_spec("fasting_glucose")], training_rules=[],
    )
    assert plain["baseline"] is None
    assert plain["literature_fit"]["sealed"]["n"] == 0
    assert plain["literature_fit"]["sealed"]["median_abs_z"] is None
    assert plain["held_out_items"] == []
    assert "literature fit (sealed): sealed papers" in render(plain)
    assert "n=0" in render(plain)


def test_the_fingerprint_covers_the_papers():
    a = scoreboard(
        ModularPhysiologyNetwork(), n_draws=0, identifiability=False,
        sealed_specs=[], sealed_rules=[], training_specs=[_spec("x")], training_rules=[],
    )
    b = scoreboard(
        ModularPhysiologyNetwork(), n_draws=0, identifiability=False,
        sealed_specs=[], sealed_rules=[], training_specs=[_spec("x", paper="other-1999")],
        training_rules=[],
    )
    assert a["evidence"]["training"] != b["evidence"]["training"]


def test_the_board_counts_open_directions(board):
    openness = board["openness"]
    assert openness["n_params"] > 0
    assert 0 < openness["n_open"] <= openness["n_params"]
    assert openness["person_axis"]["dim"] == EMBEDDING_DIM


def test_a_second_board_finds_breaks_against_the_first(board):
    worse = [
        {**i, "z": 5.0} if i["name"] == "fasting_glucose" else i for i in board["items"]
    ]
    rows = [ItemResidual(**i) for i in worse]
    found = breaks(board["items"], rows)
    held = abs(next(i["z"] for i in board["items"] if i["name"] == "fasting_glucose")) <= 1.0
    assert [b["name"] for b in found] == (["fasting_glucose"] if held else [])


def test_the_board_is_named_beside_the_checkpoint():
    assert scoreboard_object("training/jobs/iter114/model.pt") == (
        "training/jobs/iter114/model.scoreboard.json"
    )
    assert scoreboard_object("model.pt") == "model.scoreboard.json"


def test_the_board_renders_every_line(board):
    skill = {"by_source": {"cgmacros": {"glucose": {
        "n_episodes": 3, "mae": 9.0, "median_person_mae": 12.0, "running_mean_mae": 10.0,
        "vs_median_person": 0.25, "vs_running_mean": 0.1,
    }}}}
    text = render(attach_individual_skill(board, skill))
    for line in (
        "literature fit (sealed)", "literature fit (held_out_items)", "literature fit (training)",
        "untrained: median|z|=", "held out: wahren_1971_resting_splanchnic_glucose",
        "individual skill", "open directions", "conflicts", "breaks",
    ):
        assert line in text
    assert "cgmacros" in text


def test_the_command_line_can_ask_for_the_untrained_baseline(monkeypatch, tmp_path):
    import pulse.diagnostics.__main__ as cli
    import pulse.scoreboard as board_module

    seen: dict = {}

    def fake(_checkpoint, _previous, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(board_module, "scoreboard_for_checkpoint", fake)
    monkeypatch.setattr(board_module, "render", lambda board: "")
    checkpoint = str(tmp_path / "model.pt")
    assert cli.main(["scoreboard", "--checkpoint", checkpoint, "--baseline", "--no-identifiability"]) == 0
    assert seen["baseline"] is True and seen["identifiability"] is False
    assert cli.main(["scoreboard", "--checkpoint", checkpoint]) == 0
    assert seen["baseline"] is False and seen["identifiability"] is True


def test_on_sealed_ready_emits_sealed_board_and_matches_full_board():
    m = ModularPhysiologyNetwork()
    sealed_spec = _spec("sealed_fast", paper="sealed-2020", sealed=True)
    train_spec = _spec("train_fast", paper="train-2020", sealed=False)
    emitted: list[dict] = []

    full_with_cb = scoreboard(
        m, n_draws=2, seed=0, identifiability=False,
        sealed_specs=[sealed_spec], sealed_rules=[],
        training_specs=[train_spec], training_rules=[],
        on_sealed_ready=emitted.append,
    )
    full_direct = scoreboard(
        m, n_draws=2, seed=0, identifiability=False,
        sealed_specs=[sealed_spec], sealed_rules=[],
        training_specs=[train_spec], training_rules=[],
    )
    assert len(emitted) == 1
    assert emitted[0]["evidence"]["sealed"] == full_direct["evidence"]["sealed"]
    assert emitted[0]["literature_fit"]["training"]["n"] == 0
    assert [i["name"] for i in emitted[0]["items"]] == ["sealed_fast"]
    assert full_with_cb == full_direct
