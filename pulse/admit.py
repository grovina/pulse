"""The gate: ``python -m pulse.admit <file>``.

Admits one paper's file into ``corpus/``. For a finding file it checks, in order,
and says which check failed:

1. the file parses (strictly; every problem is reported together), and its
   protocols, units, place in the paper and uncertainty are each well formed;
2. it is filed once: named for its paper, no other file or Python registry holds
   the paper, no other slug carries the same DOI / PMID / PMCID, and it is not
   also a refusal;
3. it shares no people with a sealed paper (a distinctive ``value +/- spread`` pair
   printed by both, two or more, or a shared trial registration; see ``_people_check``);
   the same evidence against a paper on the same side of the seal is a warning;
4. every protocol runs on the **untrained** student;
5. each finding's predicted statistic moves when the parameters are nudged, the
   protocol rolled from the same start state as training rolls it;
6. no finding silently contradicts an item already admitted (the scoreboard's
   ``target_conflicts``, over the likelihood's own standard error); a conflict
   the file names in ``acknowledged_conflicts`` is recorded, not silent. Two arms
   with equal grams whose meals differ in a detail both state (``fat_source``,
   fibre, ...) are two protocols and are not compared.

It also says whether the paper is sealed (held out of training). Exit 0 when
admitted, 1 otherwise.

``--paper <full text>`` adds a check that needs the paper, which the repository
does not hold: that each quote in the file is in it (``knowledge/corpus_quotes.py``).
A reader runs the gate this way; a file is committed only after it passed so.

The gate uses only the untrained student, never a checkpoint, and prints nothing
about how well any model fits a finding: not a residual, not a prediction, not a
loss. Nobody should be able to drop a paper because it scores badly. Check 4
compares the statistic before and after a random nudge of every parameter, so
the number it looks at is whether the statistic can move, not where the model
stands. It runs no backward pass: the protocols of a file are rolled together
three times, which takes seconds where a gradient per finding took minutes.

``python -m pulse.admit --refusals`` counts the refusal pile by kind and by the
missing piece: the specification for the next change to the model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .knowledge.corpus import (
    CHECKS,
    REFUSAL_KINDS,
    CorpusError,
    Finding,
    Problem,
    corpus_root,
    count_refusals,
    read_finding,
    read_queue_item,
    read_refusal,
)

__all__ = ["Admission", "Check", "admit", "format_admission", "main"]

_PROBE_DRAWS = 4
_PROBE_SEED = 0
_DIRECTIONS = 2      # random nudges tried; a finding passes if any one moves it
_NUDGE = 1e-2        # relative size of a nudge (see corpus/README.md and test_admit for the measurement)
_NUDGE_FLOOR = 0.1   # added to a tensor's rms so zero-initialised corrections are nudged too
_MOVED = 1e-6        # relative move below which a prediction counts as not moving

_LABELS = {
    "parse": "the file parses",
    "protocol": "protocols are well formed",
    "units": "units are listed and values plausible",
    "place": "each number has a place in the paper",
    "uncertainty": "each uncertainty is of a stated kind",
    "quotes": "each quote is in the paper",
    "filing": "the paper is filed once",
    "people": "shares no people with a sealed paper",
    "runs": "each protocol runs on the untrained student",
    "gradient": "each finding moves when the parameters move",
    "conflicts": "no finding silently contradicts an admitted item",
}


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    reasons: tuple[str, ...] = ()
    skipped: bool = False
    note: str = ""  # said beside the label of a check that passed

    @property
    def label(self) -> str:
        return _LABELS[self.name] + (f" ({self.note})" if self.note and self.ok else "")


@dataclass(frozen=True)
class Admission:
    kind: str  # "finding" | "refusal"
    paper: str
    checks: tuple[Check, ...]
    sealed: bool | None = None
    sealed_note: str = ""
    items: int = 0
    # (protocol, keys) for each protocol with values the paper does not state
    assumed: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # traits of the group that the person model does not read yet: the finding is admitted at weight 0
    pending_traits: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def failed(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.ok and not c.skipped)


# --------------------------------------------------------------------------------
# Filing
# --------------------------------------------------------------------------------

def _raw_records(root: Path) -> list[tuple[Path, dict]]:
    out = []
    for sub in ("findings", "refusals", "queue"):
        d = root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(data, dict):
                out.append((p, data))
    return out


def _ids_of(record: Any) -> set[str]:
    """Identifiers of a raw file: in its ``citation`` (findings, refusals) or at its top level (queue)."""
    out: set[str] = set()
    for citation in (record.get("citation"), record) if isinstance(record, dict) else ():
        if not isinstance(citation, dict):
            continue
        if isinstance(citation.get("doi"), str):
            out.add(f"doi:{citation['doi'].lower()}")
        if isinstance(citation.get("pmid"), str):
            out.add(f"pmid:{citation['pmid']}")
        if isinstance(citation.get("pmcid"), str):
            out.add(f"pmcid:{citation['pmcid'].upper()}")
    return out


def _python_papers() -> set[str]:
    from .knowledge.cohort_statistics import _PYTHON_AUTHORED
    from .knowledge.physiology_rules import _AUTHORED_RULES

    return {s.paper for s in _PYTHON_AUTHORED} | {r.paper for r in _AUTHORED_RULES}


def _filing_problems(path: Path, paper: str, identifiers: set[str], root: Path) -> list[str]:
    out: list[str] = []
    me = path.resolve()
    for other, data in _raw_records(root):
        if other.resolve() == me:
            continue
        where = f"{other.parent.name}/{other.name}"
        if data.get("paper") == paper:
            hint = "; filing a finding or a refusal replaces the queue file: delete it" if other.parent.name == "queue" else ""
            out.append(f"{paper} is already filed as {where}{hint}")
        elif identifiers & _ids_of(data):
            shared = sorted(identifiers & _ids_of(data))[0]
            out.append(f"the paper is already filed under another slug, {data.get('paper')} ({shared})")
    if paper in _python_papers():
        out.append(f"{paper} is already in a Python registry; a paper has one source")
    return out


def _sealed(paper: str) -> tuple[bool, str]:
    from .knowledge.sealing import GRANDFATHERED_PAPERS, paper_is_sealed

    if paper in GRANDFATHERED_PAPERS:
        return False, "grandfathered: the warm start was fitted to it, so it trains"
    if paper_is_sealed(paper):
        return True, "drawn by the hash of its slug: held out of training, scored only on the board"
    return False, "not drawn: trains"


# --------------------------------------------------------------------------------
# People: a paper that prints a sealed paper's cohort
# --------------------------------------------------------------------------------

_PAIR = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?) ?(?:\+/- ?|\(\+/- ?)(\d+(?:\.\d+)?)")
_REGISTRATION = re.compile(
    r"\b(NCT\d{8}|ISRCTN\d+|ACTRN\d{14}|DRKS\d+|NTR\d+|ChiCTR[-\w]+|UMIN\d+|CTRI/\d{4}/\d+/\d+"
    r"|\d{4}-\d{6}-\d{2})\b", re.IGNORECASE,
)
_MIN_DIGITS = 5   # significant digits across a "value +/- spread" pair, and at least
_MIN_EACH = 2     # this many in each number: 129.43 +/- 12.12 counts, 5.0 +/- 0.4 and 120 +/- 15 never
_PAIRS_TO_FAIL = 2


def _significant(x: float) -> int:
    """Significant digits of ``x`` as written without trailing zeros (120 has two)."""
    return len(re.sub(r"[-.]", "", f"{abs(x):.10g}").strip("0")) or 1


def _distinctive(value: float, spread: float) -> bool:
    a, b = _significant(value), _significant(spread)
    return a + b >= _MIN_DIGITS and min(a, b) >= _MIN_EACH


def _strings(node: Any):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _structured_pairs(node: Any):
    """Value and spread as a raw file carries them: a finding or curve point with its
    uncertainty, and a population's mean and SD."""
    if isinstance(node, dict):
        u = node.get("uncertainty")
        if _number(node.get("value")) and isinstance(u, dict) and _number(u.get("value")):
            yield float(node["value"]), float(u["value"])
        if _number(node.get("mean")) and _number(node.get("sd")):
            yield float(node["mean"]), float(node["sd"])
        for v in node.values():
            yield from _structured_pairs(v)
    elif isinstance(node, list):
        for v in node:
            yield from _structured_pairs(v)


def _text_pairs(text: str) -> set[tuple[float, float]]:
    from .knowledge.corpus_quotes import normalise

    return {(float(a), float(b)) for a, b in _PAIR.findall(normalise(text))}


def _pairs(record: dict | None, text: str = "") -> set[tuple[float, float]]:
    found = set(_structured_pairs(record)) if record else set()
    for s in _strings(record) if record else ():
        found |= _text_pairs(s)
    found |= _text_pairs(text)
    return {p for p in ((round(v, 6), round(s, 6)) for v, s in found) if _distinctive(*p)}


def _registrations(record: dict | None, text: str = "") -> set[str]:
    blob = " ".join([*(_strings(record) if record else ()), text])
    return {re.sub(r"\s+", "", m).upper() for m in _REGISTRATION.findall(blob)}


def _people_check(path: Path, data: dict, paper: str, sealed: bool, root: Path, paper_file: Path | None) -> Check:
    """Refuse a paper that prints another paper's people when one of the two is sealed
    and the other trains. A new training paper is compared with every sealed file, a new
    sealed paper with every training file. The evidence is a distinctive ``value +/-
    spread`` pair printed by both (two are enough) or a trial registration they share.
    The new paper's pairs come from its full text with ``--paper``, else from its file."""
    from .knowledge.corpus_quotes import read_paper

    text = ""
    if paper_file is not None:
        try:
            text = read_paper(paper_file)
        except OSError:
            pass  # the quotes check says so
    mine, mine_reg = _pairs(data, text), _registrations(data, text)
    reasons: list[str] = []
    notes: list[str] = []
    warnings: list[str] = []
    sealed_word = "sealed" if sealed else "training"
    for other, record in _raw_records(root):
        if other.parent.name != "findings" or other.resolve() == path.resolve() or record.get("paper") == paper:
            continue
        slug = str(record.get("paper") or other.stem)
        shared = sorted(mine & _pairs(record))
        shared_reg = sorted(mine_reg & _registrations(record))
        show = ", ".join(f"{v:g} +/- {s:g}" for v, s in shared)
        if _sealed(slug)[0] == sealed:
            # Same side of the seal: nothing leaks, but the same people's numbers would
            # count twice. Warn; the reader decides which paper keeps which measures.
            if shared_reg or len(shared) >= _PAIRS_TO_FAIL:
                what = f"registered as {', '.join(shared_reg)}" if shared_reg else f"{len(shared)} pairs: {show}"
                warnings.append(f"{slug} may be the same people ({what}): enter each measure of theirs once")
            continue
        if shared_reg:
            reasons.append(f"{slug} ({'training' if sealed else 'sealed'}) is registered as {', '.join(shared_reg)}, as is this paper")
        if len(shared) >= _PAIRS_TO_FAIL:
            reasons.append(f"{slug} ({'training' if sealed else 'sealed'}) prints the same {len(shared)} mean +/- spread pairs: {show}")
        elif shared:
            notes.append(f"{slug}: {show}")
    if reasons:
        reasons.append(
            f"this paper is {sealed_word} and its people are {'a training' if sealed else 'a sealed'} paper's: "
            f"file it as a refusal with missing {{\"kind\": \"population\", \"name\": "
            f"\"shares_people_with_sealed_paper\"}} (see refusals/garces-2020.json)",
        )
    said = (["one pair also in " + "; ".join(notes)] if notes else []) + [f"WARNING {w}" for w in warnings]
    return Check("people", not reasons, tuple(reasons), note="; ".join(said))


# --------------------------------------------------------------------------------
# Running the untrained student
# --------------------------------------------------------------------------------

class _Probe:
    """Rolls a file's protocols on the untrained student and asks, finding by finding,
    whether its prediction can move when a parameter moves. No backward pass."""

    def __init__(self, device: str, fed_day_minutes: int | None) -> None:
        import numpy as np
        import torch

        from .model import ModularPhysiologyNetwork
        from .training.factors import FED_DAY_MINUTES

        torch.manual_seed(_PROBE_SEED)
        self.torch = torch
        self.np = np
        self.device = device
        self.fed = FED_DAY_MINUTES if fed_day_minutes is None else fed_day_minutes
        self.model = ModularPhysiologyNetwork().to(device).eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self._people: dict = {}
        self.keys: list = []
        self.codes: dict = {}
        self.states: dict = {}

    def _codes(self, population):
        """The same people for every arm of one population, as training draws them."""
        from .training.embedding_sampler import draw_people

        if population not in self._people:
            rng = self.np.random.default_rng(_PROBE_SEED)
            self._people[population] = draw_people(_PROBE_DRAWS, rng, self.device, population)
        return self._people[population]

    def prepare(self, specs) -> None:
        """The file's distinct arms, their people, and their start states from ONE batched
        spin-up. The start states are detached and fixed, as in training: only the protocol
        that follows depends on the weights."""
        from .knowledge.cohort_types import InitMode
        from .training.arm_init import student_initial_states_for_rows
        from .types import NORM_CENTER

        keys: list = []
        for spec in specs:
            for arm in spec.arms:
                if (arm, spec.init_mode) not in keys:
                    keys.append((arm, spec.init_mode))
        self.keys = keys
        self.codes = {k: self._codes(k[0].population) for k in keys}
        cold = [k for k in keys if k[1] is InitMode.COLD]
        starts = student_initial_states_for_rows(
            self.model, [(self.codes[k], k[0]) for k in cold], fed_day_minutes=self.fed,
        )
        self.states = dict(zip(cold, starts))
        basal = self.torch.tensor(NORM_CENTER, dtype=self.torch.float32, device=self.device)
        for k in keys:
            if k not in self.states:
                self.states[k] = basal.unsqueeze(0).expand(_PROBE_DRAWS, -1).contiguous()

    def roll_all(self, keys=None) -> dict:
        """Every arm (or ``keys``) rolled together as rows of one rollout, without gradient."""
        from .cohort_loss import rollout_arms

        keys = self.keys if keys is None else keys
        with self.torch.no_grad():
            trajs = rollout_arms(
                self.model, [(k[0], self.codes[k], self.states[k]) for k in keys], observe=True,
            )
        return dict(zip(keys, trajs))

    @staticmethod
    def finite(trajs) -> bool:
        import torch

        return all(bool(torch.isfinite(t).all()) for t in trajs)

    def predictions(self, spec, rolled: dict) -> list[float]:
        """The statistic of ``spec`` (one number, or one per curve point) on ``rolled``,
        scored by the function training scores it with."""
        from .cohort_loss import _score_arm_trajs
        from .knowledge.cohort_statistics import expand_curve_spec

        keys = [(arm, spec.init_mode) for arm in spec.arms]
        trajs = [rolled[k] for k in keys]
        embeddings = self.codes[keys[0]]
        out = []
        for s in expand_curve_spec(spec):
            _loss, pred, _z = _score_arm_trajs(_as_probed(s), trajs, embeddings, _PROBE_DRAWS)
            out.append(float(pred))
        return out

    def _direction(self, k: int):
        g = self.torch.Generator().manual_seed(_PROBE_SEED + 1 + k)
        return [
            self.torch.randn(p.shape, generator=g) * (float(p.detach().pow(2).mean().sqrt()) + _NUDGE_FLOOR)
            for p in self.params
        ]

    def moves(self, specs: dict, base: dict) -> dict[str, float]:
        """``{id: largest relative move of the prediction}`` over ``_DIRECTIONS`` random
        nudges of every parameter, the protocols rolled from the same start states.
        Relative to the larger of the prediction and the finding's sigma."""
        best = {i: 0.0 for i in specs}
        base_pred = {i: self.predictions(s, base) for i, s in specs.items()}
        for k in range(_DIRECTIONS):
            direction = self._direction(k)
            saved = [p.detach().clone() for p in self.params]
            try:
                with self.torch.no_grad():
                    for p, d in zip(self.params, direction):
                        p.add_(_NUDGE * d.to(p.device))
                nudged = self.roll_all()
                for i, s in specs.items():
                    scale = max(abs(self.np.array(base_pred[i])).max(), float(s.sigma))
                    now = self.predictions(s, nudged)
                    move = max(abs(a - b) for a, b in zip(now, base_pred[i])) / scale
                    best[i] = max(best[i], move if move == move else float("inf"))
            finally:
                with self.torch.no_grad():
                    for p, v in zip(self.params, saved):
                        p.copy_(v)
        return best


def _as_probed(spec):
    """``spec`` as the gradient check reads it. An incremental area whose paper does
    not say what lies under baseline is scored as the nearer of two readings of the
    model's curves, and while the paper's value lies between them the score IS that
    value, however the curves move: a live finding would look dead, and the refusal
    would tell its reader where the model stands. The check asks its question of the
    net reading, one of the two the score is made from."""
    from .knowledge.cohort_types import BelowBaseline

    if spec.below_baseline is BelowBaseline.UNSTATED:
        return replace(spec, below_baseline=BelowBaseline.SUBTRACTED)
    return spec


def _on_one_thread(fn, *args):
    """``fn(*args)`` with torch on one intra-op thread, restored afterwards. A minute of
    the model is many small operations, so threads have nothing to split; left at the
    default (every core the host shows) several gates on one small machine spend their
    time waiting on each other."""
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return fn(*args)
    finally:
        torch.set_num_threads(threads)


def _run_checks(finding: Finding, device: str, fed_day_minutes: int | None) -> tuple[Check, Check]:
    probe = _Probe(device, fed_day_minutes)
    run_problems: list[str] = []
    grad_problems: list[str] = []
    specs = {item.id: item.spec for item in finding.items}
    try:
        probe.prepare(list(specs.values()))
        base = probe.roll_all()
    except Exception:  # find which protocol the model cannot run, one arm at a time
        base = {}
        for k in probe.keys or []:
            try:
                base.update(probe.roll_all([k]))
            except Exception as err:
                run_problems.append(f"protocol {k[0].label} does not run: {type(err).__name__}: {err}")
        if not probe.keys:
            run_problems.append("the protocols could not be prepared")
    for k, traj in base.items():
        if not probe.finite([traj]):
            run_problems.append(f"protocol {k[0].label} gives a non-finite trajectory")
    if run_problems:
        return Check("runs", False, tuple(run_problems)), Check("gradient", False, ("not run: the protocols do not run",), skipped=True)
    try:
        moved = probe.moves(specs, base)
    except Exception as err:
        return Check("runs", True), Check("gradient", False, (f"the probe failed: {type(err).__name__}: {err}",))
    for item_id, move in moved.items():
        if move != move or move == float("inf"):
            grad_problems.append(f"{item_id}: the prediction is not finite when a parameter moves")
        elif move <= _MOVED:
            grad_problems.append(
                f"{item_id}: its prediction does not move when the parameters do "
                f"(the model cannot move this number; does it read only the start state?)",
            )
    return Check("runs", True), Check("gradient", not grad_problems, tuple(grad_problems))


# --------------------------------------------------------------------------------
# Conflicts
# --------------------------------------------------------------------------------

def _comparable(spec):
    """``spec`` as the conflict check compares it: arm labels dropped (two papers
    that run one protocol name it differently) and sigma the standard error the
    likelihood actually uses, so a wide between-person SD does not hide a gap."""
    from .knowledge.cohort_types import StatisticKind

    sigma = spec.sigma
    if spec.n_arm is not None and spec.kind not in (
        StatisticKind.SPREAD, StatisticKind.CORRELATION, StatisticKind.RATIO_INCREMENTS,
        StatisticKind.RATIO_TO_BASELINE,
    ):
        sigma = spec.sigma / (spec.n_arm ** 0.5)
    arms = tuple(replace(a, label="") for a in spec.arms)
    return replace(spec, arms=arms, sigma=sigma)


def _conflict_check(finding: Finding) -> Check:
    from .knowledge.cohort_statistics import (
        ALL_COHORT_STATISTICS, SEALED_COHORT_STATISTICS, expand_curve_spec,
    )
    from .scoreboard import target_conflicts

    admitted = [
        s for s in (*ALL_COHORT_STATISTICS, *SEALED_COHORT_STATISTICS) if s.paper != finding.paper
    ]
    new: list = []
    owner: dict[str, str] = {}
    for item in finding.items:
        for s in expand_curve_spec(item.spec):
            new.append(s)
            owner[s.name] = item.id
    acknowledged = {item.id: set(item.acknowledged_conflicts) for item in finding.items}
    pairs = target_conflicts([_comparable(s) for s in (*admitted, *new)])
    reasons: list[str] = []
    used: dict[str, set[str]] = {k: set() for k in acknowledged}
    for pair in pairs:
        a, b = pair["items"]
        if (a in owner) == (b in owner):
            continue  # between admitted items, or within this file: not ours to judge here
        mine, other = (a, b) if a in owner else (b, a)
        item_id = owner[mine]
        base = other.partition("__t")[0]
        if base in acknowledged[item_id]:
            used[item_id].add(base)
            continue
        reasons.append(
            f"{item_id} contradicts {base} on one protocol, marker and window "
            f"({pair['gap_sigma']:.1f} combined standard errors apart); "
            f"if the conflict is real, name it in acknowledged_conflicts",
        )
    for item_id, names in acknowledged.items():
        for nm in sorted(names - used[item_id]):
            reasons.append(f"{item_id} acknowledges a conflict with {nm}, but they do not conflict")
    return Check("conflicts", not reasons, tuple(sorted(set(reasons))))


# --------------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------------

def _group(problems: list[Problem]) -> list[Check]:
    return [
        Check(name, not any(p.check == name for p in problems),
              tuple(p.message for p in problems if p.check == name))
        for name in CHECKS
    ]


def _quotes_check(parsed, paper_file: Path) -> Check:
    """Each quote of a finding or a refusal against the paper's full text."""
    from .knowledge.corpus_quotes import FOUND, MISSING, check_quotes, read_paper

    try:
        paper = read_paper(paper_file)
    except OSError as err:
        return Check("quotes", False, (f"cannot read the paper: {err}",))
    if isinstance(parsed, Finding):
        quotes = [(item.id, item.location.quote) for item in parsed.items]
        quotes += [(f"trait {t.name}", t.location.quote) for t in parsed.traits]
    else:
        quotes = [(r.what[:60], r.location.quote) for r in parsed.reported]
    verdicts = check_quotes(quotes, paper)
    missing = tuple(f"{v.label}: {v.reason}" for v in verdicts if v.verdict == MISSING)
    word_for_word = sum(v.verdict == FOUND for v in verdicts)
    note = f"{word_for_word} word for word, {len(verdicts) - word_for_word} by their numbers"
    return Check("quotes", not missing, missing, note=note)


def _skip(names: tuple[str, ...]) -> list[Check]:
    return [Check(n, False, ("not run: an earlier check failed",), skipped=True) for n in names]


def admit(
    path: Path, *, kind: str | None = None, root: Path | None = None, device: str = "cpu",
    fed_day_minutes: int | None = None, paper_file: Path | None = None,
) -> Admission:
    """Run the gate on ``path``. ``kind`` is ``"finding"`` or ``"refusal"``; when
    omitted it is read from the directory the file sits in. ``paper_file`` is the
    paper's full text, for the check that each quote is in it; a queue item has no
    quotes, so there it is not read."""
    path = Path(path)
    root = root or corpus_root()
    kind = kind or {"findings": "finding", "refusals": "refusal", "queue": "queue"}.get(path.parent.name)
    if kind not in ("finding", "refusal", "queue"):
        return Admission("finding", "", (Check(
            "parse", False,
            (f"cannot tell whether {path} is a finding, a refusal or a queue item: put it in "
             f"findings/, refusals/ or queue/, or pass --as finding|refusal|queue",),
        ),))
    later = ("filing", "people", "runs", "gradient", "conflicts") if kind == "finding" else ("filing",)
    paper = ""
    reader = {"finding": read_finding, "refusal": read_refusal, "queue": read_queue_item}[kind]
    try:
        parsed = reader(path)
    except CorpusError as err:
        paper = err.paper
        checks = _group(err.problems) if kind == "finding" else [
            Check("parse", False, tuple(p.message for p in err.problems)),
        ]
        sealed, note = _sealed(paper) if paper else (None, "")
        return Admission(kind, paper, (*checks, *_skip(later)), sealed, note)
    except OSError as err:
        return Admission(kind, "", (Check("parse", False, (str(err),)), *_skip(later)))
    paper = parsed.paper
    base_checks = _group([]) if kind == "finding" else [Check("parse", True)]
    sealed, note = _sealed(paper)
    filing = _filing_problems(path, paper, set(parsed.identifiers() if kind == "queue" else parsed.citation.identifiers()), root)
    filing_check = Check("filing", not filing, tuple(filing))
    if paper_file is not None and kind != "queue":
        base_checks = [*base_checks, _quotes_check(parsed, paper_file)]
    if kind in ("refusal", "queue"):
        return Admission(kind, paper, (*base_checks, filing_check), sealed if kind == "queue" else None,
                         note if kind == "queue" else "")
    assert isinstance(parsed, Finding)
    assumed = tuple((name, keys) for name, keys in parsed.assumed.items() if keys)
    people = _people_check(path, json.loads(path.read_text(encoding="utf-8")), paper, sealed, root, paper_file)
    if filing or not people.ok or not all(c.ok for c in base_checks):
        return Admission(
            kind, paper, (*base_checks, filing_check, people, *_skip(("runs", "gradient", "conflicts"))),
            sealed, note, len(parsed.items), assumed, parsed.pending_traits,
        )
    runs, gradient = _on_one_thread(_run_checks, parsed, device, fed_day_minutes)
    conflicts = _conflict_check(parsed)
    return Admission(
        kind, paper, (*base_checks, filing_check, people, runs, gradient, conflicts), sealed, note,
        len(parsed.items), assumed, parsed.pending_traits,
    )


def format_admission(result: Admission) -> str:
    head = f"paper {result.paper or 'unknown'} ({result.kind}"
    head += f", {result.items} findings)" if result.kind == "finding" and result.items else ")"
    lines = [head]
    for c in result.checks:
        mark = "skip" if c.skipped else ("ok  " if c.ok else "FAIL")
        lines.append(f"  {mark}  {c.label}")
        if not c.ok and not c.skipped:
            lines.extend(f"        - {r}" for r in c.reasons)
    if result.assumed:
        lines.append("assumed by the reader, not stated by the paper:")
        lines.extend(f"  {name}: {', '.join(keys)}" for name, keys in result.assumed)
    if result.pending_traits:
        lines.append(
            f"waits on trait {', '.join(result.pending_traits)}: the person model does not read it yet, "
            f"so the items on those arms are filed at weight 0 and out of the board score"
        )
    if result.sealed is not None:
        lines.append(f"sealed: {'yes' if result.sealed else 'no'} ({result.sealed_note})")
    lines.append("admitted" if result.ok else "not admitted")
    return "\n".join(lines)


def format_refusals(root: Path) -> str:
    from .knowledge.corpus import load_corpus

    corpus = load_corpus(root)
    counts = count_refusals(corpus.refusals)
    if not counts:
        return "no refusals"
    lines = [f"{len(corpus.refusals)} refusals"]
    for kind in REFUSAL_KINDS:
        if kind in counts:
            lines.append(f"  {kind}: {sum(counts[kind].values())}")
            lines.extend(f"    {n:3d}  {name}" for name, n in counts[kind].items())
    return "\n".join(lines)


def format_traits(root: Path) -> str:
    """The traits the person model does not read yet, and how many findings wait on each."""
    from .knowledge.corpus import count_pending_traits, count_recorded_traits, load_corpus
    from .knowledge.traits import READ_TRAITS, RECORDED_PREFIXES, RECORDED_TRAITS

    corpus = load_corpus(root)
    counts = count_pending_traits(corpus)
    recorded = count_recorded_traits(corpus)
    named = sorted({t.name for f in corpus.findings for t in f.traits})
    lines = [f"traits the person model reads: {', '.join(sorted(READ_TRAITS)) or 'none yet'}",
             f"traits recorded, training as-is: {', '.join(sorted(RECORDED_TRAITS))} "
             f"(and any {' / '.join(p + '<group>' for p in RECORDED_PREFIXES)})",
             f"traits named in findings: {', '.join(named) or 'none'}"]
    if recorded:
        lines.append("recorded and training as-is (papers, items):")
        lines.extend(f"  {c['papers']:3d} {c['items']:3d}  {name}" for name, c in recorded.items())
    if counts:
        lines.append("waiting on a trait (papers, items held at weight 0):")
        lines.extend(f"  {c['papers']:3d} {c['items']:3d}  {name}" for name, c in counts.items())
    else:
        lines.append("no finding waits on a trait")
    return "\n".join(lines)


def format_missing(root: Path) -> str:
    """What the papers report that the corpus could not take, by the missing piece."""
    from .knowledge.corpus import LEFT_OUT_KINDS, count_missing, load_corpus

    counts = count_missing(load_corpus(root))
    if not counts:
        return "nothing refused or left out"
    lines = ["papers refused / papers that left something out, by the missing piece"]
    for kind in LEFT_OUT_KINDS:
        if kind in counts:
            lines.append(f"  {kind}")
            lines.extend(f"    {r:3d} {o:3d}  {name}" for name, (r, o) in counts[kind].items())
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pulse.admit",
        description="Admit one paper's file into corpus/. Exit 0 when admitted.",
    )
    parser.add_argument("path", type=Path, nargs="?", help="corpus/{findings,refusals,queue}/<paper>.json")
    parser.add_argument("--as", dest="kind", choices=("finding", "refusal", "queue"),
                        help="what the file is, when its directory does not say")
    parser.add_argument("--paper", dest="paper_file", type=Path, metavar="FULL_TEXT",
                        help="the paper's full text (XML, HTML or plain): also check that each quote is in it")
    parser.add_argument("--refusals", action="store_true", help="count the refusal pile by kind and name")
    parser.add_argument("--missing", action="store_true",
                        help="count refusals and what finding files left out, by the missing piece")
    parser.add_argument("--traits", action="store_true",
                        help="count the findings that wait on a trait the person model does not read yet")
    parser.add_argument("--piles", action="store_true", help="count the papers in queue, findings and refusals")
    args = parser.parse_args(argv)
    if args.piles:
        from .knowledge.corpus import count_piles

        print("\n".join(f"{k}: {n}" for k, n in count_piles(corpus_root()).items()))
        return 0
    if args.refusals:
        print(format_refusals(corpus_root()))
        return 0
    if args.missing:
        print(format_missing(corpus_root()))
        return 0
    if args.traits:
        print(format_traits(corpus_root()))
        return 0
    if args.path is None:
        parser.error("a file is required")
    result = admit(args.path, kind=args.kind, paper_file=args.paper_file)
    print(format_admission(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
