"""
Training pipeline for the modular physiology network.

A step samples evidence items, rolls each arm out on people drawn from the
factor prior, and sums the Gaussian likelihoods. The teacher tape is one
extra term, and its weight decays to zero across the run.
"""

import argparse
import fnmatch
import faulthandler
import gc
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .training.deadline import DEFAULT_FINAL_RESERVE_MIN, PROCESS_START, RunDeadline

# Iter 67 follow-up: epoch-scoped watchdog. cxtcj (iter 67 first run)
# went silent at phase 1 epoch 5 and stayed silent until Cloud Run
# eventually killed the container ~90 min later — pure hang, no stderr,
# no diagnostics. faulthandler.dump_traceback_later() fires from a
# background thread and writes every thread's Python stack to stderr,
# which Cloud Run captures into Cloud Logging. We rearm it at each
# epoch start (see the loop below), so a stuck epoch surfaces a stack
# trace after PULSE_WATCHDOG_TIMEOUT_S of no progress instead of hours
# of silence. Also enable() so a native crash (segfault, abort) dumps
# the same trace instead of dying mute.
faulthandler.enable()
# Iter 68 r8: bump default from 3600s to 14400s (4h). r7's phase-2 epochs
# structurally take 70-75 min each — the 1h watchdog fired *every*
# phase-2 epoch, and ep 53's dump correlated with a SIGSEGV inside
# torch.nn.Linear.forward (faulthandler's per-thread stack walk racing
# with a torch CPU kernel that briefly drops the GIL). The watchdog
# exists for hang detection — any hang > 4h is real; epochs that
# legitimately take 70 min should not fire it. Override via env var
# PULSE_WATCHDOG_TIMEOUT_S if needed for local debugging.
_WATCHDOG_TIMEOUT_S = int(os.environ.get("PULSE_WATCHDOG_TIMEOUT_S", "14400"))

# Iter 67 OOM saga: 9 rounds of phase-2 OOM with the suspect (Move B FULL)
# already reverted. A 64K-param model on 32Gi has ~4 orders of magnitude of
# headroom over the parameters themselves — OOMs must come from per-step
# activation/autograd-graph accumulation across the rollout, not the model.
# We print RSS + autograd-tensor counts every epoch so the next dispatch
# captures a growth curve (flat-ish = one-shot ceiling, monotonic rise =
# leak). Linux-only path via /proc/self/status; falls back to None elsewhere
# so local sanity runs on macOS still execute.
def _proc_status_kb(key: str) -> int | None:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except (FileNotFoundError, PermissionError, ValueError):
        return None
    return None


def _memory_stats() -> dict[str, float | int]:
    """RSS / peak in MB + autograd-tensor counts via gc walk.

    The gc walk is O(objects) — a few hundred ms on a typical pulse run.
    Cheap enough to do every epoch; the resulting series is what tells us
    whether the OOM is structural (flat then ceiling) or a leak (monotonic).
    """
    rss_kb = _proc_status_kb("VmRSS")
    peak_kb = _proc_status_kb("VmPeak")
    n_tensors = 0
    n_grad_tensors = 0
    total_elems = 0
    grad_elems = 0
    for obj in gc.get_objects():
        try:
            # type/issubclass, not isinstance: isinstance(obj, Tensor) on the
            # deprecated torch.distributed.reduce_op alias (still in the GC after
            # torch imports distributed) emits FutureWarning from that alias.
            obj_t = type(obj)
            if not isinstance(obj_t, type) or not issubclass(obj_t, torch.Tensor):
                continue
            if issubclass(obj_t, _FakeTensor):
                continue  # held by torch.compile's caches: metadata only, no storage
            numel = obj.numel()
            if not isinstance(numel, int):
                continue  # symbolic size (torch.compile tracing state)
            n_tensors += 1
            total_elems += numel
            if obj.requires_grad or obj.grad_fn is not None:
                n_grad_tensors += 1
                grad_elems += numel
        except (ReferenceError, RuntimeError, TypeError):
            continue
    return {
        "rss_mb": (rss_kb / 1024.0) if rss_kb is not None else -1.0,
        "peak_mb": (peak_kb / 1024.0) if peak_kb is not None else -1.0,
        "n_tensors": n_tensors,
        "n_grad_tensors": n_grad_tensors,
        "total_elems_m": total_elems / 1e6,
        "grad_elems_m": grad_elems / 1e6,
    }

import numpy as np
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensor as _FakeTensor

from .knowledge import (
    ALL_CONTRIBUTIONS, ALL_COHORT_STATISTICS,
    TEACHER_DISTILL_LONG_ONLY, TEACHER_DISTILL_MARKERS,
)
from .knowledge.physiology_rules import PHYSIOLOGY_RULES
from .model import ModularPhysiologyNetwork, enable_compiled_steps
from .dose_response import DoseResponseProtocol, MarkerDoseTarget
from .training import (
    CarbMassBalanceSignal,
    GutDoseSweepProtocol,
    InsulinSweepProtocol,
    NaNTrainingAbort,
    RolloutEvidenceSignal,
    SignalContext,
    joint_aux_step,
    SignalResult,
    TrajectoryRolloutSignal,
    WeightSchedule,
)
from .training.embedding_prior_signal import DEFAULT_CENTER_WEIGHT
from .correction import shrinkage_of
from .training.evidence_step import (
    PAPER_WEIGHTINGS, EvidenceTerm, accumulate_evidence_step, evidence_probabilities, sample_evidence,
)
from .anchor import hold_anchor, snapshot_anchor
from .gastric import set_solid_lag, solid_lag_record
from .incretin import hold_incretin_gain_nonneg, set_incretin_at_glucose
from .training.factors import reference_prior_stats, set_fitness_from_vo2max, teacher_tape_weight as tape_weight_at
from .training.population_prior_signal import PopulationPriorSignal, population_prior_nll
from .training.safe_step import accumulate_grad
from .training.trajectory_signal import (
    DEFAULT_CONTRIBUTION_WEIGHTS,
    TRAIN_WINDOW,
    normalize_contribution_weights,
    parse_band_per_marker,
)
from .knowledge.sealing import paper_is_validation
from .scoreboard import (
    attach_individual_skill, render as render_scoreboard, score_cohorts, scoreboard,
    scoreboard_object, scoreboard_path,
)
from .types import EMBEDDING_DIM, MARKERS, MODULE_COUPLING_CHANNELS

# Tie-break among shapes the evidence allows. Pulls on correction terms only.
_CORRECTION_SHRINKAGE = 0.01

# Re-export for backwards-compatible test imports.
from .training.trajectory_signal import sample_window_start as _sample_window_start  # noqa: F401


def _parse_dose_response_markers(raw: str) -> tuple[MarkerDoseTarget, ...]:
    """Parse --dose-response-markers spec into typed targets.

    Spec syntax: ``marker:mode:params[;next...]`` (``;`` between markers
    avoids gcloud --args= comma-splitting on inter-arg ``,``).

    * ``glucose:slope:<target>:<sigma>[:<weight>]`` — Gaussian z² on OLS
      slope vs literature target (offset-invariant).
    * ``<marker>:peak:<target_per_g>:<sigma_per_g>[:<weight>]`` — Gaussian z²
      on absolute Δpeak vs a literature line through the origin
      (``target_per_g · dose``). Pins absolute amplitude, not just slope.
    * ``<marker>:rank:<margin>[:<weight>]`` — hinge on adjacent-dose Δpeak
      monotonicity with minimum slack ``margin``.

    Empty / whitespace input returns ``()`` and the protocol falls back to
    the legacy single-glucose-slope target (iter-32-era behaviour).
    """
    if not raw or not raw.strip():
        return ()
    out: list[MarkerDoseTarget] = []
    for spec in raw.split(";"):
        spec = spec.strip()
        if not spec:
            continue
        parts = spec.split(":")
        if len(parts) < 3:
            raise ValueError(
                f"dose-response-markers spec '{spec}': expected marker:mode:params...",
            )
        marker, mode = parts[0], parts[1]
        if mode in ("slope", "peak"):
            if len(parts) < 4:
                raise ValueError(
                    f"'{spec}': {mode} mode requires target:sigma (per g carb)",
                )
            target = float(parts[2])
            sigma = float(parts[3])
            weight = float(parts[4]) if len(parts) > 4 else 1.0
            out.append(MarkerDoseTarget(
                marker=marker, mode=mode,
                target_slope=target, sigma_slope=sigma, weight=weight,
            ))
        elif mode == "rank":
            margin = float(parts[2])
            weight = float(parts[3]) if len(parts) > 3 else 1.0
            out.append(MarkerDoseTarget(
                marker=marker, mode="rank",
                rank_margin=margin, weight=weight,
            ))
        else:
            raise ValueError(f"'{spec}': unknown mode '{mode}' (use slope|peak|rank)")
    return tuple(out)


def _split_markers(raw: str) -> tuple[str, ...]:
    """Parse a marker list from CLI. Accepts either ``:`` or ``,`` as
    separator. We prefer ``:`` because gcloud's ``--args=`` value uses
    ``,`` as the inter-argument delimiter, so commas inside an argument
    value get re-split into positional args (the iter-39 first-attempt
    bug). Authors of new ``spec.json`` should use ``:`` for any marker
    list with more than one entry; ``,`` is supported for single-marker
    backward compat (where ``,`` happens not to be present)."""
    pieces = raw.replace(",", ":").split(":")
    return tuple(p.strip() for p in pieces if p.strip())


def _merge_results(parts: list[SignalResult]) -> SignalResult:
    """Sum losses / units over the aux steps of an epoch; average sub-metrics."""
    if not parts:
        return SignalResult()
    loss_sum = sum(float(r.loss_sum) for r in parts)
    n_units = sum(int(r.n_units) for r in parts)
    keys: dict[str, list[float]] = {}
    for r in parts:
        for k, v in r.sub_metrics.items():
            keys.setdefault(k, []).append(float(v))
    sub = {k: float(np.mean(v)) for k, v in keys.items()}
    return SignalResult(loss_sum=loss_sum, n_units=n_units, sub_metrics=sub)


def _load_contribution_weights_json(path: str | None) -> dict[str, float] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("contribution weights JSON must be an object name -> float")
    return {str(k): float(v) for k, v in data.items()}


def _load_spec_train_args(path: str) -> list[str]:
    """Read a committed iter recipe (``spec.json``) and return its ``trainArgs``.

    The recipe is the single source of truth for an iteration's full flag set
    (40+ tuned flags). Before this loader the recipe lived only in an external
    file that got dropped from the repo, so the numbers it produced were not
    reproducible (iter-77). Now ``--spec path`` injects these args, and any
    explicit CLI flag overrides the spec (the trainer's launch command passes
    only ``--spec`` + the GCS in/out URIs).
    """
    data = json.loads(Path(path).read_text())
    train_args = (data.get("params") or {}).get("trainArgs")
    if not isinstance(train_args, list) or not all(isinstance(a, str) for a in train_args):
        raise ValueError(f"spec {path}: params.trainArgs must be a list of strings")
    # Drop any nested --spec to avoid recursion.
    return [a for a in train_args if not a.startswith("--spec")]


def _set_runtime(seed: int, *, deterministic: bool, torch_threads: int = 1) -> None:
    """Initialize RNGs and PyTorch threading.

    ``deterministic=True`` pins threads to 1 and asks PyTorch for
    deterministic algorithms — useful for unit tests / spec verification.

    ``torch_threads`` sets the intra-op thread count (0 leaves PyTorch's default,
    one per core). The default is 1. Every rollout here is a sequential
    chain of tiny ops — dispatch-bound, never FLOP-bound — so intra-op threads have
    nothing to split: measured on the planned integrator, a 240-min window took
    1.78 s on 1 thread and 1.87 s on 2, and 14.9 s on 4 threads sharing the machine
    with one other busy process (OpenMP barriers spinning against a throttled or
    shared core). Cloud Run can hand the container fewer cores than requested
    (cgroup throttling — see the diagnostic below), which is exactly that case.
    Iter 78 saw 4 pinned threads run slower than the default; on this code the
    default buys nothing and risks the cliff.
    """
    import os
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    elif torch_threads > 0:
        torch.set_num_threads(int(torch_threads))
    # One-shot diagnostic so we can confirm the trainer is actually using the
    # CPU it was scheduled on. Cloud Run / Vertex sometimes hand out fewer
    # cores than the wrapper requested (cgroup throttling), and the symptom
    # is just "training is slow" with no log clue.
    print(
        f"[runtime] torch_threads={torch.get_num_threads()} "
        f"interop={torch.get_num_interop_threads()} "
        f"os_cpus={os.cpu_count()} "
        f"sched_affinity={len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'n/a'} "
        f"deterministic={deterministic}",
    )


def _last_good_checkpoint(
    model: nn.Module,
    *,
    hidden_dim: int,
    epoch: int,
    phase: int,
    metrics: dict[str, float],
    seed: int,
) -> dict[str, Any]:
    """The rolling per-epoch checkpoint: enough for ``--resume-from`` and for
    ``ModularPhysiologyNetwork.from_checkpoint`` to rebuild a model that carries
    the factor prior.
    """
    prior_mean, prior_std = reference_prior_stats()
    return {
        "model_state": model.state_dict(),
        "model_config": getattr(model, "constructor_kwargs", None),
        "coupling_channels": {k: list(v) for k, v in MODULE_COUPLING_CHANNELS.items()},
        "hidden_dim": hidden_dim,
        "embedding_dim": EMBEDDING_DIM,
        "embedding_prior_mean": prior_mean,
        "embedding_prior_std": prior_std,
        "epoch": epoch,
        "phase": phase,
        "metrics": metrics,
        "seed": seed,
    }


def _parse_train_only(raw: str | None) -> tuple[str, ...]:
    return tuple(p.strip() for p in (raw or "").split(",") if p.strip())


def _parse_train_only_lr(raw: str | None) -> tuple[tuple[str, float], ...]:
    """``'pattern=mult,pattern=mult'`` to ((pattern, mult), ...); mult is relative to the phase lr."""
    out: list[tuple[str, float]] = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        pat, sep, mult = item.rpartition("=")
        try:
            m = float(mult)
        except ValueError:
            m = float("nan")
        if not sep or not pat.strip() or not (m > 0.0) or m == float("inf"):
            raise ValueError(f"--train-only-lr: '{item}' is not PATTERN=MULTIPLIER with a multiplier above 0")
        out.append((pat.strip(), m))
    return tuple(out)


def _lr_multipliers(
    model: nn.Module, params: list[nn.Parameter], rules: tuple[tuple[str, float], ...],
) -> list[float]:
    """The lr multiplier of each trained parameter (the last matching rule wins; 1.0 if none).

    A rule that matches no trained parameter raises, and so does a run in which no trained
    parameter keeps the plain phase lr (the cosine schedule runs on that group).
    """
    names = {id(p): n for n, p in model.named_parameters()}
    got: list[float] = []
    for p in params:
        m = 1.0
        for pat, mult in rules:
            if fnmatch.fnmatchcase(names[id(p)], pat):
                m = mult
        got.append(m)
    dead = [pat for pat, _ in rules
            if not any(fnmatch.fnmatchcase(names[id(p)], pat) for p in params)]
    if dead:
        raise ValueError(f"--train-only-lr: pattern(s) {dead} match no trained parameter")
    if rules and 1.0 not in got:
        raise ValueError("--train-only-lr: at least one trained parameter must keep the phase lr")
    return got


def _make_adam(
    params: list[nn.Parameter], lr: float, mults: list[float] | None, eps: float = 1e-8,
) -> torch.optim.Adam:
    """Adam over ``params``; with ``mults``, one group per distinct multiplier (plain-lr group first).

    ``eps`` is Adam's denominator floor: a parameter whose gradient is far below it moves in
    proportion to the gradient, not by about ``lr`` whatever the gradient is (``--adam-eps``)."""
    if not mults or all(m == 1.0 for m in mults):
        return torch.optim.Adam(params, lr=lr, eps=eps)
    levels = [1.0] + sorted({m for m in mults if m != 1.0})
    groups = [{"params": [p for p, m in zip(params, mults) if m == lv], "lr": lr * lv, "lr_mult": lv}
              for lv in levels]
    return torch.optim.Adam(groups, lr=lr, eps=eps)


def _apply_lr_mults(optimizer: torch.optim.Optimizer) -> None:
    """Set every group's lr to its multiplier times group 0's (the scheduled one)."""
    base = optimizer.param_groups[0]["lr"]
    for g in optimizer.param_groups[1:]:
        g["lr"] = base * g.get("lr_mult", 1.0)


def _freeze_all_but(model: nn.Module, patterns: tuple[str, ...]) -> list[nn.Parameter]:
    """The parameters to optimise. With no patterns, all of them (today's behaviour).

    With patterns, only the parameters whose name matches one (fnmatch) keep
    ``requires_grad``; every other parameter is frozen, so autograd computes nothing
    for it and the optimizer cannot move it. A pattern that matches nothing raises.
    """
    named = list(model.named_parameters())
    if not patterns:
        return [p for _, p in named]
    dead = [pat for pat in patterns if not any(fnmatch.fnmatchcase(n, pat) for n, _ in named)]
    if dead:
        raise ValueError(
            f"--train-only: pattern(s) {dead} match no parameter; names look like "
            f"{[n for n, _ in named[:3]]}",
        )
    chosen: list[tuple[str, nn.Parameter]] = []
    for n, p in named:
        keep = any(fnmatch.fnmatchcase(n, pat) for pat in patterns)
        p.requires_grad_(keep)
        if keep:
            chosen.append((n, p))
    total = sum(p.numel() for _, p in named)
    n_train = sum(p.numel() for _, p in chosen)
    print(
        f"[TRAIN-ONLY] {len(chosen)} of {len(named)} parameter tensors trained "
        f"({n_train:,} of {total:,} values); the rest are frozen at their starting values:",
        flush=True,
    )
    for n, p in chosen:
        print(f"[TRAIN-ONLY]   {n} {tuple(p.shape)}", flush=True)
    return [p for _, p in chosen]


def split_validation(specs, rules, fraction: float):
    """(training specs, validation specs, training rules). The validation papers are
    drawn from the papers that train (``sealing.paper_is_validation``); their cohort
    items are scored, never stepped on, and their rules are not drawn either."""
    if fraction <= 0.0:
        return list(specs), [], list(rules)
    val = [s for s in specs if paper_is_validation(s.paper, fraction)]
    return (
        [s for s in specs if not paper_is_validation(s.paper, fraction)],
        val,
        [r for r in rules if not paper_is_validation(r.paper, fraction)],
    )


def validation_median_abs_z(model: nn.Module, val_specs, *, n_draws: int = 4, seed: int = 0) -> float:
    """Median |z| of ``val_specs``, scored the way the board scores cohorts
    (``score_cohorts``), without disturbing the training RNG or train mode."""
    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng():
            rows = score_cohorts(model, val_specs, n_draws, seed)
    finally:
        model.train(was_training)
    return float(np.median([abs(r.z) for r in rows]))


class BestOnValidation:
    """Keeps the weights with the lowest validation median |z| (first one on a tie)
    and the curve of every scoring."""

    def __init__(self) -> None:
        self.curve: list[dict[str, float]] = []
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.best_state: dict[str, torch.Tensor] | None = None

    def consider(self, epoch: int, score: float, model: nn.Module) -> bool:
        self.curve.append({"epoch": epoch, "median_abs_z": score})
        if self.best_score is not None and not score < self.best_score:
            return False
        self.best_score, self.best_epoch = score, epoch
        self.best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return True

    def report(self, fraction: float, every: int, papers: list[str], n_items: int, last_epoch: int) -> dict:
        return {
            "fraction": fraction, "every": every, "papers": papers, "n_items": n_items,
            "curve": self.curve, "best_epoch": self.best_epoch,
            "best_median_abs_z": self.best_score, "last_epoch": last_epoch,
            "kept": "best" if self.best_epoch != last_epoch else "last",
        }


def _warm_start_patient_table(
    embeddings: nn.Embedding, ckpt: dict, source: str, *, seed: int,
) -> bool:
    """``--init-from``: restore the patient table ``ckpt`` trained, when it is the same people.

    Plan A8. The seed-42 patients are deterministic -- row i is the same simulated person every run
    -- and every iteration since 104 has warm-started the decoders. Leaving the table at a fresh
    N(0, 0.1) makes the decoders warm and the codes cold: the heads already assume a table that the
    first epochs must then re-derive. Restored only when its shape is this run's (n_patients,
    EMBEDDING_DIM) and the checkpoint was not trained on a different seed (then row i is another
    person; both checkpoint kinds record it, a hand-built init.pt may not). Otherwise the fresh
    init stands and the line printed says why. Returns whether the table was restored.
    ``--resume-from`` has its own path and does not come through here.
    """
    fresh = "patient table stays at its fresh N(0, 0.1) init"
    state = ckpt.get("embeddings_state")
    weight = state.get("weight") if isinstance(state, dict) else None
    if weight is None or not hasattr(weight, "shape"):
        print(
            f"[INIT] {source} carries no embeddings_state (a final artifact saved before plan A8 does "
            f"not; last_good.pt does): {fresh}",
            flush=True,
        )
        return False
    want = tuple(embeddings.weight.shape)
    if tuple(weight.shape) != want:
        print(
            f"[INIT] {source} embeddings_state is {tuple(weight.shape)}, this run's table is {want}: {fresh}",
            flush=True,
        )
        return False
    saved_seed = ckpt.get("seed")
    if saved_seed is not None and int(saved_seed) != int(seed):
        print(
            f"[INIT] {source} trained its table on seed {saved_seed}, this run is seed {seed}: its rows "
            f"are different people; {fresh}",
            flush=True,
        )
        return False
    embeddings.load_state_dict(state)
    with torch.no_grad():
        table = embeddings.weight.detach()
        print(
            f"[INIT] {source} patient table restored {want}: centre norm "
            f"{float(table.mean(dim=0).norm()):.3f}, mean row norm {float(table.norm(dim=-1).mean()):.3f}",
            flush=True,
        )
    return True


def train(
    n_patients: int = 20,
    n_epochs: int = 80,
    hidden_dim: int = 48,
    lr: float = 3e-3,
    grad_clip: float = 10.0,
    seed: int = 42,
    windows_per_patient: int = 3,
    meal_window_bias: float = 0.55,
    output_path: str = "pulse-model.pt",
    input_dropout: float = 0.3,
    gut_loss_weight: float = 0.5,
    n_days: int = 14,
    contribution_weights: dict[str, float] | None = None,
    coupling_prior_weight: float = 0.03,
    coupling_prior_samples: int = 3,
    verifier_loss_weight: float = 0.02,
    huber_delta: float = 1.0,
    cohort_statistic_weight: float = 0.05,
    cohort_sample_patients: int = 16,
    cohort_statistic_adaptive: bool = False,
    trajectory_band: float = 0.0,
    trajectory_band_default: float = 0.0,
    dose_response_weight: float = 0.0,
    dose_response_sample_patients: int = 4,
    dose_response_markers: tuple[MarkerDoseTarget, ...] = (),
    gut_dose_sweep_weight: float = 0.0,
    gut_dose_sweep_sample_patients: int = 0,
    gut_dose_sweep_auc_weight: float = 1.0,
    insulin_sweep_weight: float = 0.0,
    insulin_sweep_sample_patients: int = 0,
    insulin_sweep_auc_weight: float = 1.0,
    insulin_sweep_ranking_weight: float = 1.0,
    setpoint_supervision_weight: float = 0.0,
    meal_response_weight: float = 0.0,
    embedding_prior_weight: float = 0.0,
    embedding_prior_center_weight: float = DEFAULT_CENTER_WEIGHT,
    population_prior_weight: float = 1.0,
    meal_response_sample_patients: int = 4,
    carb_mass_balance_weight: float = 0.0,
    carb_mass_balance_sample_patients: int = 2,
    cold_distill_weight: float = 0.0,
    cold_distill_markers: tuple[str, ...] = TEACHER_DISTILL_MARKERS,
    cold_distill_protocols_per_epoch: int = 4,
    cold_distill_pool: str = "synthetic",
    cold_distill_mode: str = "trajectory",
    cold_distill_anchor_window: int = 60,
    cold_distill_anchor_samples: int = 8,
    cold_distill_anchor_local_scale_floor: float = 0.0,
    cold_distill_anchor_long_window: int = 0,
    cold_distill_anchor_long_samples: int = 0,
    cold_distill_anchor_long_only: tuple[str, ...] = TEACHER_DISTILL_LONG_ONLY,
    physiology_rules_weight: float = 0.0,
    physiology_rules_sample_patients: int = 4,
    physiology_rules_adaptive: bool = False,
    n_default_patients: int = 0,
    cohort_use_cold_init: bool = True,
    phase1_epochs: int | None = None,
    phase2_epochs: int = 0,
    phase2_lr: float | None = None,
    # Iter 97 (review 4.1): phase 2's cosine floor (absolute LR); None keeps
    # the legacy 5 % of phase2_lr.
    phase2_lr_floor: float | None = None,
    # Iter 97 (review 4.9): phase 3 = "diversity and stress-testing" (PRD phased
    # training, stage 4): every signal stays on, input dropout is raised on ALL
    # inputs (sleep, activity, and meal macros), at its own LR.
    phase3_epochs: int = 0,
    phase3_lr: float | None = None,
    phase3_input_dropout: float | None = None,
    phase3_meal_dropout: float = 0.0,
    # A step samples this many evidence items. 0 samples none.
    evidence_batch_size: int = 4,
    evidence_paper_weighting: str = "item",
    # Optimizer steps per epoch. 0 means one step per ``n_patients``.
    steps_per_epoch: int = 0,
    # Teacher-tape term at epoch 0. It decays to 0 on the last epoch.
    teacher_tape_weight: float = 1.0,
    # Kept on the signal classes. The epoch does not walk windows.
    trajectory_windows_per_step: int = 1,
    # Iter 97 (review 4.11): per-signal contribution clip before the joint clip.
    aux_signal_clip: float = 0.0,
    cohort_groups_per_step: int = 0,
    rules_arms_per_step: int = 0,
    # Iter 97 (review 4.2): per-marker trajectory bands and shape-only markers.
    trajectory_band_per_marker: dict[str, float] | None = None,
    trajectory_shape_markers: tuple[str, ...] = (),
    # Iter 97 (review 4.7 / 4.10).
    cold_distill_level_band: float = 0.0,
    perturb_protocols: bool = False,
    # The gut reads what a meal is made of (``modules/food.py``). Off is the model without it.
    meal_details: bool = False,
    # Iter 97 (review 1.5): the resolved configuration, recorded verbatim in
    # the checkpoint so a run can be checked against its recipe.
    train_config: dict[str, Any] | None = None,
    spec_path: str | None = None,
    init_from: str | None = None,
    resume_from: str | None = None,
    gcs_bucket: str | None = None,
    gcs_object: str | None = None,
    benchmark_dataset_uri: str | None = None,
    benchmark_thresholds_uri: str | None = None,
    benchmark_report_path: str | None = None,
    scoreboard: bool = True,
    scoreboard_identifiability: bool = True,
    deadline_hours: float = 0.0,
    final_reserve_min: float = DEFAULT_FINAL_RESERVE_MIN,
    val_fraction: float = 0.0,
    val_every: int = 1,
    val_draws: int = 4,
    val_seed: int = 0,
    deterministic: bool = False,
    torch_threads: int = 1,
    compile_steps: bool = False,
    fitness_from_vo2max: bool = False,
    train_only: str | None = None,
    train_only_lr: str | None = None,
    incretin_at_glucose: bool = False,
    incretin_gain_nonneg: bool = False,
    solid_lag: bool = False,
    anchor_strength: float = 0.0,
    adam_eps: float = 1e-8,
    evidence_huber: float = 0.0,
    hr_act_gain: bool = False,
):
    _set_runtime(seed, deterministic=deterministic, torch_threads=torch_threads)
    set_fitness_from_vo2max(fitness_from_vo2max)
    set_incretin_at_glucose(incretin_at_glucose)
    if solid_lag and meal_details:
        raise ValueError(
            "--solid-lag and --meal-details both set the stomach's timing for a meal; the meal "
            "reader steps the stomach meal by meal and does not read the lag. Use one.")
    set_solid_lag(solid_lag)
    device = torch.device("cpu")

    cnames, cprobs = normalize_contribution_weights(contribution_weights)
    print(
        f"People are drawn from the factor prior ({n_patients} step(s)/epoch unless overridden); "
        "teacher-tape contribution mix: "
        + ", ".join(f"{n}:{p:.2f}" for n, p in zip(cnames, cprobs)),
    )

    # Phase boundary: after Phase 1, additive losses turn on.
    phased = phase2_epochs > 0
    if phased:
        p1_epochs = phase1_epochs if phase1_epochs is not None else n_epochs
        p2_lr = phase2_lr if phase2_lr is not None else lr
        total_epochs = p1_epochs + phase2_epochs
        phase_boundary = p1_epochs
    else:
        p2_lr = lr
        total_epochs = n_epochs
        phase_boundary = 0
    # Iter 97: phase 3 (input-dropout stress-test) follows phase 2.
    p3_epochs = int(phase3_epochs) if phased else 0
    p3_lr = phase3_lr if phase3_lr is not None else p2_lr
    p3_start = total_epochs
    total_epochs += p3_epochs
    # Epoch counts at which a phase has just ended (the last one is the end of the run).
    phase_ends = {phase_boundary, p3_start} if phased else set()
    p2_floor = float(phase2_lr_floor) if phase2_lr_floor is not None else p2_lr * 0.05

    enable_at = phase_boundary if phased else 0
    tape_base = float(teacher_tape_weight)
    tape_needed = any(
        tape_weight_at(e, total_epochs, tape_base) > 0.0 for e in range(total_epochs)
    )

    trajectory_signal: TrajectoryRolloutSignal | None = None
    if tape_needed:
        trajectory_signal = TrajectoryRolloutSignal(
            n_patients=n_patients,
            n_days=n_days,
            seed=seed,
            contribution_weights=contribution_weights,
            windows_per_patient=windows_per_patient,
            meal_window_bias=meal_window_bias,
            input_dropout=input_dropout,
            huber_delta=huber_delta,
            gut_loss_weight=gut_loss_weight,
            coupling_weight=WeightSchedule(coupling_prior_weight, enable_at_epoch=enable_at),
            verifier_weight=WeightSchedule(verifier_loss_weight, enable_at_epoch=enable_at),
            coupling_prior_samples=coupling_prior_samples,
            trajectory_band=trajectory_band,
            trajectory_band_default=trajectory_band_default,
            n_default_patients=n_default_patients,
            trajectory_band_per_marker=trajectory_band_per_marker,
            shape_markers=tuple(trajectory_shape_markers),
            windows_per_step=trajectory_windows_per_step,
        )
    else:
        print(
            "[TAPE] teacher-tape weight is 0 on every epoch; the teacher dataset is not built",
            flush=True,
        )
    cohort_weight = WeightSchedule(cohort_statistic_weight, enable_at_epoch=enable_at)
    rules_weight = WeightSchedule(physiology_rules_weight, enable_at_epoch=enable_at)
    dose_response_protocol = DoseResponseProtocol(
        marker_targets=tuple(dose_response_markers),
    )
    dose_response_signal = RolloutEvidenceSignal(
        family="dose",
        n_patients=n_patients,
        sample_patients=dose_response_sample_patients,
        weight=WeightSchedule(dose_response_weight, enable_at_epoch=enable_at),
        protocol=dose_response_protocol,
        perturb_protocols=perturb_protocols,
    )
    population_prior_signal = PopulationPriorSignal(
        weight=WeightSchedule(population_prior_weight, enable_at_epoch=0),
    )
    carb_mass_balance_signal = CarbMassBalanceSignal(
        weight=WeightSchedule(carb_mass_balance_weight, enable_at_epoch=enable_at),
        n_patients=n_patients,
        sample_patients=carb_mass_balance_sample_patients,
    )
    n_priors = len(trajectory_signal.priors) if trajectory_signal is not None else 0
    print(
        f"Coupling priors: {n_priors} edges, "
        f"weight={coupling_prior_weight}; verifier surrogate weight={verifier_loss_weight}; "
        f"meal window bias={meal_window_bias}",
    )
    print(
        f"Trajectory band={trajectory_band:.3f} (per-patient), "
        f"{trajectory_band_default:.3f} (default-patient, norm units)",
    )
    _dr_targets = dose_response_protocol.effective_targets()
    _dr_target_desc = ", ".join(
        f"{t.marker}[{t.mode}"
        + (f" target={t.target_slope}±{t.sigma_slope}" if t.mode == "slope" else f" margin={t.rank_margin}")
        + f" w={t.weight}]"
        for t in _dr_targets
    )
    print(
        f"Dose-response: weight={dose_response_weight}, "
        f"doses={dose_response_protocol.carb_doses_g} g, "
        f"targets=[{_dr_target_desc}], "
        f"sample_patients={dose_response_sample_patients}",
    )
    print(
        "[SKIP] teacher roles with no literature replacement in this step: "
        f"setpoint={setpoint_supervision_weight} "
        f"gut_sweep={gut_dose_sweep_weight} insulin_sweep={insulin_sweep_weight} "
        f"meal={meal_response_weight} embedding_prior={embedding_prior_weight} "
        f"cold_distill={cold_distill_weight}",
        flush=True,
    )
    n_steps_default = steps_per_epoch if steps_per_epoch > 0 else max(int(n_patients), 1)
    print(
        f"Evidence step: batch={evidence_batch_size} item(s) weighted by {evidence_paper_weighting}, "
        f"{cohort_sample_patients} draw(s) each, {n_steps_default} step(s)/epoch, "
        f"teacher-tape base={tape_base}",
        flush=True,
    )
    print(
        f"Trajectory bands per marker: {trajectory_band_per_marker or 'scalar'}; "
        f"shape markers={tuple(trajectory_shape_markers)}; "
        f"perturb protocols={perturb_protocols}",
    )

    model = ModularPhysiologyNetwork(
        metabolic_hidden=hidden_dim,
        appetite_hidden=max(24, hidden_dim // 2),
        stress_hidden=max(24, hidden_dim // 2),
        cardiovascular_hidden=hidden_dim,
        thermoreg_hidden=max(16, hidden_dim // 3),
        respiratory_hidden=max(16, hidden_dim // 3),
        meal_details=meal_details,
    ).to(device)
    if meal_details:
        print(
            f"[MEAL-DETAILS] the gut reads meal details: {sum(p.numel() for p in model.meal_reader.parameters())} "
            "parameters, starting at no effect",
            flush=True,
        )

    if compile_steps:
        enable_compiled_steps(model)

    start_epoch = 0
    if resume_from:
        resumed = _load_checkpoint_uri(resume_from)
        model.load_model_state(resumed["model_state"], strict=True)
        if "embeddings_state" in resumed:
            print(
                "[RESUME] checkpoint embeddings_state ignored; people are drawn from the factor prior",
                flush=True,
            )
        start_epoch = resume_start_epoch(resumed)
        print(f"[RESUME] {resume_from} -> epoch {start_epoch} (Adam moments reset)")
    elif init_from:
        seeded = _load_checkpoint_uri(init_from)
        missing, unexpected, mismatched = load_compatible_state_dict(
            model, seeded["model_state"])
        print(
            f"[INIT] {init_from} missing={missing} unexpected={unexpected} "
            f"shape_mismatch={mismatched}",
            flush=True,
        )
        if "embeddings_state" in seeded:
            print(
                "[INIT] checkpoint embeddings_state ignored; people are drawn from the factor prior",
                flush=True,
            )

    anchor_reference: dict[str, torch.Tensor] | None = None
    if anchor_strength:
        if anchor_strength < 0:
            raise ValueError("--anchor-strength must be positive (0 is off)")
        if not init_from or resume_from:
            raise ValueError("--anchor-strength pulls toward the --init-from checkpoint; give it, "
                             "and no --resume-from")
        no_reference = {k.split(" ", 1)[0] for k in (*missing, *mismatched)}
        anchor_reference = snapshot_anchor(model, no_reference)
        print(
            f"[ANCHOR] strength {anchor_strength:g} toward {init_from}: "
            f"{sum(v.numel() for v in anchor_reference.values()):,} elements in {len(anchor_reference)} "
            f"tensors anchored, {len(no_reference)} without a reference",
            flush=True,
        )

    train_only_patterns = _parse_train_only(train_only)
    params = _freeze_all_but(model, train_only_patterns)
    if not hr_act_gain:
        # The intensity term on heart rate is opt-in: off, it stays at its value, bit for bit.
        gain = model.cardiovascular.hr_act_gain_raw
        gain.requires_grad_(False)
        params = [p for p in params if p is not gain]
    lr_rules = _parse_train_only_lr(train_only_lr)
    if lr_rules and not train_only_patterns:
        raise ValueError("--train-only-lr needs --train-only")
    lr_mults = _lr_multipliers(model, params, lr_rules) if lr_rules else None
    if lr_rules:
        print(f"[TRAIN-ONLY] lr multipliers on the phase lr: {dict(lr_rules)}", flush=True)
    rng = np.random.default_rng(seed)

    scheduler_T = phase_boundary if phased else total_epochs
    optimizer = _make_adam(params, lr, lr_mults, adam_eps)
    if incretin_gain_nonneg:
        hold_incretin_gain_nonneg(optimizer, model.metabolic.incretin_glu_gain)
    if anchor_reference is not None:
        hold_anchor(optimizer, model, anchor_reference, anchor_strength)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=scheduler_T, eta_min=lr * 0.05,
    )
    _apply_lr_mults(optimizer)

    def _arm_phase(epoch_now: int, *, announce: bool) -> None:
        """Point the optimizer and cosine at the phase ``epoch_now`` is in.

        ``done`` is how many epochs of this phase have already finished, so a
        resume lands on the learning rate the next epoch would have had.
        Adam moments start fresh: a phase change already did that, and a
        resume has no saved optimizer.
        """
        nonlocal cur_phase, optimizer, scheduler
        if phased and p3_epochs > 0 and epoch_now >= p3_start:
            phase, lr_now, t_max, eta = 3, p3_lr, p3_epochs, min(p2_floor, p3_lr)
            done = epoch_now - p3_start
        elif phased and epoch_now >= phase_boundary:
            phase, lr_now, t_max, eta = 2, p2_lr, phase2_epochs, p2_floor
            done = epoch_now - phase_boundary
        else:
            phase, lr_now, t_max, eta = 1, lr, scheduler_T, lr * 0.05
            done = epoch_now
        cur_phase = phase
        optimizer = _make_adam(params, lr_now, lr_mults, adam_eps)
        if incretin_gain_nonneg:
            hold_incretin_gain_nonneg(optimizer, model.metabolic.incretin_glu_gain)
        if anchor_reference is not None:
            hold_anchor(optimizer, model, anchor_reference, anchor_strength)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(t_max, 1), eta_min=eta,
        )
        for _ in range(done):
            scheduler.step()
        _apply_lr_mults(optimizer)
        if phase == 3 and trajectory_signal is not None:
            if phase3_input_dropout is not None:
                trajectory_signal.input_dropout = float(phase3_input_dropout)
            trajectory_signal.meal_macro_dropout = float(phase3_meal_dropout)
        if announce:
            print(
                f"[PHASE] epoch {epoch_now} enters phase {phase} at lr={scheduler.get_last_lr()[0]:.6g} "
                f"({done} epoch(s) of this phase already done)",
                flush=True,
            )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {total_params:,} parameters")
    print(
        f"People: fresh draws from the factor prior into a {EMBEDDING_DIM}-wide code; "
        f"no patient table",
    )
    if phased:
        print(
            f"Phased training: Phase 1 = {p1_epochs} epochs (tape + population prior), "
            f"Phase 2 = {phase2_epochs} epochs (evidence on, lr {p2_lr} -> floor {p2_floor})"
            + (f", Phase 3 = {p3_epochs} epochs (tape input dropout {phase3_input_dropout}, "
               f"meal-macro dropout {phase3_meal_dropout}, literature arms on-protocol, "
               f"lr {p3_lr})" if p3_epochs else ""),
        )
    print(
        f"Training: {total_epochs} epochs, {n_steps_default} evidence step(s)/epoch, "
        f"window={TRAIN_WINDOW} min\n",
    )

    last_good_path = output_path + ".last-good.pt"
    run_deadline = RunDeadline(
        deadline_hours, reserve_min=final_reserve_min, started_at=_RUN_START, clock=_clock,
    )
    stopped_for_deadline = False
    step_s = 0.0  # seconds per step, from the last epoch and then the running one
    recent_metrics: list[dict[str, float]] = []

    cur_phase = 1
    epoch = 0
    if start_epoch < total_epochs:
        _arm_phase(start_epoch, announce=start_epoch > 0)
    aux_steps_by_signal: dict[str, int] = {}
    evidence_pool, val_specs, rules_pool = split_validation(
        ALL_COHORT_STATISTICS, PHYSIOLOGY_RULES, val_fraction,
    )
    keeper = BestOnValidation() if val_specs else None
    last_scored = -1
    if val_fraction > 0.0:
        val_papers = sorted({s.paper for s in val_specs})
        print(
            f"[VAL] {len(val_papers)} validation papers ({len(val_specs)} items) held out of "
            f"the evidence step, scored every {val_every} epoch(s) on "
            f"{val_draws} people per study (seed {val_seed}): {', '.join(val_papers)}",
            flush=True,
        )
        if keeper is None:
            print("[VAL] no paper drawn: keeping the last epoch", flush=True)
    evidence_p = evidence_probabilities(evidence_pool, evidence_paper_weighting)
    try:
        for epoch in range(start_epoch, total_epochs):
            if epoch > start_epoch and run_deadline.must_stop(step_s):
                _announce_deadline(run_deadline, epoch - 1, "before an epoch began")
                stopped_for_deadline = True
                epoch -= 1
                break
            entering = epoch != start_epoch and (
                (phased and epoch == phase_boundary)
                or (phased and p3_epochs > 0 and epoch == p3_start)
            )
            if entering:
                _arm_phase(epoch, announce=True)
                if cur_phase == 2:
                    print(f"\n--- Phase 2: {phase2_epochs} epochs, lr={p2_lr} (floor {p2_floor}) ---\n")
                elif cur_phase == 3:
                    drop = (
                        trajectory_signal.input_dropout
                        if trajectory_signal is not None else float(phase3_input_dropout or 0.0)
                    )
                    print(
                        f"\n--- Phase 3: {p3_epochs} epochs, lr={p3_lr}, input dropout "
                        f"{drop} on the teacher tape "
                        f"(literature arms stay on-protocol), "
                        f"meal-macro dropout {phase3_meal_dropout} ---\n",
                    )

            epoch_start = time.time()
            epoch_start_c = _clock()
            if _WATCHDOG_TIMEOUT_S > 0:
                faulthandler.dump_traceback_later(_WATCHDOG_TIMEOUT_S, repeat=False)
            model.train()
            ctx = SignalContext(
                epoch=epoch,
                total_epochs=total_epochs,
                rng=rng,
                device=device,
                optimizer=optimizer,
                params=params,
                grad_clip=grad_clip,
                aux_signal_clip=float(aux_signal_clip),
                aux_steps_by_signal=aux_steps_by_signal,
                input_dropout=0.0,
            )
            w_cohort = cohort_weight.at(epoch)
            w_rules = rules_weight.at(epoch)
            w_tape = tape_weight_at(epoch, total_epochs, tape_base)
            w_prior = population_prior_signal.weight_at(epoch)
            w_dose = dose_response_signal.weight_at(epoch)
            w_carb = carb_mass_balance_signal.weight_at(epoch)
            evidence_sum = 0.0
            rules_sum = 0.0
            n_rules = 0
            tape_sum = 0.0
            prior_sum = 0.0
            dose_sum = 0.0
            carb_sum = 0.0
            n_items = 0
            n_tape = 0
            n_dose = 0
            n_carb = 0
            evidence_backwards = 0
            evidence_clipped = 0
            joint_norms: list[float] = []
            signal_times = {
                "evidence": 0.0, "evidence_spinup": 0.0, "teacher_tape": 0.0, "population_prior": 0.0,
                "dose_response": 0.0, "carb_mass_balance": 0.0,
            }

            epoch_deadline_hit = False
            steps_done = 0
            for _step in range(n_steps_default):
                if _step > 0 and run_deadline.must_stop(
                    (_clock() - epoch_start_c) / _step,
                ):
                    _announce_deadline(run_deadline, epoch, f"after {_step}/{n_steps_default} steps")
                    epoch_deadline_hit = True
                    break
                steps_done += 1
                # One rollout group's graph at a time: the evidence step backwards
                # each group before rolling the next. Summing a batch of day-long
                # arms before backward is what hit the memory limit.
                accumulate_grad(
                    _CORRECTION_SHRINKAGE * shrinkage_of(model), ctx, signal="evidence",
                )
                evidence_on = w_cohort > 0.0 and bool(evidence_pool) and evidence_batch_size > 0
                rules_on = w_rules > 0.0 and bool(rules_pool)
                if evidence_on or rules_on:
                    t0 = time.time()
                    item_terms = [
                        EvidenceTerm(spec, w_cohort * float(spec.weight), cohort_sample_patients)
                        for spec in (
                            sample_evidence(evidence_pool, evidence_batch_size, rng, evidence_p)
                            if evidence_on else []
                        )
                    ]
                    rule_terms = [
                        EvidenceTerm(
                            rule, w_rules * float(rule.weight), physiology_rules_sample_patients,
                        )
                        for rule in (sample_evidence(rules_pool, 1, rng) if rules_on else [])
                    ]
                    step_report = accumulate_evidence_step(
                        model, ctx, [*item_terms, *rule_terms], rng=rng, device=device,
                        huber_z=evidence_huber,
                    )
                    n_split = len(item_terms)
                    evidence_sum += sum(step_report.nll[:n_split])
                    rules_sum += sum(step_report.nll[n_split:])
                    n_items += n_split
                    n_rules += len(rule_terms)
                    evidence_backwards += step_report.n_backwards
                    evidence_clipped += step_report.n_clipped
                    signal_times["evidence"] += time.time() - t0
                    signal_times["evidence_spinup"] += step_report.spinup_s
                if w_tape > 0.0 and trajectory_signal is not None:
                    t0 = time.time()
                    tape_loss = trajectory_signal.tape_window_loss(model, ctx)
                    accumulate_grad(w_tape * tape_loss, ctx, signal="evidence")
                    tape_sum += float(tape_loss.detach())
                    n_tape += 1
                    signal_times["teacher_tape"] += time.time() - t0
                if w_prior > 0.0:
                    t0 = time.time()
                    prior_nll = population_prior_nll(model.metabolic)
                    accumulate_grad(w_prior * prior_nll, ctx, signal="evidence")
                    prior_sum += float(prior_nll.detach())
                    signal_times["population_prior"] += time.time() - t0
                if w_dose > 0.0:
                    t0 = time.time()
                    dose_res = dose_response_signal.compute(model, None, ctx)  # type: ignore[arg-type]
                    dose_sum += float(dose_res.loss_sum)
                    n_dose += int(dose_res.n_units)
                    signal_times["dose_response"] += time.time() - t0
                if w_carb > 0.0:
                    t0 = time.time()
                    carb_res = carb_mass_balance_signal.compute(model, None, ctx)  # type: ignore[arg-type]
                    carb_sum += float(carb_res.loss_sum)
                    n_carb += int(carb_res.n_units)
                    signal_times["carb_mass_balance"] += time.time() - t0
                if ctx.aux_accumulated:
                    stats = joint_aux_step(ctx)
                    joint_norms.append(float(stats.get("joint_grad_norm_pre_clip", 0.0)))
                else:
                    optimizer.zero_grad()

            scheduler.step()
            _apply_lr_mults(optimizer)
            elapsed = time.time() - epoch_start
            if steps_done:
                step_s = (_clock() - epoch_start_c) / steps_done
            mem = _memory_stats()
            evidence_mean = evidence_sum / n_items if n_items else 0.0
            rules_mean = rules_sum / n_rules if n_rules else 0.0
            tape_mean = tape_sum / n_tape if n_tape else 0.0
            prior_mean = prior_sum / n_steps_default if w_prior > 0.0 else 0.0
            print(
                f"[EVIDENCE] epoch={epoch:3d} phase={cur_phase} steps={n_steps_default} "
                f"items={n_items} nll={evidence_mean:.6f} rules={rules_mean:.6f} "
                f"teacher_weight={w_tape:.4f} tape={tape_mean:.6f} "
                f"prior={prior_mean:.6f} dose={dose_sum:.6f} carb={carb_sum:.6f}",
                flush=True,
            )
            _tn = np.asarray(ctx.traj_grad_norms, dtype=np.float64)
            _aux_desc = " ".join(
                f"{nm}={np.mean(v):.3f}x{len(v)}"
                for nm, v in sorted(ctx.aux_grad_norms.items())
            )
            print(
                f"[GRADNORM] epoch={epoch:3d} phase={cur_phase} "
                f"joint_pre_clip_mean={np.mean(joint_norms) if joint_norms else 0.0:.3f} "
                f"| {_aux_desc}",
                flush=True,
            )

            print(
                f"[CLIP] epoch={epoch:3d} phase={cur_phase} evidence_backwards={evidence_backwards} "
                f"clipped={evidence_clipped} aux_signal_clip={float(aux_signal_clip):g}",
                flush=True,
            )

            metrics_summary: dict[str, float] = {
                "epoch": float(epoch),
                "phase": float(cur_phase),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": float(elapsed),
                "evidence_items": float(n_items),
                "evidence_backwards": float(evidence_backwards),
                "evidence_clipped": float(evidence_clipped),
                "evidence_nll": float(evidence_mean),
                "rules_nll": float(rules_mean),
                "teacher_tape_weight": float(w_tape),
                "teacher_tape_loss": float(tape_mean),
                "population_prior_nll": float(prior_mean),
                "dose_loss": float(dose_sum) if n_dose else 0.0,
                "carb_loss": float(carb_sum) if n_carb else 0.0,
                "traj_grad_norm_mean": float(_tn.mean()) if _tn.size else 0.0,
            }
            for sig_name, t in signal_times.items():
                metrics_summary[f"time_{sig_name}_s"] = float(t)
            for sig_name, v in ctx.aux_grad_norms.items():
                metrics_summary[f"gradnorm_{sig_name}"] = float(np.mean(v))
            for k, v in mem.items():
                metrics_summary[f"mem_{k}"] = float(v)
            recent_metrics.append(metrics_summary)
            if len(recent_metrics) > 5:
                recent_metrics.pop(0)

            torch.save(
                _last_good_checkpoint(
                    model, hidden_dim=hidden_dim, epoch=epoch,
                    phase=cur_phase, metrics=metrics_summary, seed=seed,
                ),
                last_good_path,
            )
            if gcs_bucket and gcs_object:
                try:
                    _upload_to_gcs(
                        last_good_path, gcs_bucket, _gcs_sibling(gcs_object, "last_good.pt"),
                    )
                except Exception as err:
                    print(f"[LAST-GOOD] upload failed: {err}", flush=True)

            print(
                f"[MEMPROF] epoch={epoch:3d} phase={cur_phase} "
                f"rss_mb={mem['rss_mb']:.1f} peak_mb={mem['peak_mb']:.1f} "
                f"tensors={mem['n_tensors']} grad_tensors={mem['n_grad_tensors']} "
                f"elems_m={mem['total_elems_m']:.2f} grad_elems_m={mem['grad_elems_m']:.2f}",
                flush=True,
            )

            if keeper is not None and ((epoch + 1) % val_every == 0 or epoch + 1 == total_epochs):
                t_val = time.time()
                score = validation_median_abs_z(model, val_specs, n_draws=val_draws, seed=val_seed)
                run_deadline.note_validation(time.time() - t_val)
                last_scored = epoch
                kept = keeper.consider(epoch, score, model)
                print(
                    f"[VAL] epoch={epoch:3d} median_abs_z={score:.4f} "
                    f"best={keeper.best_score:.4f}@{keeper.best_epoch}"
                    f"{' kept' if kept else ''} ({time.time() - t_val:.0f}s)",
                    flush=True,
                )

            if epoch_deadline_hit:
                stopped_for_deadline = True
                break

            if (
                scoreboard and phased and epoch + 1 in phase_ends and epoch + 1 < total_epochs
                and not run_deadline.must_stop(step_s)
            ):
                t_board = _clock()
                _write_phase_board(
                    model, cur_phase, output_path, gcs_bucket, gcs_object,
                    previous=_previous_board(init_from or resume_from),
                )
                run_deadline.note_board(_clock() - t_board)

            if epoch + 1 < total_epochs and run_deadline.must_stop(step_s * n_steps_default):
                _announce_deadline(run_deadline, epoch, "at the end of the epoch")
                stopped_for_deadline = True
                break

            last_in_phase = (epoch == total_epochs - 1) or (phased and epoch == phase_boundary - 1)
            if epoch % 5 == 0 or last_in_phase:
                label = f"Phase {cur_phase} " if phased else ""
                parts = [
                    f"{label}Epoch {epoch:3d}/{total_epochs}",
                    f"nll={evidence_mean:.6f}",
                    f"tape_w={w_tape:.3f}",
                    f"tape={tape_mean:.6f}",
                    f"prior={prior_mean:.6f}",
                ]
                if n_dose:
                    parts.append(f"dose={dose_sum:.4f}")
                if n_carb:
                    parts.append(f"carb={carb_sum:.4f}")
                parts.append(f"lr={scheduler.get_last_lr()[0]:.5f}")
                parts.append(f"({elapsed:.1f}s)")
                print("  ".join(parts))

        if _WATCHDOG_TIMEOUT_S > 0:
            faulthandler.cancel_dump_traceback_later()
    except NaNTrainingAbort as abort:
        print(
            f"\n[ABORT] TRAINING_ABORTED_NAN signal={abort.signal} "
            f"epoch={abort.epoch} cause={abort.cause} loss={abort.loss_value!r}",
            flush=True,
        )
        diagnostic = {
            "outcome": "aborted_nan",
            "abort": {
                "signal": abort.signal,
                "epoch": abort.epoch,
                "cause": abort.cause,
                "loss_value": abort.loss_value,
                "phase": cur_phase,
                "lr": float(scheduler.get_last_lr()[0]),
                "extra": abort.extra,
            },
            "recent_metrics": recent_metrics,
            "config": {
                "total_epochs": total_epochs,
                "phase1_epochs": phase_boundary if phased else total_epochs,
                "phase2_epochs": phase2_epochs,
                "phase2_lr": p2_lr if phased else None,
                "lr": lr,
                "grad_clip": grad_clip,
                "hidden_dim": hidden_dim,
                "n_patients": n_patients,
                "windows_per_patient": windows_per_patient,
                "meal_window_bias": meal_window_bias,
            },
            "aborted_at": datetime.now(timezone.utc).isoformat(),
        }
        abort_local = output_path + ".abort.json"
        Path(abort_local).write_text(json.dumps(diagnostic, indent=2, default=str))
        print(f"[ABORT] diagnostics written to {abort_local}", flush=True)
        if gcs_bucket and gcs_object:
            prefix = gcs_object.rsplit("/", 1)[0] if "/" in gcs_object else ""
            abort_object = f"{prefix}/abort_diagnostics.json" if prefix else "abort_diagnostics.json"
            last_good_object = _gcs_sibling(gcs_object, "last_good.pt")
            try:
                _upload_to_gcs(abort_local, gcs_bucket, abort_object)
            except Exception as e:
                print(f"[ABORT] failed to upload diagnostics: {e}", flush=True)
            if Path(last_good_path).exists():
                try:
                    _upload_to_gcs(last_good_path, gcs_bucket, last_good_object)
                except Exception as e:
                    print(f"[ABORT] failed to upload last-good checkpoint: {e}", flush=True)
            else:
                print("[ABORT] no last-good checkpoint to upload (aborted before any epoch completed)", flush=True)
        return 42

    validation = None
    if keeper is not None:
        if last_scored != epoch:  # stopped early (deadline): the last epoch is a candidate too
            score = validation_median_abs_z(model, val_specs, n_draws=val_draws, seed=val_seed)
            keeper.consider(epoch, score, model)
            print(f"[VAL] epoch={epoch:3d} median_abs_z={score:.4f} (final)", flush=True)
        validation = keeper.report(
            val_fraction, val_every, sorted({s.paper for s in val_specs}), len(val_specs), epoch,
        )
        validation.update(draws=val_draws, seed=val_seed)
        last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if keeper.best_epoch != epoch:
            model.load_state_dict(keeper.best_state)
        print(
            f"[VAL] curve {[(c['epoch'], round(c['median_abs_z'], 4)) for c in keeper.curve]}; "
            f"keeping epoch {keeper.best_epoch} ({keeper.best_score:.4f}) as the model, "
            f"last epoch {epoch} saved as model_last.pt",
            flush=True,
        )

    _emb_prior_mean, _emb_prior_std = reference_prior_stats()
    gut_dose_sweep_protocol = GutDoseSweepProtocol()
    insulin_sweep_protocol = InsulinSweepProtocol()
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": getattr(model, "constructor_kwargs", None),
        "coupling_channels": {k: list(v) for k, v in MODULE_COUPLING_CHANNELS.items()},
        "hidden_dim": hidden_dim,
        "marker_ids": [m.id for m in MARKERS],
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "embedding_dim": EMBEDDING_DIM,
        "embedding_prior_mean": _emb_prior_mean,
        "embedding_prior_std": _emb_prior_std,
        "n_patients": n_patients,
        "knowledge_sources": [c.name for c in ALL_CONTRIBUTIONS],
        "contribution_weights": contribution_weights
        if contribution_weights is not None
        else dict(DEFAULT_CONTRIBUTION_WEIGHTS),
        "coupling_prior_weight": coupling_prior_weight,
        "n_coupling_priors": len(trajectory_signal.priors) if trajectory_signal is not None else 0,
        "verifier_loss_weight": verifier_loss_weight,
        "huber_delta": huber_delta,
        "cohort_statistic_weight": cohort_statistic_weight,
        "cohort_statistic_adaptive": cohort_statistic_adaptive,
        "cohort_statistic_specs": [s.name for s in ALL_COHORT_STATISTICS],
        "trajectory_band": trajectory_band,
        "trajectory_band_default": trajectory_band_default,
        "dose_response_weight": dose_response_weight,
        "dose_response_sample_patients": dose_response_sample_patients,
        "dose_response_target_slope": dose_response_protocol.target_slope,
        "dose_response_sigma_slope": dose_response_protocol.sigma_slope,
        "dose_response_carb_doses_g": list(dose_response_protocol.carb_doses_g),
        "dose_response_marker_targets": [
            {
                "marker": t.marker, "mode": t.mode,
                "target_slope": t.target_slope, "sigma_slope": t.sigma_slope,
                "rank_margin": t.rank_margin, "weight": t.weight,
            }
            for t in dose_response_protocol.effective_targets()
        ],
        "gut_dose_sweep_weight": gut_dose_sweep_weight,
        "gut_dose_sweep_sample_patients": gut_dose_sweep_sample_patients,
        "gut_dose_sweep_auc_weight": gut_dose_sweep_auc_weight,
        "gut_dose_sweep_carb_doses_g": list(gut_dose_sweep_protocol.carb_doses_g),
        "gut_dose_sweep_post_window_min": gut_dose_sweep_protocol.post_window_min,
        "insulin_sweep_weight": insulin_sweep_weight,
        "insulin_sweep_sample_patients": insulin_sweep_sample_patients,
        "insulin_sweep_auc_weight": insulin_sweep_auc_weight,
        "insulin_sweep_ranking_weight": insulin_sweep_ranking_weight,
        "insulin_sweep_glucose_mg_dL": list(insulin_sweep_protocol.glucose_sweep_mg_dL),
        "insulin_sweep_insulin_uU_mL": list(insulin_sweep_protocol.insulin_sweep_uU_mL),
        "setpoint_supervision_weight": setpoint_supervision_weight,
        "meal_response_weight": meal_response_weight,
        "embedding_prior_weight": embedding_prior_weight,
        "embedding_prior_center_weight": embedding_prior_center_weight,
        "population_prior_weight": population_prior_weight,
        "carb_mass_balance_weight": carb_mass_balance_weight,
        "carb_mass_balance_sample_patients": carb_mass_balance_sample_patients,
        "cold_distill_weight": cold_distill_weight,
        "cold_distill_markers": list(cold_distill_markers),
        "cold_distill_protocols_per_epoch": cold_distill_protocols_per_epoch,
        "cold_distill_pool": cold_distill_pool,
        "cold_distill_mode": cold_distill_mode,
        "cold_distill_anchor_window": cold_distill_anchor_window,
        "cold_distill_anchor_samples": cold_distill_anchor_samples,
        "cold_distill_anchor_local_scale_floor": cold_distill_anchor_local_scale_floor,
        "cold_distill_anchor_long_window": cold_distill_anchor_long_window,
        "cold_distill_anchor_long_samples": cold_distill_anchor_long_samples,
        "cold_distill_anchor_long_only": list(cold_distill_anchor_long_only),
        "physiology_rules_weight": physiology_rules_weight,
        "physiology_rules_sample_patients": physiology_rules_sample_patients,
        "physiology_rules_adaptive": physiology_rules_adaptive,
        "physiology_rules_names": [r.name for r in PHYSIOLOGY_RULES],
        "n_default_patients": n_default_patients,
        "cohort_use_cold_init": cohort_use_cold_init,
        "phase_schedule": {
            "phase1_epochs": phase_boundary if phased else total_epochs,
            "phase2_epochs": phase2_epochs,
            "phase2_lr": phase2_lr,
            "phase2_lr_floor": p2_floor if phased else None,
            "phase3_epochs": p3_epochs,
            "phase3_lr": p3_lr if p3_epochs else None,
            "phase3_input_dropout": phase3_input_dropout,
            "phase3_meal_dropout": phase3_meal_dropout,
            "phase3_arm_input_dropout": 0.0,
        },
        "meal_window_bias": meal_window_bias,
        "evidence_batch_size": evidence_batch_size,
        "evidence_paper_weighting": evidence_paper_weighting,
        "steps_per_epoch": n_steps_default,
        "teacher_tape_weight": tape_base,
        "trajectory_windows_per_step": trajectory_windows_per_step,
        "aux_signal_clip": aux_signal_clip,
        "aux_steps_by_signal": dict(aux_steps_by_signal),
        "cohort_groups_per_step": cohort_groups_per_step,
        "rules_arms_per_step": rules_arms_per_step,
        "trajectory_band_per_marker": dict(trajectory_band_per_marker) if trajectory_band_per_marker else None,
        "trajectory_shape_markers": list(trajectory_shape_markers),
        "cold_distill_level_band": cold_distill_level_band,
        "perturb_protocols": perturb_protocols,
        "meal_details": meal_details,
        "grad_clip": grad_clip,
        "seed": seed,
        "stopped_for_deadline": stopped_for_deadline,
        "deadline_hours": deadline_hours,
        "validation": validation,
        "input_dropout": input_dropout,
        "train_config": dict(train_config) if train_config else None,
        # Read back by every loader that builds people (probe.load_model_from_checkpoint).
        "fitness_from_vo2max": bool(fitness_from_vo2max),
        # Read back by every loader (it sets the incretin module's switch the same way).
        "incretin_at_glucose": bool(incretin_at_glucose),
        "incretin_gain_nonneg": bool(incretin_gain_nonneg),
        # The solid-meal lag switch and its constants (``gastric.apply_solid_lag`` reads them back).
        **solid_lag_record(),
        "anchor_strength": float(anchor_strength),
        "adam_eps": float(adam_eps),
        "evidence_huber": float(evidence_huber),
        "hr_act_gain": bool(hr_act_gain),
        # None = every parameter trained; else the fnmatch patterns that chose the trained ones.
        "train_only": list(train_only_patterns) if train_only_patterns else None,
        "train_only_lr": train_only_lr or None,
        "spec_path": spec_path,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(checkpoint, output_path)
    print(f"\nModel saved to {output_path}")

    if gcs_bucket and gcs_object:
        _upload_to_gcs(output_path, gcs_bucket, gcs_object)

    if validation is not None and keeper.best_epoch != epoch:
        last_path = str(Path(output_path).with_name("model_last.pt"))
        torch.save({**checkpoint, "model_state": last_state, "validation": validation}, last_path)
        print(f"Last epoch saved to {last_path}")
        if gcs_bucket and gcs_object:
            _upload_to_gcs(last_path, gcs_bucket, _gcs_sibling(gcs_object, "model_last.pt"))

    board = None
    if scoreboard:
        board = score_on_board(
            model,
            previous=_previous_board(init_from or resume_from),
            identifiability=scoreboard_identifiability,
        )
        # The benchmark forks this process. Writing first means a scorer that
        # dies there still leaves the board, which is the expensive part.
        board["validation"] = validation
        _write_board(board, output_path, gcs_bucket, gcs_object)

    exit_code = 0
    if benchmark_dataset_uri:
        model._embedding_prior_mean = torch.tensor(_emb_prior_mean, dtype=torch.float32)
        model._embedding_prior_std = torch.tensor(_emb_prior_std, dtype=torch.float32)
        exit_code, report = _run_benchmark(
            model, output_path,
            benchmark_dataset_uri, benchmark_thresholds_uri,
            benchmark_report_path, gcs_bucket,
        )
        if board is not None and report is not None:
            board = attach_individual_skill(board, report["individual_skill"])
    if board is not None:
        board["validation"] = validation
        _write_board(board, output_path, gcs_bucket, gcs_object)
    return exit_code


def _announce_deadline(deadline: RunDeadline, epoch: int, where: str) -> None:
    print(
        f"[DEADLINE] stopping {where} (epoch {epoch}): {deadline.remaining_s():.0f}s to the "
        f"{deadline.hours:g} h ceiling, {deadline.reserve_s:.0f}s kept for the final "
        f"validation, board, checkpoint and uploads",
        flush=True,
    )


def score_on_board(
    model: ModularPhysiologyNetwork,
    *,
    previous: dict | None,
    identifiability: bool,
) -> dict:
    """The checkpoint on the PLAN section 4 board (``pulse.scoreboard``)."""
    print("\nScoring on the board (sealed literature, training literature"
          + (", identifiability" if identifiability else "") + ")...", flush=True)
    board = scoreboard(
        model, previous=previous, identifiability=identifiability,
    )
    print(render_scoreboard(board), flush=True)
    return board


def _write_phase_board(
    model: ModularPhysiologyNetwork,
    phase: int,
    output_path: str,
    gcs_bucket: str | None,
    gcs_object: str | None,
    *,
    previous: dict | None,
) -> None:
    """The model at the end of ``phase`` on the literature board, written beside the
    checkpoint as ``<stem>.phase<N>.scoreboard.json`` (and uploaded), so a run that dies
    later still leaves it. Without the identifiability pass: it is the expensive part, and
    the individual ruler only ever runs with the benchmark at the end of the run."""
    board = score_on_board(model, previous=previous, identifiability=False)
    path = Path(output_path)
    path = path.with_name(f"{path.stem}.phase{phase}.scoreboard.json")
    path.write_text(json.dumps(board, indent=2))
    print(f"Phase {phase} scoreboard saved to {path}", flush=True)
    if gcs_bucket and gcs_object:
        try:
            _upload_to_gcs(str(path), gcs_bucket, _gcs_sibling(gcs_object, path.name))
        except Exception as err:
            print(f"[BOARD] phase {phase} upload failed: {err}", flush=True)


def _previous_board(checkpoint_uri: str | None) -> dict | None:
    """The board beside the checkpoint this run started from, if it has one."""
    if not checkpoint_uri:
        return None
    if checkpoint_uri.startswith("gs://"):
        bucket, blob = _parse_gs_uri(checkpoint_uri)
        local = tempfile.mktemp(suffix=".json")
        try:
            _download_gs_uri_to_file(
                f"gs://{bucket}/{_gcs_sibling(blob, scoreboard_path(blob).name)}", local,
            )
        except Exception:
            return None
        return json.loads(Path(local).read_text())
    path = scoreboard_path(checkpoint_uri)
    return json.loads(path.read_text()) if path.exists() else None


def _write_board(board: dict, output_path: str, gcs_bucket: str | None, gcs_object: str | None) -> None:
    path = scoreboard_path(output_path)
    path.write_text(json.dumps(board, indent=2))
    print(f"Scoreboard saved to {path}")
    if gcs_bucket and gcs_object:
        _upload_to_gcs(str(path), gcs_bucket, scoreboard_object(gcs_object))


def resume_start_epoch(checkpoint: dict) -> int:
    """Epoch index to run next. ``checkpoint['epoch']`` is the last one that finished."""
    if "epoch" not in checkpoint:
        raise ValueError("resume checkpoint has no epoch")
    start = int(checkpoint["epoch"]) + 1
    if start < 1:
        raise ValueError(f"resume epoch {checkpoint['epoch']} is not a completed epoch")
    return start


def _gcs_sibling(gcs_object: str, name: str) -> str:
    prefix = gcs_object.rsplit("/", 1)[0] if "/" in gcs_object else ""
    return f"{prefix}/{name}" if prefix else name


def load_compatible_state_dict(
    module: nn.Module, state: dict,
) -> tuple[list[str], list[str], list[str]]:
    """Load every checkpoint tensor whose shape still matches.

    ``strict=False`` still raises on a size mismatch. A head widened by a new
    state column stays at its new init. Copying a slice of the old weight
    would be a different model that looks warm.
    """
    if hasattr(module, "adjusted_state"):
        state = module.adjusted_state(state)
    current = module.state_dict()
    keep: dict[str, torch.Tensor] = {}
    mismatched: list[str] = []
    unexpected: list[str] = []
    for key, value in state.items():
        if key not in current:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(current[key].shape):
            mismatched.append(
                f"{key} checkpoint {tuple(value.shape)} model {tuple(current[key].shape)}"
            )
            continue
        keep[key] = value
    missing, also_unexpected = module.load_state_dict(keep, strict=False)
    unexpected.extend(also_unexpected)
    skipped = {item.split(" ", 1)[0] for item in mismatched}
    missing = [key for key in missing if key not in skipped]
    return list(missing), unexpected, mismatched


def _load_checkpoint_uri(uri: str) -> dict:
    import tempfile

    if uri.startswith("gs://"):
        local = tempfile.mktemp(suffix=".pt")
        _download_gs_uri_to_file(uri, local)
        path = local
    else:
        path = uri
    return torch.load(path, map_location="cpu", weights_only=False)


def _parse_gs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Not a gs:// URI: {uri}")
    rest = uri[5:]
    slash = rest.find("/")
    if slash < 0:
        raise ValueError(f"Invalid gs:// URI: {uri}")
    return rest[:slash], rest[slash + 1 :]


def _download_gs_uri_to_file(gs_uri: str, dest_path: str) -> None:
    from google.cloud import storage as gcs

    bucket_name, blob_name = _parse_gs_uri(gs_uri)
    client = gcs.Client()
    client.bucket(bucket_name).blob(blob_name).download_to_filename(dest_path)


def _upload_file_to_gs_uri(local_path: str, gs_uri: str) -> None:
    from google.cloud import storage as gcs

    bucket_name, blob_name = _parse_gs_uri(gs_uri)
    client = gcs.Client()
    client.bucket(bucket_name).blob(blob_name).upload_from_filename(local_path)


def _upload_to_gcs(local_path: str, bucket: str, obj: str) -> None:
    try:
        _upload_file_to_gs_uri(local_path, f"gs://{bucket}/{obj}")
        print(f"Uploaded to gs://{bucket}/{obj}")
    except Exception as e:
        print(f"GCS upload failed: {e}")
        import subprocess
        result = subprocess.run(
            ["gsutil", "cp", local_path, f"gs://{bucket}/{obj}"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            print(f"Uploaded via gsutil to gs://{bucket}/{obj}")
        else:
            stderr = (result.stderr or "").strip()
            raise RuntimeError(
                f"GCS upload failed for {local_path}: {stderr or 'gsutil cp failed'}",
            ) from None


def _run_benchmark(
    model: ModularPhysiologyNetwork,
    model_path: str,
    dataset_uri: str,
    thresholds_uri: str | None,
    report_path: str | None,
    gcs_bucket: str | None,
) -> tuple[int, dict | None]:
    from .benchmark import (
        describe_benchmark_dataset_load_failure,
        load_benchmark_dataset,
        evaluate_model_against_benchmark,
        default_thresholds,
        individual_skill,
    )
    import tempfile

    print(f"\nRunning benchmark against {dataset_uri}...")

    dataset_local = dataset_uri
    if dataset_uri.startswith("gs://"):
        dataset_local = tempfile.mktemp(suffix=".json")
        try:
            _download_gs_uri_to_file(dataset_uri, dataset_local)
        except Exception as e:
            print(f"Benchmark dataset download failed: {e}")
            return 1, None

    thresholds = default_thresholds()
    if thresholds_uri and thresholds_uri.startswith("gs://"):
        thresh_local = tempfile.mktemp(suffix=".json")
        try:
            _download_gs_uri_to_file(thresholds_uri, thresh_local)
        except Exception as e:
            print(f"Benchmark thresholds download failed: {e}")
            return 1, None
        thresholds = json.loads(Path(thresh_local).read_text())

    episodes = load_benchmark_dataset(dataset_local)
    if not episodes:
        detail = describe_benchmark_dataset_load_failure(dataset_local)
        print(f"No benchmark episodes loaded — {detail}")
        print("  (Migrate the dataset to the current STATE_DIM with "
              "scripts/migrate_benchmark_initial_state.py, then sync to GCS.)")
        return 0, None

    from .knowledge.benchmark_extras import all_cohort_benchmark_episodes

    episodes = list(episodes) + all_cohort_benchmark_episodes()

    model.eval()
    # Iter 97 (review 5.2): the ruler fingerprint records the dataset the run was
    # scored against. ``evaluate_model_against_benchmark`` reads it from the
    # environment (and hashes the local file it loaded); export the URI we were
    # given so a gs:// path shows up verbatim rather than the tempfile name.
    os.environ["PULSE_BENCHMARK_DATASET_URI"] = str(dataset_uri)
    import inspect as _inspect
    _eval_kwargs: dict[str, Any] = {}
    _eval_params = _inspect.signature(evaluate_model_against_benchmark).parameters
    if "dataset_uri" in _eval_params:
        _eval_kwargs["dataset_uri"] = dataset_uri
    if "dataset_local" in _eval_params:
        _eval_kwargs["dataset_local"] = dataset_local
    results = evaluate_model_against_benchmark(model, episodes, thresholds, **_eval_kwargs)

    from .knowledge.textbook_scenarios.neural_eval import run_textbook_scenarios_on_model

    textbook_block = run_textbook_scenarios_on_model(model, rng=np.random.default_rng(42))

    from .knowledge.emergence_chain import fed_morning_chain, second_meal, two_basal_fasts

    emergence = fed_morning_chain(model)
    _fail = emergence.get("first_failure")
    print(
        f"[emergence] fed-morning chain passed={emergence['passed']} "
        f"first_failure={_fail} embedding={emergence['embedding_source']}",
        flush=True,
    )
    two_basal = two_basal_fasts(model)
    print(
        f"[emergence] two-basal fasts passed={two_basal['passed']} "
        f"first_failure={two_basal['first_failure']}",
        flush=True,
    )
    meal = second_meal(model)
    print(
        f"[emergence] second meal passed={meal['passed']} "
        f"first_failure={meal['first_failure']} rises={meal['rise_mgdl']}",
        flush=True,
    )

    failures = []
    mape_max = thresholds.get("overall_weighted_mape_max", 0.16)
    verifier_min = thresholds.get("verifier_overall_min", 0.70)
    marker_thresholds = thresholds.get("marker_mape_max", {})
    verifier_cat_min = thresholds.get("verifier_category_min") or {}
    textbook_min = float(thresholds.get("textbook_mean_pass_rate_min", 0.0))

    if results["overall_weighted_mape"] > mape_max:
        failures.append(f"overall_mape={results['overall_weighted_mape']:.4f} > {mape_max}")
    if results["verifier_overall"] < verifier_min:
        failures.append(f"verifier={results['verifier_overall']:.4f} < {verifier_min}")
    for mid, max_val in marker_thresholds.items():
        pm = results.get("per_marker", {}).get(mid, {})
        if pm and pm.get("mean_mape", 0) > max_val:
            failures.append(f"{mid}_mape={pm['mean_mape']:.4f} > {max_val}")

    vcat_mean = results.get("verifier_category_mean") or {}
    if isinstance(verifier_cat_min, dict):
        for cat, need in verifier_cat_min.items():
            got = vcat_mean.get(cat)
            if got is None:
                continue
            if float(got) < float(need):
                failures.append(f"verifier_cat[{cat}]={got:.4f} < {float(need):.4f}")

    if textbook_min > 0.0 and textbook_block["textbook_mean_pass_rate"] < textbook_min:
        failures.append(
            f"textbook_mean_pass_rate={textbook_block['textbook_mean_pass_rate']:.4f} < {textbook_min}",
        )

    # Iter 94: gate on SKILL, per source. An absolute MAPE threshold on a quiescent
    # window is not a test — measured on the legacy episodes, carrying the last
    # reading forward scores 0.0004-0.014 while the thresholds sit at 0.02-0.20, so a
    # constant passes with 11-50x margin (scripts/iter94_ruler_audit.py). Skill is
    # 1 - mape/persistence_mape, so 0.0 means "exactly as good as predicting no
    # change" and negative means worse. Applied ONLY to sources listed in the
    # thresholds file, so the deliberately-flat legacy set is excluded by omission
    # rather than by a special case here.
    skill_min_by_source = thresholds.get("skill_vs_persistence_min_by_source") or {}
    pm_by_source = results.get("per_marker_by_source", {})
    for src, marker_mins in skill_min_by_source.items():
        src_pm = pm_by_source.get(src) or {}
        if not src_pm:
            # Absent source = the ruler was rebuilt without it. Loud, not silent:
            # a threshold nobody evaluates is worse than no threshold.
            failures.append(f"skill[{src}]: source missing from the ruler")
            continue
        for mid, need in (marker_mins or {}).items():
            entry = src_pm.get(mid) or {}
            got = entry.get("skill_vs_persistence")
            if got is None:
                continue
            if float(got) < float(need):
                failures.append(
                    f"skill[{src}].{mid}={float(got):+.3f} < {float(need):+.3f}")

    gate_passed = len(failures) == 0

    report = {
        "episodes": results["episodes"],
        # Iter 97 (5.2 / 5.5): what the ruler was, and the honest headline.
        "ruler_fingerprint": results.get("ruler_fingerprint", {}),
        "headline": results.get("headline", {}),
        "source_summary": results.get("source_summary", {}),
        # Continuity line: point-pooled, legacy-dominated. Not the headline.
        "overall_weighted_mape": results["overall_weighted_mape"],
        "overall_weighted_mape_by_source": results.get("overall_weighted_mape_by_source", {}),
        "per_marker": results["per_marker"],
        "per_marker_by_source": results.get("per_marker_by_source", {}),
        "per_episode": results.get("per_episode", []),
        "verifier": {
            "overall_score": results["verifier_overall"],
            "category_mean": results.get("verifier_category_mean", {}),
        },
        "textbook_mean_pass_rate": textbook_block["textbook_mean_pass_rate"],
        # Iter 97 (5.9): soft margins reported next to the binary rate; not gated.
        "textbook_mean_soft_score": textbook_block.get("textbook_mean_soft_score"),
        "textbook_hairline": textbook_block.get("textbook_hairline", []),
        "textbook_scenarios": textbook_block["textbook_scenarios"],
        # Sealed readout. Reported, not gated: a failure here does not enter
        # ``failures`` and does not change ``gate.passed``.
        "emergence_chain": emergence,
        "two_basal_fasts": two_basal,
        "second_meal": meal,
        "individual_skill": individual_skill(results),
        "gate": {
            "passed": gate_passed,
            "failures": failures,
        },
    }

    report_json = json.dumps(report, indent=2)
    print(f"\nBenchmark: gate.passed={gate_passed}")
    _hl = results.get("headline") or {}
    if _hl:
        print(f"  headline normalized_mae={_hl.get('normalized_mae', float('nan')):.4f} "
              f"over {_hl.get('sources')} (MAE/sigma_obs, equal source weight)")
        for _s, _v in sorted((_hl.get("by_source") or {}).items()):
            print(f"    {_s}: {_v['normalized_mae']:.4f}  "
                  + ", ".join(f"{m}={x:.3f}" for m, x in sorted(_v["markers"].items())))
    _fp = results.get("ruler_fingerprint") or {}
    if _fp:
        print(f"  ruler: git={_fp.get('git_sha')} dataset_md5={_fp.get('dataset_md5')} "
              f"thresholds_md5={_fp.get('thresholds_md5')} frozen={_fp.get('frozen_ruler')}")
    print(f"  overall_weighted_mape={results['overall_weighted_mape']:.4f} (continuity line, legacy-dominated)")
    by_src = results.get("overall_weighted_mape_by_source", {})
    if by_src:
        print(
            "  overall by source: "
            + ", ".join(f"{s}={v:.4f}" for s, v in sorted(by_src.items())),
        )
    # Persistence skill on the measured (real) markers — the honest read the
    # flat-window MAPE hides. <0 means worse than carrying the last reading.
    # Iter 94: print EVERY source, not just "real". That label was a code default
    # (benchmark.py: `source: str = "real"`), not an assertion about provenance, and
    # printing only it hid both which episodes were being scored and the fact that
    # the dynamic sources existed at all.
    for src, src_pm in sorted(results.get("per_marker_by_source", {}).items()):
        skills = {
            m: e["skill_vs_persistence"]
            for m, e in src_pm.items()
            if "skill_vs_persistence" in e
        }
        if skills:
            print(
                f"  skill vs persistence ({src}): "
                + ", ".join(f"{m}={skills[m]:+.2f}" for m in sorted(skills)),
            )
    print(f"  verifier.overall_score={results['verifier_overall']:.4f}")
    print(f"  textbook_mean_pass_rate={textbook_block['textbook_mean_pass_rate']:.4f}"
          f"  soft_score={textbook_block.get('textbook_mean_soft_score', float('nan')):.4f}"
          f"  hairline={[(h['scenario'], h['check'], 'pass' if h['passed'] else 'MISS') for h in textbook_block.get('textbook_hairline', [])]}")
    if failures:
        print(f"  failures: {failures}")

    if report_path:
        if report_path.startswith("gs://"):
            report_local = tempfile.mktemp(suffix=".json")
            Path(report_local).write_text(report_json)
            try:
                _upload_file_to_gs_uri(report_local, report_path)
            except Exception as err:
                print(f"  Benchmark report GCS upload failed: {err}")
                return 1, report
            print(f"  Report uploaded to {report_path}")
        else:
            Path(report_path).write_text(report_json)
            print(f"  Report saved to {report_path}")

    if not gate_passed:
        print(
            "Benchmark gate did not pass — see report for details. "
            "(Trainer still exits 0; gate enforcement is the orchestrator's job.)",
        )
    return 0, report


# Run plumbing: flags that say WHERE a run reads/writes or whether it
# benchmarks, not WHAT it trains. These may differ from the recipe.
_RUN_PLUMBING_KEYS = frozenset({
    "spec", "gcs_bucket", "gcs_object", "output_path", "benchmark_dataset_uri",
    "benchmark_thresholds_uri", "benchmark_report_path", "benchmark_only",
    "frozen_ruler", "deterministic", "allow_spec_override", "torch_threads", "compile_steps",
    "init_from", "resume_from", "scoreboard", "scoreboard_identifiability", "deadline_hours",
    "final_reserve_min",
})


def resolved_train_config(args: argparse.Namespace) -> dict[str, Any]:
    """The run's training configuration: every non-plumbing flag, resolved."""
    return {k: v for k, v in sorted(vars(args).items()) if k not in _RUN_PLUMBING_KEYS}


def spec_config_divergence(
    spec_only: argparse.Namespace, resolved: argparse.Namespace,
) -> list[tuple[str, Any, Any]]:
    """(key, spec value, resolved value) for every non-plumbing flag that differs."""
    a = resolved_train_config(spec_only)
    b = resolved_train_config(resolved)
    return [(k, a[k], b[k]) for k in a if a[k] != b.get(k)]


def build_arg_parser() -> argparse.ArgumentParser:
    """The trainer's CLI. Factored out of ``main`` (iter 97) so tests can pin the
    argparse defaults against the ``train()`` defaults (review 1.5)."""
    parser = argparse.ArgumentParser(description="Train the modular physiology network")
    parser.add_argument(
        "--spec", type=str, default=None,
        help="Path to an iter recipe JSON; its params.trainArgs are injected as "
             "defaults (explicit CLI flags override). Keeps the full recipe in a "
             "committed, reproducible file.",
    )
    parser.add_argument("--n-patients", type=int, default=20)
    parser.add_argument("--n-epochs", type=int, default=80)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--grad-clip", type=float, default=10.0,
        help="Joint gradient-norm clip for every optimizer step (iter 97: was a "
             "train() default with no flag, so the recipe could not pin it).",
    )
    parser.add_argument("--windows-per-patient", type=int, default=3)
    parser.add_argument(
        "--meal-window-bias",
        type=float,
        default=0.55,
        help="Probability of anchoring a window so a carb meal sits in the interior (post-meal dynamics + verifier); 0 = uniform starts only",
    )
    parser.add_argument("--output-path", type=str, default="pulse-model.pt")
    parser.add_argument("--input-dropout", type=float, default=0.3)
    parser.add_argument("--gut-loss-weight", type=float, default=0.5)
    parser.add_argument("--n-days", type=int, default=14)
    parser.add_argument(
        "--contribution-weights-json",
        type=str,
        default=None,
        help="Optional JSON object mapping knowledge contribution name to relative sampling weight",
    )
    parser.add_argument(
        "--coupling-prior-weight",
        type=float,
        default=0.03,
        help="Weight for coupling-prior (rate sensitivity sign) loss; 0 disables",
    )
    parser.add_argument(
        "--coupling-prior-samples",
        type=int,
        default=3,
        help="Interior timesteps per window for coupling prior loss",
    )
    parser.add_argument(
        "--verifier-loss-weight",
        type=float,
        default=None,
        help="Weight for training surrogate aligned with verifier.py (0 disables). "
             "Iter 97 (review 1.5): default None -> the train() default (0.02); the CLI "
             "used to say 0.03 while the function said 0.02.",
    )
    parser.add_argument(
        "--huber-delta",
        type=float,
        default=1.0,
        help="Normalized residual scale for huber trajectory loss on partial contributions",
    )
    parser.add_argument(
        "--equal-contribution-weights",
        action="store_true",
        help="Sample all knowledge contributions uniformly (ignore default full_body tilt)",
    )
    parser.add_argument(
        "--cohort-statistic-weight",
        type=float,
        default=0.05,
        help="Weight for end-of-epoch cohort statistic loss (0 disables)",
    )
    parser.add_argument(
        "--cohort-sample-patients",
        type=int,
        default=16,
        help="Patient embeddings sampled per epoch for cohort rollouts. Iter 20 raised the default from 4→16 to give cohort statistics enough effective batch size to constrain downstream modules; the per-spec gradient quality scales sub-linearly past ~32.",
    )
    parser.add_argument(
        "--trajectory-band",
        type=float,
        default=0.0,
        help="Banded distillation for per-patient (sampled embedding) episodes: residuals within ±band (normalized σ) carry zero loss. 0 = pure imitation.",
    )
    parser.add_argument(
        "--trajectory-band-default",
        type=float,
        default=0.0,
        help="Banded distillation for default-patient (zero embedding) episodes. Lower than --trajectory-band so the zero embedding receives tighter cold-model imitation (the benchmark queries it directly; no patient identity to preserve).",
    )
    parser.add_argument(
        "--dose-response-weight",
        type=float,
        default=0.0,
        help="Per-epoch dose-response slope loss weight (Wolever 1996; differentiable soft Δpeak vs carb dose). 0 disables.",
    )
    parser.add_argument(
        "--dose-response-sample-patients",
        type=int,
        default=4,
        help="Patient embeddings sampled per epoch for the dose-response protocol",
    )
    parser.add_argument(
        "--dose-response-markers",
        type=str,
        default="",
        help=(
            "Multi-marker dose-response targets. Empty falls back to the legacy "
            "single-glucose-slope target (Wolever). Syntax: "
            "'marker:mode:params[;next]' with ';' as the inter-marker delimiter "
            "(gcloud --args= uses ',' as the inter-argument delimiter, so ',' is "
            "unsafe inside a single value). slope: "
            "'glucose:slope:<target>:<sigma>[:<weight>]'. peak (absolute "
            "amplitude vs literature line through origin): "
            "'<marker>:peak:<target_per_g>:<sigma_per_g>[:<weight>]'. rank: "
            "'<marker>:rank:<margin>[:<weight>]'. Example: "
            "'glucose:peak:0.7:0.25;insulin:peak:0.4:0.3;glp1:rank:0.3'."
        ),
    )
    parser.add_argument(
        "--gut-dose-sweep-weight",
        type=float,
        default=0.0,
        help="Per-epoch direct distillation of model.gut.forward_window against the cold-model absorption profile across an explicit dose sweep. Bypasses integrate(), so gradient lands directly on the gut kernel + embedding projection. 0 disables.",
    )
    parser.add_argument(
        "--gut-dose-sweep-sample-patients",
        type=int,
        default=0,
        help="Patient embeddings sampled per epoch for the gut dose sweep, in addition to the zero embedding. 0 scores only the zero embedding, against PatientParams() (the median person). Above 0, each sampled row is scored against that patient's own teacher PatientParams from the trajectory record; a sampled patient with no patient_params aborts the run.",
    )
    parser.add_argument(
        "--gut-dose-sweep-auc-weight",
        type=float,
        default=1.0,
        help=(
            "Multiplier on the AUC-matching sub-term inside gut_dose_sweep "
            "(introduced iter 18). The per-element MSE component is mean over "
            "[B, T, C] with mostly-inactive entries; the AUC term collapses "
            "(T, C) into per-(dose, batch, channel) integrals before squaring "
            "so it does not get diluted. Total gut_dose_sweep loss is "
            "mse + ranking_weight·rank + auc_weight·auc, scaled by "
            "--gut-dose-sweep-weight. Bump above 1.0 if iter-18-style residual "
            "uniform over-amplitude persists; set to 0 to ablate."
        ),
    )
    parser.add_argument(
        "--insulin-sweep-weight",
        type=float,
        default=0.0,
        help=(
            "Per-epoch direct distillation of model.metabolic against the "
            "cold-model GSIR / clearance / hepatic-suppression curves on "
            "explicit (glucose, insulin) state sweeps. Bypasses integrate(), "
            "so gradient lands directly on the metabolic MLP + embedding "
            "projection. Iter 20's downstream analog of gut_dose_sweep — set "
            "non-zero to break the 'compensatory equilibrium' between gut "
            "amplitude and downstream miscalibration."
        ),
    )
    parser.add_argument(
        "--insulin-sweep-sample-patients",
        type=int,
        default=0,
        help="Patient embeddings sampled per epoch for the insulin sweep, in addition to the zero embedding. 0 scores only the zero embedding, against PatientParams() (the median person). Above 0, each sampled row is scored against that patient's own teacher PatientParams from the trajectory record; a sampled patient with no patient_params aborts the run.",
    )
    parser.add_argument(
        "--insulin-sweep-auc-weight",
        type=float,
        default=1.0,
        help=(
            "Multiplier on the AUC-matching sub-term inside insulin_sweep. "
            "Same dilution-defeating role as in gut_dose_sweep but over the "
            "sweep-grid axis: sums the per-(grid-point, batch, species) rates "
            "before squaring so a uniform multiplicative miscalibration "
            "cannot hide behind near-zero entries. Bump above 1.0 if "
            "amplitude on the GSIR / clearance curves persists."
        ),
    )
    parser.add_argument(
        "--insulin-sweep-ranking-weight",
        type=float,
        default=1.0,
        help=(
            "Multiplier on the dose-monotonicity hinge inside insulin_sweep. "
            "Forces the metabolic module's predicted dI/dt to actually "
            "rank-order its sweep points (strictly increasing in glucose "
            "above the GSIR threshold; strictly decreasing in insulin), "
            "which per-element MSE alone does not imply."
        ),
    )
    parser.add_argument(
        "--embedding-prior-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for the embedding-prior signal (iter 91): L2 toward the origin on the learned "
            "patient codes. Calibration solves an UNDERDETERMINED inverse problem (~50 observations "
            "vs 32 unknowns), so it needs a prior -- but the eval prior is a diagonal Gaussian "
            "fitted POST-HOC to whatever cloud training left behind (measured on iter-90: "
            "||prior_mean||=0.26, per-dim scales differing 1.7x). Training the codes to be centred "
            "and isotropic makes that prior correct BY CONSTRUCTION. Keep it weak: too strong and "
            "the codes collapse toward the population mean (watch setpoint_supervision's MAE). "
            "This is the per-row SCALE term; it does not centre the table -- see "
            "--embedding-prior-center-weight. 0 disables (default)."
        ),
    )
    parser.add_argument(
        "--population-prior-weight",
        type=float,
        default=1.0,
        help=(
            "Weight on the negative log density of k_ii, f_gng, k_ffa and glucagon "
            "basal. These used to be pins. The gradient is zero at the citation mode "
            "and restoring away from it, so a direction nothing identifies stays put "
            "and a later measurement can move it. 0 disables."
        ),
    )
    parser.add_argument(
        "--embedding-prior-center-weight",
        type=float,
        default=DEFAULT_CENTER_WEIGHT,
        help=(
            "Weight on ||mean_i e_i||^2, the squared norm of the patient table's mean (plan A2). "
            "Independent of --embedding-prior-weight (either may be 0). The centre is a gauge "
            "direction -- every consumer of a code reads it through an affine map -- so the "
            "reconstruction loss never pins it, and the calibration prior (built at mean(table)) "
            "disagrees with the soft norm, the hard clamp and the zero-embedding evaluation point "
            "(all centred at 0). Pinning it centres the cloud on the zero embedding (the median "
            "person) and makes the fitted embedding_prior_mean ~0 by construction. Strong by "
            "design (default 1.0, three orders above the per-row weight): the gradient is "
            "identical on every row, so it moves the cloud rigidly and cannot flatten per-patient "
            "differences. The evidence step does not apply this weight; the factor prior "
            "carries between-person spread. 0 disables the signal where a caller still runs it."
        ),
    )
    parser.add_argument(
        "--meal-response-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for per-patient meal-response supervision (iter 91). iter-90 measured the "
            "per-patient meal gain Ra FROZEN (trained std 0.01) because nothing supervised it: "
            "SetpointSupervision covers Gb/HR0/.../DBP0 but not Ra, and dose-response only "
            "supplies a POPULATION target. With a meal in the calibration window the optimizer "
            "therefore cannot fit a person's amplitude and INFLATES their Gb instead -- which "
            "broke person-recovery (Gb skill -1.38 with a meal vs +0.87 without) AND the glucose "
            "gate (0.193->0.210). This supervises each patient's realized 75 g-meal peak-rise and "
            "time-to-peak against the teacher's own. 0 disables (default)."
        ),
    )
    parser.add_argument(
        "--meal-response-sample-patients",
        type=int,
        default=4,
        help="Patients sampled per epoch for meal-response supervision (one short rollout each).",
    )
    parser.add_argument(
        "--setpoint-supervision-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for the setpoint-supervision signal (iter 90): MSE, in z-units, between "
            "each patient's DECODED resting setpoints (glucose_baseline_net -> Gb; "
            "cardiovascular.setpoint_net -> HR0/HRV0/SBP0/DBP0) and the ground-truth "
            "PatientParams the teacher simulated that patient from. The benchmark finds a new "
            "person by INVERTING the embedding->physiology map, but that map was never "
            "supervised: measured best-case recovery of fasting glucose is worse than "
            "predicting the population mean (skill -24.7). Cheap (no rollout); on from epoch 0. "
            "0 disables (default)."
        ),
    )
    parser.add_argument(
        "--carb-mass-balance-weight",
        type=float,
        default=0.0,
        help=(
            "Iter 74: weight for the cross-module carb→glycogen mass-balance "
            "conservation signal. Hinge-penalises two physical violations over "
            "a fasted→fed rollout: storing more glycogen than carbohydrate was "
            "ingested (Δglycogen > dose), and net-depleting glycogen while fed "
            "(Δglycogen < 0). Conservation inequalities — zero gradient when "
            "satisfied, so they cannot fight real dynamics; when they bind they "
            "give the otherwise gradient-starved glycogen pools an absolute-mass "
            "signal. Gated at the phase boundary. 0 disables (default)."
        ),
    )
    parser.add_argument(
        "--carb-mass-balance-sample-patients",
        type=int,
        default=2,
        help=(
            "Patient embeddings sampled per epoch for the carb-mass-balance "
            "rollouts, in addition to the zero default embedding. Kept small "
            "(default 2) because each (embedding, dose) pair is a full rollout."
        ),
    )
    parser.add_argument(
        "--cold-distill-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for the cold-model distillation signal: the learned model, at a "
            "per-protocol embedding calibrated to the teacher's observed markers, is "
            "matched to simulate_full_body over a broad protocol pool on teacher-internal "
            "markers listed in --cold-distill-markers (not hormones a cohort statistic "
            "already owns). Loss shape is --cold-distill-mode (the dispatch recipe uses "
            "'anchored' = teacher-forced rate matching + free-rollout level anchors; "
            "slow states in --cold-distill-anchor-long-only skip rate and short level). "
            "Phase-2 gated. 0 disables (default)."
        ),
    )
    parser.add_argument(
        "--cold-distill-markers",
        type=str,
        default=None,
        help=(
            "':'-separated marker ids distilled from the cold model by "
            "--cold-distill-weight. Default None uses the teacher-internal set "
            "(CRH, sympathetic tone, insulin_action, insulin_slow, mito, bile pools)."
        ),
    )
    parser.add_argument(
        "--cold-distill-protocols-per-epoch",
        type=int,
        default=4,
        help=(
            "How many protocols from the distillation pool to sample per "
            "epoch (minibatching the protocol set). Each adds ~one rollout to "
            "the epoch. Default 4."
        ),
    )
    parser.add_argument(
        "--cold-distill-pool",
        type=str,
        default="synthetic",
        choices=("synthetic", "bench_cohorts", "both"),
        help=(
            "Which protocol pool the cold-model distillation distils over. "
            "'synthetic' = the 8-protocol broad pool (bench cohorts held out). "
            "'bench_cohorts' = exactly the two cohort episodes the bench scores "
            "unobserved markers on, calibrated to their own check-ins (trades "
            "the held-out check for distilling at the eval's operating point). "
            "'both' = synthetic + bench cohorts. Default 'synthetic'."
        ),
    )
    parser.add_argument(
        "--cold-distill-mode",
        type=str,
        default="trajectory",
        choices=("trajectory", "rate", "anchored"),
        help=(
            "Loss shape for cold-model distillation. 'trajectory' (legacy, "
            "iters 47-49) rolls the model out at the calibrated embedding and "
            "matches the integrated trajectory — diagnostic showed the "
            "gradient to the dead-marker heads vanishes (~1e-5) through the "
            "integration chain. 'rate' (iter 50+) teacher-forces the cold "
            "state at each step and matches the model's instantaneous d/dt to "
            "the cold ODE's — gradient straight to the head, ~T× stronger, but "
            "offset-invariant (level can drift). 'anchored' (iter 75) = 'rate' "
            "PLUS a short-horizon free-running absolute-level anchor (reset to "
            "cold truth every --cold-distill-anchor-window minutes) that closes "
            "that offset-invariance hole. Default 'trajectory'."
        ),
    )
    parser.add_argument(
        "--fitness-from-vo2max",
        dest="fitness_from_vo2max",
        action="store_true",
        help=(
            "Set the fitness code of a cohort arm's people from the arm's printed group "
            "VO2max ((VO2max - 38) / 9), so the heart-rate fitness gain can be learned. Off "
            "by default: a run without it never sees a fitness code set from a paper. "
            "Recorded in the checkpoint; the scoreboard and every checkpoint loader apply it."
        ),
    )
    parser.add_argument(
        "--anchor-strength",
        dest="anchor_strength",
        type=float,
        default=0.0,
        help=(
            "L2 pull toward the --init-from checkpoint: strength x sum over elements of "
            "(parameter - its value after the init loaded)^2, its gradient added before every "
            "optimizer step (pulse/anchor.py). A parameter the init checkpoint lacks is not "
            "anchored. 0 is off (the default). Needs --init-from; recorded in the checkpoint."
        ),
    )
    parser.add_argument(
        "--evidence-huber",
        dest="evidence_huber",
        type=float,
        default=0.0,
        help=(
            "Bound on an evidence item's pull: 0.5 z^2 up to |z| = this, linear beyond (a Huber loss on "
            "z), so the few items far from their target stop dominating the gradient. 0 is off (the "
            "default, the plain Gaussian NLL). Rules are unchanged. Recorded in the checkpoint."
        ),
    )
    parser.add_argument(
        "--adam-eps",
        dest="adam_eps",
        type=float,
        default=1e-8,
        help=(
            "Adam's denominator floor (default 1e-8, Adam's own). With the default every parameter "
            "with a nonzero gradient moves about lr a step, however small the gradient: a fresh Adam "
            "on a warm start is a sign step on all parameters. An eps near the typical per-parameter "
            "gradient (0.01 to 0.1) makes a parameter move in proportion to its gradient where that is "
            "smaller. Recorded in the checkpoint."
        ),
    )
    parser.add_argument(
        "--hr-act-gain",
        dest="hr_act_gain",
        action="store_true",
        help=(
            "Train the heart rate's intensity term (cardiovascular.hr_act_gain_raw: bpm = 10 x raw, "
            "added to the settling point as act/(act + 0.5)). Off by default: the term stays at "
            "its checkpoint value (zero for every earlier one) and a run is bit for bit the one "
            "before. Recorded in the checkpoint."
        ),
    )
    parser.add_argument(
        "--solid-lag",
        dest="solid_lag",
        action="store_true",
        help=(
            "A meal whose recorded form is solid or mixed is held SOLID_LAG_MIN minutes in the "
            "stomach and then empties at a steady SOLID_RATE_FACTOR x the learned calorie rate "
            "(pulse/gastric.py); liquid meals and meals with no stated form keep the shared law. "
            "Off by default: a run without it is bit for bit the one before. Recorded in the "
            "checkpoint with its constants; every loader applies it."
        ),
    )
    parser.add_argument(
        "--incretin-at-glucose",
        dest="incretin_at_glucose",
        action="store_true",
        help=(
            "Add the soma-shaped incretin term to insulin secretion: gain x gamma x (the incretin "
            "factor above the person's own fasted factor) x a sigmoid of glucose (threshold and "
            "width learned, 90 and 10 mg/dL at the start). The gain starts at 0, so switching it "
            "on changes nothing until it is trained (--train-only 'metabolic.*incretin_glu_*'). "
            "Off by default. Recorded in the checkpoint; every loader applies it."
        ),
    )
    parser.add_argument(
        "--incretin-gain-nonneg",
        dest="incretin_gain_nonneg",
        action="store_true",
        help=(
            "Clamp metabolic.incretin_glu_gain to at least 0 after every optimizer step, so the "
            "soma-shaped term can only add insulin (iter 125's free gain went to -0.47). Needs the "
            "gain trained (--train-only 'metabolic.*incretin_glu_*'); off by default. Recorded in "
            "the checkpoint."
        ),
    )
    parser.add_argument(
        "--train-only",
        dest="train_only",
        type=str,
        default=None,
        help=(
            "Comma-separated fnmatch patterns on parameter names (e.g. "
            "'cardiovascular.hr_*,cardiovascular.slow_tau_raw'). Only the matching parameters "
            "are trained; every other one keeps its warm-start value bit for bit (requires_grad "
            "off, not in the optimizer), so drift cannot reach the frozen networks. A pattern "
            "that matches nothing is an error. Default: all parameters. Recorded in the checkpoint."
        ),
    )
    parser.add_argument(
        "--train-only-lr",
        dest="train_only_lr",
        type=str,
        default=None,
        help=(
            "With --train-only: comma-separated PATTERN=MULTIPLIER, fnmatch on parameter names. "
            "A matching parameter's lr is the multiplier times the phase lr, on the same cosine "
            "(floor included), e.g. 'metabolic.incretin_glu_gain=3'. Adam moves a scalar about "
            "one lr a step whatever its gradient, so a scalar that must travel further than the "
            "others wants a larger multiplier. A pattern that matches no trained parameter is an "
            "error; at least one trained parameter must keep the plain lr. Recorded in the checkpoint."
        ),
    )
    parser.add_argument(
        "--cold-distill-anchor-window",
        type=int,
        default=60,
        help=(
            "mode='anchored' only: minutes between resets-to-truth for the "
            "free-running level anchor. Bounds the integration chain (gradient "
            "dilution ~W×, not ~T×) and how far an untrained head can diverge. "
            "Default 60 (≈ one meal-response arc)."
        ),
    )
    parser.add_argument(
        "--cold-distill-anchor-samples",
        type=int,
        default=8,
        help=(
            "mode='anchored' only: max free-rollout level-anchor windows per "
            "protocol per epoch, evenly spaced across the protocol. Bounds peak "
            "autograd memory (all windows are retained until backward). Default "
            "8 (≈ morning / each meal / overnight over a 24 h protocol)."
        ),
    )
    parser.add_argument(
        "--cold-distill-anchor-local-scale-floor",
        type=float,
        default=0.0,
        help=(
            "mode='anchored' only: normalize the level residual by the reference's "
            "own peak-to-peak range within each window, floored at this fraction of "
            "NORM_SCALE, instead of by NORM_SCALE. Fixes the ~1:3000 gradient "
            "attenuation slow markers suffered against meal-scale ones. 0 (default) "
            "keeps the pre-iter-94 behaviour; 0.05 caps amplification at 20x."
        ),
    )
    parser.add_argument(
        "--cold-distill-anchor-long-window",
        type=int,
        default=0,
        help=(
            "mode='anchored' only: length in minutes of a second, longer set of "
            "reset-to-truth windows, so slow arcs are scored as arcs and not as N "
            "local slopes. 0 (default) disables."
        ),
    )
    parser.add_argument(
        "--cold-distill-anchor-long-samples",
        type=int,
        default=0,
        help=(
            "mode='anchored' only: how many long windows per protocol per epoch. "
            "Keep small — each retains ~window steps of autograd graph."
        ),
    )
    parser.add_argument(
        "--cold-distill-anchor-long-only",
        type=str,
        default=None,
        help=(
            "':'-separated markers scored only on long level windows (no rate "
            "matching, no 60-minute level). Default is mitochondrial_capacity. "
            "Empty string disables."
        ),
    )
    parser.add_argument(
        "--physiology-rules-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for the physiology-rules signal: per-trajectory squared-hinge "
            "supervision against literature-derived plausibility constraints "
            "(direction-after-event, sign, timing band, anti-correlation, etc.). "
            "See pulse/knowledge/physiology_rules.py for the registry. Each rule "
            "is hinge-shaped — gradient stops at satisfaction, never enforcing "
            "more than the literature claims. Phase-2 enabled. 0 disables (default)."
        ),
    )
    parser.add_argument(
        "--physiology-rules-sample-patients",
        type=int,
        default=4,
        help=(
            "Number of patient embeddings sampled per epoch for physiology-rule "
            "supervision (in addition to the zero default embedding). "
            "Default 4 matches dose-response / sweep signal cadence."
        ),
    )
    parser.add_argument(
        "--physiology-rules-adaptive",
        dest="physiology_rules_adaptive",
        action="store_true",
        help=(
            "Iter 67: violation-proportional reweighting between rules. Maintains "
            "a per-rule EMA of violation_mean and reweights so badly-violated "
            "rules pull harder while satisfied rules fade — total signal weight "
            "is preserved across the reweighting (only the inter-rule "
            "distribution shifts). With ~60 rules at signal weight 0.05, the "
            "default per-rule pull is ~8e-4 regardless of satisfaction; adaptive "
            "concentrates the budget on rules that still have work to do."
        ),
    )
    parser.add_argument(
        "--cohort-statistic-adaptive",
        dest="cohort_statistic_adaptive",
        action="store_true",
        help=(
            "Iter 74: violation-proportional reweighting between cohort specs, "
            "the analog of --physiology-rules-adaptive. Maintains a per-spec EMA "
            "of the Gaussian-z² discrepancy and reweights so badly-missed specs "
            "pull harder while matched specs fade — total signal weight is "
            "preserved (only the inter-spec distribution shifts). With ~31 specs "
            "at signal weight 0.15, the default per-spec pull is ~2.6e-3; "
            "adaptive concentrates the budget on specs that still have work to "
            "do, replacing the hand-tuned per-spec weight bumps."
        ),
    )
    parser.add_argument(
        "--n-default-patients",
        type=int,
        default=0,
        help="Extra cold-model episodes (PatientParams() defaults) supervised through the zero embedding. Aligns trajectory training with the textbook benchmark which queries every scenario at zero. 0 disables.",
    )
    parser.add_argument(
        "--cohort-cold-init",
        dest="cohort_cold_init",
        action="store_true",
        default=True,
        help="Cohort signal uses per-spec cold-model fasting state as integration initial condition (matches benchmark). Default: enabled.",
    )
    parser.add_argument(
        "--no-cohort-cold-init",
        dest="cohort_cold_init",
        action="store_false",
        help="Cohort signal falls back to NORM_CENTER initial state (legacy behavior).",
    )
    parser.add_argument(
        "--phase1-epochs",
        type=int,
        default=None,
        help="Epochs for Phase 1 (distillation only); defaults to --n-epochs",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=0,
        help="Epochs for Phase 2 (full losses); 0 = single-phase",
    )
    parser.add_argument(
        "--phase2-lr",
        type=float,
        default=None,
        help="Learning rate for Phase 2; defaults to --lr",
    )
    parser.add_argument(
        "--phase2-lr-floor", type=float, default=None,
        help="Iter 97 (review 4.1): absolute floor of phase 2's cosine schedule. The "
             "literature stack used to get 25 steps at an LR decaying to 1.5e-5; "
             "None keeps the legacy 5%% of --phase2-lr.",
    )
    parser.add_argument(
        "--phase3-epochs", type=int, default=0,
        help="Phase 3 = trajectory robustness: input dropout raised on sleep/activity "
             "and meal macros for the wearable tape. Literature arm rollouts stay on-protocol.",
    )
    parser.add_argument("--phase3-lr", type=float, default=None, help="Phase 3 LR; defaults to --phase2-lr")
    parser.add_argument(
        "--phase3-input-dropout", type=float, default=None,
        help="Phase 3 dropout probability on sleep/activity for trajectory windows. "
             "Does not apply to literature arm rollouts.",
    )
    parser.add_argument(
        "--phase3-meal-dropout", type=float, default=0.0,
        help="Phase 3 probability that a window's meals keep their time but lose their macros "
             "(replaced by the population-typical meal): 'logged, quantity unknown'.",
    )
    parser.add_argument(
        "--evidence-batch-size", type=int, default=4,
        help="Evidence items sampled per step. Their Gaussian likelihoods are summed.",
    )
    parser.add_argument(
        "--evidence-paper-weighting", choices=PAPER_WEIGHTINGS, default="item",
        help="How often a paper's items are drawn: item (each item equally, so a paper weighs "
             "its item count), sqrt (a paper weighs the square root of its item count), or "
             "paper (each paper equally).",
    )
    parser.add_argument(
        "--steps-per-epoch", type=int, default=0,
        help="Optimizer steps per epoch. 0 means one step per --n-patients.",
    )
    parser.add_argument(
        "--teacher-tape-weight", type=float, default=1.0,
        help="Teacher-tape term at epoch 0. It decays linearly to 0 on the last epoch.",
    )
    parser.add_argument(
        "--trajectory-windows-per-step", type=int, default=1,
        help="Recorded on the tape signal. The epoch does not walk windows.",
    )
    parser.add_argument(
        "--aux-signal-clip", type=float, default=0.0,
        help="Iter 97 (review 4.11): clip each aux signal's OWN gradient contribution to this "
             "norm before the joint clip (0 = off). Per-signal norms are logged every epoch either way.",
    )
    parser.add_argument(
        "--cohort-groups-per-step", type=int, default=0,
        help="Cohort arm-protocol groups scored per aux step, round-robin (0 = all).",
    )
    parser.add_argument(
        "--rules-arms-per-step", type=int, default=0,
        help="Physiology-rule arm groups rolled per aux step, round-robin (0 = all).",
    )
    parser.add_argument(
        "--trajectory-band-per-marker", type=str, default="",
        help="Iter 97 (review 4.2): per-marker trajectory bands in NORM_SCALE units, "
             "'glucose:0.15;hr:0.15;*:0.3' ('*' = every other marker). When set it applies to "
             "every episode and the scalar --trajectory-band flags are ignored.",
    )
    parser.add_argument(
        "--trajectory-shape-markers", type=str, default="",
        help="Iter 97 (review 4.2): ':'-separated markers supervised by window mean + trend sign "
             "instead of pointwise (markers the teacher is known to get wrong in shape).",
    )
    parser.add_argument(
        "--cold-distill-level-band", type=float, default=0.0,
        help="Iter 97 (review 4.7): dead-zone on the distillation level anchor (normalized units).",
    )
    parser.add_argument(
        "--perturb-protocols", action="store_true",
        help="Iter 97 (review 4.10): perturb dose-response and long "
             "cohort protocols per step (dose +/-20%%, timing +/-30 min, start +/-1 h), keeping "
             "the fixed protocol as one sample in four.",
    )
    parser.add_argument(
        "--meal-details", action="store_true",
        help="The gut reads what a meal is made of beyond its grams (fibre, sugars, fat by "
             "type, protein source, form; corpus/README.md, 'What a meal says'): a small "
             "network gives each meal a speed through the stomach and an absorbed share per "
             "macronutrient (pulse/modules/food.py). It starts at no effect. Off is the model "
             "without it, exactly.",
    )
    parser.add_argument(
        "--allow-spec-override", action="store_true",
        help="Iter 97 (review 1.5): permit CLI flags that change a value the --spec sets. "
             "Without it a divergence between the recipe and the run is an error.",
    )
    parser.add_argument("--gcs-bucket", type=str, default=None)
    parser.add_argument("--gcs-object", type=str, default=None)
    parser.add_argument("--benchmark-dataset-uri", type=str, default=None)
    parser.add_argument("--benchmark-thresholds-uri", type=str, default=None)
    parser.add_argument("--benchmark-report-path", type=str, default=None)
    parser.add_argument(
        "--scoreboard", action=argparse.BooleanOptionalAction, default=True,
        help="Score the checkpoint on the PLAN section 4 board and write it beside the checkpoint.",
    )
    parser.add_argument(
        "--scoreboard-identifiability", action=argparse.BooleanOptionalAction, default=True,
        help="Include the open-direction line (one backward per literature item).",
    )
    parser.add_argument(
        "--deadline-hours", type=float, default=0.0,
        help="Ceiling on the whole job, in hours from process start: training stops (checked "
             "before every step) while --final-reserve-min remains for the final validation, "
             "board, checkpoint and uploads, and the best checkpoint so far is saved and "
             "uploaded. 0 = no deadline. deploy/launch.sh sets this with a Cloud Run task "
             "timeout just past it.",
    )
    parser.add_argument(
        "--final-reserve-min", type=float, default=DEFAULT_FINAL_RESERVE_MIN,
        help="Minutes kept after training stops for the end-of-run board (34 min measured "
             "on 4 vCPU), saves and uploads. A phase board's measured time, when longer, wins.",
    )
    parser.add_argument(
        "--frozen-ruler", type=str, default=None,
        help=(
            "Iter 97 (review 5.2): path to a frozen-ruler file; sets "
            "PULSE_BENCHMARK_FROZEN_RULER so the benchmark re-scores against the "
            "embedded truth arrays of a previous report and records it in the "
            "ruler fingerprint. Same effect as exporting the env var."
        ),
    )
    parser.add_argument(
        "--compile-steps", action="store_true",
        help="torch.compile the planned minute step (~3-5x per rollout on top of "
             "the planned integrator; needs a C++ compiler — the trainer image has g++). "
             "Its variants compile at startup (~1 min) and are checked against the eager "
             "step there; if that fails, compiled steps stay off and the reason is printed.",
    )
    parser.add_argument(
        "--torch-threads", type=int, default=1,
        help="Intra-op threads (default 1 — rollouts are dispatch-bound and "
             "extra threads only add barrier cost; 0 = PyTorch's default of one per core).",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Pin threads=1 and request deterministic PyTorch algorithms "
             "(slow on multi-CPU hosts; default off — opt in for tests).",
    )
    parser.add_argument(
        "--init-from", type=str, default=None,
        help="Warm-start model weights from this checkpoint (local path or gs://). "
             "Missing keys stay at init; unexpected keys are dropped. Epochs start at 0. "
             "A patient table in the checkpoint is ignored: people are drawn from the factor prior.",
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.0,
        help="Hold this share of the TRAINED papers (a hash of the slug, never a sealed paper) "
             "out of the evidence step, score them every --val-every epochs, and keep the "
             "epoch with the lowest validation median |z| as the model (the last epoch is "
             "saved as model_last.pt). 0 keeps the last epoch, as before.",
    )
    parser.add_argument(
        "--val-every", type=int, default=1,
        help="Epochs between validation scorings (the last epoch is always scored).",
    )
    parser.add_argument(
        "--val-draws", type=int, default=4,
        help="People sampled per study when the validation guard scores an epoch (default 4, "
             "as before; the scorer's noise falls with it, see STATE.md). The same people are "
             "drawn at every scoring, so epochs are compared on a pair.",
    )
    parser.add_argument(
        "--val-seed", type=int, default=0,
        help="Seed of those people (default 0, fixed across epochs, as before).",
    )
    parser.add_argument(
        "--resume-from", type=str, default=None,
        help="Continue a run from last_good.pt (local path or gs://). "
             "Weights must match this model. Training starts at epoch+1. "
             "Takes precedence over --init-from.",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help=(
            "Skip training. Load checkpoint from gs://<gcs-bucket>/<gcs-object> "
            "and run benchmark only. Requires --gcs-bucket, --gcs-object, and "
            "--benchmark-dataset-uri."
        ),
    )

    return parser


_clock = time.time  # the deadline's clock; tests replace it
_RUN_START = PROCESS_START  # when this process began, for the same reason


def main():
    parser = build_arg_parser()
    # Inject the recipe (if any) as defaults *before* the explicit CLI flags so
    # an override on the command line still wins (argparse keeps the last value).
    spec_pre, _ = parser.parse_known_args()
    if spec_pre.spec:
        spec_args = _load_spec_train_args(spec_pre.spec)
        args = parser.parse_args(spec_args + sys.argv[1:])
        # Iter 97 (review 1.5): the recipe IS the configuration. Anything on the
        # command line that changes a value the spec sets (other than run
        # plumbing: where to read/write, whether to benchmark) is a silent fork of
        # the experiment — refuse it unless --allow-spec-override says so.
        spec_only = parser.parse_args(spec_args + ["--spec", spec_pre.spec])
        diverged = spec_config_divergence(spec_only, args)
        if diverged and not args.allow_spec_override:
            parser.error(
                "CLI flags diverge from --spec (pass --allow-spec-override to fork the recipe): "
                + ", ".join(f"{k}: spec={sv!r} cli={av!r}" for k, sv, av in diverged),
            )
        elif diverged:
            print("[SPEC-OVERRIDE] " + ", ".join(f"{k}: {sv!r} -> {av!r}" for k, sv, av in diverged))
    else:
        args = parser.parse_args()

    if args.frozen_ruler:
        os.environ["PULSE_BENCHMARK_FROZEN_RULER"] = str(args.frozen_ruler)

    if args.benchmark_only:
        if not args.gcs_bucket or not args.gcs_object:
            parser.error("--benchmark-only requires --gcs-bucket and --gcs-object")
        if not args.benchmark_dataset_uri:
            parser.error("--benchmark-only requires --benchmark-dataset-uri")
        from .diagnostics.probe import load_model_from_checkpoint
        ckpt_local = tempfile.mktemp(suffix=".pt")
        print(f"Downloading checkpoint gs://{args.gcs_bucket}/{args.gcs_object} ...")
        _download_gs_uri_to_file(f"gs://{args.gcs_bucket}/{args.gcs_object}", ckpt_local)
        model, ckpt = load_model_from_checkpoint(ckpt_local)
        code, report = _run_benchmark(
            model, ckpt_local,
            args.benchmark_dataset_uri, args.benchmark_thresholds_uri,
            args.benchmark_report_path, args.gcs_bucket,
        )
        if args.scoreboard:
            board = score_on_board(
                model, previous=None, identifiability=args.scoreboard_identifiability,
            )
            if report is not None:
                board = attach_individual_skill(board, report["individual_skill"])
            _write_board(board, ckpt_local, args.gcs_bucket, args.gcs_object)
        sys.exit(code)

    cw = _load_contribution_weights_json(args.contribution_weights_json)
    if args.equal_contribution_weights:
        cw = {c.name: 1.0 for c in ALL_CONTRIBUTIONS}

    train_config = resolved_train_config(args)
    print("[CONFIG] " + json.dumps(train_config, sort_keys=True, default=str), flush=True)

    exit_code = train(
        n_patients=args.n_patients,
        n_epochs=args.n_epochs,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        grad_clip=args.grad_clip,
        seed=args.seed,
        windows_per_patient=args.windows_per_patient,
        meal_window_bias=args.meal_window_bias,
        output_path=args.output_path,
        input_dropout=args.input_dropout,
        gut_loss_weight=args.gut_loss_weight,
        n_days=args.n_days,
        contribution_weights=cw,
        coupling_prior_weight=args.coupling_prior_weight,
        coupling_prior_samples=args.coupling_prior_samples,
        # Iter 97 (review 1.5): None on the CLI means "the train() default".
        **({} if args.verifier_loss_weight is None else {"verifier_loss_weight": args.verifier_loss_weight}),
        huber_delta=args.huber_delta,
        cohort_statistic_weight=args.cohort_statistic_weight,
        cohort_sample_patients=args.cohort_sample_patients,
        cohort_statistic_adaptive=args.cohort_statistic_adaptive,
        trajectory_band=args.trajectory_band,
        trajectory_band_default=args.trajectory_band_default,
        dose_response_weight=args.dose_response_weight,
        dose_response_sample_patients=args.dose_response_sample_patients,
        dose_response_markers=_parse_dose_response_markers(args.dose_response_markers),
        gut_dose_sweep_weight=args.gut_dose_sweep_weight,
        gut_dose_sweep_sample_patients=args.gut_dose_sweep_sample_patients,
        gut_dose_sweep_auc_weight=args.gut_dose_sweep_auc_weight,
        insulin_sweep_weight=args.insulin_sweep_weight,
        insulin_sweep_sample_patients=args.insulin_sweep_sample_patients,
        insulin_sweep_auc_weight=args.insulin_sweep_auc_weight,
        insulin_sweep_ranking_weight=args.insulin_sweep_ranking_weight,
        setpoint_supervision_weight=args.setpoint_supervision_weight,
        meal_response_weight=args.meal_response_weight,
        embedding_prior_weight=args.embedding_prior_weight,
        embedding_prior_center_weight=args.embedding_prior_center_weight,
        population_prior_weight=args.population_prior_weight,
        meal_response_sample_patients=args.meal_response_sample_patients,
        carb_mass_balance_weight=args.carb_mass_balance_weight,
        carb_mass_balance_sample_patients=args.carb_mass_balance_sample_patients,
        cold_distill_weight=args.cold_distill_weight,
        **({} if args.cold_distill_markers is None
           else {"cold_distill_markers": _split_markers(args.cold_distill_markers)}),
        cold_distill_protocols_per_epoch=args.cold_distill_protocols_per_epoch,
        cold_distill_pool=args.cold_distill_pool,
        cold_distill_mode=args.cold_distill_mode,
        cold_distill_anchor_window=args.cold_distill_anchor_window,
        cold_distill_anchor_samples=args.cold_distill_anchor_samples,
        cold_distill_anchor_local_scale_floor=args.cold_distill_anchor_local_scale_floor,
        cold_distill_anchor_long_window=args.cold_distill_anchor_long_window,
        cold_distill_anchor_long_samples=args.cold_distill_anchor_long_samples,
        **({} if args.cold_distill_anchor_long_only is None
           else {"cold_distill_anchor_long_only": _split_markers(args.cold_distill_anchor_long_only)}),
        physiology_rules_weight=args.physiology_rules_weight,
        physiology_rules_sample_patients=args.physiology_rules_sample_patients,
        physiology_rules_adaptive=args.physiology_rules_adaptive,
        n_default_patients=args.n_default_patients,
        cohort_use_cold_init=args.cohort_cold_init,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        phase2_lr=args.phase2_lr,
        phase2_lr_floor=args.phase2_lr_floor,
        phase3_epochs=args.phase3_epochs,
        phase3_lr=args.phase3_lr,
        phase3_input_dropout=args.phase3_input_dropout,
        phase3_meal_dropout=args.phase3_meal_dropout,
        evidence_batch_size=args.evidence_batch_size,
        evidence_paper_weighting=args.evidence_paper_weighting,
        steps_per_epoch=args.steps_per_epoch,
        teacher_tape_weight=args.teacher_tape_weight,
        trajectory_windows_per_step=args.trajectory_windows_per_step,
        aux_signal_clip=args.aux_signal_clip,
        cohort_groups_per_step=args.cohort_groups_per_step,
        rules_arms_per_step=args.rules_arms_per_step,
        trajectory_band_per_marker=parse_band_per_marker(args.trajectory_band_per_marker),
        trajectory_shape_markers=_split_markers(args.trajectory_shape_markers),
        cold_distill_level_band=args.cold_distill_level_band,
        perturb_protocols=args.perturb_protocols,
        meal_details=args.meal_details,
        train_config=train_config,
        spec_path=args.spec,
        init_from=args.init_from,
        resume_from=args.resume_from,
        gcs_bucket=args.gcs_bucket,
        gcs_object=args.gcs_object,
        benchmark_dataset_uri=args.benchmark_dataset_uri,
        benchmark_thresholds_uri=args.benchmark_thresholds_uri,
        benchmark_report_path=args.benchmark_report_path,
        scoreboard=args.scoreboard,
        scoreboard_identifiability=args.scoreboard_identifiability,
        deadline_hours=args.deadline_hours,
        final_reserve_min=args.final_reserve_min,
        val_fraction=args.val_fraction,
        val_every=args.val_every,
        val_draws=args.val_draws,
        val_seed=args.val_seed,
        deterministic=args.deterministic,
        torch_threads=args.torch_threads,
        compile_steps=args.compile_steps,
        fitness_from_vo2max=args.fitness_from_vo2max,
        train_only=args.train_only,
        train_only_lr=args.train_only_lr,
        incretin_at_glucose=args.incretin_at_glucose,
        incretin_gain_nonneg=args.incretin_gain_nonneg,
        solid_lag=args.solid_lag,
        anchor_strength=args.anchor_strength,
        adam_eps=args.adam_eps,
        evidence_huber=args.evidence_huber,
        hr_act_gain=args.hr_act_gain,
    )

    if exit_code != 0:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
