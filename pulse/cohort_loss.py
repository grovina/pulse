"""
Differentiable cohort statistic losses for population-level priors.

Rolls the modular model forward under each arm's protocol per sampled
patient embedding, extracts a scalar statistic per arm (mean, peak,
soft-argmax time), and penalizes the squared z-score of the BATCH MEAN versus
the literature target at its standard error, less the batch's own sampling
variance (``score_batch_statistic``: iter 97, corrected by PLAN A7).

This is the PRD's cohort / summary-statistic supervision in concrete
form — quantitative effect sizes, not just orderings. Slope-vs-dose
statistics live in their own dedicated signal (``pulse.dose_response``)
because they need a differentiable soft-peak and a focused weight.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .knowledge.cohort_types import (
    FACTORS,
    GEOMETRIC_KINDS,
    MEAN_KINDS,
    PER_PERSON_KINDS,
    BelowBaseline,
    CohortArmSpec,
    CohortStatisticSpec,
    MealDetails,
    StatisticKind,
    StatisticWindow,
    TargetShape,
    combine_arms,
    factor_index,
)
from .model import (
    ModularPhysiologyNetwork, integrate, precompute_duodenal_outputs, precompute_gut_outputs,
)
from .modules.gut import MealEvent
from .training_verifier_loss import _safe_corr_torch
from .types import NORM_CENTER, SERIES_INDEX, is_observable

__all__ = [
    "ARM_DEFAULT_ACTIVITY",
    "ARM_DEFAULT_SLEEP_WAKE",
    "cohort_statistic_epoch_loss",
    "cohort_statistic_loss_group",
    "cohort_statistic_loss_groups",
    "cohort_statistic_loss_one_spec",
    "norm_center_initial_state",
    "rollout_arms",
    "gaussian_nll",
    "statistic_nll",
    "population_correlation",
    "per_person_statistic",
    "population_spread",
    "score_batch_statistic",
    "score_geometric",
    "score_correlation",
    "score_spread",
    "shaped_residual",
]

InitialStateFn = Callable[[CohortStatisticSpec], torch.Tensor]


def norm_center_initial_state(
    device: torch.device | str = "cpu",
) -> InitialStateFn:
    """Default initial-state factory: spec-agnostic ``NORM_CENTER`` tensor."""
    state = torch.tensor(NORM_CENTER, dtype=torch.float32, device=device)
    return lambda _spec: state


def _meals_from_spec(
    tuples: tuple[tuple[float, float, float, float], ...],
    details: tuple[MealDetails, ...] = (),
) -> list[MealEvent]:
    """An arm's meals; ``details`` is its ``meal_details`` (one per meal, or ``()``),
    carried on each meal for a model that reads them (``modules/food.py``)."""
    if details and len(details) != len(tuples):
        raise ValueError(f"{len(details)} meal details for {len(tuples)} meals")
    return [
        MealEvent(time=float(t), carbs=float(c), fats=float(f), proteins=float(p),
                  details=details[i] if details and not details[i].is_empty() else None)
        for i, (t, c, f, p) in enumerate(tuples)
    ]


def _arm_meals(arm: CohortArmSpec) -> list[MealEvent]:
    return _meals_from_spec(arm.meals, arm.meal_details)


# Iter 97 (review 1.7 / 4.9): the frame an arm runs in when it declares no
# sleep or activity series. ``base.py`` defines activity 0 = rest and the
# engine-wide sleep convention is 1 = awake; the cohort teacher audit
# (scripts/cohort_teacher_audit.py) simulates undeclared arms at exactly these
# values. Before this the student ran undeclared arms on its LEARNED scalar
# defaults (activity init 0.1 = +8 bpm of teacher-meaning drive, sleep init 0.5),
# so the student was scored against literature targets in a frame the teacher
# audit never ran — 0.84 sigma of night_hr_level was frame, not physiology.
ARM_DEFAULT_SLEEP_WAKE: float = 1.0   # awake
ARM_DEFAULT_ACTIVITY: float = 0.0     # rest


def _optional_series_tensor(
    name: str,
    series: tuple[float, ...] | None,
    n_steps: int,
    device: torch.device,
    fill: float | None = None,
) -> torch.Tensor | None:
    """Tensor for an arm's per-minute input series.

    ``fill`` is the explicit constant used when the arm declares no series
    (``None``). It is only ``None`` for callers that genuinely want "absent"
    (the student's learned default); every cohort/rule rollout passes the
    frame constants above so training and the teacher audits agree.
    """
    if series is None:
        if fill is None:
            return None
        return torch.full((n_steps,), float(fill), dtype=torch.float32, device=device)
    if len(series) != n_steps:
        raise ValueError(f"CohortArmSpec {name} length {len(series)} must equal duration_min {n_steps}")
    return torch.tensor(series, dtype=torch.float32, device=device)


def _validate_window(spec_name: str, w: StatisticWindow, duration_min: int) -> None:
    if w.start_min < 0 or w.end_min > duration_min or w.start_min >= w.end_min:
        raise ValueError(
            f"{spec_name}: window [{w.start_min}, {w.end_min}) invalid for duration {duration_min}",
        )


def _exogenous_inputs(
    arm: CohortArmSpec, n_steps: int, device: torch.device,
) -> tuple[torch.Tensor | None, ...]:
    """An arm's drug and IV series: open-loop glucose infusion, glucose clamp target,
    insulin clamp plateau and SGLT2 exposure (``None`` = absent)."""
    return tuple(
        _optional_series_tensor(f"{arm.label}.{name}", getattr(arm, name), n_steps, device)
        for name in ("glucose_infusion", "glucose_clamp", "insulin_clamp", "sglt2", "bile_fistula")
    )


def _rollout_arm_states(
    model: ModularPhysiologyNetwork,
    embeddings: torch.Tensor,
    arm: CohortArmSpec,
    state_batch: torch.Tensor,
    *,
    input_dropout: float = 0.0,
    rng: np.random.Generator | None = None,
    observe: bool = False,
) -> torch.Tensor:
    """Roll one arm forward for ``N`` (embedding, initial-state) pairs.

    ``embeddings`` is ``[N, EMB]`` and ``state_batch`` is ``[N, STATE_DIM]``
    — one starting state per batch row (unlike ``_rollout_arm_batched``,
    which broadcasts a single state across all rows). The arm's protocol
    (meals, sleep/wake, activity, duration) is shared across the batch, as
    ``integrate`` requires. Returns ``[N, T, STATE_DIM]``, or with ``observe`` the
    observed trajectory ``[N, T, STATE_DIM + OBSERVABLE_DIM]`` (``integrate``).

    This is the primitive behind cross-spec batching (iter 79): several
    cohort specs sharing one arm protocol but each with its own cold-init
    state are rolled in a single ``integrate`` call by stacking their states
    here, collapsing N sequential rollouts of the same long protocol into one.
    """
    n_steps = arm.duration_min
    t0 = float(arm.start_hour * 60.0)
    meals = _arm_meals(arm)
    device = state_batch.device
    sw = _optional_series_tensor(
        f"{arm.label}.sleep_wake", arm.sleep_wake, n_steps, device, fill=ARM_DEFAULT_SLEEP_WAKE,
    )
    act = _optional_series_tensor(
        f"{arm.label}.activity", arm.activity, n_steps, device, fill=ARM_DEFAULT_ACTIVITY,
    )
    glu_inf, glu_clamp, ins_clamp, drug, fistula = _exogenous_inputs(arm, n_steps, device)
    # Iter 97 (review 4.9): phase-3 input dropout — with probability
    # ``input_dropout`` each series is withheld and the model runs on its learned
    # default, so "no sleep log / no activity log" is a trained condition for the
    # literature signals too, not only for trajectory imitation.
    if input_dropout > 0.0 and rng is not None:
        if rng.random() < input_dropout:
            sw = None
        if rng.random() < input_dropout:
            act = None
    gut = precompute_gut_outputs(
        model, embeddings, n_steps,
        dt=1.0, start_time_minutes=t0, meals=meals,
    )
    # No gradient checkpointing. Iter 68 added sqrt(T) segments when the
    # old ~1,500-op step held ~25 GB of graph for one cohort call; the planned step
    # holds ~0.5-0.7 MB per simulated minute (1440 min x 40 rows: +1.0 GB), and
    # checkpointing it measured 2.5x SLOWER with MORE resident memory (its saved-
    # tensor hooks now cost more than the graph they save).
    return integrate(
        model, state_batch, embeddings, n_steps,
        dt=1.0, start_time_minutes=t0, meals=meals,
        sleep_wake=sw, activity=act, sglt2=drug,
        glucose_infusion=glu_inf, glucose_clamp=glu_clamp, insulin_clamp=ins_clamp,
        bile_fistula=fistula,
        gut_outputs=gut, observe=observe,
    )


def _padded_zero(series: torch.Tensor | None, T: int, device: torch.device) -> torch.Tensor:
    """``series`` padded to ``T`` minutes with 0 (no infusion / no clamp); ``None`` is all 0."""
    out = torch.zeros((T,), dtype=torch.float32, device=device)
    if series is not None:
        out[: series.shape[0]] = series
    return out


def rollout_arms(
    model: ModularPhysiologyNetwork,
    arm_rows: Sequence[tuple[CohortArmSpec, torch.Tensor, torch.Tensor]],
    *,
    input_dropout: float = 0.0,
    rng: np.random.Generator | None = None,
    observe: bool = False,
) -> list[torch.Tensor]:
    """Roll several arms as ONE batched rollout (``observe`` as ``_rollout_arm_states``).

    ``arm_rows`` holds ``(arm, embeddings[N_i, EMB], states[N_i, STATE_DIM])`` per arm.
    Every row carries its own arm's protocol (meals, start hour, sleep / activity), and
    arms shorter than the longest are held once their duration is over
    (``integrate(member_steps=...)``), so each returned ``[N_i, duration_i, STATE_DIM]``
    is what ``_rollout_arm_states`` returns for that arm alone — at the cost of one
    rollout instead of one per arm (the step costs about the same at B = 1 and B = 64).

    ``input_dropout`` draws happen per arm in order, exactly as the per-arm path.
    Not checkpointed (see ``_rollout_arm_states``).
    """
    if not arm_rows:
        return []
    device = arm_rows[0][2].device
    T = max(int(arm.duration_min) for arm, _, _ in arm_rows)
    embs, states, starts, horizons, meals, sws, acts, guts, duos = [], [], [], [], [], [], [], [], []
    infusions, clamps, ins_clamps, drugs, fistulas = [], [], [], [], []
    nan = torch.full((T,), float("nan"), dtype=torch.float32, device=device)

    def padded(series: torch.Tensor | None, fill: float) -> torch.Tensor:
        if series is None:
            return nan  # missing: the model's learned default, per minute
        out = torch.full((T,), fill, dtype=torch.float32, device=device)
        out[: series.shape[0]] = series
        return out

    for arm, emb_i, state_i in arm_rows:
        n_i = int(emb_i.shape[0])
        dur = int(arm.duration_min)
        arm_meals = _arm_meals(arm)
        sw = _optional_series_tensor(
            f"{arm.label}.sleep_wake", arm.sleep_wake, dur, device, fill=ARM_DEFAULT_SLEEP_WAKE,
        )
        act = _optional_series_tensor(
            f"{arm.label}.activity", arm.activity, dur, device, fill=ARM_DEFAULT_ACTIVITY,
        )
        if input_dropout > 0.0 and rng is not None:
            if rng.random() < input_dropout:
                sw = None
            if rng.random() < input_dropout:
                act = None
        glu_inf, glu_clamp, ins_clamp, drug, fistula = _exogenous_inputs(arm, dur, device)
        embs.append(emb_i)
        states.append(state_i)
        starts.append(torch.full((n_i,), float(arm.start_hour * 60.0), dtype=torch.float64, device=device))
        horizons.append(torch.full((n_i,), dur, dtype=torch.long, device=device))
        meals.extend([arm_meals] * n_i)
        sws.append(padded(sw, ARM_DEFAULT_SLEEP_WAKE).expand(n_i, T))
        acts.append(padded(act, ARM_DEFAULT_ACTIVITY).expand(n_i, T))
        infusions.append(_padded_zero(glu_inf, T, device).expand(n_i, T))
        clamps.append(_padded_zero(glu_clamp, T, device).expand(n_i, T))
        ins_clamps.append(_padded_zero(ins_clamp, T, device).expand(n_i, T))
        drugs.append(_padded_zero(drug, T, device).expand(n_i, T))
        fistulas.append(_padded_zero(fistula, T, device).expand(n_i, T))
        guts.append(precompute_gut_outputs(model, emb_i, T, dt=1.0, meals=arm_meals))
        duos.append(precompute_duodenal_outputs(model, T, meals=arm_meals).expand(n_i, T, -1))

    def any_arm(field: str) -> bool:
        return any(getattr(a, field) is not None for a, _, _ in arm_rows)

    traj = integrate(
        model, torch.cat(states), torch.cat(embs), T,
        dt=1.0, start_time_minutes=torch.cat(starts), meals=meals,
        sleep_wake=torch.cat(sws), activity=torch.cat(acts),
        sglt2=torch.cat(drugs) if any_arm("sglt2") else None,
        glucose_infusion=torch.cat(infusions) if any_arm("glucose_infusion") else None,
        glucose_clamp=torch.cat(clamps) if any_arm("glucose_clamp") else None,
        insulin_clamp=torch.cat(ins_clamps) if any_arm("insulin_clamp") else None,
        bile_fistula=torch.cat(fistulas) if any_arm("bile_fistula") else None,
        gut_outputs=torch.cat(guts), duodenal_outputs=torch.cat(duos),
        member_steps=torch.cat(horizons), observe=observe,
    )
    out: list[torch.Tensor] = []
    row = 0
    for arm, emb_i, _ in arm_rows:
        n_i = int(emb_i.shape[0])
        out.append(traj[row:row + n_i, : int(arm.duration_min)])
        row += n_i
    return out


def _rollout_arm_batched(
    model: ModularPhysiologyNetwork,
    embeddings: torch.Tensor,
    arm: CohortArmSpec,
    initial_state: torch.Tensor,
    *,
    input_dropout: float = 0.0,
    rng: np.random.Generator | None = None,
    observe: bool = False,
) -> torch.Tensor:
    """Roll one arm forward for ``B`` embeddings sharing one initial state.

    ``embeddings`` is ``[B, EMB]``; the same protocol AND initial state are
    applied to every batch member. Returns ``[B, T, STATE_DIM]`` (wider with
    ``observe``). Thin wrapper over ``_rollout_arm_states`` that broadcasts the
    single state.
    """
    state_b = initial_state.unsqueeze(0).expand(int(embeddings.shape[0]), -1)
    return _rollout_arm_states(
        model, embeddings, arm, state_b, input_dropout=input_dropout, rng=rng, observe=observe,
    )


def _arm_window(spec: CohortStatisticSpec, arm_idx: int) -> StatisticWindow:
    if spec.per_arm_windows is None:
        return spec.window
    return spec.per_arm_windows[arm_idx]


def _arm_statistic_batched(
    traj: torch.Tensor,
    marker_idx: int,
    window: StatisticWindow,
    kind: StatisticKind,
    softargmax_beta: float,
) -> torch.Tensor:
    """Extract one scalar per batch member: ``[B]``."""
    series = traj[:, window.start_min:window.end_min, marker_idx]  # [B, W]
    if kind in MEAN_KINDS:
        return series.mean(dim=1)
    if kind in (StatisticKind.PEAK_VALUE, StatisticKind.DELTA_PEAKS):
        return series.max(dim=1).values
    if kind == StatisticKind.TIME_TO_PEAK:
        n = int(series.shape[1])
        weights = F.softmax(softargmax_beta * series, dim=1)
        idx = torch.arange(n, device=series.device, dtype=series.dtype)
        return (weights * idx).sum(dim=1)
    raise ValueError(f"Unknown statistic kind: {kind}")


def _excess_area(
    traj: torch.Tensor, marker_idx: int, window: StatisticWindow, baseline: StatisticWindow,
) -> torch.Tensor:
    """Per-person area of the marker above its own baseline mean: ``[B]``.

    The area is in marker-units times minutes. A ratio of two such areas is
    the ratio of the baseline-subtracted integrals, and it does not depend on
    the two windows having the same length.
    """
    base = traj[:, baseline.start_min:baseline.end_min, marker_idx].mean(dim=1)
    series = traj[:, window.start_min:window.end_min, marker_idx]
    return (series - base.unsqueeze(1)).sum(dim=1)


def per_person_statistic(series: torch.Tensor, spec: CohortStatisticSpec) -> torch.Tensor:
    """One scalar per person for a single-arm per-person kind: ``[B]``.

    ``series`` is one marker's trajectories, ``[B, T]``. The result is in the
    marker's unit, which is how the spec carries it:

    * ``change_from_baseline``: mean over ``window`` minus mean over ``baseline``.
    * ``geometric_mean``: the mean over ``window`` (the log is taken by the scorer);
      ``geometric_area``: the area-under-curve number below.
    * ``area_under_curve``: the trapezoid over ``spec.sample_times`` (the minutes
      the paper drew its samples), divided by the span of those times. The model is
      read at those minutes and no others; a dense integral is a different number.
    * ``incremental_area``: the same trapezoid of ``series`` minus the person's
      baseline (the mean over ``baseline`` if the spec has one, else the value at
      the first sample time). ``subtracted`` counts what is under baseline
      negative. ``ignored`` counts only what is above it; a segment that crosses
      the baseline is cut where the straight line between its samples does.
      ``unstated`` is both: each person's number is the blend of the two readings
      whose mean over these people is nearest ``spec.target`` (the target itself
      when it lies between the two means, the nearer reading otherwise). The
      blend's weight is a constant of the batch, so a target between the readings
      costs nothing and pulls on nothing.
    """
    T = int(series.shape[1])
    if spec.kind is StatisticKind.CHANGE_FROM_BASELINE:
        assert spec.baseline is not None
        _validate_window(spec.name, spec.window, T)
        _validate_window(spec.name, spec.baseline, T)
        w, b = spec.window, spec.baseline
        return series[:, w.start_min:w.end_min].mean(dim=1) - series[:, b.start_min:b.end_min].mean(dim=1)
    if spec.kind is StatisticKind.GEOMETRIC_MEAN:
        _validate_window(spec.name, spec.window, T)
        return series[:, spec.window.start_min:spec.window.end_min].mean(dim=1)
    times = spec.sample_times
    assert times is not None
    if times[-1] >= T:
        raise ValueError(f"{spec.name}: sample time {times[-1]} is past the arm's last minute {T - 1}")
    idx = torch.as_tensor(times, dtype=torch.long, device=series.device)
    y = series[:, idx]  # [B, K]
    dt = (idx[1:] - idx[:-1]).to(series.dtype)
    span = float(times[-1] - times[0])
    if spec.kind in (StatisticKind.AREA_UNDER_CURVE, StatisticKind.GEOMETRIC_AREA):
        return (0.5 * (y[:, :-1] + y[:, 1:]) * dt).sum(dim=1) / span
    assert spec.kind is StatisticKind.INCREMENTAL_AREA
    if spec.baseline is not None:
        _validate_window(spec.name, spec.baseline, T)
        base = series[:, spec.baseline.start_min:spec.baseline.end_min].mean(dim=1)
    else:
        base = y[:, 0]
    d = y - base.unsqueeze(1)
    d0, d1 = d[:, :-1], d[:, 1:]
    net = (0.5 * (d0 + d1) * dt).sum(dim=1) / span
    if spec.below_baseline is BelowBaseline.SUBTRACTED:
        return net
    zero = torch.zeros_like(d0)
    both_above = (d0 >= 0) & (d1 >= 0)
    crosses = d0 * d1 < 0
    # A crossing segment keeps the triangle on its positive side: height p, and
    # a share p / (p + |n|) of the segment. ``den`` is 1 elsewhere so the
    # unselected branch has a finite gradient.
    den = torch.where(crosses, (d1 - d0).abs(), torch.ones_like(d0))
    p = torch.where(d0 > 0, d0, d1)
    seg = torch.where(both_above, 0.5 * (d0 + d1), zero) + torch.where(crosses, p * p / (2.0 * den), zero)
    above = (seg * dt).sum(dim=1) / span
    if spec.below_baseline is BelowBaseline.IGNORED:
        return above
    assert spec.below_baseline is BelowBaseline.UNSTATED
    low, gap = net.mean().detach(), (above.mean() - net.mean()).detach()
    if float(gap) <= 0.0:
        return net
    share = ((float(spec.target) - low) / gap).clamp(0.0, 1.0)
    return net + share * (above - net)


def _window_mean(traj: torch.Tensor, marker_idx: int, window: StatisticWindow) -> torch.Tensor:
    """Per-person mean of one marker over the window: ``[B]``."""
    return traj[:, window.start_min:window.end_min, marker_idx].mean(dim=1)


def population_spread(values: torch.Tensor) -> torch.Tensor:
    """Unbiased sample standard deviation across people.

    A published SD is a sample SD. Fewer than two people cannot separate a
    spread from a point, and the statistic is then 0 with no gradient.
    """
    if int(values.shape[0]) < 2:
        return values.new_zeros(())
    return values.std(unbiased=True)


def population_correlation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pearson correlation across people. Zero variance on either side is 0,
    and the gradient stays finite (see ``_safe_corr_torch``)."""
    return _safe_corr_torch(x, y)


def statistic_nll(z2: torch.Tensor, sigma: float, huber_z: float = 0.0) -> torch.Tensor:
    """Gaussian negative log-likelihood whose quadratic term is ``z2``.

    Mean statistics pass the debiased ``score_batch_statistic`` loss and the
    SEM of the mean. Spread and correlation pass their own squared residual
    and the published standard error. The log term is constant in the model.

    ``huber_z`` > 0 (``--evidence-huber``) bounds the pull of an item far from its target: the
    quadratic ``0.5 z^2`` holds for ``|z| <= huber_z`` and is linear beyond it, so the gradient's
    size stops growing with ``|z|`` (it is ``huber_z`` times the unit direction). 0 is the plain
    Gaussian NLL, bit for bit.
    """
    var = float(sigma) * float(sigma)
    if huber_z > 0.0:
        z = torch.sqrt(z2 + 1e-12)
        c = float(huber_z)
        quad = torch.where(z <= c, 0.5 * z2, c * z - 0.5 * c * c)
        return quad + 0.5 * math.log(2.0 * math.pi * var)
    return 0.5 * z2 + 0.5 * math.log(2.0 * math.pi * var)


def gaussian_nll(pred: torch.Tensor, target: float, sigma: float) -> torch.Tensor:
    """Negative log density of ``target`` under ``N(pred, sigma^2)``.

    ``sigma`` is fixed by the paper, so the log term does not move the model.
    It is part of the likelihood a step sums.
    """
    var = float(sigma) * float(sigma)
    return 0.5 * math.log(2.0 * math.pi * var) + 0.5 * ((pred - float(target)) / float(sigma)).pow(2)


def _scalar_z2(stat: torch.Tensor, spec: CohortStatisticSpec) -> tuple[torch.Tensor, float, float]:
    """Squared shaped residual of one population statistic, over ``spec.sigma``.

    Spread and correlation are already population summaries. ``sigma`` is the
    standard error of that published number, and it is not divided by
    ``sqrt(n)`` again.
    """
    resid = shaped_residual(stat, spec)
    loss = resid.pow(2) / (float(spec.sigma) ** 2)
    pred = float(stat.detach().item()) if stat.ndim == 0 else float(stat.detach().reshape(()).item())
    z = float(resid.detach().reshape(()).item()) / float(spec.sigma)
    return loss, pred, z


def score_spread(
    values: torch.Tensor, spec: CohortStatisticSpec,
) -> tuple[torch.Tensor, float, float]:
    """``(loss, spread, z)`` for the across-person SD of ``values[B]``."""
    stat = population_spread(values)
    if int(values.shape[0]) < 2:
        return stat, 0.0, 0.0
    return _scalar_z2(stat, spec)


def score_correlation(
    x: torch.Tensor, y: torch.Tensor, spec: CohortStatisticSpec,
) -> tuple[torch.Tensor, float, float]:
    """``(loss, r, z)`` for the Pearson correlation of two per-person series."""
    stat = population_correlation(x, y)
    if int(x.shape[0]) < 2:
        return x.new_zeros(()), 0.0, 0.0
    return _scalar_z2(stat, spec)


def shaped_residual(pred_mean: torch.Tensor, spec: CohortStatisticSpec) -> torch.Tensor:
    """Signed residual of the batch-mean statistic after the spec's shape.

    ``point``: ``mean - target``. ``band``: the excess outside
    ``target +/- band_halfwidth`` (signed), zero inside. ``at_most`` /
    ``at_least``: the excess on the forbidden side only, zero on the allowed side.
    """
    d = pred_mean - spec.target
    if spec.shape is TargetShape.POINT:
        return d
    if spec.shape is TargetShape.BAND:
        return torch.sign(d) * F.relu(d.abs() - spec.band_halfwidth)
    if spec.shape is TargetShape.AT_MOST:
        return F.relu(d)
    if spec.shape is TargetShape.AT_LEAST:
        return -F.relu(-d)
    raise ValueError(f"Unknown target shape: {spec.shape}")


def _check_n_population(n_population: int | None, n_members: int) -> int:
    """How many leading members are population draws: ``n_population``, else all.

    ``None`` and ``0`` both mean "no restriction". ``0`` is the zero-only batch of
    ``sample_patients = 0``: there are no draws, so the median person is the only
    evidence the batch holds and it is scored as before.
    """
    if n_population is None or n_population == 0:
        return n_members
    if n_population < 0 or n_population > n_members:
        raise ValueError(
            f"n_population={n_population} must lie in [0, {n_members}]: "
            f"the first n of the {n_members} supervised members are population draws",
        )
    return int(n_population)


def _debiased_sq_residual(
    pred: torch.Tensor, spec: CohortStatisticSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(mean, resid, resid^2 - s^2/B)`` for population draws ``pred[B]``.

    The third value is the UNFLOORED estimate of the squared (shaped) bias --
    ``score_batch_statistic`` floors it. At ``B == 1`` it is ``resid^2``.
    """
    B = int(pred.shape[0])
    mean = pred.mean()
    resid = shaped_residual(mean, spec)
    est = resid.pow(2)
    if B >= 2:
        est = est - pred.var(correction=1) / B
    return mean, resid, est


def score_batch_statistic(
    pred: torch.Tensor, spec: CohortStatisticSpec, n_population: int | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Loss for a batch of per-embedding statistics ``pred[B]`` (iter 97, review 4.3; PLAN A7).

    A cohort statistic is a claim about a POPULATION MEAN. The loss therefore
    scores the batch mean against the target with the standard error of a
    mean of ``n`` subjects, ``sem = sigma / sqrt(n)`` (``n`` = ``spec.n_arm``
    or the number of population members). Until iter 97 every individual was
    scored against the individual sigma, so between-patient spread that the
    literature itself reports set an irreducible floor (``Var_between / sigma^2``:
    4.8 for small_carb_glucose_peak, 3.6 for ogtt_120min) that no correct model
    could remove, and the gradient pushed every patient toward the mean.

    Iter 97 kept that floor in expectation. For ``B`` members drawn from the
    model's population (mean ``mu``, between-person variance ``v`` of the
    statistic), ``bias = mu - target`` and ``resid = mean(pred) - target``,

        E[resid^2] = bias^2 + Var(mean) = bias^2 + v / B.

    The second term is charged every step and is cut by making members more ALIKE,
    not more accurate. Against ``sem^2 = sigma^2 / n`` it is ``v / sigma^2`` when
    ``n = B`` (the per-individual floor again, with the bias term ``B`` times
    heavier) and ``v / (B sigma^2)`` for the seven ``n_arm = 1`` specs, whose sigma
    is a published standard error while individuals spread 2.5-8x wider:
    (2.5..8)^2 / B, or (2/9)(2.5..8)^2 = 1.4-14 for the old "2 sampled rows + zero"
    batch, where only the two sampled rows vary.

    The loss therefore subtracts the estimator's own sampling variance. With
    ``s^2`` the unbiased (``1/(B-1)``) sample variance of ``pred``, E[s^2] = v, so

        E[resid^2 - s^2 / B] = (bias^2 + v / B) - v / B = bias^2.

    Equivalently ``resid^2 - s^2/B`` is the mean of ``(x_i - target)(x_j - target)``
    over ordered pairs ``i != j``: independent draws share no deviation, so each
    pair's expectation is ``bias^2`` (at ``B = 2`` it is the product of the two
    residuals, positive only when both members sit on the same side of the target).
    ``band`` / ``at_most`` / ``at_least`` apply the same expression to the shaped
    residual: exact away from the allowed region's edge, and 0 inside it.

    The result is floored at zero. The floor is what makes this a LOSS rather than
    an estimator: the estimate goes negative whenever the batch mean is nearer the
    target than its own spread explains, which means "indistinguishable from the
    target at this batch size", and the gradient of that is zero. The price is an
    upward bias, ``E[(resid^2 - s^2/B)^-]``, so part of the shrinkage force
    survives (Gaussian members, simulated): at zero bias a fraction 0.64 of the
    un-debiased force at ``B = 2`` (exactly 2/pi; 0.58 at 3, 0.55 at 4, 0.48 as
    ``B -> inf``), and at ``B = 2`` still 0.56, 0.22 and 0.03 of it at one, two and
    three between-person sds of bias.

    ``B == 1``: ``s^2`` is undefined -- a single member cannot separate bias from
    spread -- so the batch is scored as before, ``resid^2 / sem^2``.

    ``n_population``: only the first ``n_population`` members are population
    draws; the mean, ``s^2`` and ``n`` are taken over those and the rest are
    rolled out by the caller but not scored here. The zero embedding (appended
    LAST by ``training.embedding_sampler``) is the MEDIAN person (PLAN section 2),
    and a lognormal outcome's mean sits above its median (PLAN section 1: Si 1.14,
    Ib 1.08, HRV0 1.09), so scoring it inside a population mean pulled the
    estimator toward the median. It is also not a draw: with ``k`` draws plus one
    fixed member ``d`` away from ``mu``, Var(mean) = k v / B^2 but
    E[s^2 / B] = (k v + d^2) / B^2, and the debiased estimate becomes
    ``bias^2 + 2 bias d / B``. Dropping it also drops its dilution of the variance
    term (``2v/9`` -> ``v/2`` at two draws), and the floor does not win that back
    at zero bias: the force on the between-person sd is 0.64 sd/sem^2 against the
    old batch's 0.44 for the ``n_arm = 1`` specs, 1.27 sd/sigma^2 against 1.33 for
    the ``n = B`` ones (Gaussian members, simulated; zero held at ``mu``).
    ``None`` scores every member; so does ``0`` (no draws -- the median person is
    all the batch holds, as under ``sample_patients = 0``).

    Returns ``(loss, pred_mean, z)``: ``pred_mean`` over the population members and
    ``z`` the shaped residual over the INDIVIDUAL sigma -- the same number the
    teacher audit reports.
    """
    pred = pred[: _check_n_population(n_population, int(pred.shape[0]))]
    B = int(pred.shape[0])
    n = int(spec.n_arm) if spec.n_arm is not None else max(B, 1)
    sem = float(spec.sigma) / (float(n) ** 0.5)
    mean, resid, est = _debiased_sq_residual(pred, spec)
    loss = F.relu(est) / (sem * sem)
    pred_mean = float(mean.detach().item())
    z = float(resid.detach().item()) / float(spec.sigma)
    return loss, pred_mean, z


def score_geometric(
    values: torch.Tensor, spec: CohortStatisticSpec, n_population: int | None = None,
) -> tuple[torch.Tensor, float, float]:
    """``(loss, geometric mean, z)`` for a geometric-mean statistic of ``values[B]``.

    The paper log-transformed the marker, so its mean is the mean of ``ln x`` over
    people and its geometric mean is the exponential of that. The batch is scored
    exactly as a window mean is, on the log scale: ``ln x`` against ``ln target`` at
    ``sigma`` (the between-person SD of ``ln x``, divided by sqrt(n_arm)). The
    returned prediction is back in the marker's unit, ``exp(mean ln x)``, and ``z`` is
    ``(ln pred - ln GM) / sigma``. A value at or under zero has no logarithm: it is
    held at a tiny positive floor, where the log term is large and the loss follows it.
    """
    logs = values.clamp_min(1e-12).log()
    # Only target, sigma, n_arm and shape are read: a stand-in, because the log of a
    # target under one is not a valid geometric-mean target.
    log_spec = SimpleNamespace(
        target=math.log(spec.target), sigma=spec.sigma, n_arm=spec.n_arm,
        shape=spec.shape, band_halfwidth=spec.band_halfwidth,
    )
    loss, pred_log, z = score_batch_statistic(logs, log_spec, n_population)
    return loss, math.exp(pred_log), z


def _score_arm_trajs(
    spec: CohortStatisticSpec,
    arm_trajs: Sequence[torch.Tensor],
    embeddings: torch.Tensor,
    n_population: int | None,
) -> tuple[torch.Tensor, float, float]:
    """Score one spec from its rolled arms.

    ``embeddings`` is ``[B, EMB]`` aligned with each trajectory's batch.
    Spread is the unbiased SD of the marker's window-mean. Correlation is
    the Pearson r of that mean with ``spec.partner`` — another marker's
    window-mean, or the named factor read out of the person code.
    """
    if spec.kind is StatisticKind.RATIO_INCREMENTS:
        # The published number is one ratio of the two group areas, not the
        # mean of each person's ratio. ``sigma`` is that number's standard
        # error, so it is not divided by the draw size again.
        assert spec.baseline is not None
        n = _check_n_population(n_population, int(arm_trajs[0].shape[0]))
        areas = [
            _excess_area(
                traj, SERIES_INDEX[spec.marker_id], _arm_window(spec, i), spec.baseline,
            )[:n]
            for i, traj in enumerate(arm_trajs)
        ]
        return _scalar_z2(areas[1].mean() / areas[0].mean(), spec)
    if spec.kind is StatisticKind.RATIO_TO_BASELINE:
        # One published ratio of the two population means (the assay's scale
        # cancels); ``sigma`` is that ratio's standard error, so it is not divided
        # by the draw size again.
        assert spec.baseline is not None
        n = _check_n_population(n_population, int(arm_trajs[0].shape[0]))
        idx = SERIES_INDEX[spec.marker_id]
        top = _window_mean(arm_trajs[0], idx, _arm_window(spec, 0))[:n].mean()
        bottom = _window_mean(arm_trajs[0], idx, spec.baseline)[:n].mean()
        return _scalar_z2(top / bottom, spec)
    if spec.kind in PER_PERSON_KINDS:
        # A mean over people of a per-person number: scored like a window mean.
        series = arm_trajs[0][:, :, SERIES_INDEX[spec.marker_id]]
        if spec.kind in GEOMETRIC_KINDS:
            return score_geometric(per_person_statistic(series, spec), spec, n_population)
        return score_batch_statistic(per_person_statistic(series, spec), spec, n_population)
    if spec.kind in (StatisticKind.SPREAD, StatisticKind.CORRELATION):
        n = _check_n_population(n_population, int(arm_trajs[0].shape[0]))
        window = _arm_window(spec, 0)
        x = _window_mean(arm_trajs[0], SERIES_INDEX[spec.marker_id], window)[:n]
        if spec.kind is StatisticKind.SPREAD:
            return score_spread(x, spec)
        assert spec.partner is not None
        if spec.partner in FACTORS:
            y = embeddings[:n, factor_index(spec.partner)]
        else:
            y = _window_mean(arm_trajs[0], SERIES_INDEX[spec.partner], window)[:n]
        return score_correlation(x, y, spec)
    per_arm: list[torch.Tensor] = []
    for arm_idx, traj in enumerate(arm_trajs):
        window = _arm_window(spec, arm_idx)
        _validate_window(spec.name, window, int(traj.shape[1]))
        per_arm.append(
            _arm_statistic_batched(traj, SERIES_INDEX[spec.marker_id], window, spec.kind, spec.softargmax_beta),
        )
    return score_batch_statistic(combine_arms(spec.kind, per_arm), spec, n_population)


def cohort_statistic_loss_one_spec(
    model: nn.Module,
    embeddings_to_supervise: list[torch.Tensor],
    spec: CohortStatisticSpec,
    initial_state: torch.Tensor,
    n_population: int | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Batch-mean statistic scored against the target at its SEM (iter 97).

    Embeddings are stacked into one batched forward pass per arm (B = len
    of ``embeddings_to_supervise``), so each arm calls ``integrate`` once
    instead of B times. Returns (loss_tensor, predicted_mean_detached,
    residual_z_detached) — see ``score_batch_statistic``. The caller decides which embeddings deserve
    supervision (typically a sampled subset of patient embeddings plus the
    zero "default" embedding the benchmark uses) — see
    ``training.embedding_sampler``. ``n_population`` says how many of them (the
    first n) are population draws; the rest are rolled out but not scored.
    """
    if not embeddings_to_supervise:
        zero = torch.tensor(0.0, device=initial_state.device)
        return zero, 0.0, 0.0
    _check_n_population(n_population, len(embeddings_to_supervise))  # before any rollout

    embs = torch.stack(embeddings_to_supervise, dim=0)  # [B, EMB]
    observe = is_observable(spec.marker_id)
    arm_trajs = [
        _rollout_arm_batched(model, embs, arm, initial_state, observe=observe)
        for arm in spec.arms
    ]
    return _score_arm_trajs(spec, arm_trajs, embs, n_population)


def cohort_statistic_loss_groups(
    model: nn.Module,
    embeddings_to_supervise: list[torch.Tensor],
    groups: Sequence[tuple[list[CohortStatisticSpec], list[torch.Tensor], tuple[CohortArmSpec, ...] | None]],
    *,
    input_dropout: float = 0.0,
    rng: np.random.Generator | None = None,
    n_population: int | None = None,
) -> dict[str, tuple[torch.Tensor, float, float]]:
    """Batched per-spec losses for several spec GROUPS in one rollout.

    Each group is ``(specs, initial_states, arms_override)``: specs that share one arm
    protocol (iter 79's grouping condition), one initial state per spec, and an
    optional per-epoch perturbed copy of the group's arms (review 4.10). For each arm
    of each group the rows are ``[S × B]`` — spec ``s``'s initial state across the B
    supervised embeddings — and EVERY arm of EVERY group goes through one
    ``rollout_arms`` call. Iter 79 batched specs within a group; arms and
    groups used to roll one by one.

    Returns ``{spec.name: (loss_tensor, predicted_mean, residual_z)}``. The losses
    share one autograd graph, so the caller sums the weighted per-spec losses and does
    ONE backward: gradient-identical, by linearity, to one backward per group.

    ``n_population`` (PLAN A7): the first n of ``embeddings_to_supervise`` are
    population draws and the rest (the zero embedding, which
    ``training.embedding_sampler`` appends last) are not part of the scored mean. The
    forward pass is unchanged -- every row is still rolled -- so a trailing zero keeps
    whatever gradient other losses send through its row; only this loss stops reading
    it. See ``score_batch_statistic``.
    """
    if not embeddings_to_supervise or not groups:
        return {}
    _check_n_population(n_population, len(embeddings_to_supervise))  # before any rollout
    embs = torch.stack(embeddings_to_supervise, dim=0)  # [B, EMB]
    B = int(embs.shape[0])

    arm_rows: list[tuple[CohortArmSpec, torch.Tensor, torch.Tensor]] = []
    layout: list[tuple[list[CohortStatisticSpec], tuple[CohortArmSpec, ...], int]] = []
    for specs, initial_states, arms_override in groups:
        arms = specs[0].arms
        assert all(s.arms == arms for s in specs), "group specs must share arms"
        if arms_override is not None:
            # Iter 97 (review 4.10): a per-epoch perturbed copy of the group's
            # protocol (meal grams / timing / start hour). Windows stay the spec's.
            assert len(arms_override) == len(arms)
            arms = arms_override
        S = len(specs)
        # Row r = s*B + b → spec s's init state, embedding b.
        emb_batch = embs.repeat(S, 1)  # [S*B, EMB]
        state_batch = torch.stack(list(initial_states), dim=0).repeat_interleave(B, dim=0)
        layout.append((specs, arms, len(arm_rows)))
        arm_rows.extend((arm, emb_batch, state_batch) for arm in arms)

    observe = any(is_observable(s.marker_id) for specs, _, _ in groups for s in specs)
    trajs = rollout_arms(model, arm_rows, input_dropout=input_dropout, rng=rng, observe=observe)

    out: dict[str, tuple[torch.Tensor, float, float]] = {}
    for specs, arms, first in layout:
        arm_trajs = trajs[first:first + len(arms)]
        for s_idx, spec in enumerate(specs):
            rows = slice(s_idx * B, (s_idx + 1) * B)
            sliced = [traj[rows] for traj in arm_trajs]
            out[spec.name] = _score_arm_trajs(spec, sliced, embs, n_population)
    return out


def cohort_statistic_loss_group(
    model: nn.Module,
    embeddings_to_supervise: list[torch.Tensor],
    specs: list[CohortStatisticSpec],
    initial_states: list[torch.Tensor],
    arms_override: tuple[CohortArmSpec, ...] | None = None,
    *,
    input_dropout: float = 0.0,
    rng: np.random.Generator | None = None,
    n_population: int | None = None,
) -> dict[str, tuple[torch.Tensor, float, float]]:
    """``cohort_statistic_loss_groups`` for one group of specs sharing one arm protocol."""
    if not specs:
        return {}
    return cohort_statistic_loss_groups(
        model, embeddings_to_supervise, [(specs, initial_states, arms_override)],
        input_dropout=input_dropout, rng=rng, n_population=n_population,
    )


def cohort_statistic_epoch_loss(
    model: nn.Module,
    embeddings_to_supervise: list[torch.Tensor],
    specs: list[CohortStatisticSpec],
    device: torch.device | str,
    initial_state_fn: InitialStateFn | None = None,
    n_population: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted average loss across all specs and the supplied embeddings.

    ``initial_state_fn`` returns the integration starting state for a given
    spec. Defaults to ``norm_center_initial_state`` when not provided; pass a
    cold-model-derived factory to mirror benchmark conditions. ``n_population``
    is forwarded to every spec (see ``score_batch_statistic``).

    Returns (loss_tensor, per_spec_z_residuals).
    """
    if not specs or not embeddings_to_supervise:
        return torch.tensor(0.0, device=device), {}
    init_fn = initial_state_fn if initial_state_fn is not None else norm_center_initial_state(device)
    total = torch.tensor(0.0, device=device)
    weight_sum = 0.0
    z_by_spec: dict[str, float] = {}
    for spec in specs:
        loss, _pred, z = cohort_statistic_loss_one_spec(
            model, embeddings_to_supervise, spec, init_fn(spec), n_population,
        )
        total = total + spec.weight * loss
        weight_sum += spec.weight
        z_by_spec[spec.name] = z
    return total / max(weight_sum, 1e-8), z_by_spec
