"""One gastric compartment, shared by the teacher and the student.

Brener, Hendrix and McHugh, Gastroenterology 1983;85:76-82. Once glucose had
filled the stomach, it left at 2.13 kcal/min for every concentration they
tried. Carbohydrate, protein and fat that are in the stomach together share
that rate in proportion to the calories still there, so a fattier meal
delivers its carbohydrate more slowly. What leaves over the whole bout is
what entered.

The rate is not quite constant for a bigger load: a stomach holding more than
Brener's 300 kcal (75 g of glucose) empties faster, as the rate times
``(held kcal / 300)^LOAD_EXPONENT``. Their drinks sit at the reference, so the
published 2.13 kcal/min is unchanged at 300 kcal and below.
"""

from __future__ import annotations

import math

import torch

from .correction import correction_weights
from .published import Published

EMPTY_KCAL_PER_MIN = 2.13
KCAL_PER_G = (4.0, 4.0, 9.0)  # carbohydrate, protein, fat
FLAG_GATE_SCALE_G = 10.0

# Load-dependent emptying: the rate is multiplied by
# clamp(held_kcal / LOAD_REF_KCAL, 1, LOAD_CAP) ** LOAD_EXPONENT. The reference
# is Brener's 75 g glucose drink; the cap (3000 kcal) keeps a huge load from
# emptying more than about twice as fast.
LOAD_REF_KCAL = 300.0
LOAD_EXPONENT = 0.33
LOAD_CAP = 10.0

# The student learns the three numbers from these values (``GastricModule.load``); the
# teacher keeps the scalars above. No study prints them: the reference is Brener's drink,
# the exponent and cap are hand-set to the faster emptying of larger loads.
LOAD: dict[str, Published] = {
    "load_ref_kcal": Published(
        LOAD_REF_KCAL, "hand-set in the gastric law (Brener 1983's 75 g glucose drink): the "
                       "stomach load (kcal) below which the calorie rate is the published 2.13; "
                       "identified by gastric emptying after loads above and below 300 kcal"),
    "load_exponent": Published(
        LOAD_EXPONENT, "hand-set in the gastric law: how much faster a load above the reference "
                       "empties, rate times (load / reference) to this power; identified by "
                       "emptying of loads from 300 to 3000 kcal"),
    "load_cap": Published(
        LOAD_CAP, "hand-set in the gastric law: the load, as a multiple of the reference, "
                  "beyond which the emptying rate stops rising; identified by emptying of "
                  "very large loads"),
}

# What the student's rate tensor carries so every stomach that is given the rate also
# has the law that goes with it: ``(reference, exponent, cap)`` tensors, or absent for the
# constants above. Read it with ``load_law_of``; the teacher never sets it.
LoadLaw = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def load_law_of(rate) -> LoadLaw | None:
    """The learned load law attached to a calorie-rate tensor, or ``None`` (the constants)."""
    return getattr(rate, "load_law", None)


# Solid-meal lag (``--solid-lag``, off by default; ``set_solid_lag``). A meal whose recorded
# ``form`` is "solid" or "mixed" (``MealDetails.form``) is held ``SOLID_LAG_MIN`` minutes before any
# of it empties, and then empties at a steady ``SOLID_RATE_FACTOR`` times the learned calorie rate,
# without the load factor, in a pool of its own. Meals whose form is "liquid" or not stated keep
# the law above. Both numbers are fitted to the one tracer paper that prints the appearance of a
# meal's oral glucose at 1, 2 and 6 h (polidori-2013, see STATE.md), not taken from a source:
# the repo holds no printed solid lag or solid rate.
SOLID_LAG_MIN = 20
SOLID_RATE_FACTOR = 3.4
SOLID_LAG = False
SOLID_FORMS = ("solid", "mixed")


def set_solid_lag(on: bool) -> None:
    """Set the module switch for this process. A run that trains with the lag turns it on, and
    whatever loads that run's checkpoint sets it the same way."""
    global SOLID_LAG
    SOLID_LAG = bool(on)


def solid_lag_record() -> dict:
    """What a checkpoint stores about the switch, so a later change of the constants
    cannot change what an old checkpoint means."""
    return {"solid_lag": bool(SOLID_LAG), "solid_lag_params": [SOLID_LAG_MIN, SOLID_RATE_FACTOR]}


def apply_solid_lag(ckpt: dict) -> None:
    """Set the switch and its constants as the checkpoint recorded them (off for a checkpoint
    that predates it). Every loader calls this beside ``set_incretin_at_glucose``."""
    global SOLID_LAG_MIN, SOLID_RATE_FACTOR
    on = bool(ckpt.get("solid_lag", False))
    if on and ckpt.get("solid_lag_params"):
        SOLID_LAG_MIN, SOLID_RATE_FACTOR = int(ckpt["solid_lag_params"][0]), float(ckpt["solid_lag_params"][1])
    set_solid_lag(on)


def is_solid_meal(meal) -> bool:
    details = getattr(meal, "details", None)
    return details is not None and details.form in SOLID_FORMS


def load_factor(held_kcal: torch.Tensor, law: LoadLaw | None = None) -> torch.Tensor:
    """Multiplier on the calorie rate for a stomach holding ``held_kcal``. ``law`` is the
    student's learned ``(reference, exponent, cap)``; ``None`` is the constants."""
    if law is None:
        return (held_kcal / LOAD_REF_KCAL).clamp(min=1.0, max=LOAD_CAP) ** LOAD_EXPONENT
    ref, exponent, cap = law
    return torch.minimum((held_kcal / ref).clamp(min=1.0), cap) ** exponent


def load_factor_scalar(held_kcal: float) -> float:
    """``load_factor`` for a float (the teacher's clock)."""
    return min(max(held_kcal / LOAD_REF_KCAL, 1.0), LOAD_CAP) ** LOAD_EXPONENT


def delivered_kcal(total_kcal: float, minutes: int, kcal_per_min: float = EMPTY_KCAL_PER_MIN) -> float:
    """Calories that have left by ``minutes`` after one meal of ``total_kcal`` is swallowed."""
    held = total_kcal
    for _ in range(minutes):
        held -= min(kcal_per_min * load_factor_scalar(held), held)
    return total_kcal - held


def _allocate_kcal(
    available: torch.Tensor, budget: torch.Tensor, weight: torch.Tensor | None,
) -> torch.Tensor:
    """Calories from each macro, proportional to ``available * weight``, capped by the pool.

    A pool has one part per macro, so this many passes always finish: each pass
    locks any part the share would empty, and the next pass gives the leftover
    calories to what remains. Equal weights (``None``) are the calorie proportion,
    and there the cap does not bind.
    """
    remaining = available
    left = budget
    taken = None
    for _ in range(available.shape[-1]):
        weighted = remaining if weight is None else remaining * weight
        total = weighted.sum(dim=-1, keepdim=True)
        proposal = left.unsqueeze(-1) * weighted / total.clamp(min=1e-12)
        proposal = torch.where(total > 0, proposal, 0.0)
        take = torch.minimum(proposal, remaining)
        taken = take if taken is None else taken + take
        remaining = remaining - take
        left = left - take.sum(dim=-1)
    return taken


def outflow_grams(
    pool: torch.Tensor,
    kcal_per_min: torch.Tensor | float,
    correction: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grams leaving this minute, same layout as ``pool`` (carb, protein, fat).

    The calorie rate is shared in proportion to the calories still in the pool.
    ``correction`` is a per-macro shift of that proportion. The teacher omits
    it. Zero leaves the proportion, and the calories that leave are still the
    rate, capped by what each macro has.
    """
    kcal_g = pool.new_tensor(KCAL_PER_G)
    rate = torch.as_tensor(kcal_per_min, dtype=pool.dtype, device=pool.device)
    weight = None if correction is None else correction_weights(
        correction, n=pool.shape[-1], like=pool)
    return leaving_grams(pool, kcal_g, rate, weight, load_law_of(kcal_per_min))


def leaving_grams(
    pool: torch.Tensor, kcal_g: torch.Tensor, rate: torch.Tensor, weight: torch.Tensor | None,
    law: LoadLaw | None = None,
) -> torch.Tensor:
    """``outflow_grams`` with its tensors given: kcal per gram, the calorie rate and the
    weights (``correction_weights``, or ``None`` for the calorie proportion). A step that
    runs every minute builds them once. ``law`` is the learned load law; without it the
    one attached to ``rate`` is used, and without that the constants."""
    available = (pool * kcal_g).clamp(min=0)
    kcal = available.sum(-1)
    law = load_law_of(rate) if law is None else law
    budget = torch.minimum(rate.expand_as(kcal) * load_factor(kcal, law), kcal)
    return _allocate_kcal(available, budget, weight) / kcal_g


def simulate(
    swallow: torch.Tensor,
    kcal_per_min: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step a compartment minute by minute.

    ``swallow`` is grams added at each minute, shape ``[T, 3]`` or ``[B, T, 3]``
    in carbohydrate, protein, fat order. Returns ``(outflow, filled)`` with
    ``filled`` the pool after that minute's swallow and before it emptied, so
    a flag can see that food is present.
    """
    batched = swallow.dim() == 3
    if not batched:
        swallow = swallow.unsqueeze(0)
    steps = int(swallow.shape[1])
    pool = swallow.new_zeros(swallow.shape[0], 3)
    kcal_g = pool.new_tensor(KCAL_PER_G)
    rate = torch.as_tensor(kcal_per_min, dtype=pool.dtype, device=pool.device)
    law = load_law_of(kcal_per_min)
    outs = []
    filled = []
    for t in range(steps):
        pool = pool + swallow[:, t]
        filled.append(pool)
        left = leaving_grams(pool, kcal_g, rate, None, law)
        outs.append(left)
        pool = pool - left
    out = torch.stack(outs, dim=1)
    full = torch.stack(filled, dim=1)
    if not batched:
        out = out.squeeze(0)
        full = full.squeeze(0)
    return out, full


def swallow_from_member_meals(
    n_steps: int, member_meals: list[list], device: torch.device,
) -> torch.Tensor:
    """Grams swallowed at each window-offset minute for each member: ``[B, T, 3]``
    carbohydrate, protein, fat. One scatter, however many members and meals."""
    where: list[tuple[int, int]] = []
    grams: list[tuple[float, float, float]] = []
    for member, meals in enumerate(member_meals):
        for meal in meals:
            # The first whole minute at or after the meal, matching the teacher's
            # integer clock (a meal at 60.2 is absent at minute 60).
            minute = int(math.ceil(float(meal.time) - 1e-9))
            if 0 <= minute < n_steps:
                where.append((member, minute))
                grams.append((float(meal.carbs), float(meal.proteins), float(meal.fats)))
    out = torch.zeros(len(member_meals), n_steps, 3, dtype=torch.float32)
    if where:
        at = torch.tensor(where, dtype=torch.long)
        out.index_put_((at[:, 0], at[:, 1]), torch.tensor(grams, dtype=torch.float32), accumulate=True)
    return out.to(device)


def swallow_from_meals(n_steps: int, meals: list, device: torch.device) -> torch.Tensor:
    """Grams swallowed at each window-offset minute: carbohydrate, protein, fat."""
    return swallow_from_member_meals(n_steps, [meals], device)[0]


def swallow_by_meal(
    n_steps: int, meal_lists: list[list], n_meals: int, device: torch.device,
) -> torch.Tensor:
    """Grams each meal adds at each window-offset minute: ``[M, n_meals, T, 3]``
    carbohydrate, protein, fat, meal ``k`` of list ``m`` in slot ``k`` (padding slots
    are empty). The minute is ``swallow_from_member_meals``' minute."""
    where: list[tuple[int, int, int]] = []
    grams: list[tuple[float, float, float]] = []
    for member, meals in enumerate(meal_lists):
        for k, meal in enumerate(meals):
            minute = int(math.ceil(float(meal.time) - 1e-9))
            if 0 <= minute < n_steps:
                where.append((member, k, minute))
                grams.append((float(meal.carbs), float(meal.proteins), float(meal.fats)))
    out = torch.zeros(len(meal_lists), n_meals, n_steps, 3, dtype=torch.float32)
    if where:
        at = torch.tensor(where, dtype=torch.long)
        out.index_put_((at[:, 0], at[:, 1], at[:, 2]), torch.tensor(grams, dtype=torch.float32), accumulate=True)
    return out.to(device)


def simulate_by_meal(
    swallow: torch.Tensor,
    kcal_per_min: torch.Tensor | float,
    speed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``simulate`` with each meal's grams kept apart, and each meal's own speed.

    ``swallow`` is ``[M, K, T, 3]`` (``swallow_by_meal``) and ``speed`` ``[M, K, 3]``. A
    part (one macro of one meal) holding ``kcal_i`` of the pool's ``K`` calories leaves
    ``kcal_i · min(1, R(K) · speed_i / K)`` a minute, ``R(K)`` the rate times ``load_factor(K)``.
    At speed 1 that is the shared law
    (each part leaves ``min(R, K) / K`` of itself), so the summed outflow is
    ``simulate``'s to float rounding; a faster part takes a larger share of the minute.
    Returns ``(outflow[M, K, T, 3], filled[M, T, 3])``, ``filled`` summed over meals.
    """
    m, k, steps, _ = swallow.shape
    pool = swallow.new_zeros(m, k, 3)
    kcal_g = pool.new_tensor(KCAL_PER_G)
    rate = torch.as_tensor(kcal_per_min, dtype=pool.dtype, device=pool.device)
    law = load_law_of(kcal_per_min)
    outs = []
    filled = []
    for t in range(steps):
        pool = pool + swallow[:, :, t]
        filled.append(pool.sum(dim=1))
        held = pool.clamp(min=0)
        total = (held * kcal_g).sum(dim=(1, 2))
        per_kcal = torch.where(total > 0, rate * load_factor(total, law) / total.clamp(min=1e-12), 0.0)
        left = held * (speed * per_kcal[:, None, None]).clamp(max=1.0)
        outs.append(left)
        pool = pool - left
    return torch.stack(outs, dim=2), torch.stack(filled, dim=1)


def step_grams(
    carb: float, protein: float, fat: float, kcal_per_min: float = EMPTY_KCAL_PER_MIN,
) -> tuple[float, float, float]:
    """The teacher's one minute. Returns grams of carb, protein and fat leaving."""
    kcal = KCAL_PER_G[0] * carb + KCAL_PER_G[1] * protein + KCAL_PER_G[2] * fat
    if kcal <= 0.0:
        return 0.0, 0.0, 0.0
    frac = min(kcal_per_min * load_factor_scalar(kcal), kcal) / kcal
    return carb * frac, protein * frac, fat * frac


def simulate_with_solids(
    liquid: torch.Tensor,
    solid: torch.Tensor,
    kcal_per_min: torch.Tensor | float,
    lag: int | None = None,
    rate_factor: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``simulate`` with the solid meals' grams (``solid``, same layout as ``liquid``) held ``lag``
    minutes and then emptied at ``rate_factor`` x ``kcal_per_min`` steadily, in a pool of their own.
    Returns ``(outflow, filled)`` as ``simulate`` does; ``filled`` counts what is held in the lag
    and in the solid pool too, so a flag still sees the food."""
    lag = SOLID_LAG_MIN if lag is None else int(lag)
    rate_factor = SOLID_RATE_FACTOR if rate_factor is None else rate_factor
    out_l, full_l = simulate(liquid, kcal_per_min)
    batched = solid.dim() == 3
    if not batched:
        solid = solid.unsqueeze(0)
    steps = int(solid.shape[1])
    delayed = solid if lag <= 0 else torch.cat(
        [solid.new_zeros(solid.shape[0], min(lag, steps), 3), solid[:, : max(steps - lag, 0)]], dim=1)
    csum = solid.cumsum(dim=1)
    held_in_lag = torch.zeros_like(csum) if lag <= 0 else csum - torch.cat(
        [csum.new_zeros(csum.shape[0], min(lag, steps), 3), csum[:, : max(steps - lag, 0)]], dim=1)
    pool = solid.new_zeros(solid.shape[0], 3)
    kcal_g = pool.new_tensor(KCAL_PER_G)
    rate = torch.as_tensor(kcal_per_min, dtype=pool.dtype, device=pool.device) * rate_factor
    outs, filled = [], []
    for t in range(steps):
        pool = pool + delayed[:, t]
        filled.append(pool)
        available = (pool * kcal_g).clamp(min=0)
        kcal = available.sum(-1)
        budget = torch.minimum(rate.expand_as(kcal), kcal)
        left = _allocate_kcal(available, budget, None) / kcal_g
        outs.append(left)
        pool = pool - left
    out_s = torch.stack(outs, dim=1)
    full_s = torch.stack(filled, dim=1) + held_in_lag
    out, full = out_l + out_s, full_l + full_s
    if not batched:
        out, full = out.squeeze(0), full.squeeze(0)
    return out, full


def simulate_meals(
    n_steps: int,
    meal_lists: list[list],
    kcal_per_min: torch.Tensor | float,
    device: torch.device,
    swallow: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The stomach over ``n_steps`` minutes for ``M`` meal lists, ``(outflow, filled)`` each
    ``[M, T, 3]``. With the solid lag off, or with no meal of a solid form, this is ``simulate``
    over ``swallow_from_member_meals`` (or the ``swallow`` given, which is that) bit for bit."""
    if SOLID_LAG and any(is_solid_meal(m) for meals in meal_lists for m in meals):
        liquid = swallow_from_member_meals(
            n_steps, [[m for m in meals if not is_solid_meal(m)] for meals in meal_lists], device)
        solid = swallow_from_member_meals(
            n_steps, [[m for m in meals if is_solid_meal(m)] for meals in meal_lists], device)
        return simulate_with_solids(liquid, solid, kcal_per_min)
    if swallow is None:
        swallow = swallow_from_member_meals(n_steps, meal_lists, device)
    return simulate(swallow, kcal_per_min)
