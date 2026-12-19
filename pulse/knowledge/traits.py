"""Traits of the people in a paper that the person model may or may not read yet.

A finding names the trait of its group (``very low birth weight``, ``type_2_diabetes``) instead of
being refused or flattened to ``unselected``. ``READ_TRAITS`` lists the trait names the person model
actually reads. A finding whose group carries a trait not listed here is admitted, filed with the
trait named, and kept out of training and out of the board score (it would otherwise teach the model
that those people are the median person, or count a missing input as a model miss). Adding a name
here switches those findings on, with no re-reading of any paper.
"""

from __future__ import annotations

from .cohort_types import TRAIT_COLS

READ_TRAITS: frozenset[str] = frozenset(TRAIT_COLS)

# Traits that are recorded but train as-is: they say who the people are (an ancestry, a community)
# without changing what the model should predict for them today, so they never hold an item.
# A name in neither list waits, as above. An ancestry named `ancestry_<group>` is recorded without
# an entry here; `old_order_amish` is the first name in use (reuse names before making one).
RECORDED_TRAITS: frozenset[str] = frozenset({"old_order_amish"})
RECORDED_PREFIXES: tuple[str, ...] = ("ancestry_",)

# One name per descent. The reader takes an ancestry from the paper's own words, and papers word one group
# several ways; these are the variants that name the same descent as the name on the right, which the gate
# asks for instead. A mix of groups has one name too (``ancestry_african_american_and_white``); a different mix, or a
# narrower group (``ancestry_non_hispanic_white``), is its own name and is not here.
ANCESTRY_SYNONYMS: dict[str, str] = {
    "ancestry_caucasian": "ancestry_white",
    "ancestry_caucasian_american": "ancestry_white",
    "ancestry_european": "ancestry_white",
    "ancestry_european_american": "ancestry_white",
    "ancestry_african_american_and_european_american": "ancestry_african_american_and_white",
    "ancestry_black_and_white_american": "ancestry_african_american_and_white",
}

# One name per property of the people, other than descent (that map is above). The reader takes a trait
# from the paper's own words, and papers word one property several ways; these are the variants that name
# the same property as the name on the right, which the gate asks for instead. A narrower group, the
# opposite, or a different diagnosis is its own name and is not here.
TRAIT_SYNONYMS: dict[str, str] = {
    "pcos": "polycystic_ovary_syndrome",
    "first_degree_relative_of_type_2_diabetes": "first_degree_relative_type_2_diabetes",
    "prior_gestational_diabetes": "gestational_diabetes_history",
    "previous_gestational_diabetes": "gestational_diabetes_history",
    "history_of_gestational_diabetes": "gestational_diabetes_history",
    "recent_gestational_diabetes": "gestational_diabetes_history",
    "oral_antidiabetic_treatment": "oral_antidiabetic_medication",
    "diabetes_medication": "glucose_lowering_medication",
    "type_2_diabetes_risk": "increased_type_2_diabetes_risk",
    "insulin_resistant": "insulin_resistance",
    "physically_inactive": "sedentary",
}


def is_recorded(trait_name: str) -> bool:
    """True for a trait that is kept on the finding and trains as-is."""
    return trait_name in RECORDED_TRAITS or trait_name.startswith(RECORDED_PREFIXES)


def is_pending(trait_name: str) -> bool:
    """True while the person model cannot read this trait and it is not merely recorded."""
    return trait_name not in READ_TRAITS and not is_recorded(trait_name)
