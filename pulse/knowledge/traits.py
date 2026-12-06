"""Traits of the people in a paper that the person model may or may not read yet.

A finding names the trait of its group (``very low birth weight``, ``type_2_diabetes``) instead of
being refused or flattened to ``unselected``. ``READ_TRAITS`` lists the trait names the person model
actually reads. It is empty today. A finding whose group carries a trait not listed here is admitted,
filed with the trait named, and kept out of training and out of the board score (it would otherwise
teach the model that those people are the median person, or count a missing input as a model miss).
Adding a name here switches those findings on, with no re-reading of any paper.
"""

from __future__ import annotations

READ_TRAITS: frozenset[str] = frozenset()


def is_pending(trait_name: str) -> bool:
    """True while the person model cannot read this trait."""
    return trait_name not in READ_TRAITS
