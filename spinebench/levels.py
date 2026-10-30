"""Spine level names and their craniocaudal order.

Vertebrae are named C1 ... C7, T1 ... T12, L1 ... L5 and S1 (the sacrum). Discs are named after the two
vertebrae they separate, upper first: C2-C3 ... L5-S1. There is no C1-C2 disc. T13 and L6, which some
tools label in transitional anatomy, sort half a step below T12 and L5.
"""

from __future__ import annotations

VERTEBRAE = (
    *(f"C{i}" for i in range(1, 8)),
    *(f"T{i}" for i in range(1, 13)),
    *(f"L{i}" for i in range(1, 6)),
    "S1",
)
TRANSITIONAL = {"T13": "T12", "L6": "L5"}
DISCS = tuple(f"{upper}-{lower}" for upper, lower in zip(VERTEBRAE[1:-1], VERTEBRAE[2:]))

# The levels CSpineSeg annotates: its masks start at C2 and often run into the upper thoracic spine.
CERVICAL_BODIES = ("C2", "C3", "C4", "C5", "C6", "C7", "T1", "T2", "T3")
CERVICAL_DISCS = tuple(f"{upper}-{lower}" for upper, lower in zip(CERVICAL_BODIES, CERVICAL_BODIES[1:]))


def is_vertebra(name: str) -> bool:
    return name in VERTEBRAE or name in TRANSITIONAL


def is_disc(name: str) -> bool:
    """True for a disc between two adjacent vertebrae (C2-C3, T12-T13, T13-L1, ...); C1-C2 is not a disc."""

    upper, sep, lower = name.partition("-")
    if not (sep and upper != "C1" and is_vertebra(upper) and is_vertebra(lower)):
        return False
    return 0 < vertebra_rank(lower) - vertebra_rank(upper) <= 1


def vertebra_rank(name: str) -> float:
    """Position from the top in vertebra steps: C1 = 0, C2 = 1, ..., S1 = 24."""

    if name in TRANSITIONAL:
        return VERTEBRAE.index(TRANSITIONAL[name]) + 0.5
    if name not in VERTEBRAE:
        raise ValueError(f"Unknown vertebra: {name!r}")
    return float(VERTEBRAE.index(name))


def level_rank(name: str) -> float:
    """Craniocaudal position of a vertebra or a disc; a disc sits midway between its two vertebrae."""

    if is_vertebra(name):
        return vertebra_rank(name)
    if is_disc(name):
        upper, _, lower = name.partition("-")
        return (vertebra_rank(upper) + vertebra_rank(lower)) / 2
    raise ValueError(f"Unknown level: {name!r}")


def level_kind(name: str) -> str:
    """'body' for a vertebra name, 'disc' for a disc name."""

    if is_vertebra(name):
        return "body"
    if is_disc(name):
        return "disc"
    raise ValueError(f"Unknown level: {name!r}")


def level_offset(predicted: str, reference: str) -> float:
    """How many vertebra steps the predicted level sits below (+) or above (-) the reference level."""

    return level_rank(predicted) - level_rank(reference)


def bodies_from(first: str, count: int) -> list[str]:
    """count consecutive vertebra names starting at first, skipping transitional names."""

    start = VERTEBRAE.index(first)
    if start + count > len(VERTEBRAE):
        raise ValueError(f"{count} vertebrae starting at {first} run past S1")
    return list(VERTEBRAE[start:start + count])


def discs_from(first_body: str, count: int) -> list[str]:
    """count consecutive disc names starting below first_body."""

    bodies = bodies_from(first_body, count + 1)
    return [f"{upper}-{lower}" for upper, lower in zip(bodies, bodies[1:])]
