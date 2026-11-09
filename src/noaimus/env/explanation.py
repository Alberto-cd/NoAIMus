"""Why an agent makes a decision, in a form every kind of agent can fill.

See "Explanations" in docs/STRATEGIES.md.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from noaimus.engine import Action, Card


@dataclass(frozen=True, slots=True)
class Factor:
    """Something that weighed in a decision.

    A rule compares a quantity with a `threshold`; an attribution says by how
    much the quantity pushed towards the action taken, as a signed `weight`.
    """

    name: str
    value: float
    threshold: float | None = None
    weight: float | None = None


@dataclass(frozen=True, slots=True)
class Option:
    """An action the agent weighed, and what it made of it, by name: a
    probability, a mean value, a number of visits."""

    action: Action
    scores: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Counterfactual:
    """What the agent would do with one card of its hand swapped for another."""

    out: Card
    into: Card
    # What it would most likely play then, and the chance it would give then
    # to the action it chose.
    action: Action
    chance: float


@dataclass(frozen=True, slots=True)
class Explanation:
    """A decision and why it was made.

    `summary` is a sentence a player can read; `factors` and `options` are the
    numbers behind it, for a table or a chart. A search adds `worlds`: some of
    the ways it took the hidden cards to lie, each as the four hands by seat,
    its own among them. A network adds `counterfactuals`: what it would do
    with one card of its hand swapped for a card of another rank.
    """

    action: Action
    summary: str
    factors: tuple[Factor, ...] = ()
    options: tuple[Option, ...] = ()
    worlds: tuple[tuple[tuple[Card, ...], ...], ...] = ()
    counterfactuals: tuple[Counterfactual, ...] = ()
