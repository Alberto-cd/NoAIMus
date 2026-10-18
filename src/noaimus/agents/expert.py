"""The expert heuristic: the reference opponent.

See "Rule-based baselines" in docs/STRATEGIES.md.
"""

import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, fields
from functools import cache
from itertools import combinations_with_replacement
from math import comb, prod

from noaimus.agents.strength import odds
from noaimus.engine import (
    Action,
    Bet,
    Card,
    Discard,
    Envido,
    Kings,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
    Suit,
    full_deck,
    lance_bonus,
    pair_of,
    rank,
    turn_order,
)
from noaimus.env import Agent, Observation

# What winning a lance is worth besides the bonuses of the hand: the stone of a
# lance en paso or of punto, and what the betting usually adds.
_STAKE = {
    Lance.GRANDE: 2.0,
    Lance.CHICA: 2.0,
    Lance.PARES: 1.0,
    Lance.JUEGO: 1.0,
    Lance.PUNTO: 2.0,
}


@dataclass(frozen=True, slots=True)
class ExpertParameters:
    """The numbers the expert plays by. The defaults are set by hand.

    Unless stated otherwise each is a probability, between 0 and 1: the
    thresholds are on the probability of beating every opponent in the lance.
    """

    # The mus is cut with a hand worth at least this many stones.
    cut: float = 4.0
    bet: float = 0.5
    # The last to speak bets with less, since no one before showed a good hand.
    steal: float = 0.35
    raise_: float = 0.7
    # How much better than the break-even odds a hand has to be to accept a
    # bet, between -1 and 1.
    margin: float = 0.1
    # From this many stones at stake, no raise is made.
    big_bet: float = 6.0
    # An opponent is taken to bet, raise and call órdago with any hand at least
    # this strong, and with a weaker one only this often.
    opens: float = 0.6
    raises: float = 0.75
    ordagos: float = 0.85
    their_bluffs: float = 0.15
    # The chance of winning the game falls from a half by a factor of e for
    # about every this many stones a pair is behind.
    scale: float = 8.0
    # A pair this unlikely to win the game calls órdago with a hand this good.
    desperate: float = 0.15
    ordago: float = 0.5
    # How often it bets in each lance with a hand it would otherwise pass with.
    bluff_grande: float = 0.0
    bluff_chica: float = 0.0
    bluff_pares: float = 0.0
    bluff_juego: float = 0.0
    bluff_punto: float = 0.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            low, high = EXPERT_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"{name} is between {low:g} and {high:g}")

    def bluff(self, lance: Lance) -> float:
        value: float = getattr(self, f"bluff_{lance.name.lower()}")
        return value


# The values each parameter may take.
EXPERT_RANGES: dict[str, tuple[float, float]] = dict.fromkeys(
    (field.name for field in fields(ExpertParameters)), (0.0, 1.0)
) | {
    # A hand is worth at most about 10 stones, and only about one in ten is
    # worth more than 6. Four players who never cut the mus would ask for it
    # for ever.
    "cut": (0.0, 6.0),
    "margin": (-1.0, 1.0),
    "big_bet": (2.0, 40.0),
    "scale": (1.0, 40.0),
}


class ExpertAgent(Agent):
    """Plays its own hand as a competent player would, bluffing only if told to.

    It weighs its hand by its seat, since the nearest to the mano wins the ties;
    it reads a bet as a sign of a good hand; it compares what a bet risks with
    what it stands to win, in stones and, for an órdago, in games; and it
    discards the cards that leave it the best hand on average. It ignores what
    its partner may hold and what the others did earlier in the hand.

    The seed decides its bluffs, so with the default parameters, which never
    bluff, it ignores the seed.
    """

    def __init__(
        self, parameters: ExpertParameters | None = None, seed: int = 0
    ) -> None:
        self.parameters = parameters or ExpertParameters()
        self._rng = random.Random(seed)

    @property
    def name(self) -> str:
        if self.parameters == ExpertParameters():
            return type(self).__name__
        # A record of a tuned agent states its parameters.
        changed = ", ".join(
            f"{k}={v:g}"
            for k, v in asdict(self.parameters).items()
            if v != getattr(ExpertParameters(), k)
        )
        return f"{type(self).__name__}({changed})"

    def act(self, observation: Observation) -> Action:
        p = self.parameters
        match observation.phase:
            case Phase.MUS:
                held = _ranks(observation.hand, observation.kings)
                worth = _worth(held, observation.kings, _tie_share(observation))
                return NoMus() if worth >= p.cut else Mus()
            case Phase.DISCARD:
                return _discard(observation)
            case _:
                action = _bet(observation, p)
                bluff = Envido(2)
                if (
                    action == Paso()
                    and bluff in observation.legal_actions
                    and self._bluffs(observation)
                ):
                    return bluff
                return action

    def _bluffs(self, observation: Observation) -> bool:
        assert observation.lance is not None
        bluff = self.parameters.bluff(observation.lance)
        # No number is drawn when it never bluffs.
        return bluff > 0 and self._rng.random() < bluff


def _ranks(cards: frozenset[Card] | tuple[Card, ...], kings: Kings) -> tuple[int, ...]:
    return tuple(sorted(rank(card, kings) for card in cards))


def _tie_share(observation: Observation) -> float:
    """The share of its ties with an opponent that the seat wins."""
    return (1.0, 0.5, 0.5, 0.0)[(observation.seat - observation.mano) % 4]


@cache
def _worth(ranks: tuple[int, ...], kings: Kings, tie_share: float) -> float:
    """Roughly the stones a hand brings in, against two random opposing hands."""
    # A card whose number is a rank has that rank, with either kings option.
    cards = [Card(r, Suit.OROS) for r in ranks]
    total = 0.0
    for lance in Lance:
        win, tie, part = odds(cards, lance, kings)
        if not part:
            continue
        beats = win + tie_share * tie
        if lance is Lance.PUNTO:
            # Punto is played only if neither opponent has juego.
            wins = (part * beats) ** 2
        else:
            # An opponent without pares or juego is beaten in them.
            wins = (1 - part * (1 - beats)) ** 2
        total += wins * (_STAKE[lance] + lance_bonus(lance, cards, kings))
    return total


@cache
def _prospect(
    kept: tuple[int, ...], thrown: tuple[int, ...], kings: Kings, tie_share: float
) -> float:
    """What the hand is worth on average once the thrown cards are replaced."""
    left = Counter(rank(card, kings) for card in full_deck())
    left.subtract(kept + thrown)
    worth = total = 0.0
    for drawn in combinations_with_replacement(sorted(left), len(thrown)):
        ways = prod(comb(left[r], n) for r, n in Counter(drawn).items())
        total += ways
        worth += ways * _worth(tuple(sorted(kept + drawn)), kings, tie_share)
    return worth / total


def _discard(observation: Observation) -> Action:
    hand, kings = frozenset(observation.hand), observation.kings
    tie_share = _tie_share(observation)

    def prospect(action: Action) -> float:
        assert isinstance(action, Discard)
        kept, thrown = _ranks(hand - action.cards, kings), _ranks(action.cards, kings)
        return _prospect(kept, thrown, kings, tie_share)

    return max(observation.legal_actions, key=prospect)


def _bet(observation: Observation, p: ExpertParameters) -> Action:
    seat, bet = observation.seat, observation.bet
    need, theirs = (
        observation.target - observation.scores[pair]
        for pair in (pair_of(seat), 1 - pair_of(seat))
    )
    chance = _chance(observation, p)
    if bet is None:
        if _winning(need, theirs, p) <= p.desperate and chance >= p.ordago:
            return Ordago()
        threshold = p.steal if _speaks_last(observation) else p.bet
        return Envido(2) if chance >= threshold else Paso()
    if theirs <= bet.standing:
        # Declining hands them the game.
        return Quiero()
    if bet.ordago:
        declined = _winning(need, theirs - bet.standing, p)
        return Quiero() if chance >= declined else NoQuiero()
    raised = Envido(2)
    if (
        chance >= p.raise_
        and bet.stake < p.big_bet
        and raised in observation.legal_actions
    ):
        return raised
    # Accepting wins or loses the stake; declining loses what stood before.
    even = (bet.stake - bet.standing) / (2 * bet.stake)
    return Quiero() if chance >= even + p.margin else NoQuiero()


def _takes_part(observation: Observation, seat: int) -> bool:
    """Whether the seat is in the lance: in pares and juego, only if it has them."""
    declared = None
    if observation.lance is Lance.PARES:
        declared = observation.pares_declared
    elif observation.lance is Lance.JUEGO:
        declared = observation.juego_declared
    return declared is None or declared[seat]


def _chance(observation: Observation, p: ExpertParameters) -> float:
    """The probability of beating every opponent in the lance."""
    assert observation.lance is not None
    win, tie, _ = odds(observation.hand, observation.lance, observation.kings)
    order = turn_order(observation.mano)
    bet = observation.bet
    chance = 1.0
    for seat in turn_order(observation.mano):
        if pair_of(seat) == pair_of(observation.seat):
            continue
        if not _takes_part(observation, seat):
            continue
        ahead = order.index(observation.seat) < order.index(seat)
        beats = win + tie if ahead else win
        if bet is not None and seat == bet.bettor:
            beats = _against(bet, beats, p)
        chance *= beats
    return chance


def _against(bet: Bet, beats: float, p: ExpertParameters) -> float:
    """The probability of beating a hand, given that its holder made the bet."""
    floor = p.ordagos if bet.ordago else p.raises if bet.standing > 1 else p.opens
    made = (1 - floor) + p.their_bluffs * floor
    if not made:
        # Such a bet is never made, so whoever makes it cannot be beaten.
        return 0.0
    return (max(0.0, beats - floor) + p.their_bluffs * min(beats, floor)) / made


def _speaks_last(observation: Observation) -> bool:
    order = turn_order(observation.mano)
    after = order[order.index(observation.seat) + 1 :]
    return not any(_takes_part(observation, seat) for seat in after)


def _winning(need: int, theirs: int, p: ExpertParameters) -> float:
    """A rough probability of winning the game, from the stones each pair needs."""
    return 1 / (1 + math.exp((need - theirs) / p.scale))
