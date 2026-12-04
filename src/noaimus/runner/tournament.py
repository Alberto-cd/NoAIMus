"""Tournaments: every team against every other, on duplicate deals.

See "Evaluation" in docs/STRATEGIES.md.
"""

import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations

from noaimus.engine import (
    Action,
    Envido,
    Game,
    GameConfig,
    Lance,
    Mus,
    NoQuiero,
    Ordago,
    Phase,
    pair_of,
)
from noaimus.env import Agent, Environment, Observation
from noaimus.env.strength import strength
from noaimus.runner.game import GameRecord, agent_seeds, play_game, play_out

# A bet is a bluff if the hand would lose to most of the hands it may meet.
_BLUFF = 0.5


@dataclass(frozen=True, slots=True)
class Team:
    """A pair of agents: two copies of one strategy."""

    name: str
    # Builds an agent from a seed, which a deterministic one ignores.
    agent: Callable[[int], Agent]


@dataclass(frozen=True, slots=True)
class LancePlay:
    """What the two players of a team did in one lance of a game, as counts."""

    # Its turns to speak, and the envidos and órdagos among them, raises
    # included.
    turns: int = 0
    bets: int = 0
    ordagos: int = 0
    # Its turns to answer a bet, and the raises among them.
    answers: int = 0
    raises: int = 0


@dataclass(frozen=True, slots=True)
class Play:
    """What the two players of a team did in a game, as counts."""

    # Every action chosen, and the seconds it took to choose them all. The time
    # depends on the machine, so two plays are not told apart by it.
    decisions: int = 0
    seconds: float = field(default=0.0, compare=False)
    # The times it was asked for mus, and the times it said mus.
    mus_turns: int = 0
    mus: int = 0
    # Its turns to speak in a lance, and the envidos and órdagos among them,
    # raises included.
    bet_turns: int = 0
    bets: int = 0
    ordagos: int = 0
    # The bets made with a hand that would lose to most of those it may meet.
    bluffs: int = 0
    # Its turns to answer a bet, the times it accepted or raised, and the times
    # it raised.
    answers: int = 0
    accepted: int = 0
    raises: int = 0
    # The same counts lance by lance, for the lances it spoke in.
    lances: Mapping[Lance, LancePlay] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GameResult:
    """How a game went for the two teams of a pairing, in the pairing's order."""

    seed: int
    winner: int
    scores: tuple[int, int]
    hands: int
    # Per lance, the stones each team scored.
    lances: Mapping[Lance, tuple[int, int]]
    play: tuple[Play, Play]


@dataclass(frozen=True, slots=True)
class MatchResult:
    """A match: games between two teams until one has won most of them."""

    # Whether the first team sat at seats 1 and 3 instead of 0 and 2.
    swapped: bool
    winner: int
    games: tuple[GameResult, ...]


@dataclass(frozen=True, slots=True)
class Pairing:
    """Two teams playing every deal twice, swapping seats in between."""

    teams: tuple[str, str]
    # Two matches per deal: the first team at seats 0 and 2, then at seats 1 and 3.
    matches: tuple[MatchResult, ...]


@dataclass(frozen=True, slots=True)
class Tournament:
    """A round-robin, in which every pair of teams plays the same deals."""

    config: GameConfig
    seed: int
    deals: int
    # A match is won by the first team to win most of this many games.
    best_of: int
    teams: tuple[str, ...]
    pairings: tuple[Pairing, ...]


def play_pairing(
    first: Team,
    second: Team,
    config: GameConfig | None = None,
    *,
    seeds: Sequence[int],
    best_of: int = 1,
) -> Pairing:
    """Play one duplicate pair of matches per seed. A seed fixes every deal.

    A match is a single game unless `best_of` says otherwise.
    """
    if best_of < 1 or best_of % 2 == 0:
        raise ValueError("a match is the best of an odd number of games")
    matches = []
    for seed in seeds:
        # The first game is played from the seed itself.
        rng = random.Random(f"games of match {seed}")
        games = [seed, *(rng.randrange(2**32) for _ in range(best_of - 1))]
        for swapped in (False, True):
            matches.append(_play_match(first, second, config, games, swapped))
    return Pairing((first.name, second.name), tuple(matches))


def play_tournament(
    teams: Sequence[Team],
    config: GameConfig | None = None,
    *,
    deals: int,
    seed: int,
    best_of: int = 1,
) -> Tournament:
    """Play every team against every other, on `deals` deals drawn from the seed."""
    seeds = _deal_seeds(teams, deals, seed)
    pairings = tuple(
        play_pairing(first, second, config, seeds=seeds, best_of=best_of)
        for first, second in combinations(teams, 2)
    )
    names = tuple(team.name for team in teams)
    return Tournament(config or GameConfig(), seed, deals, best_of, names, pairings)


def play_evaluation(
    candidate: Team,
    opponents: Sequence[Team],
    config: GameConfig | None = None,
    *,
    deals: int,
    seed: int,
    best_of: int = 1,
) -> Tournament:
    """Play one team against each of the others, on `deals` deals from the seed.

    The opponents do not play each other. The deals are those a tournament
    between the same teams would be played on.
    """
    teams = [candidate, *opponents]
    seeds = _deal_seeds(teams, deals, seed)
    pairings = tuple(
        play_pairing(candidate, opponent, config, seeds=seeds, best_of=best_of)
        for opponent in opponents
    )
    names = tuple(team.name for team in teams)
    return Tournament(config or GameConfig(), seed, deals, best_of, names, pairings)


def _deal_seeds(teams: Sequence[Team], deals: int, seed: int) -> list[int]:
    names = [team.name for team in teams]
    if len(set(names)) != len(names):
        raise ValueError("every team needs a name of its own")
    if len(teams) < 2:
        raise ValueError("a tournament takes at least two teams")
    if deals < 1:
        raise ValueError("a tournament takes at least one deal")
    return deal_seeds(deals, seed)


def deal_seeds(deals: int, seed: int) -> list[int]:
    """The seeds of the deals of every tournament played on `deals` deals from
    `seed`: the first of more deals are those of fewer."""
    rng = random.Random(seed)
    return [rng.randrange(2**32) for _ in range(deals)]


def _play_match(
    first: Team,
    second: Team,
    config: GameConfig | None,
    seeds: Sequence[int],
    swapped: bool,
) -> MatchResult:
    pairs = (second, first) if swapped else (first, second)
    games: list[GameResult] = []
    won = [0, 0]
    for seed in seeds:
        games.append(_play_game(pairs, config, seed, swapped))
        won[games[-1].winner] += 1
        if max(won) > len(seeds) // 2:
            break
    return MatchResult(swapped, won.index(max(won)), tuple(games))


def record_game(
    first: Team,
    second: Team,
    config: GameConfig | None = None,
    *,
    seed: int,
    swapped: bool,
) -> GameRecord:
    """Play again a game of a match between two teams, and return its record.

    The game is the one a tournament played from the same seed, with the first
    team at seats 1 and 3 if `swapped`: the same deals, and agents built from
    the same seeds.
    """
    pairs = (second, first) if swapped else (first, second)
    record = play_game(_agents(pairs, seed), config, seed=seed)
    # Named by team, not by the class of the agent.
    names = tuple(pairs[seat % 2].name for seat in range(4))
    return replace(record, agents=names)


def _agents(pairs: tuple[Team, Team], seed: int) -> list[Agent]:
    # Each agent gets a seed of its own, so two copies do not play alike.
    return [
        pairs[seat % 2].agent(agent_seed)
        for seat, agent_seed in enumerate(agent_seeds(seed))
    ]


def _play_game(
    pairs: tuple[Team, Team], config: GameConfig | None, seed: int, swapped: bool
) -> GameResult:
    agents = _agents(pairs, seed)
    counts: tuple[Counter[str], Counter[str]] = (Counter(), Counter())
    by_lance: tuple[dict[Lance, Counter[str]], dict[Lance, Counter[str]]] = ({}, {})
    seconds = [0.0, 0.0]

    def watch(observation: Observation, action: Action, taken: float) -> None:
        team = pair_of(observation.seat) ^ swapped
        seconds[team] += taken
        _count(counts[team], by_lance[team], observation, action)

    game = play_out(agents, Environment(config, seed), watch).game
    play = tuple(
        Play(
            seconds=seconds[team],
            lances={
                lance: LancePlay(**by_lance[team][lance])
                for lance in Lance
                if lance in by_lance[team]
            },
            **counts[team],
        )
        for team in (0, 1)
    )
    return _result(game, seed, swapped, (play[0], play[1]))


def _count(
    counts: Counter[str],
    by_lance: dict[Lance, Counter[str]],
    observation: Observation,
    action: Action,
) -> None:
    counts["decisions"] += 1
    if observation.phase is Phase.MUS:
        counts["mus_turns"] += 1
        counts["mus"] += isinstance(action, Mus)
    elif observation.phase is Phase.BETTING:
        assert observation.lance is not None
        lance = by_lance.setdefault(observation.lance, Counter())
        counts["bet_turns"] += 1
        lance["turns"] += 1
        betting = isinstance(action, Envido | Ordago)
        if betting:
            held = strength(observation.hand, observation.lance, observation.kings)
            counts["bets"] += 1
            counts["ordagos"] += isinstance(action, Ordago)
            counts["bluffs"] += held < _BLUFF
            lance["bets"] += 1
            lance["ordagos"] += isinstance(action, Ordago)
        if observation.bet is not None:
            counts["answers"] += 1
            counts["accepted"] += not isinstance(action, NoQuiero)
            counts["raises"] += betting
            lance["answers"] += 1
            lance["raises"] += betting


def _result(
    game: Game, seed: int, swapped: bool, play: tuple[Play, Play]
) -> GameResult:
    assert game.winner is not None
    target = game.config.target
    # Stones beyond the target are ignored, so they are not counted here either.
    scores = list(game.config.starting_score)
    lances = {lance: [0, 0] for lance in Lance}
    for award in game.awards:
        counted = min(award.stones, target - scores[award.pair])
        scores[award.pair] += counted
        lances[award.lance][award.pair] += counted

    def by_team[T](by_pair: Sequence[T]) -> tuple[T, T]:
        first, second = by_pair
        return (second, first) if swapped else (first, second)

    return GameResult(
        seed=seed,
        winner=1 - game.winner if swapped else game.winner,
        scores=by_team(game.scores),
        hands=game.hand_number + 1,
        lances={lance: by_team(stones) for lance, stones in lances.items()},
        play=play,
    )
