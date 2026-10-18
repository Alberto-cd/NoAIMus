"""What a tournament says about each team.

See "Metrics" in docs/STRATEGIES.md.
"""

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from statistics import fmean, variance
from typing import NamedTuple

from noaimus.engine import Lance
from noaimus.runner.tournament import LancePlay, Pairing, Play, Tournament

# The normal quantile for a 95% interval.
_Z = 1.96
# How many times the deals are drawn again to put an interval on a rating.
_RESAMPLES = 200


class Estimate(NamedTuple):
    """A quantity measured on a sample, with its 95% confidence interval."""

    value: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class LanceBehaviour:
    """How a team bets in one lance. A rate is None if it never had the occasion."""

    # Of its turns to speak in the lance, how often it bet or raised, and how
    # often with an órdago.
    bets: float | None
    ordagos: float | None
    # Of the bets it had to answer in the lance, how many it raised.
    raises: float | None


@dataclass(frozen=True, slots=True)
class Behaviour:
    """How a team plays. A rate is None if the team never had the occasion."""

    # Of the times it was asked, how often it said mus.
    mus: float | None
    # Of its turns to speak in a lance, how often it bet or raised, and how often
    # with an órdago.
    bets: float | None
    ordagos: float | None
    # Of its bets, how many it made with a hand that would lose to most of those
    # it may meet.
    bluffs: float | None
    # Of the bets it had to answer, how many it accepted or raised, and how many
    # it raised.
    accepts: float | None
    # The seconds it takes to choose an action.
    seconds: float
    raises: float | None = None
    # The same, lance by lance.
    lances: Mapping[Lance, LanceBehaviour] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Standing:
    """A team's results against one opponent, or against all of them."""

    matches: int
    games: int
    # The share of its matches that the team won.
    win_rate: Estimate
    # Stones scored minus stones conceded, per hand played.
    stones: float
    # The same for the stones of each lance.
    lances: Mapping[Lance, float]
    behaviour: Behaviour


def win_rate(shares: Sequence[float]) -> Estimate:
    """The win rate, from the share of its matches that a team won on each deal.

    The deal is the unit, not the match: the matches played on one deal are not
    independent, which is the point of playing it more than once. The interval is
    a Wilson interval for as many independent matches as would give the standard
    error measured across the deals.
    """
    count = len(shares)
    rate = fmean(shares)
    spread = variance(shares) / count if count > 1 else 0.0
    # With no spread to measure, each deal is taken as one independent match.
    matches = rate * (1 - rate) / spread if spread else count
    centre = rate + _Z**2 / (2 * matches)
    margin = _Z * math.sqrt(rate * (1 - rate) / matches + _Z**2 / (4 * matches**2))
    scale = 1 + _Z**2 / matches
    return Estimate(rate, (centre - margin) / scale, (centre + margin) / scale)


def standings(tournament: Tournament) -> dict[str, Standing]:
    """Each team's results against all the others together."""
    return {
        team: _standing(
            [(p, p.teams.index(team)) for p in tournament.pairings if team in p.teams]
        )
        for team in tournament.teams
    }


def head_to_head(tournament: Tournament) -> dict[tuple[str, str], Standing]:
    """The results of each team against each other team, keyed by both in order."""
    return {
        (pairing.teams[side], pairing.teams[1 - side]): _standing([(pairing, side)])
        for pairing in tournament.pairings
        for side in (0, 1)
    }


def ratings(tournament: Tournament) -> dict[str, Estimate]:
    """A rating per team on the Elo scale, averaging 1500 over the teams.

    A team rated 400 above another is expected to win ten of every eleven matches
    between them. The ratings are the Bradley-Terry fit to every match of the
    tournament, so unlike running Elo they do not depend on the order of play.
    Each team starts with half a win and half a loss against each opponent, which
    keeps the rating of a team that won or lost everything finite.

    The interval is the range of the ratings fitted to the tournament with its
    deals drawn again at random, with replacement. It follows from the
    tournament's seed, like everything else.
    """
    return _ratings(
        tournament.teams,
        _deals(tournament),
        random.Random(f"ratings of tournament {tournament.seed}"),
    )


def pooled_ratings(tournaments: Sequence[Tournament]) -> dict[str, Estimate]:
    """One set of ratings for the teams of several tournaments, fitted together.

    The tournaments may have different teams, as long as every team is linked
    to every other through the matches played. With a single tournament, the
    ratings are those of `ratings`.
    """
    if len(tournaments) == 1:
        return ratings(tournaments[0])
    teams = tuple(dict.fromkeys(team for t in tournaments for team in t.teams))
    deals = [deal for tournament in tournaments for deal in _deals(tournament)]
    seeds = ", ".join(str(tournament.seed) for tournament in tournaments)
    return _ratings(teams, deals, random.Random(f"ratings of tournaments {seeds}"))


def _deals(tournament: Tournament) -> list[dict[tuple[str, str], int]]:
    """Per deal, the matches each team won against each other."""
    deals = []
    for deal in range(tournament.deals):
        won = dict.fromkeys(
            ((p.teams[i], p.teams[1 - i]) for p in tournament.pairings for i in (0, 1)),
            0,
        )
        for pairing in tournament.pairings:
            for match in pairing.matches[2 * deal : 2 * deal + 2]:
                winner = match.winner
                won[pairing.teams[winner], pairing.teams[1 - winner]] += 1
        deals.append(won)
    return deals


def _ratings(
    teams: Sequence[str],
    deals: Sequence[Mapping[tuple[str, str], int]],
    rng: random.Random,
) -> dict[str, Estimate]:
    fitted = _fit(teams, deals)
    drawn = [_fit(teams, rng.choices(deals, k=len(deals))) for _ in range(_RESAMPLES)]
    result = {}
    for team in teams:
        spread = sorted(ratings[team] for ratings in drawn)
        low = spread[round(0.025 * (_RESAMPLES - 1))]
        high = spread[round(0.975 * (_RESAMPLES - 1))]
        result[team] = Estimate(fitted[team], low, high)
    return result


def _fit(
    teams: Sequence[str], deals: Sequence[Mapping[tuple[str, str], int]]
) -> dict[str, float]:
    """The Bradley-Terry ratings for the matches won on the deals.

    A deal holds the pairs of teams that played on it; a resampled set of deals
    may leave a pair out, or a team, whose rating then stays where it starts.
    """
    pairs = dict.fromkeys(pair for deal in deals for pair in deal)
    wins = {pair: 0.5 + sum(deal.get(pair, 0) for deal in deals) for pair in pairs}
    strengths = dict.fromkeys(teams, 1.0)
    for _ in range(1000):
        updated = {}
        for team in teams:
            rivals = [other for other in teams if (team, other) in wins]
            if not rivals:
                updated[team] = strengths[team]
                continue
            won = sum(wins[team, other] for other in rivals)
            played = sum(
                (wins[team, other] + wins[other, team])
                / (strengths[team] + strengths[other])
                for other in rivals
            )
            updated[team] = won / played
        mean = math.exp(fmean(math.log(s) for s in updated.values()))
        updated = {team: s / mean for team, s in updated.items()}
        moved = max(abs(math.log(updated[t] / strengths[t])) for t in teams)
        strengths = updated
        if moved < 1e-9:
            break
    return {team: 1500 + 400 * math.log10(s) for team, s in strengths.items()}


def _standing(sides: Sequence[tuple[Pairing, int]]) -> Standing:
    """The results of the team that is `side` in each of the pairings."""
    matches = [(match, side) for pairing, side in sides for match in pairing.matches]
    games = [(game, side) for match, side in matches for game in match.games]
    # Every pairing is played on the same deals, twice each.
    deals = len(sides[0][0].matches) // 2
    shares = [
        fmean(
            match.winner == side
            for pairing, side in sides
            for match in pairing.matches[2 * deal : 2 * deal + 2]
        )
        for deal in range(deals)
    ]
    hands = sum(game.hands for game, _ in games)
    return Standing(
        matches=len(matches),
        games=len(games),
        win_rate=win_rate(shares),
        stones=sum(g.scores[side] - g.scores[1 - side] for g, side in games) / hands,
        lances={
            lance: sum(
                g.lances[lance][side] - g.lances[lance][1 - side] for g, side in games
            )
            / hands
            for lance in Lance
        },
        behaviour=_behaviour([game.play[side] for game, side in games]),
    )


def _behaviour(plays: Sequence[Play]) -> Behaviour:
    total = _total(plays, [f.name for f in fields(Play) if f.name != "lances"])
    rate = _rate(total)
    by_lance = {
        lance: _total(
            [play.lances[lance] for play in plays if lance in play.lances],
            [f.name for f in fields(LancePlay)],
        )
        for lance in Lance
    }
    return Behaviour(
        mus=rate("mus", "mus_turns"),
        bets=rate("bets", "bet_turns"),
        ordagos=rate("ordagos", "bet_turns"),
        bluffs=rate("bluffs", "bets"),
        accepts=rate("accepted", "answers"),
        seconds=total["seconds"] / total["decisions"],
        raises=rate("raises", "answers"),
        lances={
            lance: LanceBehaviour(
                bets=_rate(counts)("bets", "turns"),
                ordagos=_rate(counts)("ordagos", "turns"),
                raises=_rate(counts)("raises", "answers"),
            )
            for lance, counts in by_lance.items()
        },
    )


def _total(counts: Sequence[object], names: Sequence[str]) -> dict[str, float]:
    return {name: sum(getattr(count, name) for count in counts) for name in names}


def _rate(total: Mapping[str, float]) -> Callable[[str, str], float | None]:
    def rate(count: str, out_of: str) -> float | None:
        return total[count] / total[out_of] if total[out_of] else None

    return rate
