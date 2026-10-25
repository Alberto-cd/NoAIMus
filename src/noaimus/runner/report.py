"""A tournament as text: the comparison tables."""

from collections.abc import Sequence

from noaimus.engine import Lance
from noaimus.runner.metrics import Estimate, head_to_head, ratings, standings
from noaimus.runner.tournament import Tournament


def report(tournament: Tournament) -> str:
    """The ranking, the head-to-head matrix, the lances and the way of playing."""
    config = tournament.config
    table, rated = standings(tournament), ratings(tournament)
    pairs = head_to_head(tournament)
    # Best first.
    teams = sorted(tournament.teams, key=lambda team: -rated[team].value)
    matches = 2 * tournament.deals
    played = "games"
    if tournament.best_of > 1:
        played = f"matches, each the best of {tournament.best_of} games"
    lines = [
        f"{config.kings.value} to {config.target}, seed {tournament.seed}. "
        f"Every two teams play {matches} {played}: {tournament.deals} deals, "
        "each played twice with the seats swapped.",
        "",
        "Ranking, with the win rate and stones per hand against all the others",
    ]
    lines += _table(
        ["", "rating", "95% interval", "win rate", "95% interval", "stones/hand"],
        [
            [
                team,
                f"{rated[team].value:.0f}",
                _interval(rated[team], ".0f"),
                f"{table[team].win_rate.value:.1%}",
                _interval(table[team].win_rate, ".1%"),
                f"{table[team].stones:+.2f}",
            ]
            for team in teams
        ],
    )
    lines += ["", "Head to head: how often the team on the left beats the one above"]
    lines += _table(
        ["", *teams],
        [
            [
                row,
                *(
                    "-"
                    if row == column
                    # Tournaments merged from separate pairings may leave
                    # some pairs unplayed.
                    else ""
                    if (row, column) not in pairs
                    else f"{pairs[row, column].win_rate.value:.1%}"
                    for column in teams
                ),
            ]
            for row in teams
        ],
    )
    lines += ["", "Stones per hand in each lance, won minus lost"]
    lines += _table(
        ["", *(lance.value for lance in Lance)],
        [
            [team, *(f"{table[team].lances[lance]:+.2f}" for lance in Lance)]
            for team in teams
        ],
    )
    lines += [
        "",
        "How each team plays: how often it says mus, bets when it may, bets with an "
        "órdago,",
        "bluffs when it bets and accepts a bet, and how long it takes to choose",
    ]
    lines += _table(
        ["", "mus", "bets", "órdagos", "bluffs", "accepts", "ms/action"],
        [
            [
                team,
                *(
                    "-" if rate is None else f"{rate:.1%}"
                    for rate in (
                        table[team].behaviour.mus,
                        table[team].behaviour.bets,
                        table[team].behaviour.ordagos,
                        table[team].behaviour.bluffs,
                        table[team].behaviour.accepts,
                    )
                ),
                f"{1000 * table[team].behaviour.seconds:.3f}",
            ]
            for team in teams
        ],
    )
    return "\n".join(lines)


def _interval(estimate: Estimate, spec: str) -> str:
    return f"{estimate.low:{spec}} to {estimate.high:{spec}}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """The rows in columns: the first to the left, the others to the right."""
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    return [
        "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in (header, *rows)
    ]
