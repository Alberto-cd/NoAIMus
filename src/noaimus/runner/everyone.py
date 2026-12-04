"""Everyone against everyone: one round-robin of many agents, built from the
pairings already played on the same deals and the ones still missing.

The deals of a tournament follow from its seed and how many there are, so every
saved tournament played from seed 7001 on 200 deals played the same ones, and
its pairings can be put in one tournament with any others played on them.

`python -m noaimus.runner.everyone` plays the pairings of `EVERYONE` that no
saved tournament has, in `--workers` processes, and merges them all into
`runs/everyone.json.gz`. Each pairing is saved to `runs/.everyone/` as it ends, so
a stopped run picks up where it left off. Progress goes to
`runs/everyone-status.txt`.
"""

import argparse
import json
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

from noaimus.engine import GameConfig
from noaimus.runner.results import decode_tournament, read_text, save_tournament
from noaimus.runner.tournament import (
    Pairing,
    Team,
    Tournament,
    deal_seeds,
    play_pairing,
)

SEED = 7001
DEALS = 200
RUNS = Path("runs")
PARTS = RUNS / ".everyone"
RESULT = RUNS / "everyone.json.gz"
STATUS = RUNS / "everyone-status.txt"

# Every agent, in the order they joined: the pairings of an agent are played
# before those of the agents after it, so a run stopped early has the first
# ones complete.
EVERYONE = (
    "random",
    "random-low",
    "passive",
    "hand-strength",
    "expert",
    "tuned-expert",
    "cfr",
    "cfr-rnr",
    "cfr-full",
    "ppo-v1",
    "ppo-v2",
    "determinised",
    "determinised-game",
    "determinised-chance",
    "determinised-cfr",
    "ismcts",
    "ismcts-game",
    "ismcts-chance",
    "ismcts-cfr",
    # Added after the first 19 had all met.
    "run1-stones",
    "run2-pool",
    "run3-self",
    "cfr-v1",
    "determinised-chance-20",
    "ismcts-chance-unanchored",
    "ismcts-unanchored",
    "determinised-uniform",
    "determinised-weighed",
    # Added after ppo-v3 was trained.
    "ppo-v3",
)

# Names under which the same agent was saved: `cfr` plays the policy `cfr-v2`,
# and `tuned-expert` the parameters of tuning run 4, rounded.
ALIASES = {"cfr-v2": "cfr", "run4-mixed": "tuned-expert"}

# The agents that search, which take far longer a game than the others.
SEARCHERS = ("determinised", "ismcts")


def _name(team: str) -> str:
    return ALIASES.get(team, team)


def found(paths: Iterable[Path]) -> dict[frozenset[str], Pairing]:
    """The pairings of the tournaments at `paths` played from `SEED` on
    `DEALS` single-game deals of the usual rules, by their two teams."""
    pairings: dict[frozenset[str], Pairing] = {}
    for path in paths:
        try:
            data = json.loads(read_text(path))
            if not isinstance(data, dict) or "pairings" not in data:
                continue
            tournament = decode_tournament(data)
        except (OSError, EOFError, UnicodeDecodeError, KeyError, TypeError, ValueError):
            continue
        same = (
            tournament.seed == SEED
            and tournament.deals == DEALS
            and tournament.best_of == 1
            and tournament.config == GameConfig()
        )
        if not same:
            continue
        for pairing in tournament.pairings:
            teams = (_name(pairing.teams[0]), _name(pairing.teams[1]))
            pairings.setdefault(frozenset(teams), Pairing(teams, pairing.matches))
    return pairings


def saved(root: Path) -> list[Path]:
    """Every saved tournament below `root`, gzipped or not: the round-robin
    itself, so that its pairings need not be played again, then the rest,
    the parts in `PARTS` among them."""
    rest = sorted(
        p for p in root.rglob("*.json*") if p.name.endswith((".json", ".json.gz"))
    )
    first = [p for p in rest if p.name == RESULT.name and p.parent == root]
    return first + [p for p in rest if p not in first]


def _cost(pair: tuple[str, str]) -> int:
    return sum(name.startswith(SEARCHERS) for name in pair)


def _play(pair: tuple[str, str]) -> tuple[str, str]:
    """Play one pairing and save it to `PARTS`."""
    import torch

    from noaimus.agents import AGENTS

    # Each process plays one game at a time; more threads would only contend.
    torch.set_num_threads(1)
    first, second = pair
    pairing = play_pairing(
        Team(first, AGENTS[first]),
        Team(second, AGENTS[second]),
        seeds=deal_seeds(DEALS, SEED),
    )
    part = Tournament(GameConfig(), SEED, DEALS, 1, pair, (pairing,))
    save_tournament(part, PARTS / f"{first}--{second}.json")
    return pair


def merged(
    agents: tuple[str, ...], pairings: dict[frozenset[str], Pairing]
) -> Tournament:
    """One tournament of `agents` from those of their pairings there are: with
    some missing, a round-robin with gaps, which the ratings still fit."""
    chosen = tuple(
        pairings[frozenset(pair)]
        for pair in combinations(agents, 2)
        if frozenset(pair) in pairings
    )
    playing = tuple(a for a in agents if any(a in p.teams for p in chosen))
    return Tournament(GameConfig(), SEED, DEALS, 1, playing, chosen)


def _log(message: str) -> None:
    with STATUS.open("a", encoding="utf-8") as file:
        file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")


def _merge(agents: tuple[str, ...]) -> None:
    tournament = merged(agents, found(saved(RUNS)))
    save_tournament(tournament, RESULT)
    total = len(agents) * (len(agents) - 1) // 2
    _log(f"saved {RESULT}: {len(tournament.pairings)} of {total} pairings")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--merge",
        action="store_true",
        help="only merge the pairings played so far into the tournament",
    )
    args = parser.parse_args(argv)
    if args.merge:
        _merge(EVERYONE)
        return
    PARTS.mkdir(parents=True, exist_ok=True)
    # The pairings saved in PARTS are found with the rest, so a run picks up
    # where one stopped.
    have = found(saved(RUNS))
    missing = [
        pair for pair in combinations(EVERYONE, 2) if frozenset(pair) not in have
    ]
    # By the agent that joined last, then the longest first, so that the last
    # ones of each agent to finish are short.
    order = {name: i for i, name in enumerate(EVERYONE)}
    missing.sort(key=lambda pair: (max(order[name] for name in pair), -_cost(pair)))
    _log(f"{len(have)} pairings found, {len(missing)} to play")
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_play, pair) for pair in missing]
        for done, future in enumerate(as_completed(futures), 1):
            first, second = future.result()
            _log(f"{done}/{len(missing)}  {first} against {second}")
    _merge(EVERYONE)


if __name__ == "__main__":
    main()
