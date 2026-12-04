"""The same seed plays the same games, on any machine.

`data/reproduce.json` is a small tournament saved on the machine the project's
results were found on. Playing it again must give the very same games, move for
move, wherever the tests run; only the time each decision took may differ. A
change that means to alter how an agent plays saves it again with:

    uv run python tests/test_reproduce.py
"""

import json
from pathlib import Path
from typing import Any

from noaimus.agents import AGENTS
from noaimus.runner import Team, play_tournament, save_tournament, tournament_to_json
from noaimus.runner.tournament import Tournament

SAVED = Path(__file__).parent / "data" / "reproduce.json"
# One agent of each kind that plays fast and by its seed alone: the searches,
# which stop after a time, play differently on a slower machine.
AGENTS_PLAYED = ("random", "hand-strength", "expert", "tuned-expert", "cfr", "ppo-v2")
DEALS = 3
SEED = 2026


def _played() -> Tournament:
    teams = [Team(name, AGENTS[name]) for name in AGENTS_PLAYED]
    return play_tournament(teams, deals=DEALS, seed=SEED)


def _without_timings(data: Any) -> Any:
    """The tournament without the times its decisions took, and the code that
    saved it."""
    if isinstance(data, dict):
        return {
            k: _without_timings(v)
            for k, v in data.items()
            if k not in ("seconds", "code")
        }
    if isinstance(data, list):
        return [_without_timings(v) for v in data]
    return data


def test_a_saved_tournament_plays_again_the_same() -> None:
    played = _without_timings(json.loads(tournament_to_json(_played())))
    saved = _without_timings(json.loads(SAVED.read_text(encoding="utf-8")))
    assert played == saved


if __name__ == "__main__":
    save_tournament(_played(), SAVED)
    print(f"Saved {SAVED}.")
