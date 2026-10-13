"""Runner: plays games and tournaments, and logs results."""

from noaimus.runner.game import GameRecord, agent_seeds, play_game, play_out, replay
from noaimus.runner.log import from_json, load, save, to_json
from noaimus.runner.metrics import (
    Behaviour,
    Estimate,
    Standing,
    head_to_head,
    ratings,
    standings,
    win_rate,
)
from noaimus.runner.report import report
from noaimus.runner.results import (
    load_tournament,
    save_tournament,
    tournament_from_json,
    tournament_to_json,
)
from noaimus.runner.tournament import (
    GameResult,
    MatchResult,
    Pairing,
    Play,
    Team,
    Tournament,
    play_pairing,
    play_tournament,
)

__all__ = [
    "Behaviour",
    "Estimate",
    "GameRecord",
    "GameResult",
    "MatchResult",
    "Pairing",
    "Play",
    "Standing",
    "Team",
    "Tournament",
    "agent_seeds",
    "from_json",
    "head_to_head",
    "load",
    "load_tournament",
    "play_game",
    "play_out",
    "play_pairing",
    "play_tournament",
    "ratings",
    "replay",
    "report",
    "save",
    "save_tournament",
    "standings",
    "to_json",
    "tournament_from_json",
    "tournament_to_json",
    "win_rate",
]
