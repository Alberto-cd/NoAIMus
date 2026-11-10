"""Tournaments as JSON files.

A file holds the result of every game, which is all the metrics need. The games
themselves are not kept: they can be played again from the seeds.

Version 2 added the counts of each lance and of raises. A file of version 1 is
read with those counts at zero.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from noaimus.engine import Lance
from noaimus.runner.log import decode_config, encode_config
from noaimus.runner.provenance import provenance
from noaimus.runner.tournament import (
    GameResult,
    LancePlay,
    MatchResult,
    Pairing,
    Play,
    Tournament,
)

_VERSION = 2
# The versions that can still be read.
_READABLE = (1, 2)


def tournament_to_json(tournament: Tournament) -> str:
    return json.dumps(encode_tournament(tournament), ensure_ascii=False)


def tournament_from_json(text: str) -> Tournament:
    return decode_tournament(json.loads(text))


def encode_tournament(tournament: Tournament) -> dict[str, Any]:
    """The tournament as a JSON object."""
    return {
        "version": _VERSION,
        "config": encode_config(tournament.config),
        "seed": tournament.seed,
        "deals": tournament.deals,
        "best_of": tournament.best_of,
        "teams": list(tournament.teams),
        "pairings": [
            {
                "teams": list(pairing.teams),
                "matches": [
                    {
                        "swapped": match.swapped,
                        "winner": match.winner,
                        "games": [_encode(game) for game in match.games],
                    }
                    for match in pairing.matches
                ],
            }
            for pairing in tournament.pairings
        ],
    }


def decode_tournament(data: dict[str, Any]) -> Tournament:
    if data["version"] not in _READABLE:
        raise ValueError(f"unknown tournament version {data['version']}")
    return Tournament(
        config=decode_config(data["config"]),
        seed=data["seed"],
        deals=data["deals"],
        best_of=data["best_of"],
        teams=tuple(data["teams"]),
        pairings=tuple(
            Pairing(
                teams=_two(pairing["teams"]),
                matches=tuple(
                    MatchResult(
                        swapped=match["swapped"],
                        winner=match["winner"],
                        games=tuple(_decode(game) for game in match["games"]),
                    )
                    for match in pairing["matches"]
                ),
            )
            for pairing in data["pairings"]
        ),
    )


def save_tournament(tournament: Tournament, path: Path) -> None:
    """Save the tournament, with the code that played it."""
    data = {**encode_tournament(tournament), "code": provenance()}
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def load_tournament(path: Path) -> Tournament:
    return tournament_from_json(path.read_text(encoding="utf-8"))


def _encode(game: GameResult) -> dict[str, Any]:
    return {
        "seed": game.seed,
        "winner": game.winner,
        "scores": list(game.scores),
        "hands": game.hands,
        "lances": {lance.value: list(game.lances[lance]) for lance in Lance},
        "play": [_encode_play(play) for play in game.play],
    }


def _encode_play(play: Play) -> dict[str, Any]:
    data = asdict(play)
    data["lances"] = {
        lance.value: asdict(counts) for lance, counts in play.lances.items()
    }
    return data


def _decode_play(data: dict[str, Any]) -> Play:
    lances = {
        Lance(name): LancePlay(**counts)
        for name, counts in data.get("lances", {}).items()
    }
    return Play(**{**data, "lances": lances})


def _decode(data: dict[str, Any]) -> GameResult:
    first, second = data["play"]
    return GameResult(
        seed=data["seed"],
        winner=data["winner"],
        scores=_two(data["scores"]),
        hands=data["hands"],
        lances={Lance(name): _two(stones) for name, stones in data["lances"].items()},
        play=(_decode_play(first), _decode_play(second)),
    )


def _two[T](values: list[T]) -> tuple[T, T]:
    first, second = values
    return first, second
