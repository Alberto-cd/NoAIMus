"""Game records as JSON files.

See "Logging and replay" in docs/ENVIRONMENT.md.
"""

import json
from pathlib import Path
from typing import Any

from noaimus.engine import (
    Action,
    Card,
    Discard,
    Envido,
    GameConfig,
    Kings,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Quiero,
    Suit,
)
from noaimus.runner.game import GameRecord

_VERSION = 1

_NAMES: dict[str, Action] = {
    "mus": Mus(),
    "no mus": NoMus(),
    "paso": Paso(),
    "ordago": Ordago(),
    "quiero": Quiero(),
    "no quiero": NoQuiero(),
}


def _encode(action: Action) -> dict[str, Any]:
    match action:
        case Envido(stones):
            return {"action": "envido", "stones": stones}
        case Discard(cards):
            # Sorted so that the same game always gives the same file.
            thrown = sorted((card.suit.value, card.number) for card in cards)
            return {"action": "discard", "cards": [[n, suit] for suit, n in thrown]}
        case _:
            return {"action": next(k for k, v in _NAMES.items() if v == action)}


def _decode(data: dict[str, Any]) -> Action:
    match data["action"]:
        case "envido":
            return Envido(data["stones"])
        case "discard":
            cards = (Card(number, Suit(suit)) for number, suit in data["cards"])
            return Discard(frozenset(cards))
        case name:
            return _NAMES[name]


def to_json(record: GameRecord) -> str:
    config = record.config
    data = {
        "version": _VERSION,
        "config": {
            "kings": config.kings.value,
            "target": config.target,
            "starting_score": list(config.starting_score),
            "starting_mano": config.starting_mano,
        },
        "seed": record.seed,
        "agents": list(record.agents),
        "actions": [{"seat": seat, **_encode(a)} for seat, a in record.actions],
        "scores": list(record.scores),
        "winner": record.winner,
    }
    return json.dumps(data, ensure_ascii=False)


def from_json(text: str) -> GameRecord:
    data = json.loads(text)
    if data["version"] != _VERSION:
        raise ValueError(f"unknown record version {data['version']}")
    config = data["config"]
    first, second = data["scores"]
    start_first, start_second = config["starting_score"]
    return GameRecord(
        config=GameConfig(
            kings=Kings(config["kings"]),
            target=config["target"],
            starting_score=(start_first, start_second),
            starting_mano=config["starting_mano"],
        ),
        seed=data["seed"],
        agents=tuple(data["agents"]),
        actions=tuple((a["seat"], _decode(a)) for a in data["actions"]),
        scores=(first, second),
        winner=data["winner"],
    )


def save(record: GameRecord, path: Path) -> None:
    path.write_text(to_json(record) + "\n", encoding="utf-8")


def load(path: Path) -> GameRecord:
    return from_json(path.read_text(encoding="utf-8"))
