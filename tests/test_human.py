import io
from collections.abc import Callable
from pathlib import Path

import pytest

from helpers import STANDARD, discard, table
from noaimus.agents import HumanAgent, PassiveAgent, parse_action
from noaimus.engine import (
    Envido,
    GameConfig,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Quiero,
)
from noaimus.env import Agent
from noaimus.runner import load, play_game, replay
from noaimus.runner.cli import main


def answers(*lines: str) -> Callable[[str], str]:
    left = iter(lines)
    return lambda prompt: next(left)


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("mus", Mus()),
        ("No Mus", NoMus()),
        ("paso", Paso()),
        ("envido", Envido(2)),
        ("envido 5", Envido(5)),
        ("ordago", Ordago()),
        ("órdago", Ordago()),
        ("quiero", Quiero()),
        ("no quiero", NoQuiero()),
        ("", None),
        ("envido many", None),
        ("fold", None),
    ],
)
def test_actions_are_typed_by_name(text: str, action: object) -> None:
    assert parse_action(text, table(*STANDARD).observation()) == action


def test_a_discard_is_typed_as_the_cards_to_throw() -> None:
    environment = table(*STANDARD)
    for _ in range(4):
        environment.step(Mus())
    seen = environment.observation()
    assert parse_action("c 7", seen) == discard(environment.game, "C 7")
    assert parse_action("R R R", seen) is None
    assert parse_action("", seen) is None


def test_the_person_is_asked_again_until_the_answer_is_legal() -> None:
    environment = table(*STANDARD)
    shown: list[str] = []
    agent = HumanAgent(answers("what", "paso", "no mus"), shown.append)
    assert agent.act(environment.observation()) == NoMus()
    assert shown.count("That is not one of the options.") == 2


def test_the_person_is_shown_their_hand_and_what_the_others_did() -> None:
    environment = table(*STANDARD, mano=3)
    environment.step(NoMus())
    environment.step(Envido(2))
    shown: list[str] = []
    agent = HumanAgent(answers("quiero"), shown.append)
    assert agent.act(environment.observation()) == Quiero()
    text = "\n".join(shown)
    assert "Your hand: R R C 7" in text
    assert "opponent 3: no mus" in text
    assert "— grande —" in text
    assert "opponent 3: envido 2" in text
    assert "To answer: 2 stones from opponent 3" in text
    # No one else's cards are shown.
    assert "A A" not in text


def test_a_raise_is_shown_as_one() -> None:
    environment = table(*STANDARD, mano=3)
    environment.step(NoMus())
    environment.step(Envido(2))
    environment.step(Envido(3))
    shown: list[str] = []
    agent = HumanAgent(answers("quiero"), shown.append)
    agent.act(environment.observation())
    text = "\n".join(shown)
    assert "your partner: envido 2" in text
    assert "opponent 0: 3 más (to 5)" in text


def test_a_person_plays_a_whole_game() -> None:
    def ask(prompt: str) -> str:
        if prompt.startswith("mus"):
            return "no mus"
        return "paso" if prompt.startswith("paso") else "no quiero"

    shown: list[str] = []
    others = [PassiveAgent() for _ in range(3)]
    agents: list[Agent] = [HumanAgent(ask, shown.append), *others]
    record = play_game(agents, GameConfig(target=30), seed=1)
    assert shown[-1] in ("You win the game.", "You lose the game.")
    assert (shown[-1] == "You win the game.") == (record.winner == 0)


def test_the_play_command_saves_a_game_that_can_be_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One of the three lines is a legal answer to whatever is asked.
    monkeypatch.setattr("sys.stdin", io.StringIO("no mus\npaso\nno quiero\n" * 5000))
    log = tmp_path / "game.json"
    main(["play", "--seed", "1", "--target", "30", "--log", str(log)])
    record = load(log)
    assert record.seed == 1
    assert record.agents[0] == "HumanAgent"
    assert replay(record).game.winner == record.winner


def test_the_play_command_stops_when_the_input_ends(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    main(["play", "--seed", "1"])
    assert "Game abandoned." in capsys.readouterr().out
