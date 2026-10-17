import io
from dataclasses import replace
from pathlib import Path

import pytest

from noaimus.agents import ExpertAgent, HandStrengthAgent, PassiveAgent, RandomAgent
from noaimus.engine import Action, GameConfig, Kings, Paso
from noaimus.env import Agent, HandSummary, Observation
from noaimus.runner import (
    GameRecord,
    from_json,
    load,
    play_game,
    replay,
    save,
    to_json,
)
from noaimus.runner.cli import main


class Watcher(RandomAgent):
    """A random agent that keeps what it was shown."""

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.observations: list[Observation] = []
        self.summaries: list[HandSummary] = []

    def act(self, observation: Observation) -> Action:
        self.observations.append(observation)
        return super().act(observation)

    def hand_ended(self, summary: HandSummary) -> None:
        self.summaries.append(summary)


def mixed_game(seed: int = 3, config: GameConfig | None = None) -> GameRecord:
    agents: list[Agent] = [
        HandStrengthAgent(),
        RandomAgent(seed),
        PassiveAgent(),
        HandStrengthAgent(),
    ]
    return play_game(agents, config, seed=seed)


def test_four_agents_play_a_full_game() -> None:
    record = mixed_game()
    assert record.agents == (
        "HandStrengthAgent",
        "RandomAgent(uniform)",
        "PassiveAgent",
        "HandStrengthAgent",
    )
    assert record.scores[record.winner] == 40
    assert record.scores[1 - record.winner] < 40


def test_a_game_takes_four_agents() -> None:
    with pytest.raises(ValueError):
        play_game([PassiveAgent()] * 3, seed=0)


def test_one_agent_cannot_play_two_seats() -> None:
    # Partners are separate players: one instance at both seats would see both
    # hands.
    partner = PassiveAgent()
    with pytest.raises(ValueError):
        play_game([partner, PassiveAgent(), partner, PassiveAgent()], seed=0)


def test_each_agent_is_asked_only_on_its_own_turn() -> None:
    watchers = [Watcher(seat) for seat in range(4)]
    record = play_game(watchers, seed=2)
    for seat, watcher in enumerate(watchers):
        assert all(seen.seat == seat for seen in watcher.observations)
    assert sum(len(w.observations) for w in watchers) == len(record.actions)


def test_every_agent_is_told_how_each_hand_ended() -> None:
    watchers = [Watcher(seat) for seat in range(4)]
    record = play_game(watchers, GameConfig(target=30), seed=4)
    summaries = watchers[0].summaries
    assert all(watcher.summaries == summaries for watcher in watchers)
    assert [s.hand_number for s in summaries] == list(range(len(summaries)))
    assert summaries[-1].winner == record.winner
    assert summaries[-1].scores == record.scores


def test_a_game_is_replayed_from_its_record() -> None:
    record = mixed_game()
    game = replay(record).game
    assert tuple(game.actions) == record.actions
    assert tuple(game.scores) == record.scores
    assert game.winner == record.winner


def test_a_record_survives_being_written_as_json() -> None:
    config = GameConfig(
        kings=Kings.FOUR, target=30, starting_score=(3, 7), starting_mano=2
    )
    for seed in range(5):
        record = mixed_game(seed, config)
        assert from_json(to_json(record)) == record
        assert to_json(from_json(to_json(record))) == to_json(record)


def test_a_record_is_saved_and_loaded(tmp_path: Path) -> None:
    record = mixed_game()
    save(record, tmp_path / "game.json")
    assert load(tmp_path / "game.json") == record


def test_a_record_with_the_wrong_result_is_refused() -> None:
    record = mixed_game()
    with pytest.raises(ValueError):
        replay(replace(record, winner=1 - record.winner))


def test_a_record_with_an_action_out_of_turn_is_refused() -> None:
    record = mixed_game()
    seat, _ = record.actions[0]
    actions = (((seat + 1) % 4, Paso()), *record.actions[1:])
    with pytest.raises(ValueError):
        replay(replace(record, actions=actions))


def test_a_record_of_an_unknown_version_is_refused() -> None:
    text = to_json(mixed_game()).replace('"version": 1', '"version": 2')
    with pytest.raises(ValueError):
        from_json(text)


def test_the_replay_command_shows_the_game(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = mixed_game()
    save(record, tmp_path / "game.json")
    main(["replay", str(tmp_path / "game.json")])
    shown = capsys.readouterr().out
    assert "Hand 1, mano: seat" in shown
    assert f"Pair {record.winner} wins" in shown


def test_the_watch_command_stops_after_every_decision(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two decisions are asked for one at a time, and then the game is left.
    monkeypatch.setattr("sys.stdin", io.StringIO("\n\nq\n"))
    main(["watch", "--seed", "1"])
    shown = capsys.readouterr().out
    assert "seat 0: expert, seat 1: expert" in shown
    assert shown.count("] ") == 3
    assert "Game abandoned." in shown


def test_the_watch_command_plays_on_to_the_end_of_the_hand(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("h\nq\n"))
    main(["watch", "--seed", "1"])
    shown = capsys.readouterr().out
    assert "Score" in shown
    assert "Hand 2" not in shown


def test_the_watch_command_plays_the_game_that_its_seed_gives(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("g\n"))
    main(["watch", "--agents", "expert", "passive", "--seed", "1", "--target", "30"])
    shown = capsys.readouterr().out
    assert "seat 0: expert, seat 1: passive, seat 2: expert" in shown
    agents: list[Agent] = [ExpertAgent(), PassiveAgent(), ExpertAgent(), PassiveAgent()]
    record = play_game(agents, GameConfig(target=30), seed=1)
    assert f"Pair {record.winner} wins {record.scores[0]}-{record.scores[1]}." in shown


def test_no_more_than_two_agents_are_watched() -> None:
    with pytest.raises(SystemExit):
        main(["watch", "--agents", "expert", "passive", "random"])
