"""Playing one game between four agents, and replaying it from its record."""

from collections.abc import Sequence
from dataclasses import dataclass

from noaimus.engine import Action, GameConfig
from noaimus.env import Agent, Environment


@dataclass(frozen=True, slots=True)
class GameRecord:
    """Everything needed to replay a game exactly: its seed and its actions."""

    config: GameConfig
    seed: int
    # The agents' names, by seat.
    agents: tuple[str, ...]
    actions: tuple[tuple[int, Action], ...]
    scores: tuple[int, int]
    winner: int


def play_game(
    agents: Sequence[Agent], config: GameConfig | None = None, *, seed: int
) -> GameRecord:
    """Play a game to the end. `agents[i]` plays seat i."""
    if len(agents) != 4:
        raise ValueError("a game takes four agents")
    environment = Environment(config, seed)
    game = environment.game
    while (seat := environment.current_player) is not None:
        hands_over = len(environment.summaries)
        environment.step(agents[seat].act(environment.observation()))
        for summary in environment.summaries[hands_over:]:
            for agent in agents:
                agent.hand_ended(summary)
    assert game.winner is not None
    return GameRecord(
        config=game.config,
        seed=seed,
        agents=tuple(agent.name for agent in agents),
        actions=tuple(game.actions),
        scores=(game.scores[0], game.scores[1]),
        winner=game.winner,
    )


def replay(record: GameRecord) -> Environment:
    """Play the recorded actions again and return the finished game.

    Raises ValueError if the record does not describe a game that ends as it says.
    """
    environment = Environment(record.config, record.seed)
    game = environment.game
    for seat, action in record.actions:
        if environment.current_player != seat:
            raise ValueError(f"the record has seat {seat} acting out of turn")
        environment.step(action)
    if game.winner != record.winner or tuple(game.scores) != record.scores:
        raise ValueError("the record does not end with the result it states")
    return environment
