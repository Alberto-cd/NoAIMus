"""Playing one game between four agents, and replaying it from its record."""

import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from noaimus.engine import Action, GameConfig
from noaimus.env import Agent, Environment, Observation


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
    game = play_out(agents, Environment(config, seed)).game
    assert game.winner is not None
    return GameRecord(
        config=game.config,
        seed=seed,
        agents=tuple(agent.name for agent in agents),
        actions=tuple(game.actions),
        scores=(game.scores[0], game.scores[1]),
        winner=game.winner,
    )


def agent_seeds(seed: int) -> tuple[int, ...]:
    """A seed for the agent at each seat of the game played from `seed`.

    The deals follow from the game's seed, so an agent must not be able to work
    it out from its own: the seeds are drawn from a stream of their own.
    """
    rng = random.Random(f"agents of game {seed}")
    return tuple(rng.randrange(2**32) for _ in range(4))


def play_out(
    agents: Sequence[Agent],
    environment: Environment,
    on_action: Callable[[Observation, Action, float], None] | None = None,
) -> Environment:
    """Play the game in the environment to the end, and return the environment.

    `on_action` is told what each agent was shown, what it chose and how many
    seconds it took to choose.
    """
    if len(agents) != 4:
        raise ValueError("a game takes four agents")
    if len({id(agent) for agent in agents}) != 4:
        # One instance at two seats would know two hands.
        raise ValueError("every seat takes an agent of its own")
    while (seat := environment.current_player) is not None:
        hands_over = len(environment.summaries)
        observation = environment.observation()
        started = time.perf_counter()
        action = agents[seat].act(observation)
        taken = time.perf_counter() - started
        environment.step(action)
        if on_action is not None:
            on_action(observation, action, taken)
        for summary in environment.summaries[hands_over:]:
            for agent in agents:
                agent.hand_ended(summary)
    return environment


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
