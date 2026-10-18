"""The expert in the Rust core plays as `ExpertAgent` does."""

from dataclasses import astuple

from hypothesis import given, settings
from hypothesis import strategies as st

from noaimus._core import RawExpert
from noaimus.agents import EXPERT_RANGES, TUNED_EXPERT, ExpertAgent, ExpertParameters
from noaimus.core import FastGame, encode, seed_key
from noaimus.engine import GameConfig, Kings
from noaimus.env import Environment


def _same_game(parameters: ExpertParameters, config: GameConfig, seed: int) -> int:
    """Play one game both ways, checking every decision; the number of decisions."""
    env = Environment(config, seed)
    fast = FastGame(config, seed)
    python = [ExpertAgent(parameters, seed + seat) for seat in range(4)]
    rust = [
        RawExpert(list(astuple(parameters)), seed_key(seed + seat)) for seat in range(4)
    ]
    decisions = 0
    while env.current_player is not None:
        seat = env.current_player
        action = python[seat].act(env.observation())
        assert rust[seat].act(fast.raw) == encode(action), (decisions, action)
        env.step(action)
        fast.step(action)
        decisions += 1
    return decisions


def test_the_default_and_the_tuned_expert_play_the_same_games() -> None:
    for parameters in (ExpertParameters(), TUNED_EXPERT):
        for seed in range(15):
            for kings in Kings:
                assert _same_game(parameters, GameConfig(kings=kings), seed) > 0


parameters = st.builds(
    ExpertParameters,
    **{
        name: st.floats(low, high, allow_nan=False)
        for name, (low, high) in EXPERT_RANGES.items()
    },
)


@settings(max_examples=60, deadline=None)
@given(parameters=parameters, seed=st.integers(0, 2**31), kings=st.sampled_from(Kings))
def test_any_parameters_play_the_same_games(
    parameters: ExpertParameters, seed: int, kings: Kings
) -> None:
    _same_game(parameters, GameConfig(kings=kings, target=30), seed)
