"""The typical observation, which attributions are measured from.

See "Explanations" in docs/STRATEGIES.md. It is computed here, where games can be
played, and kept in `noaimus/agents/data/typical.npy`, since agents may not play
games of their own. `uv run python -m noaimus.runner.typical` writes it again.
"""

import random

import numpy as np
import numpy.typing as npt

from noaimus.agents import TUNED_EXPERT, ExpertAgent
from noaimus.agents.attribution import TYPICAL
from noaimus.engine import GameConfig
from noaimus.env import Environment, encode


def typical_observation(games: int = 40) -> npt.NDArray[np.float32]:
    """The mean encoded observation, over every decision with a choice in
    `games` games between tuned experts, with the default rules."""
    rng = random.Random(0)
    encoded = []
    for seed in range(games):
        agents = [ExpertAgent(TUNED_EXPERT, rng.randrange(2**32)) for _ in range(4)]
        environment = Environment(GameConfig(), seed)
        while (seat := environment.current_player) is not None:
            seen = environment.observation()
            if len(seen.legal_actions) > 1:
                encoded.append(encode(seen))
            environment.step(agents[seat].act(seen))
    mean: npt.NDArray[np.float32] = np.mean(encoded, axis=0, dtype=np.float32)
    return mean


if __name__ == "__main__":
    np.save(TYPICAL, typical_observation())
    print(f"Written to {TYPICAL}.")
