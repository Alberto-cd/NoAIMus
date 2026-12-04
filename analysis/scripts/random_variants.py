"""Why ppo-v2 loses to `random` but beats `random-low`: how often the opponent
bets, or how much.

`random` bets in almost every turn and mostly big (each bet size is an action of
its own); `random-low` bets half the time, and small. The variants below cross
the two: betting half the time or almost always (0.5 / 0.95, raises included),
small (each stone more makes a bet e^-0.5 times as likely) or any size alike.

ppo-v2 plays each variant, and `random` itself, on the 200 deals of seed 7001,
each deal twice (400 games per pairing), as in runs/everyone.json.gz.

Run from the repository: uv run python analysis/scripts/random_variants.py
Saves runs/random-variants.json.gz and writes analysis/data/random_variants.dat.
"""

import os
import sys
from pathlib import Path

from noaimus.agents import AGENTS, NeuralAgent
from noaimus.agents.baselines import RandomAgent, exponential, uniform
from noaimus.agents.neural import Network
from noaimus.runner.metrics import head_to_head
from noaimus.runner.results import save_tournament
from noaimus.runner.tournament import Team, play_evaluation

SEED, DEALS = 7001, 200
CANDIDATE = sys.argv[1] if len(sys.argv) > 1 else "ppo-v2"
SAVE = Path(f"runs/random-variants-{CANDIDATE}.json.gz")
OUT = Path(f"analysis/data/random_variants_{CANDIDATE}.dat")


def agent(name: str):
    """An agent by name; ppo-v3, not checked in yet, from its checkpoint."""
    if name != "ppo-v3":
        return AGENTS[name]
    network = Network.load(Path(os.environ.get("PPO_V3", "runs/ppo-v3-1000000.pt")))
    return lambda seed: NeuralAgent(network, seed)


def variant(name: str, rate: float, bet: float) -> Team:
    return Team(name, lambda seed: RandomAgent(seed, exponential(rate=rate, bet=bet)))


OPPONENTS = [
    # name, how often it bets, how big
    (variant("poco-pequeño", 0.5, 0.5), "0.5", "pequeña"),
    (variant("poco-grande", 0.0, 0.5), "0.5", "cualquiera"),
    (variant("mucho-pequeño", 0.5, 0.95), "0.95", "pequeña"),
    (variant("mucho-grande", 0.0, 0.95), "0.95", "cualquiera"),
    (Team("random", lambda seed: RandomAgent(seed, uniform)), "uniforme", "cualquiera"),
]


def main() -> None:
    candidate = Team(CANDIDATE, agent(CANDIDATE))
    tournament = play_evaluation(
        candidate, [team for team, _, _ in OPPONENTS], deals=DEALS, seed=SEED
    )
    save_tournament(tournament, SAVE)
    h = head_to_head(tournament)
    rows = [
        "oponente frecuencia tamaño gana bajo alto piedras "
        "ap_rival ac_rival ac_ppo ap_ppo"
    ]
    for team, freq, size in OPPONENTS:
        me, them = h[(CANDIDATE, team.name)], h[(team.name, CANDIDATE)]
        w = me.win_rate
        rows.append(
            f"{team.name} {freq} {size} {w.value:.3f} {w.low:.3f} {w.high:.3f} "
            f"{me.stones:+.2f} {them.behaviour.bets:.3f} {them.behaviour.accepts:.3f} "
            f"{me.behaviour.accepts:.3f} {me.behaviour.bets:.3f}"
        )
    OUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
