"""ppo-v3 (ppo-v2's recipe with `random` in the pool) against the agents of the
report, on the 200 deals of seed 7001, each deal twice, as runs/everyone.json.gz.

Run from the repository: uv run python analysis/scripts/ppo_v3_tournament.py
The checkpoint is runs/ppo-v3-1000000.pt unless PPO_V3 names another.
Saves runs/ppo-v3-tournament.json.gz and writes analysis/data/ppo_v3.dat, with
ppo-v2's results on the same deals from runs/everyone.json.gz beside.
"""

from pathlib import Path

from random_variants import agent

from noaimus.runner.metrics import head_to_head
from noaimus.runner.results import load_tournament, save_tournament
from noaimus.runner.tournament import Team, play_evaluation

SEED, DEALS = 7001, 200
OPPONENTS = [
    "tuned-expert",
    "expert",
    "cfr",
    "hand-strength",
    "random",
    "random-low",
    "ppo-v2",
]


def main() -> None:
    tournament = play_evaluation(
        Team("ppo-v3", agent("ppo-v3")),
        [Team(name, agent(name)) for name in OPPONENTS],
        deals=DEALS,
        seed=SEED,
    )
    save_tournament(tournament, Path("runs/ppo-v3-tournament.json.gz"))
    v3 = head_to_head(tournament)
    v2 = head_to_head(load_tournament(Path("runs/everyone.json.gz")))
    rows = ["oponente v3 v3_bajo v3_alto v2 v2_bajo v2_alto"]
    for name in OPPONENTS:
        a = v3[("ppo-v3", name)].win_rate
        b = v2[("ppo-v2", name)].win_rate if name != "ppo-v2" else None
        tail = f"{b.value:.3f} {b.low:.3f} {b.high:.3f}" if b else "nan nan nan"
        rows.append(f"{name} {a.value:.3f} {a.low:.3f} {a.high:.3f} {tail}")
    Path("analysis/data/ppo_v3.dat").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )
    print("\n".join(rows))


if __name__ == "__main__":
    main()
