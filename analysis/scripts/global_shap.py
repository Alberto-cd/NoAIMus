"""Global explanations of ppo-v2 for the report.

1. Mean |Shapley| by group of features over the 993 decisions of the checks.
2. Facing a bet: the Shapley values of the log-odds of `quiero`, for ppo-v1 and
   ppo-v2, on the same decisions, and how the chance of accepting changes with
   the hand's strength in the lance.

Run from the repository: uv run python analysis/scripts/global_shap.py
Writes analysis/data/*.dat for pgfplots.
"""

import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from noaimus.agents import AGENTS, TUNED_EXPERT, ExpertAgent, NeuralAgent
from noaimus.agents.attribution import shapley
from noaimus.agents.neural import Network
from noaimus.engine import GameConfig
from noaimus.env import ACTIONS, FEATURES, Environment, encode, legal_mask
from noaimus.runner.checks import chosen, decisions

OUT = Path("analysis/data")
OUT.mkdir(parents=True, exist_ok=True)
QUIERO = ACTIONS.index("quiero")
LANCES = ("grande", "chica", "pares", "juego", "punto")


def group(name: str) -> str:
    head = name.split(":")[0]
    if head in LANCES:
        return "historial"
    return {
        "rules": "reglas",
        "seat": "posición",
        "score": "marcador",
        "phase": "fase",
        "hand": "mano",
        "strength": "fuerza",
        "thrown": "descartes",
        "mus": "mus",
        "declared": "declaraciones",
        "bet": "apuesta",
    }[head]


def global_importance() -> None:
    v2 = AGENTS["ppo-v2"](0).network
    seen = decisions(v2, games=20)
    totals: dict[str, float] = defaultdict(float)
    per_feature = np.zeros(len(FEATURES))
    for observation in seen:
        values = shapley(
            v2, encode(observation), legal_mask(observation), chosen(v2, observation)
        )
        per_feature += np.abs(values)
        for name, value in zip(FEATURES, values, strict=True):
            totals[group(name)] += abs(value)
    n = len(seen)
    with open(OUT / "groups.dat", "w") as f:
        f.write("group value\n")
        for name, value in sorted(totals.items(), key=lambda kv: kv[1]):
            f.write(f"{{{name}}} {value / n:.4f}\n")
    # What the figure draws: the groups without the rules, which never move.
    with open(OUT / "groups_plot.dat", "w") as f:
        f.write("group value\n")
        for name, value in sorted(totals.items(), key=lambda kv: kv[1]):
            if name != "reglas":
                f.write(f"{name} {value / n:.4f}\n")
    top = np.argsort(-per_feature)[:12]
    with open(OUT / "top_features.dat", "w") as f:
        f.write("feature value\n")
        for i in reversed(top):
            f.write(f"{{{FEATURES[i]}}} {per_feature[i] / n:.4f}\n")
    print(n, "decisions")


def facing_bets(games: int = 200, seed: int = 1) -> None:
    """Decisions where quiero is legal, played by ppo-v2 against tuned experts."""
    networks = {name: AGENTS[name](0).network for name in ("ppo-v1", "ppo-v2")}
    # ppo-v3 is not checked in yet: from its checkpoint, if it is there.
    v3 = Path(os.environ.get("PPO_V3", "runs/ppo-v3-1000000.pt"))
    if v3.exists():
        networks["ppo-v3"] = Network.load(v3)
    rng = random.Random(seed)
    seen = []
    for game in range(games):
        pair = game % 2
        agents = [
            NeuralAgent(networks["ppo-v2"], rng.randrange(2**32))
            if s % 2 == pair
            else ExpertAgent(TUNED_EXPERT, rng.randrange(2**32))
            for s in range(4)
        ]
        env = Environment(GameConfig(), rng.randrange(2**32))
        while (s := env.current_player) is not None:
            o = env.observation()
            if s % 2 == pair and legal_mask(o)[QUIERO]:
                seen.append(o)
            env.step(agents[s].act(o))
    print(len(seen), "decisions facing a bet")
    index = {n: i for i, n in enumerate(FEATURES)}
    rows = {name: [] for name in networks}
    for o in seen:
        x = encode(o)
        mask = legal_mask(o)
        lance = next(name for name in LANCES if x[index[f"phase: {name}"]] > 0)
        strength = float(x[index[f"strength: {lance}"]])
        for name, net in networks.items():
            with torch.no_grad():
                log_p, _ = net(torch.from_numpy(x)[None], torch.from_numpy(mask)[None])
            p = float(log_p[0, QUIERO].exp())
            phi = shapley(net, x, mask, QUIERO)
            by_group: dict[str, float] = defaultdict(float)
            for n, v in zip(FEATURES, phi, strict=True):
                by_group[group(n)] += v
            own = phi[index[f"strength: {lance}"]]
            rows[name].append((strength, p, own, by_group))
    for name, data in rows.items():
        s = np.array([r[0] for r in data])
        p = np.array([r[1] for r in data])
        own = np.array([r[2] for r in data])
        print(name, "mean P(quiero)", p.mean().round(3))
        # Accept probability by strength band.
        with open(OUT / f"accept_{name}.dat", "w") as f:
            f.write("strength p n\n")
            for lo in np.arange(0, 1, 0.1):
                sel = (s >= lo) & (s < lo + 0.1 + (lo >= 0.9) * 1e-9)
                if sel.sum() >= 5:
                    f.write(f"{lo + 0.05:.2f} {p[sel].mean():.3f} {sel.sum()}\n")
        with open(OUT / f"dependence_{name}.dat", "w") as f:
            f.write("strength phi\n")
            for a, b in zip(s, own, strict=True):
                f.write(f"{a:.3f} {b:.3f}\n")
        groups = sorted({g for r in data for g in r[3]})
        with open(OUT / f"bet_groups_{name}.dat", "w") as f:
            f.write("group meanabs mean\n")
            for g in groups:
                v = np.array([r[3].get(g, 0.0) for r in data])
                f.write(f"{{{g}}} {np.abs(v).mean():.4f} {v.mean():.4f}\n")
                print(f"  {g:14s} |phi| {np.abs(v).mean():.3f}  phi {v.mean():+.3f}")
        print("  own strength |phi|", np.abs(own).mean().round(3))


def fold_curves(
    games: int = 200, seed: int = 1, opponent: str = "tuned-expert"
) -> None:
    """P(no quiero) by strength in the lance, same decisions as facing_bets.

    Against another opponent than the tuned expert, the files are named after it.
    """
    networks = {name: AGENTS[name](0).network for name in ("ppo-v1", "ppo-v2")}
    # ppo-v3 is not checked in yet: from its checkpoint, if it is there.
    v3 = Path(os.environ.get("PPO_V3", "runs/ppo-v3-1000000.pt"))
    if v3.exists():
        networks["ppo-v3"] = Network.load(v3)
    no = ACTIONS.index("no quiero")
    rng = random.Random(seed)
    index = {n: i for i, n in enumerate(FEATURES)}
    rows = {name: [] for name in networks}
    for game in range(games):
        pair = game % 2
        agents = [
            NeuralAgent(networks["ppo-v2"], rng.randrange(2**32))
            if s % 2 == pair
            else AGENTS[opponent](rng.randrange(2**32))
            for s in range(4)
        ]
        env = Environment(GameConfig(), rng.randrange(2**32))
        while (s := env.current_player) is not None:
            o = env.observation()
            if s % 2 == pair and legal_mask(o)[QUIERO]:
                x, mask = encode(o), legal_mask(o)
                lance = next(name for name in LANCES if x[index[f"phase: {name}"]] > 0)
                for name, net in networks.items():
                    with torch.no_grad():
                        lp, _ = net(
                            torch.from_numpy(x)[None], torch.from_numpy(mask)[None]
                        )
                    rows[name].append(
                        (
                            float(x[index[f"strength: {lance}"]]),
                            1 - float(lp[0, no].exp()),
                        )
                    )
            env.step(agents[s].act(o))
    for name, data in rows.items():
        s = np.array([r[0] for r in data])
        p = np.array([r[1] for r in data])
        print(name, "mean P(not fold)", p.mean().round(3))
        suffix = "" if opponent == "tuned-expert" else f"_vs_{opponent}"
        with open(OUT / f"accept_{name}{suffix}.dat", "w") as f:
            f.write("strength p n\n")
            for k in range(10):
                lo = k / 10
                sel = (s >= lo) & ((s < lo + 0.1) if k < 9 else (s <= 1))
                f.write(f"{lo + 0.05:.2f} {p[sel].mean():.3f} {sel.sum()}\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["fold"]:
        fold_curves(opponent=sys.argv[2] if len(sys.argv) > 2 else "tuned-expert")
        sys.exit()
    global_importance()
    facing_bets()
    fold_curves()
