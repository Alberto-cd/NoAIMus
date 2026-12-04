"""Facing a bet, with the mean of the facing-bet decisions as the baseline.

Shapley values of log-odds(no quiero) for ppo-v1 and ppo-v2, grouped, and the
dependence of the own-strength value on the strength. Run from the repository.
"""

import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from noaimus.agents import AGENTS, TUNED_EXPERT, ExpertAgent, NeuralAgent
from noaimus.agents.attribution import shapley
from noaimus.engine import GameConfig
from noaimus.env import ACTIONS, FEATURES, Environment, encode, legal_mask

sys.path.insert(0, "analysis/scripts")
from global_shap import LANCES, QUIERO, group

OUT = Path("analysis/data")
NO = ACTIONS.index("no quiero")
index = {n: i for i, n in enumerate(FEATURES)}
nets = {n: AGENTS[n](0).network for n in ("ppo-v1", "ppo-v2")}
rng = random.Random(1)
seen = []
for game in range(200):
    pair = game % 2
    agents = [
        NeuralAgent(nets["ppo-v2"], rng.randrange(2**32))
        if s % 2 == pair
        else ExpertAgent(TUNED_EXPERT, rng.randrange(2**32))
        for s in range(4)
    ]
    env = Environment(GameConfig(), rng.randrange(2**32))
    while (s := env.current_player) is not None:
        o = env.observation()
        if s % 2 == pair and legal_mask(o)[QUIERO]:
            seen.append((encode(o), legal_mask(o)))
        env.step(agents[s].act(o))
base = np.mean([x for x, _ in seen], axis=0).astype(np.float32)
rng2 = np.random.default_rng(0)
sample = [seen[i] for i in rng2.choice(len(seen), 1000, replace=False)]
for name, net in nets.items():
    g = defaultdict(list)
    dep = []
    for x, m in sample:
        lance = next(name for name in LANCES if x[index[f"phase: {name}"]] > 0)
        phi = shapley(net, x, m, NO, baseline=base, permutations=8)
        acc = defaultdict(float)
        for n, v in zip(FEATURES, phi, strict=True):
            key = "fuerza en el lance" if n == f"strength: {lance}" else group(n)
            acc[key] += v
        for k, v in acc.items():
            g[k].append(v)
        dep.append((x[index[f"strength: {lance}"]], phi[index[f"strength: {lance}"]]))
    print(name)
    with open(OUT / f"betbase_groups_{name}.dat", "w") as f:
        f.write("group meanabs\n")
        for k, v in sorted(g.items(), key=lambda kv: np.abs(kv[1]).mean()):
            v = np.array(v + [0.0] * (len(sample) - len(v)))
            f.write(f"{{{k}}} {np.abs(v).mean():.4f}\n")
            print(f"  {k:20s} {np.abs(v).mean():.3f}")
    d = np.array(dep)
    print(
        "  slope of phi(strength) on strength",
        np.polyfit(d[:, 0], d[:, 1], 1)[0].round(2),
    )
    with open(OUT / f"betbase_dependence_{name}.dat", "w") as f:
        f.write("strength phi\n")
        for a, b in d:
            f.write(f"{a:.3f} {b:.3f}\n")
