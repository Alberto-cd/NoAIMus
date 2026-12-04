"""A local example: ppo-v2 folding a middling hand to a bet in grande.

Run from the repository: uv run python analysis/scripts/local_example.py
"""

import random

from noaimus.agents import AGENTS, TUNED_EXPERT, ExpertAgent, NeuralAgent
from noaimus.engine import GameConfig
from noaimus.env import ACTIONS, FEATURES, Environment, encode, legal_mask

QUIERO = ACTIONS.index("quiero")
index = {n: i for i, n in enumerate(FEATURES)}
v2 = AGENTS["ppo-v2"](0)
explainer = NeuralAgent(v2.network, 0, attribution="shapley")
rng = random.Random(1)
found = 0
for game in range(200):
    pair = game % 2
    agents = [
        NeuralAgent(v2.network, rng.randrange(2**32))
        if s % 2 == pair
        else ExpertAgent(TUNED_EXPERT, rng.randrange(2**32))
        for s in range(4)
    ]
    env = Environment(GameConfig(), rng.randrange(2**32))
    while (s := env.current_player) is not None:
        o = env.observation()
        if s % 2 == pair and legal_mask(o)[QUIERO]:
            x = encode(o)
            st = x[index["strength: grande"]]
            if x[index["phase: grande"]] > 0 and 0.5 <= st <= 0.65:
                e = explainer.explain(o)
                if e.summary.startswith("Plays no quiero"):
                    print(
                        "game",
                        game,
                        "hand",
                        o.hand,
                        "strength",
                        round(float(st), 3),
                        "score",
                        getattr(o, "score", None),
                        "bet",
                        {
                            k: round(float(x[index[k]]), 3)
                            for k in ("bet: stake", "score: us", "score: them")
                        },
                    )
                    print(e.summary)
                    for f in e.factors:
                        print(
                            "  ",
                            f.name,
                            round(f.value, 3) if f.value is not None else "",
                            round(f.weight, 2),
                        )
                    for c in (e.counterfactuals or ())[:20]:
                        print("   cf", c)
                    found += 1
                    if found >= 3:
                        raise SystemExit
        env.step(agents[s].act(o))
