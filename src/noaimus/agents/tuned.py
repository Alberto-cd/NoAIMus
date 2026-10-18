"""Agents whose parameters were found by a tuning run.

See "Tuned agents" in docs/STRATEGIES.md. Each states the run that found it, so
it can be found again.
"""

from noaimus.agents.expert import ExpertParameters

# The mean of the last generation of
#   noaimus tune runs/expert-cma.jsonl --method cma-es --generations 150 \
#     --deals 100 --checkpoint-every 10 --seed 1
# at 8 reyes to 40, rounded to three decimals.
TUNED_EXPERT = ExpertParameters(
    cut=3.808,
    bet=0.955,
    steal=0.198,
    raise_=0.882,
    margin=0.437,
    big_bet=27.265,
    opens=0.220,
    raises=0.825,
    ordagos=0.005,
    their_bluffs=0.771,
    scale=4.740,
    desperate=0.845,
    ordago=0.969,
    bluff_grande=0.007,
    bluff_chica=0.165,
    bluff_pares=0.303,
    bluff_juego=0.723,
    bluff_punto=0.191,
)
