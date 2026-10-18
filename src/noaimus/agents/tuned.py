"""Agents whose parameters were found by a tuning run.

See "Tuned agents" in docs/STRATEGIES.md. Each states the run that found it, so
it can be found again.
"""

from noaimus.agents.expert import ExpertParameters

# The mean of the last generation of
#   noaimus tune runs/expert-cma.jsonl --method cma-es --generations 150 \
#     --deals 100 --checkpoint-every 10 --seed 1
# at 8 reyes to 40, against hand-strength, expert, self and random-low, rounded
# to three decimals.
TUNED_EXPERT = ExpertParameters(
    cut=3.318,
    bet=0.956,
    steal=0.001,
    raise_=0.761,
    margin=0.217,
    big_bet=21.536,
    opens=0.268,
    raises=0.814,
    ordagos=0.941,
    their_bluffs=0.016,
    scale=3.492,
    desperate=0.671,
    ordago=0.927,
    bluff_grande=0.042,
    bluff_chica=0.054,
    bluff_pares=0.853,
    bluff_juego=0.786,
    bluff_punto=0.924,
)
