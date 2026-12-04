"""Agents whose parameters were found by a tuning run.

See "Tuned agents" in docs/STRATEGIES.md. Each states the run that found it, so
it can be found again.
"""

from noaimus.agents.expert import ExpertParameters

# The mean of the last generation of
#   noaimus tune runs/expert-cma-mixed.jsonl --method cma-es --generations 150 \
#     --deals 100 --checkpoint-every 10 --seed 1
# (tuning run 4 of "Tuned agents" in docs/STRATEGIES.md)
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

# Tuning run 1 of "Tuned agents" in docs/STRATEGIES.md, scored by stones per
# hand: the mean of the last generation of
#   noaimus tune runs/expert-cma-stones.jsonl --method cma-es --generations 150 \
#     --checkpoint-every 10 --seed 1 --fitness stones --deals 50 \
#     --opponents random-low hand-strength expert
RUN1_STONES = ExpertParameters(
    cut=5.531598962542464,
    bet=0.9999190937549409,
    steal=0.3178459617025353,
    raise_=0.748096971794178,
    margin=0.3814294030609673,
    big_bet=31.255024391305703,
    opens=0.39994003832847447,
    raises=0.7625615439874984,
    ordagos=0.05252482844456807,
    their_bluffs=0.755554690188129,
    scale=24.162614378530762,
    desperate=0.8892285113598217,
    ordago=0.8991711843655925,
    bluff_grande=0.026877053481034308,
    bluff_chica=0.3559196775309461,
    bluff_pares=0.7286532013873988,
    bluff_juego=0.626930321835002,
    bluff_punto=0.5338293240256351,
)

# Tuning run 2 of "Tuned agents" in docs/STRATEGIES.md, scored by matches won:
# the mean of the last generation of
#   noaimus tune runs/expert-cma.jsonl --method cma-es --generations 150 \
#     --checkpoint-every 10 --seed 1 --fitness wins --deals 100 \
#     --opponents random-low hand-strength expert
RUN2_POOL = ExpertParameters(
    cut=3.8081572060277473,
    bet=0.9549606573994195,
    steal=0.19798076775767376,
    raise_=0.8819309956775854,
    margin=0.43672722718599455,
    big_bet=27.265406692665444,
    opens=0.21993766842796747,
    raises=0.8247083594666189,
    ordagos=0.005292882677786563,
    their_bluffs=0.7713949558710527,
    scale=4.739655163681903,
    desperate=0.8451254157157604,
    ordago=0.9692395301736023,
    bluff_grande=0.006573758973400512,
    bluff_chica=0.16541495851582724,
    bluff_pares=0.303266372075621,
    bluff_juego=0.7229962906620617,
    bluff_punto=0.19063315496870342,
)

# Tuning run 3 of "Tuned agents" in docs/STRATEGIES.md, scored by matches won:
# the mean of the last generation of
#   noaimus tune runs/expert-cma-self.jsonl --method cma-es --generations 150 \
#     --checkpoint-every 10 --seed 1 --fitness wins --deals 100 \
#     --opponents hand-strength expert self
RUN3_SELF = ExpertParameters(
    cut=1.7993750538251678,
    bet=0.4411106276967902,
    steal=0.047125352225064754,
    raise_=0.8712405911985303,
    margin=0.30677397352971103,
    big_bet=23.77434526143574,
    opens=0.01741586868682338,
    raises=0.9126337744568809,
    ordagos=0.5931644757670467,
    their_bluffs=0.10545568668464264,
    scale=6.258551350828936,
    desperate=0.7071299245306555,
    ordago=0.9278654737243117,
    bluff_grande=0.023222619765056685,
    bluff_chica=0.15173516617529836,
    bluff_pares=0.6101221911463194,
    bluff_juego=0.966517901009719,
    bluff_punto=0.6467932843388716,
)
