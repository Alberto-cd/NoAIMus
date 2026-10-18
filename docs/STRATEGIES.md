# Strategies

This document lists the strategies NoAIMus plans to implement, how the trainable ones are trained, and how all of them are compared. It is mostly a plan: only the rule-based baselines, the evaluation, tuning and one tuned agent are implemented.

A strategy is anything that, given what a player can see and the legal actions, picks an action. See [ENVIRONMENT.md](ENVIRONMENT.md) for what an agent observes and can do.

## Rule-based baselines

No training. These exist to give every other strategy something to be measured against.

| Agent | Behaviour | Purpose |
| --- | --- | --- |
| Random | Picks a legal action from a distribution. *Uniform* gives every action the same weight; since every bet size is a separate action, most of its actions are large bets and its games are short. *Exponential* makes each extra stone in a bet less likely, with the órdago as the largest bet of all, so it mostly bets small, and how often it bets at all can be set | Sanity check; anything useful must beat it clearly |
| Passive | Never bets, accepts nothing, never asks for mus | Shows how much is won by hand quality alone |
| Hand-strength heuristic | Bets and accepts according to how strong its hand is in each lance, using fixed thresholds | A reasonable non-bluffing opponent |
| Expert heuristic | Hand strength plus position, score awareness and discarding for the best hand on average | The baseline to beat; approximates a competent human |
| Tuned expert | The expert with parameters found by CMA-ES, bluffs included; see [Tuned agents](#tuned-agents) | The strongest agent so far |

Hand strength in a lance is computed exactly: given a player's four cards, the probability that they beat a random opposing hand is a matter of enumeration. In pares, juego and punto the opposing hand is drawn from those that take part in the lance.

The expert heuristic plays its own hand well and does nothing else. On top of hand strength it uses:

- **Position.** A tie goes to the player nearest the mano, so the expert counts its ties as won against those who speak after it and as lost against the rest. The last to speak bets with less, since no one before it showed a good hand.
- **What a bet says.** Whoever bets is taken to hold a good hand, and a better one for a raise or an órdago, apart from the occasional bluff. The expert accepts when its chances against such a hand are worth what the bet risks, compared with the stones that declining gives away.
- **The score.** It never declines a bet when that would hand over the game. It accepts an órdago when its chance of winning the lance is better than its chance of winning the game by declining, estimated from the stones each pair still needs; and it calls órdago itself with a good hand when the game is nearly lost.
- **Discarding.** It values a hand as the stones it should bring in against two random opposing hands, cuts the mus with a hand in roughly the best third, and otherwise throws the cards that leave it the best hand on average after the draw. Keeping the kings, or two kings and an as, follows from that rather than being a rule.

It ignores what its partner may hold and what the others did earlier in the hand. As a baseline it does not bluff.

Every number it plays by is a parameter: the stones a hand must be worth to cut the mus, the thresholds for betting, stealing as the last to speak, raising and calling órdago, the margin over the break-even odds it needs to accept, the stake above which it stops raising, how strong it takes a bettor's hand to be and how often it takes them to bluff, and how fast its chance of winning the game falls with the stones it is behind. One more parameter per lance sets how often it bets anyway with a hand it would pass with; these bluffs are drawn from the agent's seed, so a game can still be played again. The defaults are set by hand and never bluff, and they are what `expert` plays. Its results barely change when any one of them is moved, so tuning them together is the job of the [optimization](#optimization) strategies.

## Reinforcement learning

Agents that learn by playing, mostly against copies of themselves.

| Approach | Idea | Concern for mus |
| --- | --- | --- |
| Policy gradient with self-play (e.g. PPO) | Improve a policy directly from game outcomes | Naive self-play can cycle in imperfect-information games instead of converging |
| Value-based (e.g. DQN) | Learn the value of each action | Tends toward deterministic play, which is exploitable when bluffing matters |
| Fictitious self-play (e.g. NFSP) | Learn a best response and an average policy together | Designed for imperfect information; slower to train |
| Population-based training | Train against a pool of past and diverse opponents | Counters the cycling problem; costs more compute |

Points every RL agent has to address:

- **The partner.** Both partners share a reward. Start with both seats of a pair controlled by the same policy, then test pairing with a different partner.
- **Reward.** Train on a dense signal if needed, but always evaluate on game wins.
- **Memory.** The betting history of the current hand carries information, so the agent needs it either in the observation or through a recurrent model.

## Game-theoretic and search

Methods that reason about what the opponents might hold instead of only learning from outcomes.

| Approach | Idea | Concern for mus |
| --- | --- | --- |
| Counterfactual regret minimisation (CFR, MCCFR, Deep CFR) | Iteratively reduce regret at every decision point | Convergence guarantees are for two-player zero-sum games; with two teams of two they hold only if each pair is treated as one player, which hides the partner's lack of information |
| Determinised Monte Carlo | Sample possible hidden hands consistent with what has been seen, evaluate each, and average | Simple and strong for hand evaluation; cannot bluff or reason about what its own actions reveal |
| Information-set MCTS | Tree search over information sets rather than fully known states | Handles hidden information more soundly; expensive per decision |

The full game is too large to solve directly, mostly because the score is part of the state. Practical options are to solve single hands at a fixed score, or to abstract the game (group similar hands, restrict raise sizes).

## Optimization

Take a heuristic agent with tunable numbers — betting thresholds, bluff frequencies, discard rules — and search for the best values.

| Approach | Idea |
| --- | --- |
| Evolutionary strategies (e.g. CMA-ES, genetic algorithms) | Maintain a population of parameter sets, keep and mutate the best |
| Bayesian optimisation | Model the win rate as a function of the parameters and sample where improvement is likely |

The quantity being optimised is noisy — it is a win rate estimated from a finite number of games — so the number of evaluation games per candidate matters as much as the optimiser. Tuning against a single fixed opponent produces an agent specialised against that opponent; tune against a mixed pool.

### Tuning

`noaimus tune` tunes a parametrised agent, `hand-strength` or `expert`, starting from its default parameters. The search works on each parameter as a share of the values it may take, so a step means as much for a probability as for a number of stones. Every set of parameters is played against a mixed pool of opponents. The opponent `self` is the agent as the run has it so far: the best set of a (1+1) run, or the mean of the current CMA-ES generation. The (1+1) strategy plays `random-low`, `hand-strength` and `expert` by default. CMA-ES plays `hand-strength`, `expert`, `self` and `random-low`. Playing itself makes the agent beat the latest version of itself as well as the fixed baselines. The random agent keeps it honest against a player who bets at random, but only with a quarter of the weight: as one of three opponents, being the only one that bluffs wildly, it taught the agent to read every órdago as a bluff; left out, the agent learned to read every bet as weak, and lost to it far more often than the untuned expert does (see [Tuned agents](#tuned-agents)). Its fitness is then measured against a moving opponent, so it does not compare from one generation to the next; the evaluations, against fixed opponents, do. The fitness, set by `--fitness`, is either the stones won per hand, which has less variance, or the share of matches won, which is what counts. The two part ways for an agent that calls órdago: an órdago decides the game but scores no stones in the count, so tuning the expert for stones makes it bluff for stones and lose games on órdagos. A first CMA-ES run on stones raised the expert's stones per hand from +1.67 to +2.62 in its evaluation without changing its win rate. The (1+1) strategy scores stones by default and CMA-ES scores wins. Two optimisers are available:

- **(1+1) evolution strategy**, `--method 1+1-es`, the default. Each trial adds Gaussian noise of standard deviation `--step-size` to every parameter of the best set so far, keeping each in its range. The new set and the best are played on the same deals, fresh for every trial, and the new set is kept if it wins more. Playing both on the same deals cancels most of the luck that would otherwise decide which is kept.
- **CMA-ES**, `--method cma-es`, which follows Hansen's tutorial with its default settings. Each generation draws `--population` sets around a mean (by default 4 + 3 ln n for n parameters), plays them all and the mean on the same deals, fresh for every generation, and moves the mean towards the sets that did best. It also learns how far to step and which parameters to move together. A parameter drawn outside its range is reflected back into it, so one that starts at an edge, like the expert's bluffs at 0, can move away from it. The mean is the run's best guess: it is what the run keeps and checkpoints. A generation's sets are played in `--workers` processes side by side, and the run is the same with any number of them.

```sh
uv run noaimus tune runs/hand-strength.jsonl --trials 100 --seed 1
uv run noaimus tune runs/expert.jsonl --method cma-es --generations 100 --seed 1
```

A checkpoint is taken every `--checkpoint-every` trials or generations, and every `--evaluate-every` checkpoints is evaluated; the untuned agent and the final checkpoint are always both. The evaluation opponents include `random` and `passive`, which the default pool leaves out, so a tuned agent is also measured against opponents it was not tuned against.

### Tuned agents

`tuned-expert` is the expert with the parameters found by CMA-ES, scored by matches won:

```sh
uv run noaimus tune runs/expert-cma.jsonl --method cma-es --generations 150 --deals 100 --checkpoint-every 10 --seed 1
```

The run took 38 minutes on 8 processes. Each generation played 12 sets of parameters and their mean on 100 deals against `random-low`, `hand-strength` and `expert`. The parameters are those of the last checkpoint, rounded to three decimals, in `src/noaimus/agents/tuned.py`. In its evaluations, on deals the tuning never played, its win rate against the expert rose from 50% for the untuned agent to 61.5% (57.3% to 65.5%) at the last checkpoint. On 500 deals from seed 2, used by neither, it beats the expert in 61.1% of 1000 games (59.2% to 63.0%), at +0.74 stones per hand.

What the tuning changed, from the defaults:

| | Default | Tuned | What it does |
| --- | --- | --- | --- |
| `bet` | 0.5 | 0.955 | Opens a bet only with a near-certain winner |
| `steal` | 0.35 | 0.198 | Bets much more readily as the last to speak |
| `raise_` | 0.7 | 0.882 | Raises only with a very strong hand |
| `margin` | 0.1 | 0.437 | Needs much better than break-even odds to accept |
| `opens` | 0.6 | 0.220 | Reads an opening bet as a weak signal |
| `their_bluffs` | 0.15 | 0.771 | Expects most bets below the floor to be bluffs |
| `ordagos` | 0.85 | 0.005 | Hardly credits an órdago with a good hand |
| `desperate`, `ordago` | 0.15, 0.5 | 0.845, 0.969 | Calls órdago when behind, but only with an almost sure hand |
| Bluffs by lance | 0 | grande 0.01, chica 0.17, pares 0.30, juego 0.72, punto 0.19 | Bluffs often in juego and pares, almost never in grande |

It plays tighter in what it bets on its own hand and looser in what it believes of the others: it bets less, bluffs a quarter of its bets, and reads the opponents' bets as weak. Against the random agents, which bet at random, it wins slightly less often than the untuned expert; the tuning pool had only one of them, and the gain is against opponents that bet on their hands. The órdago settings are suspicious: in the pool only `random-low` calls órdago without a good hand, so the run may have learned from it that órdagos are bluffs. An opponent that calls órdago only with a strong hand would punish this, which is the kind of exploit [Things to watch for](#things-to-watch-for) warns about.

## Training

For every strategy that needs training, the repo will hold:

- the training script and the exact configuration used;
- the seed;
- the resulting parameters or model, or instructions to regenerate them;
- a learning curve measured against the fixed baselines, not only against itself.

### Run logs

A training run appends to a log as it goes, so it can be followed while it runs and compared with other runs afterwards. The log is a [JSON Lines](https://jsonlines.org/) file: one JSON object per line, each with a `type`. The first is the run itself; the others follow in the order they happen.

| Type | Holds |
| --- | --- |
| `run` | The method, the game configuration, the seed, the method's own settings, the evaluation settings, and when the run started |
| `stats` | Training statistics at a step, by name: a loss, a policy entropy, the fitness of the best set so far |
| `trial` | A set of parameters a tuning run tried, its fitness, and whether it was kept |
| `checkpoint` | The agent at a step, as the name of a parametrised agent and its parameters, which is enough to build it again |
| `evaluation` | A checkpoint's evaluation tournament, every game result of it, as a saved tournament holds them |
| `league` | A self-play checkpoint against earlier checkpoints, on the evaluation's deals. The dashboard fits one set of ratings to all of a run's leagues together, so checkpoints from any step are on one scale |
| `pool` | The opponents a self-play run trains against from a step on |
| `end` | Whether the run finished, was stopped or failed |

Every record is written to disk as soon as it is logged. A reader leaves out a last line still being written, and skips records of a type it does not know. A log is never written over.

Times are the seconds spent training, counted from the start of the run without the time taken by evaluations, so runs that are evaluated more or less often can be compared by time.

### Evaluation during training

Every few checkpoints, the checkpoint plays a fixed tournament against the reference opponents: every baseline by default, each on 100 deals played twice with the seats swapped. The opponents do not play each other. The deals come from the evaluation's own seed, not the run's, so every run evaluated with the same settings plays the same deals and their curves can be compared directly. The tournament is kept whole in the log, so the dashboard can compute any metric of [Evaluation](#evaluation) from it, and any of its games can be played again.

## Evaluation

### Format

- A **team** is a pair of agents. The default is two copies of the same strategy; mixed pairs are a separate experiment that measures how well a strategy copes with an unfamiliar partner.
- Strategies are compared in a **round-robin**: every team plays every other team.
- Games are played as **duplicate pairs**: each deal sequence is played twice with the teams swapping seats. This cancels most of the luck of the deal, which otherwise dominates.
- A **match** is a single game by default, or the best of an odd number of games: it ends as soon as a team has won most of them. A duplicate pair is then two matches, played from the same deals.

A tournament does all of this in one command, for the agents named or for all of them:

```sh
uv run noaimus tournament --seed 1 --deals 200            # every agent, single games
uv run noaimus tournament --best-of 3 --save results.json # matches of three, kept in a file
uv run noaimus report results.json                        # the tables of a saved tournament
uv run noaimus serve                                      # the same as charts, in the Dashboard tab
```

Every two teams in a tournament play the same deals, which are drawn from the seed. A seed fixes the cards that come off the stock, so the two games of a duplicate pair start alike and stay alike until the players discard differently.

A saved tournament holds the result of every game: its seed, winner, score, number of hands, stones by lance, and the counts behind the behavioural statistics, for the whole game and lance by lance. The games themselves are not kept, since each can be played again from its seed. Tournaments saved before the counts by lance were added are still read, with those counts at zero.

### Metrics

| Metric | What it tells you |
| --- | --- |
| Win rate | The real objective. Report with a confidence interval. |
| Stone difference per hand | Lower-variance signal of the same thing; useful with few games |
| Per-lance breakdown | Stones won and lost in grande, chica, pares, juego and punto |
| Rating (e.g. Elo) across the pool | A single ranking; hides non-transitive results |
| Head-to-head matrix | Shows non-transitive results (A beats B, B beats C, C beats A) |
| Behavioural statistics | Bet frequency, bluff frequency, órdago frequency, mus acceptance rate |
| Decision time | Cost per action; search agents can be orders of magnitude slower |

How the reported numbers are computed:

- **Win rate.** The share of matches won. The unit is the deal, not the match: a team's result on a deal is the share of the matches played on it that the team won. The two matches of a duplicate pair are not independent, which is why they are played, so the interval is a 95% Wilson interval for as many independent matches as would give the standard error measured across the deals. Against the whole pool, a deal's result is the share of all the matches played on it.
- **Stone difference.** Stones scored minus stones conceded, divided by the hands played, counting only the stones that fit within the game target. The per-lance breakdown splits the same number by lance, so its columns add up to it.
- **Rating.** The Bradley-Terry fit to every match, on the Elo scale with the pool averaging 1500: a team 400 points above another is expected to win ten matches of every eleven. Unlike running Elo it does not depend on the order of play. Each team is given half a win and half a loss against each opponent, so that winning everything does not give an infinite rating. The interval is a bootstrap: the ratings are fitted again 200 times to the tournament with its deals drawn at random with replacement, and the interval runs from the 2.5th to the 97.5th percentile. The draws follow from the tournament's seed.
- **Behavioural statistics.** *Mus* is how often a team says mus when asked. *Bets* is how often it bets or raises on its turns to speak in a lance, and *órdagos* how often it does so with an órdago. *Bluffs* is the share of its bets made with a hand that would lose to most of the opposing hands that take part in the lance. *Accepts* is how often it accepts or raises a bet it has to answer, and *raises* how often it raises one. Bets, órdagos and raises are also measured lance by lance; the dashboard shows them over training.
- **Decision time.** The time an agent takes to choose an action, averaged over all its actions. It depends on the machine, and includes whatever an agent computes once and keeps, so compare orders of magnitude, not digits.

### Baseline results

8 reyes to 40, seed 1, single games, 200 deals and so 400 games between every two teams, with two copies of each agent as a team. `random-low` is the random agent with exponential bet sizes that bets half the time.

| Team | Rating | 95% interval | Win rate | 95% interval | Stones per hand |
| --- | --- | --- | --- | --- | --- |
| tuned-expert | 1724 | 1704 to 1744 | 77.5% | 75.9% to 79.2% | +1.96 |
| expert | 1693 | 1677 to 1709 | 74.0% | 72.5% to 75.3% | +1.63 |
| hand-strength | 1612 | 1598 to 1629 | 63.5% | 61.8% to 65.2% | +1.09 |
| random-low | 1424 | 1411 to 1436 | 38.8% | 37.4% to 40.2% | −1.11 |
| random | 1409 | 1395 to 1422 | 36.9% | 35.2% to 38.5% | −2.57 |
| passive | 1138 | 1101 to 1170 | 9.3% | 7.6% to 11.3% | −1.66 |

How often the team on the left beats the one above:

| | tuned-expert | expert | hand-strength | random-low | random | passive |
| --- | --- | --- | --- | --- | --- | --- |
| tuned-expert | – | 63.7% | 66.8% | 85.8% | 84.5% | 87.0% |
| expert | 36.2% | – | 65.8% | 89.5% | 91.5% | 86.8% |
| hand-strength | 33.2% | 34.2% | – | 80.8% | 87.5% | 82.0% |
| random-low | 14.2% | 10.5% | 19.2% | – | 52.0% | 98.0% |
| random | 15.5% | 8.5% | 12.5% | 48.0% | – | 99.8% |
| passive | 13.0% | 13.2% | 18.0% | 2.0% | 0.2% | – |

Stones per hand in each lance, won minus lost:

| Team | Grande | Chica | Pares | Juego | Punto |
| --- | --- | --- | --- | --- | --- |
| tuned-expert | +0.78 | +0.59 | +0.23 | +0.24 | +0.12 |
| expert | +0.66 | +0.51 | +0.27 | +0.11 | +0.09 |
| hand-strength | +0.59 | +0.38 | +0.11 | −0.09 | +0.09 |
| random-low | −0.56 | −0.29 | −0.08 | −0.13 | −0.05 |
| random | −1.66 | −0.89 | +0.02 | −0.01 | −0.03 |
| passive | −0.49 | −0.53 | −0.37 | −0.10 | −0.16 |

How each team plays. Every agent chooses in a few hundredths of a millisecond or less:

| Team | Mus | Bets | Órdagos | Bluffs | Accepts |
| --- | --- | --- | --- | --- | --- |
| tuned-expert | 67.4% | 21.9% | 2.2% | 25.4% | 19.8% |
| expert | 68.4% | 28.6% | 1.0% | 2.2% | 24.0% |
| hand-strength | 57.3% | 26.6% | 0.0% | 0.0% | 33.5% |
| random-low | 49.4% | 49.7% | 0.3% | 50.7% | 74.7% |
| random | 50.6% | 94.5% | 2.9% | 50.9% | 88.7% |
| passive | 0.0% | 0.0% | 0.0% | – | 0.0% |

The matrix shows something the ranking hides. The passive agent loses to everything, but not in the order of the ranking: the random agents beat it almost every game by betting into an opponent that never accepts, while the heuristics, which bet only on good hands, let it win about one game in seven. And the tuned expert, first in the ranking, beats the random agents less often than the untuned expert does.

### Things to watch for

- **Variance.** Mus is high-variance. A difference in win rate means nothing without enough games to separate it from noise; state the number of games and the interval with every result.
- **Non-transitivity.** A ranking alone is misleading in a bluffing game. Always keep the head-to-head matrix.
- **Overfitting to the pool.** An agent trained or tuned against the evaluation opponents will look better than it is. Keep some opponents out of training.
- **Exploitability.** How much a best-responding opponent could win against a strategy is the theoretically right measure of robustness, but computing it exactly is not feasible for the full game. An approximation is to train a fresh agent specifically against the frozen strategy and see how much it wins.
- **Rule variant.** Results from 8 reyes to 40 do not automatically carry over to other variants. State the configuration with every result.
