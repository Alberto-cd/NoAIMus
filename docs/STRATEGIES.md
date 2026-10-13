# Strategies

This document lists the strategies NoAIMus plans to implement, how the trainable ones are trained, and how all of them are compared. It is mostly a plan: only the random, passive and hand-strength baselines are implemented.

A strategy is anything that, given what a player can see and the legal actions, picks an action. See [ENVIRONMENT.md](ENVIRONMENT.md) for what an agent observes and can do.

## Rule-based baselines

No training. These exist to give every other strategy something to be measured against.

| Agent | Behaviour | Purpose |
| --- | --- | --- |
| Random | Picks a legal action from a distribution. *Uniform* gives every action the same weight; since every bet size is a separate action, most of its actions are large bets and its games are short. *Exponential* makes each extra stone in a bet less likely, with the órdago as the largest bet of all, so it mostly bets small, and how often it bets at all can be set | Sanity check; anything useful must beat it clearly |
| Passive | Never bets, accepts nothing, never asks for mus | Shows how much is won by hand quality alone |
| Hand-strength heuristic | Bets and accepts according to how strong its hand is in each lance, using fixed thresholds | A reasonable non-bluffing opponent |
| Expert heuristic | Hand strength plus position, score awareness and conventional discarding | The baseline to beat; approximates a competent human |

Hand strength in a lance is computed exactly: given a player's four cards, the probability that they beat a random opposing hand is a matter of enumeration. In pares, juego and punto the opposing hand is drawn from those that take part in the lance.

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

## Training

For every strategy that needs training, the repo will hold:

- the training script and the exact configuration used;
- the seed;
- the resulting parameters or model, or instructions to regenerate them;
- a learning curve measured against the fixed baselines, not only against itself.

## Evaluation

### Format

- A **team** is a pair of agents. The default is two copies of the same strategy; mixed pairs are a separate experiment that measures how well a strategy copes with an unfamiliar partner.
- Strategies are compared in a **round-robin**: every team plays every other team.
- Games are played as **duplicate pairs**: each deal sequence is played twice with the teams swapping seats. This cancels most of the luck of the deal, which otherwise dominates.

### Metrics

| Metric | What it tells you |
| --- | --- |
| Game win rate | The real objective. Report with a confidence interval. |
| Stone difference per hand | Lower-variance signal of the same thing; useful with few games |
| Per-lance breakdown | Stones won and lost in grande, chica, pares, juego and punto |
| Rating (e.g. Elo) across the pool | A single ranking; hides non-transitive results |
| Head-to-head matrix | Shows non-transitive results (A beats B, B beats C, C beats A) |
| Behavioural statistics | Bet frequency, bluff frequency, órdago frequency, mus acceptance rate |
| Decision time | Cost per action; search agents can be orders of magnitude slower |

### Things to watch for

- **Variance.** Mus is high-variance. A difference in win rate means nothing without enough games to separate it from noise; state the number of games and the interval with every result.
- **Non-transitivity.** A ranking alone is misleading in a bluffing game. Always keep the head-to-head matrix.
- **Overfitting to the pool.** An agent trained or tuned against the evaluation opponents will look better than it is. Keep some opponents out of training.
- **Exploitability.** How much a best-responding opponent could win against a strategy is the theoretically right measure of robustness, but computing it exactly is not feasible for the full game. An approximation is to train a fresh agent specifically against the frozen strategy and see how much it wins.
- **Rule variant.** Results from 8 reyes to 40 do not automatically carry over to other variants. State the configuration with every result.
