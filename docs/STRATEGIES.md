# Strategies

This document lists the strategies NoAIMus plans to implement, how the trainable ones are trained, and how all of them are compared. It is partly a plan: the rule-based baselines, the evaluation, tuning, one tuned agent and the determinised Monte Carlo agents are implemented.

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

### Self-play

`noaimus selfplay` trains a neural agent, `NeuralAgent`, by PPO against a pool of opponents, and logs the run for the dashboard. The network is a multilayer perceptron in PyTorch, two hidden layers of 256 rectified units by default, over the [observation encoding](ENVIRONMENT.md#encoding): its 195 named features in, and two heads out, a policy over the 60 actions and a value. It plays only legal actions, and of the bets only 2, 5 and 10 stones and órdago, a choice of its own that keeps the policy small. It draws each choice from its seed, so a game can be played again.

- **The partner.** Both seats of the learner's pair play the same network, as two separate agents that share nothing at the table.
- **Reward.** After each hand, the change in the pair's [chance of winning the game](#winning-chances) from the score it leaves, given to the last decision each seat made in it. Over a game these add up to the result, 1 or 0, less the chance at the start, which no decision changes: the policy is still trained for the game, but learns sooner which hands went well. The advantages are estimated by GAE (λ = 0.95), undiscounted.
- **Memory.** The encoding sums up the hand's moves by seat and lance, so the network needs no recurrence.
- **Opponents.** In half the games the learner plays the policy as it is, and then both pairs learn; in a fifth, one of the last 10 checkpoints; and in the rest, as often each, `tuned-expert`, `expert`, `cfr`, `determinised-chance-20` and `random-low`. `determinised-chance-20` is `determinised-chance` with 20 worlds in place of 100, since a search costs far more than the others: still about 15 times a game of `tuned-expert`.

Each update plays 256 games in `--workers` processes and trains on their decisions for 4 epochs, with the PPO clip at 0.2, an entropy bonus of 0.01 and Adam at 3·10⁻⁴. A checkpoint is saved every 10,000 games, evaluated, and played against the 4 before it in a league; the dashboard shows the ratings of the checkpoints from the leagues, the pool, and the training statistics: the losses, the entropy, the approximate KL divergence, the share of clipped ratios, the explained variance of the values and the win rate in training against each opponent. Every process plays on one thread and the games come back in order, so a run is the same with any number of workers. On the development machine a run plays about 40 games a second on 6 workers at first; the games grow longer as the policy stops going órdago at random.

**The first run (`ppo-v1`).** `noaimus selfplay runs/ppo.jsonl --games 1000000 --checkpoint-every 25000 --workers 6 --seed 1 --evaluation-opponents tuned-expert expert cfr hand-strength random-low random passive`, with every other setting at its default, took 3.5 hours of training. Its last network is played as `ppo-v1`. Its whole log, 112 MB, is over the 100 MB GitHub takes in one file, since every evaluation and league keeps each of its games; the log kept in `runs/` holds every record but the evaluations and leagues of every other checkpoint, the last always kept. Later runs evaluate every other checkpoint to stay under the limit.

| Games | Against `tuned-expert` | Against `expert` | Against `cfr` | Against `random` |
| --- | --- | --- | --- | --- |
| 0 | 8% | 10% | 20% | 58% |
| 100,000 | 45% | 53% | 49% | 85% |
| 500,000 | 50% | 53% | 49% | 61% |
| 1,000,000 | 49% | 49% | 50% | 79% |

Win rates are from the evaluations, 200 games against each opponent, so each is within about 7 points either way. The agent learned fast and then stood still: from 100,000 games on it plays the strongest agents about even and no better. It wins about 0.1 stones a hand from `tuned-expert`, yet not more games, so what it lacks is play for the game rather than for the hand; it goes órdago in pares four times as often as the experts and accepts 35% of the bets it is offered, against their 15 to 20%. Its value estimates explain under a tenth of the variance of what follows, which leaves its advantages noisy, and its policy turned nearly deterministic early, with an entropy about 0.2.

**What the second run changes.** The options of `noaimus selfplay` keep the first run's settings unless given, so its log still says how it was trained. The second run, `runs/ppo-v2.jsonl`, adds:

- `--separate-value`: the value gets hidden layers of its own, so that learning the worth of a score does not pull the policy's layers about;
- `--self-play 0.3 --past 0.1`: six games in ten against the fixed opponents rather than three, so that it learns to beat them and not only itself, as the restricted Nash response did for CFR;
- `--anneal --games-per-update 512`: the learning rate falls to 0 over the run, and each update learns from twice the games, to settle where the first run wandered.

**The second run (`ppo-v2`).** `noaimus selfplay runs/ppo-v2.jsonl --games 1000000 --games-per-update 512 --checkpoint-every 25000 --evaluate-every 2 --self-play 0.3 --past 0.1 --anneal --separate-value --workers 6 --seed 1`, evaluated against the same opponents as the first, took 3.4 hours of training. Its log is kept in `runs/`, and its last network is played as `ppo-v2`. A first attempt stopped after 210,000 games, when `determinised-chance-20` met a position it could not deal a world for; the search agents now play their usual choice there (see [Determinised Monte Carlo](#determinised-monte-carlo)), and the run was played again from the start.

| Games | Against `tuned-expert` | Against `expert` | Against `cfr` | Against `random` |
| --- | --- | --- | --- | --- |
| 0 | 8% | 10% | 20% | 58% |
| 250,000 | 49% | 52% | 49% | 85% |
| 500,000 | 47% | 57% | 53% | 48% |
| 1,000,000 | 61% | 53% | 48% | 44% |

It learned more slowly than the first run but kept improving against the experts to the end, where the first stood still. Its values explain about 0.11 of the variance, against 0.08, and its policy stayed more mixed, with an entropy about 0.45. It plays more like the experts: it goes órdago in 0.5% to 2.5% of its turns in each lance, and accepts 22% of the bets it is offered.

**What the trained agents showed.** On 200 deals from seed 7001, which training never used, 400 games each, the two networks against the strongest agents of every kind, searches at 0.1 s a decision as in [Search agents ranked](#search-agents-ranked). The tournaments are in `runs/rl/`.

| `ppo-v2` against | Win rate | 95% interval | Stones per hand |
| --- | --- | --- | --- |
| `ismcts-chance` | 78.8% | 74.6% to 82.4% | +5.51 |
| `determinised-chance` | 74.5% | 70.3% to 78.3% | +5.49 |
| `ismcts-cfr` | 62.7% | 58.5% to 66.8% | +2.14 |
| `determinised-cfr` | 59.5% | 55.3% to 63.6% | +1.77 |
| `tuned-expert` | 59.0% | 55.2% to 62.7% | +0.47 |
| `expert` | 55.2% | 51.7% to 58.7% | +0.38 |
| `cfr-rnr` | 49.8% | 45.9% to 53.6% | −0.25 |
| `cfr` | 48.5% | 44.5% to 52.5% | −0.13 |
| `ppo-v1` | 44.8% | 41.2% to 48.3% | −0.33 |

`ppo-v1` beats `ismcts-chance` in 70.5% of games (66.6% to 74.1%) and `determinised-chance` in 71.5% (67.3% to 75.3%).

`ppo-v2` beats both experts and every search agent, `determinised-cfr`, the first of the search ranking, included, each with the whole interval above 50%: the first agent to do so. The searches read the others as the expert or `cfr-v2` would play, and a network that plays like neither is read wrongly, the more so the more the search trusts its model. It holds the CFR policies even, and loses to `ppo-v1`, so the circle of [Search agents ranked](#search-agents-ranked) is not broken, only widened.

It has a weakness the strong agents do not find: in its evaluations it beats `random` in only 44% of games, where `ppo-v1` beats it in 79% and `tuned-expert` in 89.5%. It folds to most bets, and a player who bets with anything takes the stones it leaves. Training against more of the fixed opponents taught it to beat them, and `random`, which it never trained against, is unlike all of them; `random-low`, which it did, bets far less. Adding `random` to the pool, or a best response trained against the network, would show how much a player who set out to exploit it could take.

## Game-theoretic and search

Methods that reason about what the opponents might hold instead of only learning from outcomes.

| Approach | Idea | Concern for mus |
| --- | --- | --- |
| Counterfactual regret minimisation (CFR, MCCFR, Deep CFR) | Iteratively reduce regret at every decision point | Convergence guarantees are for two-player zero-sum games; with two teams of two they hold only if each pair is treated as one player, which hides the partner's lack of information |
| Determinised Monte Carlo | Sample possible hidden hands consistent with what has been seen, evaluate each, and average | Simple and strong for hand evaluation; cannot bluff or reason about what its own actions reveal |
| Information-set MCTS | Tree search over information sets rather than fully known states | Handles hidden information more soundly; expensive per decision |

The full game is too large to solve directly, mostly because the score is part of the state. Practical options are to solve single hands at a fixed score, or to abstract the game (group similar hands, restrict raise sizes).

Search runs on the [Rust core](ENVIRONMENT.md#engine-performance), which plays the same games as the Python engine, and holds a copy of the expert that makes the same decisions as `ExpertAgent` from the same parameters and seed, for playouts.

### Determinised Monte Carlo

`determinised`, `determinised-game` and `determinised-chance` decide by trying each action in many deals of the cards they cannot see:

1. **Deal a world.** The cards the agent has not seen are dealt at random to the other hands, the stock and the discard pile, as many to each as the moves of the hand leave there. A world respects the pares and juego the others declared, and is played up to the agent's turn again, so it matches the real game in everything the agent can see.
2. **Read the others' moves.** Each world is weighed by how likely the others' moves in the current round were, had they held the hands dealt to them and played as the expert: who asked for mus and who cut it, and every bet, call and pass. A move the expert would not make keeps a small probability, the *slip* (0.1). Ten worlds are dealt and weighed for every one played, and those played are drawn from them by weight.
3. **Play every candidate out.** Each legal action is played in the same worlds, and then all four seats play as the tuned expert: to the end of the hand for `determinised`, scored in stones won less stones lost; to the end of the game for `determinised-game`, scored by whether it is won; and to the end of the hand for `determinised-chance`, scored by the [chance of winning the game](#winning-chances) from the score it leaves. Only bets of 2 and 5 stones are tried, besides órdago.
4. **Leave the expert only when sure.** The agent plays what the tuned expert would, unless the action that did best beats it by more than two standard errors, deal by deal.

Each decision plays 100 worlds. Each step was needed. Against `tuned-expert`, on 200 deals from seed 6001 (400 games), `determinised` won:

| Version | Win rate | 95% interval | What went wrong |
| --- | --- | --- | --- |
| Uniform deals, best average | 34.5% | 30.6% to 38.6% | It dealt the others random hands even after they bet, so it accepted 87% of bets and went órdago with 19% of its own |
| Deals weighed by the others' moves | 43.0% | 38.8% to 47.3% | The best of noisy averages is most often the action whose outcomes vary most: it still went órdago with 18% of its bets |
| Leaving the expert only when sure | 48.2% | 43.8% to 52.7% | Nothing yet: this is `determinised` |

`determinised-game` uses the same steps with the other objective. Played together with `tuned-expert` on 200 deals from seed 7001, which none of the choices above looked at, 400 games between each two:

| Team | Rating | 95% interval | Win rate | 95% interval | Stones per hand | ms per decision |
| --- | --- | --- | --- | --- | --- | --- |
| determinised-game | 1582 | 1566 to 1597 | 67.0% | 63.9% to 70.0% | +2.38 | 98 |
| determinised | 1471 | 1455 to 1486 | 44.0% | 40.8% to 47.2% | −1.35 | 28 |
| tuned-expert | 1447 | 1432 to 1463 | 39.0% | 36.0% to 42.0% | −1.19 | 0.02 |

Head to head, `determinised-game` beats `tuned-expert` in 75.5% of games (71.1% to 79.5%) and `determinised` in 58.5% (53.6% to 63.2%); `determinised` and `tuned-expert` are even, at 46.5% (41.7% to 51.4%).

Playing for the game rather than the hand's stones is what makes the difference. The two agents see the same worlds and make the same kind of choice, but stones are a poor measure of an órdago, which is worth the game and scores no more than the stones the winners still needed, and of any bet near the end of a game, when a stone more or less can decide it. `determinised-game` accepts 42% of bets against `determinised`'s 62%, and goes órdago less, at 8% of its bets against 12%.

The first two versions are kept as `determinised-uniform` and `determinised-weighed`, so that they can be played against the rest.

`determinised-chance` came after these, with the [table of winning chances](#winning-chances): on the deals of seed 6001 it beats `tuned-expert` in 75.2% of games (71.4% to 78.7%) at 43 ms a decision, as well as `determinised-game` does at less than half its time.

All three share the limits of the method. They assume everyone, themselves included, plays as the tuned expert after this decision, so they cannot plan a bluff or see what their own moves give away, and they read the others' moves only through that same model: an opponent who plays otherwise is read wrongly. Each decision takes tens of milliseconds where the expert takes hundredths.

### Winning chances

What a hand's result is worth depends on the score: two stones are nothing at 5 to 5 and the game at 38 to 30. The *chance* objective plays a rollout only to the end of the hand and reads, from a table, the chance of winning the game from the score it leaves, so a search gets the value of playing for the game at the cost of playing for the hand.

The table holds, for every score below the target and with the next mano in either pair, the chance of winning when all four seats play as the tuned expert. It is built backwards from the target: every hand scores at least one stone, since grande is always worth one to someone, so a hand from a score leads only to higher totals. From each score the experts play 128 hands, and the chance there is the mean of what each led to: the game won or lost in it, or the chance at the score it left. It takes about 7 seconds on 8 threads, once per process, and is built for the rules and rollout parameters in use.

Each entry is the mean of 128 hands, so it is noisy, but the game is the same for both pairs and the table agrees with itself: a pair's chance from a score and the other pair's from the same score seen the other way round add up to 1 within 0.014 on average. At 0 to 0 the pair with the mano wins 49%; at 10 to 0, 76%; at 30 to 20, 83%.

### Information-set MCTS

`ismcts`, `ismcts-game` and `ismcts-chance` search a tree of their own decisions in the rest of the hand:

1. **Deal a world**, weighed by the others' moves, as determinised Monte Carlo does.
2. **Walk the tree in it.** At each of its own decisions the agent chooses an action by UCB1, and between them the other three seats play as the tuned expert, holding the cards the world dealt them. A node is what the agent has seen by then: the others' moves as the table saw them, the lance and who declared pares and juego, and its own hand after each draw. Worlds share a node exactly when the agent could not tell them apart there, so it plans its later decisions in the hand, a bet now and what to do if raised, knowing only what it would know then.
3. **Play out below the tree**, with the tuned expert in every seat, and score as the objective says: stones for `ismcts`, the game for `ismcts-game`, the [winning chance](#winning-chances) for `ismcts-chance`. Every edge on the path gets the value.
4. **Leave the expert only when sure.** The agent plays the action tried most if its mean beats that of the tuned expert's choice by more than two standard errors, and the expert's choice otherwise.

It searches for 0.1 s per decision, about 1,000 iterations with stones and 1,900 with the winning chance, but only 350 when every rollout plays to the end of the game. Its partners and opponents are a model, not players it optimises for, so like determinised Monte Carlo it reads the others only through the expert.

On the deals of seed 6001, 400 games each, its win rate against `tuned-expert` went:

| Version | `ismcts` | `ismcts-game` | `ismcts-chance` |
| --- | --- | --- | --- |
| Most visited action | 62.3% | 53.0% | 67.0% |
| Leaving the expert only when sure | 68.5% | | 70.5% |

The versions without the anchor of step 4 are kept as `ismcts-unanchored` and `ismcts-chance-unanchored`. Rolling out to the end of the game leaves it too few iterations, and the winning chance fixes that. Without the anchor of step 4 it went órdago with a fifth of its bets, accepted seven bets in ten and asked for mus a third as often as anyone else: choosing the best of noisy averages at each of its own decisions makes the lines with most of them look better than they are. With it, `ismcts-chance` and `determinised-chance` are even on the same deals, at 51.7% (48.0% to 55.4%).

On 200 deals from seed 7001, which none of these choices looked at, 400 games each, `ismcts-chance` beats `tuned-expert` in 73.0% of games (69.0% to 76.6%), searching for a fixed 0.1 s a decision, and `determinised-chance` in 53.2% (49.4% to 57.0%): a little ahead, though not surely.

### Counterfactual regret minimisation

`cfr` plays a policy that Monte Carlo CFR found for an abstraction of one hand, trained with `noaimus cfr`, which logs the run for the dashboard; wherever the policy has nothing to say, the agent plays as `tuned-expert`. The abstraction has versions, and every one is kept: the code plays any of them, a policy file says which it is for, and the checked-in policies are in `src/noaimus/agents/data/`, `cfr-v1.policy` and so on. `cfr-v1`, `cfr-v2`, `cfr-rnr` and `cfr-full` play them by name, and `cfr` is `cfr-v2`.

| Agent | Abstraction | Trained by | Information sets |
| --- | --- | --- | --- |
| `cfr-v1` | version 1 | CFR, 30 million hands | 125,739 |
| `cfr-v2`, `cfr` | version 2 | CFR, 60 million hands | 216,382 |
| `cfr-rnr` | version 2 | a restricted Nash response, 60 million hands | |
| `cfr-full` | version 2 with the pot and earlier bets | CFR, 60 million hands | 1,687,856 |

Each is trained again by `noaimus cfr` with its `--abstraction` and `--exploit`, the iterations and `--seed 1`; the runs are below.

**The abstraction (version 1).** The abstract game is the real hand with fewer choices, all of them legal moves of the real game, so a policy for it plays the real game as it is:

- the mus is asked for at most once a hand; in the next mus round the hand is cut
- cards are thrown as the expert throws them
- every bet is of 2 stones, and a bet is raised at most once in a lance; órdago, quiero and no quiero are as they are

Each seat has its own information sets, from its own cards only, never its partner's: its seat from the mano and the score, in three bands of stones still needed for each pair; in the mus round, its hand's worth in stones (as the expert counts it, 10 bands) and how many asked for mus before it; in a lance, its hand's strength there against one random hand (8 bands), which of the others take part, the moves of the lance so far, each as its kind and whether its own pair or the others made it, and the stones earlier lances left in the pot (3 bands). It forgets everything else, so it does not recall perfectly.

**Scoring and training.** A hand is drawn with a random score and mano, and scored by the [chance of winning the game](#winning-chances) from where it leaves the score, so the policy plays for the game; partners share that value and opponents have its complement. Training is external-sampling Monte Carlo CFR with regret matching+: in each hand one seat, in turn, explores all its actions while the other three play the current strategy. The policy is the average strategy.

**Exploitability.** At each checkpoint a best response for each pair is trained by the same method against the policy held fixed, for 400,000 hands, and then plays 40,000 against it, picking at each information set the action with the most regret. Exploitability is how far the two best responses' chances of winning add up above 1. Since the response is trained only for a while and is confined to the same abstraction, this is a lower bound on the policy's exploitability in the abstraction, and says nothing of what the abstraction itself gives away.

**The run.** `noaimus cfr runs/cfr.jsonl --iterations 30000000 --checkpoint-every 3000000 --seed 1` took 42 minutes of training on one thread, at about 12,000 hands a second, and met 125,739 information sets; the policy file is 1.9 MB.

| Hands | Exploitability | Win rate in its evaluation against `expert` |
| --- | --- | --- |
| 0 | 0.456 | 61.5% |
| 3,000,000 | 0.021 | 42.0% |
| 9,000,000 | 0.004 | 41.0% |
| 12,000,000 | −0.002 | 40.0% |
| 21,000,000 | −0.011 | 46.5% |
| 30,000,000 | −0.014 | 49.0% |

At step 0 the policy has nothing, so the agent is `tuned-expert`. The exploitability falls fast and then below zero: from about 12 million hands on, a best response trained for 400,000 hands can no longer beat the policy at all, so below about 0.01 the estimate measures the response's budget, not the policy. A best response trained ten times longer, for 4 million hands, finds +0.015 in the last policy, where the shorter one found −0.010.

**What it showed.** The policy is hard to exploit inside its abstraction and weak in the real game, which is what an abstraction can cost. On 200 deals from seed 7001 it wins 44.0% of games against `tuned-expert` (39.9% to 48.2%), losing 0.28 stones a hand in grande and 0.22 in chica, where the abstraction is crudest, while holding its own in pares and juego. It cuts the mus far too often, asking for it 22% of the time where `tuned-expert` asks 65%, which a single mus round invites, and it accepts 47% of bets against 20%. As an equilibrium it does not exploit weak players either: it beats `random` in 71.5% of games, where `tuned-expert` beats it in 89.5%.

Yet it beats `ismcts-chance`, the agent that beats `tuned-expert` in three games out of four, in 61.5% of games on the same deals (57.3% to 65.5%). The search reads the others and plays its rollouts as if they were `tuned-expert`; the CFR policy plays very differently, cutting the mus three times as often and accepting more bets, so the search reads it wrongly and is exploited. The three go round in a circle: `tuned-expert` beats `cfr`, `ismcts-chance` beats `tuned-expert`, and `cfr` beats `ismcts-chance`. A search is only as good as its model of the others.

**The abstraction (version 2).** Version 2 refines what version 1 lost most by:

- the mus is asked for in at most two rounds, where version 1 cut the hand after one
- bets are of 2 or 5 stones, still raised at most once in a lance; a real bet of 2 or 3 stones counts as one of 2, a larger one as one of 5
- hands are told apart by 16 strength bands in grande and chica, which every hand plays, and 8 in the other lances
- in place of the lance's whole sequence of moves, a seat sees what they leave: up to two bets, each its size and which pair made it, and what its partner did in the lance (nothing yet, passed or declined); and which pair cut the mus

Every part of an information set multiplies the others. A first draft also kept what earlier lances left in the pot and which pairs bet in them, and met 1.2 million information sets in its first million hands, still growing. Measured one part at a time, the score multiplied their number by 7, the strength by 6.7, the lance's bets by 4.6, and the pot and the earlier bets by 2.4 and 2.3; those last two were dropped, as the parts least likely to change a decision, and version 2 settles at about 216,000 information sets, under twice version 1's.

**Training on every core.** Version 2's training plays hands in batches of 65,536, each against the strategy as it stood when the batch began, in chunks of 1,024 that run side by side; each chunk's updates are added to the table in the order of the chunks, and each hand is drawn from its own number. So a run is the same on any number of threads, which a test checks. The table is split into 64 shards by key, so that the updates of a batch are added by every thread at once, and kept in single precision. On the development machine, a laptop with four cores and eight threads, it trains about 9,500 hands a second, against 4,900 on one thread.

**A restricted Nash response.** CFR looks for an equilibrium, which defends but does not try to win the most against anyone in particular: against the tuned expert it gains little. With `--exploit p`, in a share *p* of the training hands, drawn from each hand's own generator, the exploring seat's opponents play as `tuned-expert`, bluffs included and with every choice of the real game, instead of the strategy being learned. The policy learns to beat the expert where it can while still having to hold its own against the rest of the time's opponents, which keeps it hard to exploit; *p* sets the balance, from plain CFR at 0 to a best response to the expert at 1. `cfr-rnr` is trained with *p* = 0.5.

**Version 2 with everything (`full`).** The two parts version 2 dropped to stay small, what earlier lances left in the pot and which pairs bet in them, are kept in `full`, trained for as many hands as version 2: the comparison of the two shows what the parts are worth for the information sets they cost.

`noaimus cfr runs/cfr-full.jsonl --abstraction full --iterations 60000000 --checkpoint-every 6000000 --seed 1` took 1 hour 36 minutes of training on a machine with twelve threads, at about 10,200 hands a second, and met 1,687,856 information sets, nearly eight times version 2's; the policy file is 26 MB. Its log is kept in `runs/` (see [Keeping runs](#keeping-runs)).

| Hands | Exploitability | Information sets | Win rate in its evaluation against `expert` |
| --- | --- | --- | --- |
| 0 | 0.373 | 0 | 62.0% |
| 6,000,000 | −0.020 | 1,539,945 | 39.0% |
| 12,000,000 | −0.038 | 1,596,882 | 41.0% |
| 24,000,000 | −0.058 | 1,642,246 | 44.0% |
| 36,000,000 | −0.055 | 1,664,724 | 38.0% |
| 48,000,000 | −0.058 | 1,678,686 | 40.0% |
| 60,000,000 | −0.065 | 1,687,856 | 40.0% |

Nothing improves after about 24 million hands, and the best response's budget is far behind: its estimate is below zero from the first checkpoint on.

**What `full` showed.** The two parts cost more than they give. On 200 deals from seed 7001, `cfr-full` wins 44.0% of games against `cfr-v2` (40.0% to 48.1%) and 43.8% against `tuned-expert` (39.5% to 48.1%), where `cfr-v2` wins 46.2% (42.2% to 50.4%). Against all the others, the gap is widest in chica, where it wins 0.09 stones a hand and `cfr-v2` wins 0.32. The likely cause is the number of information sets: in 60 million hands version 2 meets each of its information sets about 280 times on average, and `full` about 35, so most of `full`'s are barely trained. The tournament is saved as `runs/cfr-versions.json`.

**CFR as a blueprint.** The search agents read the others, play their moves and play out through a *blueprint*, until now always `tuned-expert`. With the `blueprint` option, a CFR policy takes its place everywhere: in weighing the worlds, where a move's likelihood is the probability the policy gives its kind; in playing the others' moves in the tree and every seat in the rollouts; and as the choice the agent starts from and leaves only when sure. The expert remains wherever the policy has nothing to say, and makes the discards, as in the abstraction. A CFR policy's information sets need the moves of the round, so worlds hand back the moves they replayed, and a search steps its games through a record of them. `determinised-cfr` and `ismcts-cfr` are `determinised-chance` and `ismcts-chance` with `cfr-v2` as their blueprint.

**What the blueprint showed.** A search is as good as its model of the others, against those the model fits. On 200 deals from seed 7001, 400 games each, at 0.1 s a decision for ISMCTS:

| | Against the same search with the expert as blueprint | Against `cfr-v2` | Against `tuned-expert` |
| --- | --- | --- | --- |
| `determinised-cfr` | 68.8% (64.6% to 72.6%) | 55.5% (51.5% to 59.4%) | 43.2% (39.5% to 47.1%) |
| `ismcts-cfr` | 65.5% (61.0% to 69.7%) | 54.0% (50.1% to 57.9%) | 38.8% (35.1% to 42.5%) |

With the CFR policy as their model, both searches beat the same searches modelling the expert by a wide margin, and beat `cfr-v2` itself by a little: the policy that beat `ismcts-chance` in 63.7% of games (59.3% to 68.0%) no longer fools a search that expects it. Against the expert they lose, by 0.4 to 0.55 stones a hand in each of grande and chica. Modelling CFR, a search accepts nearly half the bets it is offered, 48% for both where the expert accepts 23%: it reads the others' moves as the policy would have made them, and the expert's come from other hands. The searches that model the expert beat it instead: `determinised-chance` in 76.8% of games (72.9% to 80.2%), `ismcts-chance` in 71.2% (67.0% to 75.1%).

So the agents go round in a circle, as they did with version 1: the searches modelling the expert beat the expert, the CFR policy and the searches modelling it beat those searches, and the expert beats the searches modelling CFR, and holds `cfr-v2` itself about even, at 53.8% (49.6% to 57.8%). None is best against all, and a search that knew which kind of player it faced, or a blueprint that held its own against both, such as `cfr-rnr`, would be the next step. The full ranking of the search agents is in [Search agents ranked](#search-agents-ranked).

### Search agents ranked

Every search agent, the CFR policies and `tuned-expert` played each other on 200 deals from seed 7001, which none of their choices looked at: 55 pairings of 400 games, 22,000 games in all. ISMCTS searches for a fixed 0.1 s a decision; determinised Monte Carlo plays a fixed 100 worlds, so its time per decision is what that took. The pairings were played six at a time, one per core of a six-core machine, and merged into one tournament, `runs/search-0.4.json`, since every pairing plays the same deals.

| Agent | Rating | 95% interval | Win rate against all | 95% interval | Stones per hand | Against `tuned-expert` | ms per decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `determinised-cfr` | 1556 | 1543 to 1570 | 58.8% | 56.7% to 60.7% | +1.40 | 43.2% (39.5% to 47.1%) | 47 |
| `cfr-rnr` | 1545 | 1535 to 1558 | 57.0% | 55.3% to 58.8% | +1.04 | 72.2% (68.1% to 76.1%) | 0.1 |
| `ismcts-cfr` | 1539 | 1527 to 1550 | 56.1% | 54.3% to 57.8% | +1.04 | 38.8% (35.1% to 42.5%) | 104 |
| `cfr-v2` | 1538 | 1528 to 1552 | 55.9% | 53.9% to 57.8% | +1.00 | 46.2% (42.2% to 50.4%) | 0.2 |
| `determinised-game` | 1515 | 1506 to 1528 | 52.4% | 50.9% to 53.9% | +0.17 | 75.5% (71.4% to 79.2%) | 286 |
| `determinised` | 1493 | 1484 to 1504 | 48.9% | 47.3% to 50.5% | +0.08 | 74.0% (70.0% to 77.7%) | 48 |
| `ismcts-game` | 1489 | 1477 to 1499 | 48.3% | 46.5% to 50.1% | −0.53 | 58.5% (54.2% to 62.7%) | 101 |
| `ismcts-chance` | 1479 | 1469 to 1489 | 46.7% | 45.0% to 48.3% | −0.97 | 71.2% (67.0% to 75.1%) | 104 |
| `determinised-chance` | 1473 | 1462 to 1483 | 45.8% | 44.1% to 47.5% | −1.36 | 76.8% (72.9% to 80.2%) | 49 |
| `ismcts` | 1457 | 1447 to 1468 | 43.2% | 41.7% to 44.8% | −1.16 | 74.0% (69.8% to 77.8%) | 101 |
| `tuned-expert` | 1415 | 1404 to 1427 | 37.0% | 35.2% to 38.8% | −1.25 | | 0.06 |

The ranking is not an order of strength, since the agents go round in a circle:

- **Every search that models the expert beats it**, from `ismcts-game` in 58.5% of games to `determinised-chance` in 76.8%, each with the whole interval above 50%. With a fixed time for each decision, `ismcts-chance`, the strongest search before the blueprint, beats it in 71.2% (67.0% to 75.1%).
- **CFR beats those searches.** `cfr-v2` and the two searches modelling it win 52% to 69% of their games against every search that models the expert, and take the top of the ranking.
- **The expert beats the searches modelling CFR**, `ismcts-cfr` in 61.3% of games and `determinised-cfr` in 56.8%, and holds `cfr-v2` about even, so it is last overall while beating two of the top four.
- **`cfr-rnr` comes nearest to beating everyone.** It beats the expert in 72.2% of games and every search that models the expert, in 59.8% to 65.5%, at a tenth of a millisecond a decision. It loses only to the agents that play like `cfr-v2`: to `cfr-v2` itself in 56.8%, and to the searches modelling it in 58.8% and 62.0%.

At these budgets ISMCTS is not ahead of determinised Monte Carlo: `ismcts-chance` and `determinised-chance` are even, at 53.5% (49.8% to 57.2%). The determinised agents' times were measured with six tournaments sharing the machine.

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

`tuned-expert` is the expert with the parameters found by CMA-ES, scored by matches won, with the default pool of `hand-strength`, `expert`, `self` and `random-low`:

```sh
uv run noaimus tune runs/expert-cma-mixed.jsonl --method cma-es --generations 150 --deals 100 --checkpoint-every 10 --seed 1
```

The run took 45 minutes on 8 processes. Each generation played 12 sets of parameters and their mean on 100 deals. The parameters are those of the last checkpoint, rounded to three decimals, in `src/noaimus/agents/tuned.py`. In its evaluations, on deals the tuning never played, its win rate against the expert rose from 50% for the untuned agent to 62.0% (57.3% to 66.5%) at the last checkpoint. On 500 deals from seed 2, used by neither, it beats the expert in 61.5% of 1000 games (59.5% to 63.4%), at +0.73 stones per hand.

It took four runs to get there, all from seed 1 with 150 generations, and each taught something:

| Run | Fitness | Pool | Against the expert | What went wrong |
| --- | --- | --- | --- | --- |
| 1 | Stones per hand | `random-low`, `hand-strength`, `expert` | 50.0% | Stones rose from +1.67 to +2.62 per hand without a single game more: it bluffed for stones and lost games on órdagos, which score none |
| 2 | Matches won | the same | 61.5% | It read every órdago as a bluff (`ordagos` 0.005), learned from `random-low`, the one opponent that bluffs wildly |
| 3 | Matches won | `hand-strength`, `expert`, `self` | 61.5% | It read every bet as weak (`opens` 0.02), and won only 78% against `random-low`, which the untuned expert beats 90% of the time |
| 4 | Matches won | `hand-strength`, `expert`, `self`, `random-low` | 62.0% | Nothing yet: this is `tuned-expert` |

Runs 2, 3 and 4 were played together on 300 deals from seed 2, 600 games between each two: run 4 beat run 3 in 56.7% of them and run 2 in 69.5%, and was the only one at least as good as the untuned expert against every opponent.

What the tuning changed, from the defaults:

| | Default | Tuned | What it does |
| --- | --- | --- | --- |
| `bet` | 0.5 | 0.956 | Opens a bet only with a near-certain winner… |
| `steal` | 0.35 | 0.001 | …unless it speaks last, when it bets with anything |
| `margin` | 0.1 | 0.217 | Needs better than break-even odds to accept |
| `opens` | 0.6 | 0.268 | Reads an opening bet as a weak signal… |
| `their_bluffs` | 0.15 | 0.016 | …but not as a bluff |
| `ordagos` | 0.85 | 0.941 | Takes an órdago to mean a very good hand |
| `desperate`, `ordago` | 0.15, 0.5 | 0.671, 0.927 | Calls órdago whenever it is well behind, but only with an almost sure hand |
| `scale` | 8 | 3.49 | Sees the game as lost or won sooner when the score is uneven |
| Bluffs by lance | 0 | grande 0.04, chica 0.05, pares 0.85, juego 0.79, punto 0.92 | Bluffs most of the time it would pass in pares, juego and punto, almost never in grande and chica |

Its bluffs in pares and juego come cheap: only those who have pares or juego play those lances, so a bet there gives little away, and an opponent who holds them and accepts would have won anyway. Over the whole game a third of its bets are bluffs. It has only been tuned and tested against these opponents: a player who calls its bluffs in pares and juego, or punishes its steals from the last seat, may well beat it.

## Explanations

Every agent can say why it makes a decision: `agent.explain(observation)` makes the decision `act` would, drawing any random choice the same way, and returns it with an `Explanation`:

| Part | Holds |
| --- | --- |
| `summary` | A sentence a player can read |
| `factors` | The quantities that weighed in it, each with its name and value, and either the threshold a rule compared it with or, for an attribution, how far it pushed towards the action |
| `options` | The actions weighed, each with what the agent made of it: a probability, a mean value, a number of visits |

An agent that cannot say why gives its decision and no reasons.

**Heuristic agents** name the rule that decided and the numbers it compared. The expert, holding S 7 6 5 against a bet of 5 in grande: "Declines envido 5: it has a 1% chance of beating them in grande, reading their bet as a sign of a good hand, less than the 50% that would make risking 5 stones worth more than giving up 1." Discarding, it weighs every discard by what the hand it leaves is worth after the draw, and a tuned expert says when it bluffs and how often it does. `hand-strength` names the strength it compared and its threshold, `random` the chance it gave each action, and `passive` its one rule.

**CFR agents** give how often their policy plays each choice where they stand, read from the policy, and say that it mixes its choices on purpose; where they play as the expert, discarding or where the policy never met the situation, they say so and give the expert's reasons.

**Search agents** give each action they weighed with what the search made of it, and some of the ways they took the hidden cards to lie. Determinised Monte Carlo gives each action's mean value over the deals it searched, with its standard error, and says whether it left the expert's choice and by how much; ISMCTS gives each action tried at the root with its visits, mean and spread. Values are in stones, or as a chance of winning the game for the objectives that play for it. `ismcts-chance`, at 12 to 30 with R R C 7 as mano in grande: "Plays envido 5: it tried it most, in 341 of 1024 iterations, and it came to a 13% chance of winning the game on average." The worlds shown, five, are the four hands of deals drawn by `deal_worlds` in the core as the search draws its own, from the same key and weighed the same way by how well they explain the others' moves: after an opponent's bet in grande, the hands dealt to it are mostly those with kings.

**Neural agents** give the probability of each action their policy might have played, and the features of the [encoding](ENVIRONMENT.md#encoding) that moved the one it chose most, by name. An attribution says how much a feature moved the action's log-odds, log *p* / (1 − *p*), from the typical observation, the mean of every encoded decision in 40 games between tuned experts (kept in `src/noaimus/agents/data/typical.npy`, since agents may not play games of their own, and written again by `python -m noaimus.runner.typical`), to the one seen: positive for a feature that pushed towards the action, negative for one that pushed away. Log-odds rather than the probability, since a policy is often all but sure of its choice, and its probability then barely moves even when a feature counts; the typical observation rather than one with every feature at 0, since a blank observation is unlike any the network met, and against it what every position shares, the rules among them, would be credited with the decision.

Two methods are available, and their attributions both add up to the change in log-odds:

- **Integrated gradients**, the default: the gradient averaged along the straight line from the typical observation to the one seen, times how far each feature moved. Its total is right within the error of the average, which 64 steps keep small.
- **Sampled Shapley values**, `NeuralAgent(..., attribution="shapley")`: in 16 random orders the features are switched from their typical value to theirs one at a time, each credited with the change it makes. Its total is exact, and a feature at its typical value is credited with nothing.

A network also says what it would do with one card of its hand swapped for a card of another rank, each rank of the hand for each of the others, the card put in being one it neither holds nor threw away: what it would most likely play then, and the chance it would then give the action it chose. The swap that would most change its mind is told in the summary.

`ppo-v2`, holding S 7 6 5 against a bet of 5 in grande at 12 to 30: "Plays no quiero, which its policy gives a 100% chance; in log-odds, most moved by bet: open (−2.0), score: them (−1.8), bet: stake (+1.5). … With R in place of 5, it would most likely play quiero." The Shapley values put the same three first, and a king in place of any of its cards is the only swap that makes it accept.

### Checking the explanations

An attribution can look plausible and still say little about the network. `python -m noaimus.runner.checks faithfulness|robustness|seeds` tests those of `ppo-v2` on the decisions it makes in 20 games against `tuned-expert`, 993 decisions in all, each explained for the action it likes most, and keeps what it found in `runs/explanations/`, which the dashboard draws. Attributions are compared over the features that differ from the typical observation, the only ones they can credit, by their rank correlation.

**Faithfulness: the explanations follow the network.**

| Test | Integrated gradients | Shapley values |
| --- | --- | --- |
| Rank correlation with the attributions of the network with its heads drawn anew | 0.22 | 0.22 |
| … with every weight drawn anew | −0.03 | −0.02 |
| Change in log-odds with the top feature set to its typical value, against a random one | 1.98 against 0.10 | 2.06 against 0.11 |
| … the top 3, against 3 at random | 1.94 against 0.25 | 2.14 against 0.24 |
| … the top 5, against 5 at random | 2.38 against 0.39 | 2.47 against 0.32 |

With every weight drawn anew, the attributions are unrelated to the trained network's, so they come from what it learned rather than from the inputs alone; with only the heads drawn anew, they keep a little of their order, as the trained hidden layers remain. Setting the most credited feature to its typical value moves the decision about twenty times as far as setting a random one. Three features move it little more than one, and sometimes less, since features act together: taking away the second can undo some of what taking away the first did.

**Robustness: the explanations ignore what should not matter.** Moving every suit round, and swapping a rey for a 3 or an as for a 2 in 8 reyes in the 866 decisions where the hand had one and no card had been thrown, changes no attribution at all, by either method: the encoding counts cards by rank, so the network cannot tell such hands apart. The Shapley values sampled from two seeds agree, with a rank correlation of 0.93 and 86% of the five largest in common; the two methods agree as much with each other, at 0.92.

**Across networks trained alike.** `ppo-v2` was trained twice more with its recipe, with seeds 2 and 3 in place of 1 (`runs/ppo-v2-seed2.jsonl`, `runs/ppo-v2-seed3.jsonl`, which keep the evaluations every 250,000 games and the last league, without the bets by lance of each game), and the three networks explained the same 993 decisions, each for the action `ppo-v2` likes most (`python -m noaimus.runner.checks seeds`). The other two like that action most in 80% of them. Their attributions agree with `ppo-v2`'s by integrated gradients, a rank correlation of 0.43 and 58% of the five largest in common; by shapley, a rank correlation of 0.45 and 59% of the five largest in common. That is far above the agreement with a network whose weights are drawn anew, about 0, but far below that of two seeds of the Shapley sampling, 0.93: networks trained alike share their broad reading of a position, mostly the same few features at the top, but not the order of the rest. An explanation says how the one network weighs a decision, not how any network trained this way would.

### Probes

What do a network's hidden layers know? `python -m noaimus.runner.probes` reads concepts from `ppo-v2`'s inputs and from each of its hidden layers by ridge regression, on its decisions in 200 games against `tuned-expert` with every hand whole, 9,509 in all. Each probe is fitted on three quarters of the games, its penalty chosen by holding out each of those quarters in turn, and scored by its R² on the decisions of the last quarter, 2,427 of them. The same layers of a network with its weights drawn anew show how much any such layer would make of the inputs. The results are kept in `runs/explanations/probes.json`.

| Concept | Inputs | Hidden layer 1 | Hidden layer 2 | Layer 1, weights drawn anew | Layer 2, weights drawn anew |
| --- | --- | --- | --- | --- | --- |
| Own strength in grande | 1.00 | 0.99 | 0.95 | 0.99 | 0.96 |
| Partner's strength in grande | 0.14 | 0.08 | 0.05 | 0.07 | 0.05 |
| Partner's strength in chica | 0.12 | 0.07 | 0.06 | 0.06 | 0.06 |
| Partner has pares | 0.21 | 0.19 | 0.16 | 0.20 | 0.19 |
| Partner has juego | 0.10 | 0.06 | 0.04 | 0.05 | 0.04 |
| Best opponent's strength in grande | 0.32 | 0.28 | 0.21 | 0.26 | 0.21 |

Its own strength, a feature of the encoding, is read from every layer, as it should be. What it cannot see is another matter: the inputs tell a little of the partner's and the opponents' hands, through their bets and declarations, and the hidden layers keep less of that than the inputs hold, the second less than the first, and no more than layers with their weights drawn at random. `ppo-v2` does not work out what the others hold: it plays on its own hand and the state of the table, which fits how often it folds, and what a player who bets with anything takes from it.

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

### Keeping runs

Runs are trained on one machine and looked at on others, so the repository keeps what the dashboard needs and leaves out what is only bulky:

| Kept | Where | Why |
| --- | --- | --- |
| Every run log (`.jsonl`) and saved tournament (`.json`) | `runs/`, and the directories below it | Every chart and table of the dashboard is drawn from them; git compresses a log about tenfold |
| The last policy of a run worth keeping, added with `git add -f` | `runs/`, where its checkpoint names it | The games of its last evaluation can be played again |
| The same policy, under the run's name, with an entry in `AGENTS` and `POLICIES` | `src/noaimus/agents/data/` | It can be played, watched and put in tournaments by name |

The other policies stay on the machine that trained them; `.gitignore` leaves out every file in `runs/` but logs and tournaments. A run checkpoints ten policies, which for `full` would be about 60 MB in git for each run, and a file committed stays in the history and in every clone for good, even once deleted. Without them, a run's curves and evaluations are all on every machine, but only the games of checkpoints whose policy is there can be played again; the dashboard says so for the others. The same policy in two places costs nothing, since git keeps a file once. GitHub refuses a file over 100 MB, so a policy that grows past that would need Git LFS.

Two machines that both train should give their runs different names, so that no log is written on both.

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
| tuned-expert | 1760 | 1742 to 1777 | 80.2% | 78.6% to 81.7% | +2.36 |
| expert | 1707 | 1690 to 1725 | 74.2% | 72.8% to 75.4% | +1.67 |
| hand-strength | 1624 | 1609 to 1643 | 64.1% | 62.3% to 65.8% | +1.16 |
| random-low | 1421 | 1408 to 1433 | 38.5% | 37.1% to 39.8% | −1.15 |
| random | 1399 | 1383 to 1414 | 35.9% | 34.3% to 37.6% | −2.82 |
| passive | 1089 | 1055 to 1122 | 7.2% | 5.8% to 8.9% | −1.80 |

How often the team on the left beats the one above:

| | tuned-expert | expert | hand-strength | random-low | random | passive |
| --- | --- | --- | --- | --- | --- | --- |
| tuned-expert | – | 62.7% | 64.0% | 87.5% | 89.2% | 97.5% |
| expert | 37.2% | – | 65.8% | 89.5% | 91.5% | 86.8% |
| hand-strength | 36.0% | 34.2% | – | 80.8% | 87.5% | 82.0% |
| random-low | 12.5% | 10.5% | 19.2% | – | 52.0% | 98.0% |
| random | 10.8% | 8.5% | 12.5% | 48.0% | – | 99.8% |
| passive | 2.5% | 13.2% | 18.0% | 2.0% | 0.2% | – |

Stones per hand in each lance, won minus lost:

| Team | Grande | Chica | Pares | Juego | Punto |
| --- | --- | --- | --- | --- | --- |
| tuned-expert | +1.03 | +0.77 | +0.20 | +0.25 | +0.12 |
| expert | +0.71 | +0.51 | +0.25 | +0.12 | +0.09 |
| hand-strength | +0.63 | +0.38 | +0.12 | −0.08 | +0.10 |
| random-low | −0.64 | −0.33 | −0.03 | −0.13 | −0.03 |
| random | −1.88 | −1.08 | +0.16 | −0.01 | −0.01 |
| passive | −0.55 | −0.54 | −0.42 | −0.11 | −0.18 |

How each team plays. Every agent chooses in a few hundredths of a millisecond or less:

| Team | Mus | Bets | Órdagos | Bluffs | Accepts |
| --- | --- | --- | --- | --- | --- |
| tuned-expert | 62.9% | 29.8% | 2.5% | 35.2% | 26.8% |
| expert | 68.6% | 27.8% | 1.0% | 2.1% | 23.6% |
| hand-strength | 57.5% | 26.1% | 0.0% | 0.0% | 33.9% |
| random-low | 49.7% | 49.7% | 0.3% | 50.7% | 74.6% |
| random | 50.4% | 94.5% | 2.8% | 50.8% | 89.6% |
| passive | 0.0% | 0.0% | 0.0% | – | 0.0% |

The matrix shows something the ranking hides. The passive agent loses to everything, but not in the order of the ranking: the random agents beat it almost every game by betting into an opponent that never accepts, while the two hand-set heuristics, which bet only on good hands, let it win about one game in six. The tuned expert, which bets from the last seat with anything, beats it 39 games in 40.

### Things to watch for

- **Variance.** Mus is high-variance. A difference in win rate means nothing without enough games to separate it from noise; state the number of games and the interval with every result.
- **Non-transitivity.** A ranking alone is misleading in a bluffing game. Always keep the head-to-head matrix.
- **Overfitting to the pool.** An agent trained or tuned against the evaluation opponents will look better than it is. Keep some opponents out of training.
- **Exploitability.** How much a best-responding opponent could win against a strategy is the theoretically right measure of robustness, but computing it exactly is not feasible for the full game. An approximation is to train a fresh agent specifically against the frozen strategy and see how much it wins.
- **Rule variant.** Results from 8 reyes to 40 do not automatically carry over to other variants. State the configuration with every result.
