# Reproducing the results

Every result in these documents comes from a file in `runs/` or `src/noaimus/agents/data/`, and every one of those can be made again from the command below it. This page lists them, says how long each takes and how exactly it reproduces, and names what does not yet reproduce.

## Setting up

Install [uv](https://docs.astral.sh/uv/) and run `uv sync` in the repository. That installs Python 3.12 (pinned in `.python-version`), every Python dependency at the version in `uv.lock`, and builds the Rust core with [maturin](https://www.maturin.rs/). The build needs Rust: `rust-toolchain.toml` pins the version, 1.99.1, which [rustup](https://rustup.rs/) uses, after `rustup toolchain install 1.99.1` if it is missing; without rustup, maturin fetches a compiler itself. The Rust dependencies are pinned in `core/Cargo.lock`.

Every command below runs from the repository with `uv run`. Results were found on a six-core Windows 10 PC; the times are from it.

## Checking without training

Nothing needs training to check the numbers in the documents. The trained policies and networks are committed (`src/noaimus/agents/data/`), and so is every run log and tournament the documents quote:

```sh
uv run noaimus report runs/search-0.4.json   # the tables of a saved tournament
uv run noaimus serve                         # every run and tournament, in the Dashboard tab
```

## How exactly a result reproduces

A seed fixes everything random: the deals of a tournament follow from its seed and how many deals it has, and an agent draws its choices from its own seed. So, with the same code:

- **Exactly, on any machine**: the games between agents that decide by their seed alone, which is every agent but the searches. `tests/test_reproduce.py` plays a small saved tournament of one agent of each such kind again in every test run, in CI on Linux as well as on Windows, and fails if a single move differs.
- **Exactly, on the same machine**: tuning and CFR. Re-running `runs/hand-strength.jsonl` from the settings its log records gave the same 144 records, game for game; one parameter of one trial differed in its sixteenth digit.
- **Statistically only**: anything with ISMCTS, which searches for a fixed time a decision (0.1 s), so that a faster or busier machine searches more or less and plays other moves; and PPO training, whose arithmetic in PyTorch may round differently on other processors. The same command gives an agent of the same strength, within the intervals reported, not the same weights.

A result reproduces with the code that made it, and the commands and their defaults change between versions. Run logs and saved tournaments record that code since version 0.6.0: the package version, the git commit, whether it had changes not yet committed, and the command line, under `code`. Older files record their seed and settings but not the commit; their commits are those that added them to `runs/`, found with `git log -- <file>`.

## Training

Each log's first line holds its method, seed and settings, from which its command is read again.

The times are of training alone, as the log's last line records them; the evaluations along the way add to them.

| Result | Command | Time |
| --- | --- | --- |
| `runs/hand-strength.jsonl`, the hand-strength agent tuned | `noaimus tune runs/hand-strength.jsonl --trials 60 --deals 10 --checkpoint-every 6 --step-size 0.05 --opponents random-low hand-strength expert --evaluation-deals 30 --seed 2` | under a minute |
| `runs/expert-cma-stones.jsonl`, tuning run 1 of [Tuned agents](STRATEGIES.md#tuned-agents) | `noaimus tune runs/expert-cma-stones.jsonl --method cma-es --generations 150 --checkpoint-every 10 --seed 1 --fitness stones --deals 50 --opponents random-low hand-strength expert` | 14 minutes on 8 processes |
| `runs/expert-cma.jsonl`, run 2 | `noaimus tune runs/expert-cma.jsonl --method cma-es --generations 150 --checkpoint-every 10 --seed 1 --fitness wins --deals 100 --opponents random-low hand-strength expert` | 38 minutes |
| `runs/expert-cma-self.jsonl`, run 3 | `noaimus tune runs/expert-cma-self.jsonl --method cma-es --generations 150 --checkpoint-every 10 --seed 1 --fitness wins --deals 100 --opponents hand-strength expert self` | 39 minutes |
| `runs/expert-cma-mixed.jsonl`, run 4, the parameters of `tuned-expert` | `noaimus tune runs/expert-cma-mixed.jsonl --method cma-es --generations 150 --checkpoint-every 10 --seed 1 --fitness wins --deals 100 --opponents hand-strength expert self random-low` | 45 minutes |
| `runs/cfr.jsonl`, `cfr-v1.policy` | `noaimus cfr runs/cfr.jsonl --abstraction v1 --iterations 30000000 --checkpoint-every 3000000 --seed 1` | 43 minutes on one thread |
| `runs/cfr2.jsonl`, `cfr-v2.policy`, which `cfr` plays | `noaimus cfr runs/cfr2.jsonl --abstraction v2 --iterations 60000000 --checkpoint-every 6000000 --seed 1` | 2.0 hours |
| `runs/cfr-rnr.jsonl`, `cfr-rnr.policy` | the same as `cfr2`, to `runs/cfr-rnr.jsonl`, with `--exploit 0.5` | 4.1 hours |
| `runs/cfr-full.jsonl`, `cfr-full.policy` | `noaimus cfr runs/cfr-full.jsonl --abstraction full --iterations 60000000 --checkpoint-every 6000000 --seed 1` | 1.6 hours on 12 threads |
| `runs/ppo.jsonl`, `ppo-v1.pt` | `noaimus selfplay runs/ppo.jsonl --games 1000000 --checkpoint-every 25000 --workers 6 --seed 1 --evaluation-opponents tuned-expert expert cfr hand-strength random-low random passive` | 3.5 hours on 6 processes |
| `runs/ppo-v2.jsonl`, `ppo-v2.pt` | `noaimus selfplay runs/ppo-v2.jsonl --games 1000000 --games-per-update 512 --checkpoint-every 25000 --evaluate-every 2 --self-play 0.3 --past 0.1 --anneal --separate-value --workers 6 --seed 1 --evaluation-opponents tuned-expert expert cfr hand-strength random-low random passive` | 3.4 hours on 6 processes |
| `runs/ppo-v2-seed2.jsonl`, `-seed3`, for [Across networks trained alike](STRATEGIES.md#checking-the-explanations) | the `ppo-v2` command with `--workers 5` and `--seed 2` or `--seed 3` | 5.3 and 4.4 hours on 5 processes |
| `runs/ppo-v3.jsonl`, `ppo-v3.pt`: `ppo-v2`'s recipe with `random` among the fixed opponents | the `ppo-v2` command, to `runs/ppo-v3.jsonl`, with `--opponents tuned-expert expert cfr determinised-chance-20 random-low random` | 3.2 hours on 6 processes |

The policy files were trained by the logs above: each has within 1% of the information sets its log ends with. The CFR logs did not record their abstraction when they were run, and the default has since changed from v1 to v2; the policy files record theirs, and the commands above give each. A trained network or policy is saved next to its log in `runs/`, which git leaves out; the ones the agents play are copied to `src/noaimus/agents/data/`.

**Shortening a log.** A self-play log logs a tournament at every evaluation and league, which makes it larger than GitHub takes. The committed logs keep some of them, cut down from the whole log by `python -m noaimus.runner.trim`:

```sh
uv run python -m noaimus.runner.trim runs/ppo.jsonl.full runs/ppo.jsonl --every 2
uv run python -m noaimus.runner.trim runs/ppo-v2-seed2.jsonl.full runs/ppo-v2-seed2.jsonl --every 5 --leagues last --drop-lance-play
```

Run on the whole logs of this machine, these give the committed `ppo.jsonl`, `ppo-v2-seed2.jsonl` and `ppo-v2-seed3.jsonl` byte for byte. `ppo-v2.jsonl` is whole.

## Tournaments

A tournament file holds its seed, deals and agents, so `noaimus tournament --agents <its agents> --deals <deals> --seed <seed> --save <file>` plays it again.

| Result | Agents | Deals, seed |
| --- | --- | --- |
| `runs/baselines.json`, `runs/baselines-0.3.json` | the baselines, and `tuned-expert` in the second | 40 from seed 1; 200 from seed 1 |
| `runs/done-when.json` | `tuned-expert`, `expert` | 500 from seed 2 |
| `runs/cfr-versions.json` | `cfr-full`, `cfr-v2`, `cfr-rnr`, `tuned-expert`, `expert`, `random` | 200 from seed 7001 |
| `runs/search-0.4.json` | every search agent, the CFR policies and `tuned-expert` | 200 from seed 7001 |
| `runs/rl/<a>-vs-<b>.json` | each network against one agent | 200 from seed 7001 |
| `runs/everyone.json.gz` | every agent, `ppo-v3` included, `cfr-v2` as `cfr` | 200 from seed 7001 |
| `runs/ppo-v3-tournament.json.gz` | `ppo-v3` against `tuned-expert`, `expert`, `cfr`, `hand-strength`, `random`, `random-low` and `ppo-v2`, by `python analysis/scripts/ppo_v3_tournament.py` | 200 from seed 7001 |
| `runs/random-variants-ppo-v2.json.gz`, `-ppo-v3` | a network against random agents that bet half the time or almost always, small or of any size, by `python analysis/scripts/random_variants.py ppo-v2` (or `ppo-v3`) | 200 from seed 7001 |
| `runs/tuned-runs.json` | `run1-stones`, `run2-pool`, `run3-self` and `run4-mixed`, the last checkpoints of the four tuning runs (`run4-mixed` is `tuned-expert` before rounding), `expert` and the baselines | 300 from seed 2 |

`noaimus tournament` plays its pairings one after the other. Tournaments from the same seed on as many deals play the same deals, so a long one can be played a pairing at a time, in several processes, and merged; `python -m noaimus.runner.everyone` does that for `runs/everyone.json.gz`, reusing every pairing already saved on those deals and saving each new one as it ends, so a stopped run picks up where it left off. `search-0.4.json` was played six pairings at a time in the same way, before that module existed.

The first three tuning runs are agents by those names, with their logs' last parameters, and replay the games of `tuned-runs.json`; `run4-mixed` is not, as `tuned-expert` plays its parameters rounded.

## The checks of the explanations

| Result | Command | Time |
| --- | --- | --- |
| `src/noaimus/agents/data/typical.npy`, the baseline of the attributions | `python -m noaimus.runner.typical` | minutes |
| `runs/explanations/faithfulness.json`, `robustness.json` | `python -m noaimus.runner.checks faithfulness`, `robustness` | minutes |
| `runs/explanations/seeds.json` | `python -m noaimus.runner.checks seeds`, after the two seed runs above | about a minute |
| `runs/explanations/probes.json` | `python -m noaimus.runner.probes` | minutes |

## The figures of the analysis

The analysis of `ppo-v2`'s weakness against `random`, and of `ppo-v3`, which fixes it, is drawn from the files in `analysis/data/`, which the scripts in `analysis/scripts/` write. Each runs from the repository with `uv run python`, in minutes.

| Script | Writes |
| --- | --- |
| `analysis/scripts/global_shap.py` | `groups.dat`, `groups_plot.dat` and `top_features.dat`, the mean size of `ppo-v2`'s Shapley values by group of features and by feature; and, facing a bet, `bet_groups_*.dat`, `dependence_*.dat` and `accept_*.dat`, how often each network accepts or raises by the strength of its hand. With `fold random`, the same curves against `random`, as `accept_*_vs_random.dat` |
| `analysis/scripts/bet_baseline.py` | `betbase_groups_*.dat` and `betbase_dependence_*.dat`: the same Shapley values with the mean of the decisions facing a bet as the baseline, and the dependence of the hand's strength on it |
| `analysis/scripts/local_example.py` | nothing: it prints the explanations of a few decisions where `ppo-v2` declines a bet with a middling hand in grande |
| `analysis/scripts/ppo_v3_tournament.py`, `random_variants.py` | `ppo_v3.dat` and `random_variants_*.dat`, from the tournaments above |

The scripts load `ppo-v3` from `runs/ppo-v3-1000000.pt`, or from the file `PPO_V3` names.

## Not reproducible yet

- **ISMCTS plays by the clock.** Its tournaments, `search-0.4.json`, the `rl/` ones with an ISMCTS agent, and `everyone.json.gz`, reproduce only statistically. A search by a fixed number of iterations would make them exact.
