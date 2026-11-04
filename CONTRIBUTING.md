# Contributing

NoAIMus is at an early stage, so the most useful contributions right now are to the design itself: corrections to the rules, and input on the [open decisions](ROADMAP.md#open-decisions).

## Setup

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/), and the rules engine also exists in Rust, which needs a stable [Rust toolchain](https://rustup.rs/) (`rustup default stable`).

```sh
uv sync                     # create .venv, build the Rust core and install the dev tools
uv run pre-commit install   # run the checks below on every commit
```

| Command | Does |
| --- | --- |
| `uv run pytest` | Runs the tests |
| `uv run ruff check` | Lints |
| `uv run ruff format` | Formats |
| `uv run mypy` | Type-checks, in strict mode |
| `cargo test --manifest-path core/Cargo.toml` | Runs the Rust core's own tests |
| `cargo clippy --manifest-path core/Cargo.toml --all-targets -- -D warnings` | Lints the Rust core |
| `cargo fmt --manifest-path core/Cargo.toml` | Formats the Rust core |

CI runs all of these checks on every pull request. `uv sync` and `uv run` rebuild the core whenever its sources change. The cargo commands build against the Python in `.venv`, so run `uv sync` once before them.

Code is formatted in the [Black](https://black.readthedocs.io/) style with its default line length of 88. The project formatter is `ruff format`, which reproduces Black's output, so editors set up with Black at its defaults produce the same result. Formatting is never discussed in review: run the formatter and commit what it produces.

## Layout

| Path | Contents |
| --- | --- |
| `src/noaimus/engine/` | Rules engine. Standard library only. |
| `core/` | The rules engine in Rust, built as `noaimus._core` |
| `src/noaimus/core/` | `FastGame`, the Rust core with the interface of the Python engine |
| `src/noaimus/env/` | Agent interface, observation encoding, framework adapters |
| `src/noaimus/agents/` | Strategies |
| `src/noaimus/runner/` | Games, tournaments, logging, run logs |
| `src/noaimus/training/` | Training and tuning runs |
| `src/noaimus/web/` | Browser app for playing, watching and replaying, and the dashboard. Standard library only. |
| `src/noaimus/lan/` | LAN server: tables that people on the local network join from the browser, over WebSockets |
| `tests/` | Tests |

## Principles

**The rules document is the specification.** [docs/RULES.md](docs/RULES.md) defines correct behaviour. If the engine and the document disagree, one of them has a bug; fix whichever is wrong, and never leave them out of step. A change to the rules changes the document and the engine together.

**Every rule has a test.** Mus has many edge cases — ties by position, pares held by only one pair, the game ending mid-count. Each one needs a test that names the rule it checks.

**The Rust core plays the same games.** The Python engine is the reference; the core in `core/` must agree with it on every state, from the same seed and actions, and a test plays both side by side to check it. A rule changes in both, in the same pull request.

**The engine stays independent.** The rules engine must not depend on any RL or search framework, or on any other third-party package; a test enforces this. Framework code belongs in the wrapper layer described in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

**Results are reproducible.** Anything random takes a seed. A reported result comes with the seed, the configuration and the number of games behind it.

**Agents do not cheat.** An agent receives only the observation defined by the environment. It must not reach into the engine for hidden cards, even for convenience during development. That covers the partner's cards as much as the opponents': the two agents of a pair are separate players, and must not share anything between them that the table could not see. Tests check that an observation holds no card but the player's own, and that the agents package does not import the game behind it.

## Branching

The repository follows [git flow](https://nvie.com/posts/a-successful-git-branching-model/). Two branches live forever:

- **`main`** — released history only. Every commit on it is a release and carries a version tag.
- **`develop`** — the integration branch, and the default branch on GitHub. Day-to-day work lands here.

Everything else is a short-lived branch, deleted once merged:

| Branch | Starts from | Merges into | Used for |
| --- | --- | --- | --- |
| `feature/<name>` | `develop` | `develop` | New work: a rule, an agent, a document |
| `release/<version>` | `develop` | `main` and `develop` | Preparing a release: version bump, final fixes, no new features |
| `hotfix/<version>` | `main` | `main` and `develop` | An urgent fix to something already released |

Nothing is committed directly to `main` or `develop`; changes arrive through a pull request from one of the branches above. Merges use a merge commit (`--no-ff`) so each feature, release and hotfix stays visible in the history.

Branch names are lowercase and hyphenated: `feature/hand-comparison`, `release/0.1.0`, `hotfix/0.1.1`.

Releases are tagged on `main` as `v<version>` using [semantic versioning](https://semver.org/). Versions stay at `0.x` until 1.0.0, which ships with milestone 9; the [release plan](ROADMAP.md#releases) maps each version to its milestones.

A feature from start to finish:

```sh
git switch develop && git pull
git switch -c feature/hand-comparison
# ...commit...
git push -u origin feature/hand-comparison
# open a pull request into develop
```

A release from start to finish:

```sh
git switch develop && git pull
git switch -c release/0.2.0
# bump the version in pyproject.toml, run `uv lock`, mark the release in ROADMAP.md
git push -u origin release/0.2.0
# open a pull request into main, and once it is merged:
git switch main && git pull
git tag -a v0.2.0 -m "Release 0.2.0" && git push origin v0.2.0
gh release create v0.2.0 --verify-tag --title "0.2.0" --notes-file notes.md
# open a pull request from release/0.2.0 into develop, then delete the branch
```

Each release gets a [GitHub release](https://github.com/Alberto-cd/NoAIMus/releases) on its tag, with notes on what it delivers.

The `git flow` command-line extension automates these steps but is not required.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org/): a type, an optional scope, and a short summary in the imperative, lowercase and without a full stop.

```
feat(engine): compare hands for grande and chica
fix(scoring): end the game as soon as the target is reached
docs: describe the bet response order
```

| Type | Used for |
| --- | --- |
| `feat` | A new capability: a rule, an agent, a metric |
| `fix` | A bug fix |
| `docs` | Documentation only |
| `test` | Adding or correcting tests |
| `refactor` | A code change that neither fixes a bug nor adds a capability |
| `perf` | A performance improvement |
| `style` | Formatting only, with no change in behaviour |
| `ci` | CI workflows and the checks they run |
| `chore` | Tooling, dependencies, repository upkeep |

A change that breaks existing behaviour or interfaces adds `!` after the type (`feat!:`) and explains the break in the commit body.

## Adding a strategy

1. Describe it in [docs/STRATEGIES.md](docs/STRATEGIES.md): the idea, what it needs for training, and any known weaknesses.
2. Implement it against the common agent interface.
3. If it is trained, commit the training script and configuration alongside it.
4. Run it through the standard evaluation against the fixed baselines and include the results.

## Reporting a rules problem

Mus is played differently from region to region, so say which of these it is:

- **An error** — the document or engine contradicts the variant it claims to implement.
- **An ambiguity** — the document does not say what happens in some situation.
- **A variant request** — a different way of playing that you would like supported as an option.

Include a concrete example: the four hands, who is mano, the actions taken, and the result you expected.

## Language

Code, comments and documentation are in English. Game terms keep their Spanish names (mus, envido, órdago, pares, juego, mano) since those are the names players use and they have no good translations.
