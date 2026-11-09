"""The `noaimus` command."""

import argparse
import os
import random
from collections.abc import Sequence
from pathlib import Path

from noaimus.agents import AGENTS, TUNABLE, HumanAgent
from noaimus.engine import Action, GameConfig, Kings
from noaimus.env import (
    Agent,
    Environment,
    Observation,
    action_text,
    award_text,
    hand_text,
)
from noaimus.runner.game import GameRecord, agent_seeds, play_game, play_out, replay
from noaimus.runner.log import load, save
from noaimus.runner.report import report
from noaimus.runner.results import load_tournament, save_tournament
from noaimus.runner.runs import REFERENCE, EvaluationSettings, Stats, Trial
from noaimus.runner.tournament import Team, play_tournament
from noaimus.training import (
    ABSTRACTIONS,
    FITNESS,
    SELF,
    CfrSettings,
    CmaSettings,
    SelfPlaySettings,
    TuningSettings,
    train_cfr,
    train_selfplay,
    tune,
)
from noaimus.web import serve


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="noaimus", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    play = commands.add_parser("play", help="play a game against agents")
    play.add_argument("--partner", choices=AGENTS, default="hand-strength")
    play.add_argument("--opponents", choices=AGENTS, default="hand-strength")
    play.add_argument("--log", type=Path, help="file to save the game record to")

    compare = commands.add_parser("tournament", help="compare agents with each other")
    compare.add_argument(
        "--agents",
        nargs="+",
        choices=AGENTS,
        default=list(AGENTS),
        metavar="AGENT",
        help=f"two or more of {', '.join(AGENTS)}; all of them if not given",
    )
    compare.add_argument(
        "--deals",
        type=int,
        default=200,
        help="deals per match, each played twice (default: %(default)s)",
    )
    compare.add_argument(
        "--best-of",
        type=int,
        default=1,
        metavar="GAMES",
        help="play matches of up to this many games instead of single games",
    )
    compare.add_argument("--save", type=Path, help="file to save the results to")

    watch = commands.add_parser(
        "watch", help="watch agents play each other, one decision at a time"
    )
    watch.add_argument(
        "--agents",
        nargs="+",
        choices=AGENTS,
        default=["expert"],
        metavar="AGENT",
        help=f"one or two of {', '.join(AGENTS)}: the agent of each pair, or of "
        "both if only one is given (default: expert)",
    )

    tuning = commands.add_parser(
        "tune", help="tune a parametrised agent, logging the run"
    )
    tuning.add_argument("log", type=Path, help="file to log the run to")
    one, cma = TuningSettings(), CmaSettings()
    tuning.add_argument(
        "--method",
        choices=("1+1-es", "cma-es"),
        default="1+1-es",
        help="default: %(default)s",
    )
    tuning.add_argument(
        "--agent",
        choices=TUNABLE,
        help="default: hand-strength for 1+1-es, expert for cma-es",
    )
    tuning.add_argument(
        "--trials",
        type=int,
        default=one.trials,
        help="for 1+1-es (default: %(default)s)",
    )
    tuning.add_argument(
        "--generations",
        type=int,
        default=cma.generations,
        help="for cma-es (default: %(default)s)",
    )
    tuning.add_argument(
        "--population",
        type=int,
        default=cma.population,
        help="points per generation, for cma-es (default: 4 + 3 ln n for n parameters)",
    )
    tuning.add_argument(
        "--deals",
        type=int,
        default=one.deals,
        help="deals per trial or generation, each played twice (default: %(default)s)",
    )
    tuning.add_argument(
        "--opponents",
        nargs="+",
        choices=[*AGENTS, SELF],
        metavar="AGENT",
        help=f"the agents to tune against, {SELF} for the agent as tuned so far "
        f"(default: {' '.join(one.opponents)} for 1+1-es, {' '.join(cma.opponents)} "
        "for cma-es)",
    )
    tuning.add_argument(
        "--fitness",
        choices=FITNESS,
        help="what a set of parameters is scored by: stones per hand or the share "
        "of matches won (default: stones for 1+1-es, wins for cma-es)",
    )
    tuning.add_argument(
        "--step-size",
        type=float,
        help="how far the search moves each parameter, as a share of its range "
        f"(default: {one.step_size} for 1+1-es, {cma.step_size} to start with "
        "for cma-es)",
    )
    tuning.add_argument(
        "--checkpoint-every",
        type=int,
        default=one.checkpoint_every,
        metavar="STEPS",
        help="default: %(default)s",
    )
    tuning.add_argument(
        "--evaluate-every",
        type=int,
        default=one.evaluate_every,
        metavar="CHECKPOINTS",
        help="default: %(default)s",
    )
    tuning.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="processes to play a cma-es generation in; the run is the same with "
        "any number (default: %(default)s)",
    )
    reference = EvaluationSettings()

    solving = commands.add_parser(
        "cfr", help="train the CFR policy for an abstracted hand, logging the run"
    )
    solving.add_argument("log", type=Path, help="file to log the run to")
    cfr = CfrSettings()
    for flag, value, text in (
        ("--iterations", cfr.iterations, "hands to train for"),
        ("--checkpoint-every", cfr.checkpoint_every, "hands between checkpoints"),
        ("--evaluate-every", cfr.evaluate_every, "checkpoints between evaluations"),
        ("--response", cfr.response, "hands a best response trains for"),
        ("--response-hands", cfr.response_hands, "hands a best response plays"),
    ):
        solving.add_argument(
            flag, type=int, default=value, help=f"{text} (default: %(default)s)"
        )
    solving.add_argument(
        "--abstraction",
        choices=ABSTRACTIONS,
        default=cfr.abstraction,
        help="the version of the abstraction (default: %(default)s)",
    )
    solving.add_argument(
        "--exploit",
        type=float,
        default=cfr.exploit,
        help="the share of hands in which the opponents play as tuned-expert, "
        "for a policy that also beats it (default: %(default)s, plain CFR)",
    )
    learning = commands.add_parser(
        "selfplay", help="train a neural agent by self-play, logging the run"
    )
    learning.add_argument("log", type=Path, help="file to log the run to")
    selfplay = SelfPlaySettings()
    for flag, value, text in (
        ("--games", selfplay.games, "games to train on"),
        ("--games-per-update", selfplay.games_per_update, "games between updates"),
        ("--checkpoint-every", selfplay.checkpoint_every, "games between checkpoints"),
        ("--evaluate-every", selfplay.evaluate_every, "checkpoints per evaluation"),
    ):
        learning.add_argument(
            flag, type=int, default=value, help=f"{text} (default: %(default)s)"
        )
    learning.add_argument(
        "--opponents",
        nargs="+",
        choices=AGENTS,
        default=list(selfplay.opponents),
        metavar="AGENT",
        help="the fixed opponents of the pool (default: %(default)s)",
    )
    learning.add_argument(
        "--hidden",
        nargs="+",
        type=int,
        default=list(selfplay.hidden),
        metavar="UNITS",
        help="the hidden layers' sizes (default: %(default)s)",
    )
    learning.add_argument(
        "--learning-rate",
        type=float,
        default=selfplay.learning_rate,
        help="default: %(default)s",
    )
    learning.add_argument(
        "--anneal",
        action="store_true",
        help="let the learning rate fall linearly to 0 over the run",
    )
    learning.add_argument(
        "--separate-value",
        action="store_true",
        help="give the value hidden layers of its own, rather than the policy's",
    )
    for option, share, meaning in (
        ("--self-play", selfplay.self_play, "the share of games against itself"),
        ("--past", selfplay.past, "the share of games against past checkpoints"),
    ):
        learning.add_argument(
            option, type=float, default=share, help=f"{meaning} (default: %(default)s)"
        )
    learning.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="processes to play the games in; the run is the same with any number "
        "(default: %(default)s)",
    )
    for command in (tuning, solving, learning):
        command.add_argument(
            "--evaluation-opponents",
            nargs="+",
            choices=AGENTS,
            default=list(REFERENCE),
            metavar="AGENT",
            help="the reference opponents of the evaluations (default: all)",
        )
        command.add_argument(
            "--evaluation-deals",
            type=int,
            default=reference.deals,
            help="deals per evaluation, each played twice (default: %(default)s)",
        )
        command.add_argument(
            "--evaluation-seed",
            type=int,
            default=reference.seed,
            help="the same for every run that is to be compared (default: %(default)s)",
        )

    for command in (play, compare, watch, tuning, solving, learning):
        command.add_argument("--kings", choices=("8", "4"), default="8")
        command.add_argument("--target", type=int, choices=(30, 40), default=40)
        command.add_argument("--seed", type=int, help="drawn at random if not given")

    show = commands.add_parser("replay", help="show a saved game move by move")
    show.add_argument("log", type=Path)

    tables = commands.add_parser("report", help="show the tables of a saved tournament")
    tables.add_argument("results", type=Path)

    web = commands.add_parser("serve", help="play, watch and replay in the browser")
    web.add_argument("--port", type=int, default=8000, help="default: %(default)s")
    web.add_argument(
        "--no-browser", action="store_true", help="do not open the browser"
    )
    web.add_argument(
        "--runs",
        type=Path,
        default=Path("runs"),
        help="where the dashboard finds run logs and saved tournaments "
        "(default: %(default)s)",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        serve(port=args.port, browser=not args.no_browser, runs=args.runs)
        return
    if args.command == "replay":
        print_replay(load(args.log))
        return
    if args.command == "report":
        print(report(load_tournament(args.results)))
        return
    seed = random.randrange(2**32) if args.seed is None else args.seed
    kings = Kings.EIGHT if args.kings == "8" else Kings.FOUR
    config = GameConfig(kings=kings, target=args.target)
    if args.command == "tournament":
        teams = [Team(name, AGENTS[name]) for name in dict.fromkeys(args.agents)]
        if len(teams) < 2 or args.deals < 1:
            parser.error("a tournament takes at least two agents and one deal")
        if args.best_of < 1 or args.best_of % 2 == 0:
            parser.error("a match is the best of an odd number of games")
        tournament = play_tournament(
            teams, config, deals=args.deals, seed=seed, best_of=args.best_of
        )
        print(report(tournament))
        if args.save is not None:
            save_tournament(tournament, args.save)
            print(f"\nSaved to {args.save}.")
        return
    if args.command == "tune":
        tune_agent(args, config, seed, parser)
        return
    if args.command == "cfr":
        solve(args, config, seed, parser)
        return
    if args.command == "selfplay":
        learn(args, config, seed, parser)
        return
    if args.command == "watch":
        if len(args.agents) > 2:
            parser.error("a game is watched between at most two agents")
        watch_game(args.agents[0], args.agents[-1], config, seed)
        return
    # The person plays seat 0, so their partner is seat 2.
    _, right, opposite, left = agent_seeds(seed)
    agents: list[Agent] = [
        HumanAgent(),
        AGENTS[args.opponents](right),
        AGENTS[args.partner](opposite),
        AGENTS[args.opponents](left),
    ]
    print(f"Seed {seed}. You are seat 0.")
    try:
        record = play_game(agents, config, seed=seed)
    except (EOFError, KeyboardInterrupt):
        print("\nGame abandoned.")
        return
    if args.log is not None:
        save(record, args.log)
        print(f"Saved to {args.log}.")


def tune_agent(
    args: argparse.Namespace,
    config: GameConfig,
    seed: int,
    parser: argparse.ArgumentParser,
) -> None:
    if args.log.exists():
        parser.error(f"{args.log} already exists")
    shared = {
        "deals": args.deals,
        "checkpoint_every": args.checkpoint_every,
        "evaluate_every": args.evaluate_every,
    }
    if args.agent is not None:
        shared["agent"] = args.agent
    if args.opponents is not None:
        shared["opponents"] = tuple(dict.fromkeys(args.opponents))
    if args.fitness is not None:
        shared["fitness"] = args.fitness
    if args.step_size is not None:
        shared["step_size"] = args.step_size
    try:
        settings: TuningSettings | CmaSettings = (
            CmaSettings(
                generations=args.generations, population=args.population, **shared
            )
            if args.method == "cma-es"
            else TuningSettings(trials=args.trials, **shared)
        )
        evaluation = EvaluationSettings(
            opponents=tuple(dict.fromkeys(args.evaluation_opponents)),
            deals=args.evaluation_deals,
            seed=args.evaluation_seed,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Seed {seed}. Logging to {args.log}.")

    def on_trial(trial: Trial) -> None:
        if isinstance(settings, CmaSettings):
            if trial.accepted:
                mean = f"mean {trial.fitness:+.3f} stones/hand"
                print(f"  generation {trial.step:>4}  {mean}")
            return
        kept = "kept" if trial.accepted else "    "
        print(f"  trial {trial.step:>4}  {trial.fitness:+.3f} stones/hand  {kept}")

    try:
        best = tune(
            args.log,
            settings,
            config,
            seed=seed,
            evaluation=evaluation,
            on_trial=on_trial,
            workers=args.workers,
        )
    except KeyboardInterrupt:
        print("\nStopped. The log holds the run up to here.")
        return
    found = ", ".join(f"{k} {v:.3f}" for k, v in best.items())
    print(f"Best parameters: {found}.")


def learn(
    args: argparse.Namespace,
    config: GameConfig,
    seed: int,
    parser: argparse.ArgumentParser,
) -> None:
    if args.log.exists():
        parser.error(f"{args.log} already exists")
    try:
        settings = SelfPlaySettings(
            games=args.games,
            games_per_update=args.games_per_update,
            checkpoint_every=args.checkpoint_every,
            evaluate_every=args.evaluate_every,
            opponents=tuple(dict.fromkeys(args.opponents)),
            hidden=tuple(args.hidden),
            learning_rate=args.learning_rate,
            anneal=args.anneal,
            separate_value=args.separate_value,
            self_play=args.self_play,
            past=args.past,
        )
        evaluation = EvaluationSettings(
            opponents=tuple(dict.fromkeys(args.evaluation_opponents)),
            deals=args.evaluation_deals,
            seed=args.evaluation_seed,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Seed {seed}. Logging to {args.log}.")

    def on_update(stats: Stats) -> None:
        values = stats.values
        print(
            f"  {stats.step:>9,} games  entropy {values['entropy']:.3f}  "
            f"value loss {values['value loss']:.4f}  "
            f"{values['games per second']:.0f} games/s"
        )

    try:
        last = train_selfplay(
            args.log,
            settings,
            config,
            seed=seed,
            evaluation=evaluation,
            workers=args.workers,
            on_update=on_update,
        )
    except KeyboardInterrupt:
        print("\nStopped. The log holds the run up to here.")
        return
    print(f"The last network is in {last}.")


def solve(
    args: argparse.Namespace,
    config: GameConfig,
    seed: int,
    parser: argparse.ArgumentParser,
) -> None:
    if args.log.exists():
        parser.error(f"{args.log} already exists")
    try:
        settings = CfrSettings(
            iterations=args.iterations,
            checkpoint_every=args.checkpoint_every,
            evaluate_every=args.evaluate_every,
            response=args.response,
            response_hands=args.response_hands,
            abstraction=args.abstraction,
            exploit=args.exploit,
        )
        evaluation = EvaluationSettings(
            opponents=tuple(dict.fromkeys(args.evaluation_opponents)),
            deals=args.evaluation_deals,
            seed=args.evaluation_seed,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Seed {seed}. Logging to {args.log}.")

    def on_checkpoint(stats: Stats) -> None:
        values = stats.values
        print(
            f"  {stats.step:>12,} hands  exploitability "
            f"{values['exploitability']:+.3f}  "
            f"{int(values['information sets']):,} information sets"
        )

    try:
        last = train_cfr(
            args.log,
            settings,
            config,
            seed=seed,
            evaluation=evaluation,
            on_checkpoint=on_checkpoint,
        )
    except KeyboardInterrupt:
        print("\nStopped. The log holds the run up to here.")
        return
    print(f"The last policy is in {last}.")


def print_replay(record: GameRecord) -> None:
    """Print the game with every hand face up."""
    finished = replay(record)
    names = ", ".join(f"seat {seat}: {name}" for seat, name in enumerate(record.agents))
    print(f"Seed {record.seed}, {record.config.kings.value} to {record.config.target}.")
    print(names)
    environment = Environment(record.config, record.seed)
    narrator = _Narrator(environment)
    for _, action in record.actions:
        observation = environment.observation()
        environment.step(action)
        print("\n".join(narrator.lines(observation, action)))
    scores = finished.game.scores
    print(f"\nPair {record.winner} wins {scores[0]}-{scores[1]}.")


def watch_game(first: str, second: str, config: GameConfig, seed: int) -> None:
    """Play a game between two agents, stopping after every decision.

    `first` plays pair 0 and `second` pair 1. Every hand is shown face up.
    """
    seeds = agent_seeds(seed)
    agents = [(first, second)[seat % 2] for seat in range(4)]
    environment = Environment(config, seed)
    narrator = _Narrator(environment)
    # What to play up to without stopping: the next decision, or the end of the
    # hand or of the game.
    until = "decision"

    def on_action(observation: Observation, action: Action, taken: float) -> None:
        nonlocal until
        *shown, last = narrator.lines(observation, action)
        hand_over = environment.game.hand_number != observation.hand_number
        if environment.game.winner is not None:
            # The result follows, so there is nothing to wait for.
            until = "game"
        elif until == "hand" and hand_over:
            until = "decision"
        if until != "decision":
            print("\n".join([*shown, last]))
            return
        if shown:
            print("\n".join(shown))
        # The line is ended by the Enter that asks for the next one.
        match input(f"{last} ").strip().lower():
            case "h":
                until = "hand"
            case "g":
                until = "game"
            case "q":
                raise KeyboardInterrupt

    print(f"Seed {seed}, {config.kings.value} to {config.target}.")
    print(", ".join(f"seat {seat}: {name}" for seat, name in enumerate(agents)))
    print("Enter: next decision · h: end of the hand · g: end of the game · q: quit")
    try:
        play_out(
            [AGENTS[name](seeds[seat]) for seat, name in enumerate(agents)],
            environment,
            on_action,
        )
    except (EOFError, KeyboardInterrupt):
        print("\nGame abandoned.")
        return
    game = environment.game
    print(f"\nPair {game.winner} wins {game.scores[0]}-{game.scores[1]}.")


class _Narrator:
    """Tells a game one action at a time, with every hand face up."""

    def __init__(self, environment: Environment) -> None:
        self._environment = environment
        self._hand_number = -1
        self._hands_over = 0

    def lines(self, observation: Observation, action: Action) -> list[str]:
        """What to show for an action, once the environment has taken it.

        `observation` is what the player who took it was shown.
        """
        lines = []
        if observation.hand_number != self._hand_number:
            self._hand_number = observation.hand_number
            lines += [
                "",
                f"Hand {self._hand_number + 1}, mano: seat {observation.mano}",
            ]
        where = observation.lance.value if observation.lance else "mus"
        hand = hand_text(observation.hand)
        said = action_text(action, observation.bet.stake if observation.bet else 0)
        lines.append(f"  {where:<7} seat {observation.seat} [{hand:<11}] {said}")
        for summary in self._environment.summaries[self._hands_over :]:
            awards = ", ".join(award_text(award) for award in summary.awards)
            lines.append(f"  {awards}. Score {summary.scores[0]}-{summary.scores[1]}")
        self._hands_over = len(self._environment.summaries)
        return lines
