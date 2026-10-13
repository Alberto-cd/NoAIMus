"""The `noaimus` command."""

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

from noaimus.agents import AGENTS, HumanAgent
from noaimus.engine import GameConfig, Kings
from noaimus.env import Agent, Environment, action_text, award_text, hand_text
from noaimus.runner.game import GameRecord, agent_seeds, play_game, replay
from noaimus.runner.log import load, save
from noaimus.runner.report import report
from noaimus.runner.results import load_tournament, save_tournament
from noaimus.runner.tournament import Team, play_tournament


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

    for command in (play, compare):
        command.add_argument("--kings", choices=("8", "4"), default="8")
        command.add_argument("--target", type=int, choices=(30, 40), default=40)
        command.add_argument("--seed", type=int, help="drawn at random if not given")

    show = commands.add_parser("replay", help="show a saved game move by move")
    show.add_argument("log", type=Path)

    tables = commands.add_parser("report", help="show the tables of a saved tournament")
    tables.add_argument("results", type=Path)

    args = parser.parse_args(argv)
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


def print_replay(record: GameRecord) -> None:
    """Print the game with every hand face up."""
    finished = replay(record)
    names = ", ".join(f"seat {seat}: {name}" for seat, name in enumerate(record.agents))
    print(f"Seed {record.seed}, {record.config.kings.value} to {record.config.target}.")
    print(names)
    environment = Environment(record.config, record.seed)
    game = environment.game
    hand_number = -1
    for seat, action in record.actions:
        if game.hand_number != hand_number:
            hand_number = game.hand_number
            print(f"\nHand {hand_number + 1}, mano: seat {game.mano}")
        hand, lance = hand_text(game.hands[seat]), game.lance
        hands_over = len(environment.summaries)
        environment.step(action)
        where = lance.value if lance else "mus"
        print(f"  {where:<7} seat {seat} [{hand:<11}] {action_text(action)}")
        for summary in environment.summaries[hands_over:]:
            awards = ", ".join(award_text(award) for award in summary.awards)
            print(f"  {awards}. Score {summary.scores[0]}-{summary.scores[1]}")
    scores = finished.game.scores
    print(f"\nPair {record.winner} wins {scores[0]}-{scores[1]}.")
