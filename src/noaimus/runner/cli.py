"""The `noaimus` command."""

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

from noaimus.agents import AGENTS, HumanAgent
from noaimus.engine import GameConfig, Kings
from noaimus.env import Agent, Environment, action_text, award_text, hand_text
from noaimus.runner.game import GameRecord, play_game, replay
from noaimus.runner.log import load, save


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="noaimus", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    play = commands.add_parser("play", help="play a game against agents")
    play.add_argument("--partner", choices=AGENTS, default="hand-strength")
    play.add_argument("--opponents", choices=AGENTS, default="hand-strength")
    play.add_argument("--kings", choices=("8", "4"), default="8")
    play.add_argument("--target", type=int, choices=(30, 40), default=40)
    play.add_argument("--seed", type=int, help="drawn at random if not given")
    play.add_argument("--log", type=Path, help="file to save the game record to")

    show = commands.add_parser("replay", help="show a saved game move by move")
    show.add_argument("log", type=Path)

    args = parser.parse_args(argv)
    if args.command == "replay":
        print_replay(load(args.log))
        return
    seed = random.randrange(2**32) if args.seed is None else args.seed
    kings = Kings.EIGHT if args.kings == "8" else Kings.FOUR
    # The person plays seat 0, so their partner is seat 2.
    agents: list[Agent] = [
        HumanAgent(),
        AGENTS[args.opponents](seed + 1),
        AGENTS[args.partner](seed + 2),
        AGENTS[args.opponents](seed + 3),
    ]
    print(f"Seed {seed}. You are seat 0.")
    config = GameConfig(kings=kings, target=args.target)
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
