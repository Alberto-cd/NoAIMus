"""Shortening a run log to commit it.

A long self-play run logs a tournament at every evaluation and league, which
makes its log larger than GitHub takes. The committed logs keep only some of
them; see "Keeping runs" in docs/STRATEGIES.md. Every other record, and every
kept tournament, is copied as it was, so a shortened log is what the run would
have logged had it evaluated less often.

    python -m noaimus.runner.trim runs/ppo.jsonl.full runs/ppo.jsonl --every 2
    python -m noaimus.runner.trim runs/ppo-v2-seed2.jsonl.full \\
        runs/ppo-v2-seed2.jsonl --every 5 --leagues last --drop-lance-play
"""

import argparse
import json
from pathlib import Path
from typing import Any

# Which leagues are kept: those at the steps of the kept evaluations, only the
# last, every one, or none.
LEAGUES = ("with-evaluations", "last", "all", "none")


def _without_lance_play(record: dict[str, Any]) -> dict[str, Any]:
    for pairing in record["tournament"]["pairings"]:
        for match in pairing["matches"]:
            for game in match["games"]:
                for play in game["play"]:
                    play.pop("lances", None)
    return record


def trim(
    lines: list[str],
    every: int,
    leagues: str = "with-evaluations",
    drop_lance_play: bool = False,
) -> list[str]:
    """The lines of a run log with only every `every`-th evaluation, counting
    from the first, and the last; the leagues chosen by `leagues`; and, if
    asked, the bets by lance of each game left out of the tournaments kept."""
    if every < 1:
        raise ValueError("every is a whole number of at least 1")
    if leagues not in LEAGUES:
        raise ValueError(f"leagues is one of {', '.join(LEAGUES)}")
    kinds = [json.loads(line)["type"] for line in lines]
    evaluations = [i for i, kind in enumerate(kinds) if kind == "evaluation"]
    kept = {i for n, i in enumerate(evaluations) if n % every == 0}
    if evaluations:
        kept.add(evaluations[-1])
    steps = {json.loads(lines[i])["step"] for i in kept}
    league_lines = [i for i, kind in enumerate(kinds) if kind == "league"]
    if leagues == "all":
        kept.update(league_lines)
    elif leagues == "last" and league_lines:
        kept.add(league_lines[-1])
    elif leagues == "with-evaluations":
        kept.update(i for i in league_lines if json.loads(lines[i])["step"] in steps)
    out = []
    for i, line in enumerate(lines):
        if kinds[i] not in ("evaluation", "league"):
            out.append(line)
        elif i in kept:
            if drop_lance_play:
                record = _without_lance_play(json.loads(line))
                line = json.dumps(record, ensure_ascii=False)
            out.append(line)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Shorten a run log to commit it.")
    parser.add_argument("source", type=Path, help="the whole log")
    parser.add_argument("target", type=Path, help="where the shortened log goes")
    parser.add_argument(
        "--every", type=int, required=True, help="keep every this many evaluations"
    )
    parser.add_argument("--leagues", choices=LEAGUES, default="with-evaluations")
    parser.add_argument(
        "--drop-lance-play",
        action="store_true",
        help="leave out the bets by lance of each game of the tournaments kept",
    )
    args = parser.parse_args(argv)
    lines = args.source.read_text(encoding="utf-8").splitlines()
    out = trim(lines, args.every, args.leagues, args.drop_lance_play)
    args.target.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    before, after = args.source.stat().st_size, args.target.stat().st_size
    print(f"{args.target}: {after / 1e6:.1f} MB, from {before / 1e6:.1f} MB.")


if __name__ == "__main__":
    main()
