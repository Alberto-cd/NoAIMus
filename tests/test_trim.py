import json
from typing import Any

from noaimus.runner.trim import trim


def _log() -> list[str]:
    game = {"play": [{"bets": 1, "lances": {"grande": {"bets": 1}}}] * 2}
    tournament = {"pairings": [{"matches": [{"games": [game]}]}]}
    records: list[dict[str, Any]] = [{"type": "run", "name": "x"}]
    for step in range(0, 60, 10):
        records.append({"type": "stats", "step": step, "values": {}})
        records.append({"type": "evaluation", "step": step, "tournament": tournament})
        if step:
            records.append({"type": "league", "step": step, "tournament": tournament})
    records.append({"type": "end", "status": "finished"})
    return [json.dumps(r) for r in records]


def _steps(lines: list[str], kind: str) -> list[int]:
    return [json.loads(x)["step"] for x in lines if json.loads(x)["type"] == kind]


def test_a_shortened_log_keeps_every_nth_evaluation_and_the_last() -> None:
    lines = _log()
    out = trim(lines, 4)
    assert _steps(out, "evaluation") == [0, 40, 50]
    assert _steps(out, "league") == [40, 50]
    assert _steps(out, "stats") == _steps(lines, "stats")
    assert out[0] == lines[0] and out[-1] == lines[-1]


def test_a_shortened_log_can_keep_only_the_last_league_and_drop_lance_play() -> None:
    out = trim(_log(), 2, leagues="last", drop_lance_play=True)
    assert _steps(out, "evaluation") == [0, 20, 40, 50]
    assert _steps(out, "league") == [50]
    kept = [json.loads(x) for x in out if json.loads(x)["type"] == "evaluation"]
    play = kept[0]["tournament"]["pairings"][0]["matches"][0]["games"][0]["play"]
    assert all("lances" not in p for p in play)
