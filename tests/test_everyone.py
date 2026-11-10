from dataclasses import replace
from pathlib import Path

import pytest

import noaimus.runner.everyone as everyone
from noaimus.agents import AGENTS
from noaimus.engine import GameConfig
from noaimus.runner import Team, play_tournament, save_tournament
from noaimus.runner.everyone import found, merged
from noaimus.runner.tournament import deal_seeds
from noaimus.web.overview import overview_view


def test_the_deals_of_a_tournament_follow_from_its_seed_alone() -> None:
    teams = [Team(n, AGENTS[n]) for n in ("passive", "random")]
    tournament = play_tournament(teams, deals=3, seed=5)
    seeds = [m.games[0].seed for m in tournament.pairings[0].matches[::2]]
    assert seeds == deal_seeds(3, 5)
    assert deal_seeds(2, 5) == deal_seeds(3, 5)[:2]


def test_pairings_on_the_same_deals_are_found_and_merged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(everyone, "SEED", 5)
    monkeypatch.setattr(everyone, "DEALS", 2)
    names = ("passive", "random", "random-low")
    full = play_tournament([Team(n, AGENTS[n]) for n in names], deals=2, seed=5)
    save_tournament(full, tmp_path / "full.json")
    other = replace(full, seed=6)
    save_tournament(other, tmp_path / "other.json")
    have = found([tmp_path / "full.json", tmp_path / "other.json"])
    assert set(have) == {frozenset(p.teams) for p in full.pairings}
    partial = merged(names, {k: v for k, v in have.items() if "random-low" not in k})
    assert partial.teams == ("passive", "random") and len(partial.pairings) == 1
    assert merged(names, have).pairings == full.pairings
    assert full.config == GameConfig()


def test_the_overview_counts_a_pairing_saved_twice_once() -> None:
    names = ("passive", "random", "random-low")
    full = play_tournament([Team(n, AGENTS[n]) for n in names], deals=2, seed=5)
    once = overview_view({"a": full})
    twice = overview_view({"a": full, "b": full})
    assert once["matches"] == twice["matches"]
    assert [a["rating"] for a in once["agents"]] == [
        a["rating"] for a in twice["agents"]
    ]
