import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from noaimus.agents import AGENTS, PassiveAgent
from noaimus.engine import Action, Card, GameConfig, Kings, Lance
from noaimus.env import Agent, Observation
from noaimus.runner import (
    GameResult,
    MatchResult,
    Pairing,
    Play,
    Team,
    Tournament,
    agent_seeds,
    head_to_head,
    load_tournament,
    play_evaluation,
    play_game,
    play_pairing,
    play_tournament,
    pooled_ratings,
    ratings,
    replay,
    report,
    save_tournament,
    standings,
    tournament_from_json,
    tournament_to_json,
    win_rate,
)
from noaimus.runner.cli import main


def team(name: str) -> Team:
    return Team(name, AGENTS[name])


def small_tournament(seed: int = 1) -> Tournament:
    names = ("hand-strength", "random-low", "passive")
    return play_tournament([team(name) for name in names], deals=10, seed=seed)


def match(winner: int) -> MatchResult:
    """A made-up match of one game, of which only the winner matters."""
    scores = (40, 0) if winner == 0 else (0, 40)
    lances = dict.fromkeys(Lance, (0, 0))
    game = GameResult(0, winner, scores, 1, lances, (Play(1), Play(1)))
    return MatchResult(False, winner, (game,))


def made_up(*matches: tuple[str, str, int, int]) -> Tournament:
    """A tournament from two teams and the matches each won, per pairing."""
    teams = tuple(dict.fromkeys(name for a, b, _, _ in matches for name in (a, b)))
    played = tuple(
        Pairing((a, b), tuple([match(0)] * won + [match(1)] * lost))
        for a, b, won, lost in matches
    )
    # Two matches per deal.
    deals = len(played[0].matches) // 2
    return Tournament(GameConfig(), 0, deals, 1, teams, played)


def test_every_deal_is_played_twice_with_the_seats_swapped() -> None:
    # Per game, the team and the hand at each seat when the first hand began.
    seen: list[dict[int, tuple[str, tuple[Card, ...]]]] = []

    class Recorder(PassiveAgent):
        def __init__(self, team: str) -> None:
            self.team = team

        def act(self, observation: Observation) -> Action:
            if observation.hand_number == 0:
                if not observation.history:
                    # The mano opens the game.
                    seen.append({})
                seen[-1][observation.seat] = (self.team, observation.hand)
            return super().act(observation)

    def recorders(name: str) -> Team:
        return Team(name, lambda seed: Recorder(name))

    pairing = play_pairing(recorders("a"), recorders("b"), seeds=[4, 8])
    assert [(m.games[0].seed, m.swapped) for m in pairing.matches] == [
        (4, False),
        (4, True),
        (8, False),
        (8, True),
    ]
    for first, second in (seen[:2], seen[2:]):
        for seat in range(4):
            assert first[seat][1] == second[seat][1]
            assert first[seat][0] == ("a", "b")[seat % 2]
            assert second[seat][0] == ("b", "a")[seat % 2]
    assert seen[0][0][1] != seen[2][0][1]


def test_a_team_is_two_instances_of_its_strategy() -> None:
    built: list[Agent] = []

    def build(seed: int) -> Agent:
        built.append(PassiveAgent())
        return built[-1]

    play_pairing(Team("a", build), Team("b", build), seeds=[0])
    # Four per game, and two games.
    assert len({id(agent) for agent in built}) == 8
    shared = PassiveAgent()
    with pytest.raises(ValueError):
        play_pairing(Team("a", lambda seed: shared), team("passive"), seeds=[0])


def test_a_result_is_in_the_order_of_the_match_whatever_the_seats() -> None:
    # The random agent takes a stone from the passive one with every bet.
    pairing = play_pairing(team("passive"), team("random"), seeds=range(10))
    assert pairing.teams == ("passive", "random")
    assert sum(m.winner == 1 for m in pairing.matches if not m.swapped) >= 9
    assert sum(m.winner == 1 for m in pairing.matches if m.swapped) >= 9
    for played in pairing.matches:
        (result,) = played.games
        assert result.winner == played.winner
        assert result.scores[result.winner] == 40


def test_a_result_matches_the_game_played_from_the_same_seeds() -> None:
    pairing = play_pairing(team("random-low"), team("hand-strength"), seeds=[6])
    seeds = agent_seeds(6)
    for played in pairing.matches:
        (result,) = played.games
        names = ("hand-strength", "random-low")[:: 1 if played.swapped else -1]
        agents: list[Agent] = [
            AGENTS[names[seat % 2]](seeds[seat]) for seat in range(4)
        ]
        record = play_game(agents, seed=6)
        scores = record.scores[::-1] if played.swapped else record.scores
        assert result.scores == scores
        assert result.hands == replay(record).game.hand_number + 1


@pytest.mark.parametrize("target", [30, 40])
def test_the_stones_of_the_lances_add_up_to_the_score(target: int) -> None:
    # Random agents bet far more than the game is worth, and stones beyond the
    # target are not counted.
    config = GameConfig(target=target, starting_mano=0)
    pairing = play_pairing(team("random"), team("random-low"), config, seeds=range(20))
    for result in (game for played in pairing.matches for game in played.games):
        for side in (0, 1):
            stones = sum(result.lances[lance][side] for lance in Lance)
            assert stones == result.scores[side]


def test_every_team_plays_every_other_on_the_same_deals() -> None:
    tournament = small_tournament()
    assert tournament.teams == ("hand-strength", "random-low", "passive")
    assert [pairing.teams for pairing in tournament.pairings] == [
        ("hand-strength", "random-low"),
        ("hand-strength", "passive"),
        ("random-low", "passive"),
    ]
    seeds = [
        [m.games[0].seed for m in pairing.matches] for pairing in tournament.pairings
    ]
    assert seeds[0] == seeds[1] == seeds[2]
    assert len(seeds[0]) == 20 and len(set(seeds[0])) == 10


def test_a_tournament_is_reproducible_from_its_seed() -> None:
    assert small_tournament() == small_tournament()
    assert small_tournament() != small_tournament(seed=2)


def test_a_tournament_uses_the_configuration_it_is_given() -> None:
    config = GameConfig(kings=Kings.FOUR, target=30)
    teams = [team("passive"), team("random")]
    tournament = play_tournament(teams, config, deals=3, seed=0)
    assert tournament.config == config
    for played in tournament.pairings[0].matches:
        assert max(played.games[0].scores) == 30


def test_a_tournament_needs_two_teams_with_different_names_and_a_deal() -> None:
    with pytest.raises(ValueError):
        play_tournament([team("passive")], deals=1, seed=0)
    with pytest.raises(ValueError):
        play_tournament([team("passive"), team("passive")], deals=1, seed=0)
    with pytest.raises(ValueError):
        play_tournament([team("passive"), team("random")], deals=0, seed=0)


def test_an_evaluation_plays_one_team_against_each_of_the_others() -> None:
    teams = [team("hand-strength"), team("random-low"), team("passive")]
    evaluation = play_evaluation(teams[0], teams[1:], deals=3, seed=2)
    assert evaluation.teams == ("hand-strength", "random-low", "passive")
    assert [p.teams for p in evaluation.pairings] == [
        ("hand-strength", "random-low"),
        ("hand-strength", "passive"),
    ]
    # On the deals that a tournament between the same teams is played on.
    full = play_tournament(teams, deals=3, seed=2)
    assert evaluation.pairings == full.pairings[:2]
    assert set(standings(evaluation)) == set(evaluation.teams)


def test_the_win_rate_comes_with_an_interval_around_it() -> None:
    rate = win_rate([1, 1, 0.5, 0, 1, 0.5, 1, 0])
    assert rate.value == pytest.approx(0.625)
    assert 0 < rate.low < rate.value < rate.high < 1


def test_the_interval_narrows_with_more_deals() -> None:
    few, many = win_rate([1, 0, 0.5, 1] * 5), win_rate([1, 0, 0.5, 1] * 50)
    assert few.value == pytest.approx(many.value)
    assert many.high - many.low < (few.high - few.low) / 2


def test_deals_that_come_out_even_narrow_the_interval() -> None:
    # A deal shared half and half says the teams are level; a deal won outright
    # may only say who had the cards.
    shared = win_rate([0.5] * 98 + [0, 1])
    outright = win_rate([0, 1] * 50)
    assert shared.value == outright.value == 0.5
    assert shared.high - shared.low < (outright.high - outright.low) / 2


def test_winning_every_game_still_leaves_some_doubt() -> None:
    rate = win_rate([1.0] * 20)
    assert rate.value == 1
    assert 0.8 < rate.low < 1
    assert rate.high == pytest.approx(1)


def test_the_two_sides_of_a_match_mirror_each_other() -> None:
    pairs = head_to_head(small_tournament())
    assert len(pairs) == 6
    one, other = pairs["hand-strength", "passive"], pairs["passive", "hand-strength"]
    assert one.matches == other.matches == one.games == 20
    assert one.win_rate.value > 0.5
    assert one.win_rate.value + other.win_rate.value == pytest.approx(1)
    assert one.stones == pytest.approx(-other.stones)
    assert one.stones > 0
    for lance in Lance:
        assert one.lances[lance] == pytest.approx(-other.lances[lance])


def test_the_stones_of_the_lances_add_up_to_the_stone_difference() -> None:
    for standing in standings(small_tournament()).values():
        assert sum(standing.lances.values()) == pytest.approx(standing.stones)


def test_a_standing_covers_all_the_opponents() -> None:
    tournament = small_tournament()
    table, pairs = standings(tournament), head_to_head(tournament)
    for name in tournament.teams:
        others = [pairs[name, other] for other in tournament.teams if other != name]
        assert table[name].matches == 40
        assert table[name].win_rate.value == pytest.approx(
            sum(other.win_rate.value for other in others) / 2
        )
    assert table["hand-strength"].win_rate.value > table["passive"].win_rate.value


def test_ratings_average_1500_and_follow_the_results() -> None:
    rated = ratings(small_tournament())
    assert sum(rating.value for rating in rated.values()) / 3 == pytest.approx(1500)
    assert (
        rated["hand-strength"].value
        > rated["random-low"].value
        > rated["passive"].value
    )


def test_a_rating_comes_with_an_interval_that_narrows_with_more_deals() -> None:
    few = ratings(made_up(("a", "b", 12, 8)))["a"]
    many = ratings(made_up(("a", "b", 120, 80)))["a"]
    assert few.low < few.value < few.high
    assert many.high - many.low < (few.high - few.low) / 2
    # The interval follows from the tournament's seed.
    assert ratings(small_tournament()) == ratings(small_tournament())


def test_a_rating_gap_is_the_odds_of_winning() -> None:
    # Half a win and half a loss are added to each side.
    rated = ratings(made_up(("a", "b", 30, 10)))
    gap = rated["a"].value - rated["b"].value
    assert gap == pytest.approx(400 * math.log10(30.5 / 10.5))


def test_ratings_rank_teams_that_never_met_through_those_they_both_played() -> None:
    rated = ratings(made_up(("a", "b", 15, 5), ("b", "c", 15, 5)))
    assert rated["a"].value > rated["b"].value > rated["c"].value


def test_pooled_ratings_of_one_tournament_are_its_ratings() -> None:
    tournament = small_tournament()
    assert pooled_ratings([tournament]) == ratings(tournament)


def test_pooled_ratings_put_teams_of_several_tournaments_on_one_scale() -> None:
    # a beats b, and b beats c, in two tournaments that never had a and c meet.
    first = made_up(("a", "b", 30, 10))
    second = made_up(("b", "c", 30, 10))
    rated = pooled_ratings([first, second])
    assert rated["a"].value > rated["b"].value > rated["c"].value
    assert sum(r.value for r in rated.values()) / 3 == pytest.approx(1500)
    for rating in rated.values():
        assert rating.low <= rating.value <= rating.high


def test_a_team_that_wins_everything_has_a_finite_rating() -> None:
    rated = ratings(made_up(("a", "b", 20, 0), ("a", "c", 20, 0), ("b", "c", 10, 10)))
    assert math.isfinite(rated["a"].value)
    assert rated["a"].value > rated["b"].value == pytest.approx(rated["c"].value)


def test_the_report_ranks_the_teams_and_states_how_it_was_played() -> None:
    lines = report(small_tournament()).splitlines()
    assert lines[0].startswith("8 reyes to 40, seed 1. Every two teams play 20 games")
    ranking = lines[lines.index(next(x for x in lines if "rating" in x)) + 1 :][:3]
    assert [line.split()[0] for line in ranking] == [
        "hand-strength",
        "random-low",
        "passive",
    ]
    assert any(line.startswith("Head to head") for line in lines)
    assert any(
        line.split() == ["grande", "chica", "pares", "juego", "punto"] for line in lines
    )


def test_the_report_leaves_blank_the_pairs_that_did_not_play() -> None:
    # As a tournament merged from separate pairings may be.
    full = small_tournament()
    # Of three teams, the last two never meet: each beats one team, the first two.
    partial = replace(full, pairings=full.pairings[:-1])
    lines = report(partial).splitlines()
    start = lines.index(next(x for x in lines if x.startswith("Head to head")))
    rows = lines[start + 2 : start + 5]
    first, *others = full.teams
    win_rates = {row.split()[0]: row.count("%") for row in rows}
    assert win_rates == {first: 2, **dict.fromkeys(others, 1)}


def test_the_tournament_command_compares_the_agents(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["tournament", "--agents", "passive", "random", "--deals", "2", "--seed", "3"])
    shown = capsys.readouterr().out
    assert "seed 3" in shown
    assert "Every two teams play 4 games" in shown
    assert shown.count("passive") == 5


def test_the_tournament_command_needs_two_agents() -> None:
    with pytest.raises(SystemExit):
        main(["tournament", "--agents", "passive", "passive"])


def test_a_match_is_won_by_the_first_to_win_most_of_its_games() -> None:
    pairing = play_pairing(
        team("random"), team("random-low"), seeds=range(15), best_of=3
    )
    lengths = set()
    for played in pairing.matches:
        won = [sum(g.winner == side for g in played.games) for side in (0, 1)]
        assert won[played.winner] == 2
        assert played.games[-1].winner == played.winner
        lengths.add(len(played.games))
    # A match stops as soon as it is decided.
    assert lengths == {2, 3}


def test_the_two_matches_of_a_deal_are_played_from_the_same_seeds() -> None:
    pairing = play_pairing(team("passive"), team("random"), seeds=[5, 9], best_of=3)
    for first, second in zip(pairing.matches[::2], pairing.matches[1::2], strict=True):
        assert (first.swapped, second.swapped) == (False, True)
        seeds = [[game.seed for game in played.games] for played in (first, second)]
        assert seeds[0] == seeds[1]
        assert len(set(seeds[0])) == len(seeds[0])
    assert pairing.matches[0].games[0].seed == 5


def test_a_match_is_the_best_of_an_odd_number_of_games() -> None:
    for games in (0, 2):
        with pytest.raises(ValueError):
            play_pairing(team("passive"), team("random"), seeds=[0], best_of=games)


def test_a_tournament_of_matches_counts_matches_won() -> None:
    teams = [team("hand-strength"), team("random-low")]
    tournament = play_tournament(teams, deals=10, seed=1, best_of=3)
    standing = head_to_head(tournament)["hand-strength", "random-low"]
    assert standing.matches == 20
    assert 40 <= standing.games <= 60
    won = sum(played.winner == 0 for played in tournament.pairings[0].matches)
    assert standing.win_rate.value == pytest.approx(won / 20)
    assert "20 matches, each the best of 3 games" in report(tournament)


def test_how_each_team_plays_is_counted() -> None:
    pairing = play_pairing(team("passive"), team("random"), seeds=range(5))
    for result in (game for played in pairing.matches for game in played.games):
        passive, other = result.play
        # The passive agent keeps its cards, never bets and accepts nothing.
        assert passive.mus == passive.bets == passive.accepted == 0
        assert passive.answers > 0
        assert other.bets >= other.ordagos
        assert other.bets >= other.bluffs
        assert other.bet_turns >= other.bets > 0
        assert passive.decisions > 0 and other.decisions > 0
        assert passive.seconds > 0


def test_how_each_team_plays_is_counted_lance_by_lance() -> None:
    pairing = play_pairing(team("passive"), team("random"), seeds=range(5))
    for result in (game for played in pairing.matches for game in played.games):
        for play in result.play:
            lances = play.lances.values()
            # The lances add up to the counts of the whole game.
            assert sum(lance.turns for lance in lances) == play.bet_turns
            assert sum(lance.bets for lance in lances) == play.bets
            assert sum(lance.ordagos for lance in lances) == play.ordagos
            assert sum(lance.answers for lance in lances) == play.answers
            assert sum(lance.raises for lance in lances) == play.raises
            # A raise is a bet made in answer to one, and is accepting it too.
            assert play.raises <= min(play.bets, play.accepted)
        assert result.play[0].raises == 0
    betting = play_pairing(team("random"), team("random-low"), seeds=range(3))
    assert any(game.play[0].raises for m in betting.matches for game in m.games)


def test_how_a_team_bets_in_each_lance_is_measured() -> None:
    behaviour = standings(small_tournament())["random-low"].behaviour
    assert set(behaviour.lances) == set(Lance)
    assert behaviour.raises is not None and 0 < behaviour.raises < 1
    for lance in behaviour.lances.values():
        assert lance.bets is not None and 0 < lance.bets < 1
    passive = standings(small_tournament())["passive"].behaviour
    assert passive.raises == 0
    assert all(lance.bets == 0 for lance in passive.lances.values())


def test_a_bluff_is_a_bet_with_a_weak_hand() -> None:
    table = standings(small_tournament())
    # The hand-strength agent never bets without a strong hand; a random agent
    # bets whatever it holds.
    assert table["hand-strength"].behaviour.bluffs == 0
    bluffs = table["random-low"].behaviour.bluffs
    assert bluffs is not None and 0.3 < bluffs < 0.7


def test_a_rate_is_missing_for_a_team_that_never_had_the_occasion() -> None:
    behaviour = standings(small_tournament())["passive"].behaviour
    assert behaviour.bets == 0
    assert behaviour.bluffs is None
    assert behaviour.accepts == 0
    assert behaviour.seconds > 0


def test_a_tournament_survives_being_written_as_json(tmp_path: Path) -> None:
    config = GameConfig(kings=Kings.FOUR, target=30)
    teams = [team("passive"), team("random"), team("random-low")]
    tournament = play_tournament(teams, config, deals=3, seed=5, best_of=3)
    again = tournament_from_json(tournament_to_json(tournament))
    assert again == tournament
    # The times are kept too, though two tournaments are not told apart by them.
    assert report(again) == report(tournament)
    save_tournament(tournament, tmp_path / "results.json")
    assert load_tournament(tmp_path / "results.json") == tournament


def test_a_tournament_of_an_unknown_version_is_refused() -> None:
    text = tournament_to_json(small_tournament())
    with pytest.raises(ValueError):
        tournament_from_json(text.replace('"version": 2', '"version": 3'))


def test_a_tournament_saved_before_the_lances_were_counted_is_read() -> None:
    tournament = small_tournament()
    data = json.loads(tournament_to_json(tournament))
    data["version"] = 1
    for pairing in data["pairings"]:
        for match in pairing["matches"]:
            for game in match["games"]:
                for play in game["play"]:
                    del play["lances"], play["raises"]
    old = tournament_from_json(json.dumps(data))
    game = old.pairings[0].matches[0].games[0]
    assert game.play[0].lances == {}
    assert game.play[0].raises == 0
    # Everything the report showed before is the same.
    assert report(old) == report(tournament)


def test_a_saved_tournament_is_reported_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(tmp_path / "results.json")
    main(
        [
            "tournament",
            "--agents",
            "passive",
            "random",
            "--deals",
            "2",
            "--seed",
            "3",
            "--save",
            path,
        ]
    )
    first = capsys.readouterr().out
    main(["report", path])
    assert capsys.readouterr().out in first


def test_the_tournament_command_plays_matches_of_several_games(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(
        [
            "tournament",
            "--agents",
            "passive",
            "random",
            "--deals",
            "1",
            "--best-of",
            "3",
        ]
    )
    assert "each the best of 3 games" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["tournament", "--best-of", "2"])
