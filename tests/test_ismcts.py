"""Information-set Monte Carlo tree search."""

import time
from dataclasses import astuple

import pytest

from noaimus._core import ismcts, win_chance
from noaimus.agents import AGENTS, TUNED_EXPERT, ISMCTSAgent
from noaimus.core import decode, position
from noaimus.engine import Envido
from noaimus.env import Environment
from test_determinised import _decisions


def _parameters() -> list[float]:
    return list(astuple(TUNED_EXPERT))


def test_the_tree_never_meets_an_action_it_cannot_play() -> None:
    # Every node is an information set of the seat, so the actions found there
    # can be played in every world that reaches it.
    for i, (_, observation) in enumerate(_decisions(range(12))):
        if len(observation.legal_actions) == 1:
            continue
        for objective in ("stones", "game"):
            tried, iterations, lost = ismcts(
                position(observation), _parameters(), objective, 60, None, [i], 0.1
            )
            assert (iterations, lost) == (60, 0)
            assert sum(visits for _, visits, _, _ in tried) == 60
            legal = observation.legal_actions
            assert all(decode(code) in legal for code, _, _, _ in tried)


def test_only_the_bet_sizes_given_are_tried() -> None:
    for i, (_, observation) in enumerate(_decisions(range(3))):
        if not any(isinstance(a, Envido) for a in observation.legal_actions):
            continue
        tried, _, _ = ismcts(
            position(observation), _parameters(), "stones", 30, None, [i], None, [3]
        )
        actions = [decode(code) for code, _, _, _ in tried]
        sizes = {a.stones for a in actions if isinstance(a, Envido)}
        assert sizes <= {3}


def test_the_agent_repeats_from_its_seed_with_a_number_of_iterations() -> None:
    games = []
    for _ in range(2):
        env = Environment(seed=8)
        agents = [
            ISMCTSAgent(1, seconds=None, iterations=40),
            AGENTS["expert"](0),
            ISMCTSAgent(2, seconds=None, iterations=40, objective="game"),
            AGENTS["expert"](0),
        ]
        moves = []
        while env.current_player is not None:
            observation = env.observation()
            action = agents[observation.seat].act(observation)
            assert action in observation.legal_actions
            moves.append(action)
            env.step(action)
        games.append(moves)
    assert games[0] == games[1]


def test_the_agent_keeps_to_its_time() -> None:
    env = Environment(seed=9)
    agent = ISMCTSAgent(seconds=0.05)
    observation = env.observation()
    start = time.perf_counter()
    agent.act(observation)
    # A batch of worlds is dealt before the clock is looked at again.
    assert time.perf_counter() - start < 0.5


def test_the_win_table_is_fair_and_rewards_a_lead() -> None:
    def chance(ours: int, theirs: int, mano_ours: bool) -> float:
        return win_chance(True, 40, _parameters(), ours, theirs, mano_ours)

    # The game is the same for both pairs: one's chance from a score is the
    # other's chance of losing from the same score seen the other way round, up
    # to the noise of the hands played to build the table.
    for ours in range(0, 40, 7):
        for theirs in range(0, 40, 7):
            mirrored = chance(ours, theirs, True) + chance(theirs, ours, False)
            assert abs(mirrored - 1) < 0.15
    assert chance(20, 0, True) > chance(10, 0, True) > chance(0, 0, True)
    assert chance(0, 35, True) < 0.1 < 0.9 < chance(35, 0, True)


def test_the_chance_objective_values_are_probabilities() -> None:
    observation = Environment(seed=3).observation()
    tried, _, _ = ismcts(position(observation), _parameters(), "chance", 50, None, [2])
    assert all(0 <= mean <= 1 for _, _, mean, _ in tried)


def test_a_position_it_cannot_search_is_played_as_the_expert_would(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsearchable(*args: object) -> None:
        raise ValueError("the score does not follow from the moves")

    monkeypatch.setattr("noaimus.agents.ismcts.ismcts", unsearchable)
    agent = ISMCTSAgent(0, seconds=None, iterations=5)
    expert = AGENTS["tuned-expert"](0)
    for _, seen in _decisions(range(1)):
        if len(seen.legal_actions) > 1:
            assert agent.act(seen) == expert.act(seen)
    assert agent.unsearched > 0
