"""A CFR policy as the blueprint of the search agents."""

from dataclasses import astuple

import pytest

from noaimus._core import RawCfr, RawPolicy, ismcts, search
from noaimus.agents import AGENTS, TUNED_EXPERT, DeterminisedAgent, ISMCTSAgent
from noaimus.core import decode, encode, position
from noaimus.engine import Action
from noaimus.env import Agent, Environment
from test_determinised import _decisions


@pytest.fixture(scope="module")
def policy() -> RawPolicy:
    cfr = RawCfr(True, 40, list(astuple(TUNED_EXPERT)), [7])
    cfr.train(30_000)
    return cfr.policy()


def _parameters() -> list[float]:
    return list(astuple(TUNED_EXPERT))


def test_ismcts_with_the_policy_never_meets_an_action_it_cannot_play(
    policy: RawPolicy,
) -> None:
    checked = 0
    for i, (_, observation) in enumerate(_decisions(range(6))):
        if len(observation.legal_actions) == 1:
            continue
        tried, iterations, lost = ismcts(
            position(observation),
            _parameters(),
            "chance",
            40,
            None,
            [i],
            0.1,
            blueprint=policy,
        )
        assert (iterations, lost) == (40, 0)
        assert all(decode(code) in observation.legal_actions for code, *_ in tried)
        checked += 1
    assert checked > 20


def test_the_policy_changes_what_the_search_finds(policy: RawPolicy) -> None:
    # The same worlds and seeds, read and played out by another blueprint, give
    # other values.
    differ = 0
    for i, (_, observation) in enumerate(_decisions(range(3))):
        if len(observation.legal_actions) == 1:
            continue
        codes = [encode(a) for a in observation.legal_actions[:6]]
        args = (position(observation), codes, _parameters(), "chance", 20, None, [i])
        expert = search(*args, 0.1)
        cfr = search(*args, 0.1, policy)
        differ += expert != cfr
    assert differ > 0


@pytest.mark.parametrize("kind", [DeterminisedAgent, ISMCTSAgent])
def test_an_agent_with_the_policy_plays_and_repeats_from_its_seed(
    kind: type[DeterminisedAgent] | type[ISMCTSAgent], policy: RawPolicy
) -> None:
    def make(seat: int) -> Agent:
        if kind is DeterminisedAgent:
            return DeterminisedAgent(
                seat, worlds=6, objective="chance", blueprint=policy
            )
        return ISMCTSAgent(
            seat, seconds=None, iterations=30, objective="chance", blueprint=policy
        )

    def game() -> list[Action]:
        env = Environment(seed=11)
        searching = [make(0), make(2)]
        agents: list[Agent] = [
            searching[0],
            AGENTS["tuned-expert"](1),
            searching[1],
            AGENTS["tuned-expert"](3),
        ]
        moves: list[Action] = []
        while env.current_player is not None:
            observation = env.observation()
            action = agents[observation.seat].act(observation)
            assert action in observation.legal_actions
            moves.append(action)
            env.step(action)
        return moves

    assert game() == game()
