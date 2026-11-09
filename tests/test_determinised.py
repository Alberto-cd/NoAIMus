"""Worlds dealt from what a seat has seen, and the determinised Monte Carlo agent."""

from collections import Counter
from collections.abc import Iterator

import pytest

from noaimus._core import RawPosition
from noaimus.agents import AGENTS, DeterminisedAgent, RandomAgent, exponential
from noaimus.core import CARDS, encode, position
from noaimus.engine import Envido, GameConfig, Kings, Lance, Ordago, Paso, Phase
from noaimus.env import Agent, Environment, Observation


def _players(seed: int) -> list[Agent]:
    # Random players who ask for mus often, so hands see many mus rounds and the
    # stock runs out, with an expert among them for realistic bets.
    return [
        RandomAgent(seed, exponential(bet=0.3)),
        AGENTS["expert"](seed),
        RandomAgent(seed + 2, exponential(bet=0.3)),
        RandomAgent(seed + 3, exponential(bet=0.3)),
    ]


def _decisions(
    seeds: range, kings: Kings = Kings.EIGHT
) -> Iterator[tuple[Environment, Observation]]:
    """Every decision in some games: the environment and its observation."""
    for seed in seeds:
        env = Environment(GameConfig(kings=kings), seed)
        players = _players(seed)
        while env.current_player is not None:
            observation = env.observation()
            yield env, observation
            env.step(players[observation.seat].act(observation))


def _check_world(env: Environment, observation: Observation, key: int) -> None:
    game, seat = env.game, observation.seat
    world = position(observation).world([key])
    assert world.current_player == seat
    assert [CARDS[i] for i in world.hands[seat]] == list(observation.hand)
    assert world.legal_actions() == [encode(a) for a in observation.legal_actions]
    assert world.scores == observation.scores and world.mano == observation.mano
    assert world.phase == list(Phase).index(observation.phase)
    lance = None if observation.lance is None else list(Lance).index(observation.lance)
    assert world.lance == lance
    bet = observation.bet
    assert world.bet == (
        None if bet is None else (bet.bettor, bet.stake, bet.standing, bet.ordago)
    )
    pots = {list(Lance)[lance]: pot for lance, pot in world.pots}
    assert pots == observation.pots
    for declared, seen in (
        (world.pares_declared, observation.pares_declared),
        (world.juego_declared, observation.juego_declared),
    ):
        assert (None if declared is None else tuple(declared)) == seen
    # The cards are where they could be: as many in each hand, the stock and the
    # pile as in the real game.
    assert [len(h) for h in world.hands] == [len(h) for h in game.hands]
    assert len(world.stock) == len(game._stock)
    assert len(world.pile) == len(game._pile)


def test_every_world_matches_what_the_seat_has_seen() -> None:
    checked = Counter[str]()
    for i, (env, observation) in enumerate(_decisions(range(25))):
        _check_world(env, observation, i)
        checked[observation.phase.value] += 1
        rounds = len(env.game.discard_counts)
        checked["after a reshuffle"] += rounds >= 2
    # Every phase was checked, and hands in which the stock ran out.
    assert all(checked[phase] > 20 for phase in ("mus", "discard", "betting"))
    assert checked["after a reshuffle"] > 20


def test_worlds_fit_both_kings_options() -> None:
    for i, (env, observation) in enumerate(_decisions(range(5), Kings.FOUR)):
        _check_world(env, observation, i)


def test_the_hidden_cards_are_dealt_evenly() -> None:
    env = Environment(seed=4)
    observation = env.observation()
    seen = position(observation)
    unseen = [i for i, card in enumerate(CARDS) if card not in observation.hand]
    held = Counter[tuple[int, int]]()
    worlds = 3000
    for key in range(worlds):
        world = seen.world([key])
        for other in range(4):
            if other != observation.seat:
                held.update((other, card) for card in world.hands[other])
    # Each unseen card is in a given other hand 4 times in 36, the true hands
    # included: a world knows nothing of them.
    expected = worlds * 4 / 36
    for other in range(4):
        if other != observation.seat:
            for card in unseen:
                assert abs(held[other, card] - expected) < 0.25 * expected


def test_a_position_that_does_not_add_up_is_refused() -> None:
    with pytest.raises(ValueError, match="size"):
        RawPosition(True, 40, (0, 0), 0, 0, [0, 1, 2], [], [], None, None)
    with pytest.raises(ValueError, match="own is missing"):
        RawPosition(
            True, 40, (0, 0), 0, 0, [0, 1, 2], [(0, 8 | 1 << 4)], [], None, None
        )


def test_the_agent_plays_legal_actions_and_repeats_from_its_seed() -> None:
    for objective in ("stones", "game"):
        choices = []
        for _ in range(2):
            env = Environment(seed=7)
            agents = [
                DeterminisedAgent(1, worlds=8, objective=objective),
                AGENTS["expert"](0),
                DeterminisedAgent(2, worlds=8, objective=objective),
                AGENTS["expert"](0),
            ]
            moves = []
            while env.current_player is not None:
                observation = env.observation()
                action = agents[observation.seat].act(observation)
                assert action in observation.legal_actions
                moves.append(action)
                env.step(action)
            choices.append(moves)
        assert choices[0] == choices[1]


def test_it_bets_only_the_sizes_it_was_given() -> None:
    agent = DeterminisedAgent(bets=(3,))
    legal = (Paso(), Envido(2), Envido(3), Envido(4), Ordago())
    assert agent.candidates(legal) == [Paso(), Envido(3), Ordago()]


def test_a_time_budget_cuts_the_search_short() -> None:
    from noaimus._core import search

    observation = Environment(seed=3).observation()
    codes = [encode(a) for a in observation.legal_actions]
    parameters = [0.5] * 18
    values = search(position(observation), codes, parameters, "game", 10**9, 0.05, [1])
    assert 1 <= len(values) < 10**9


def test_a_position_it_cannot_search_is_played_as_the_expert_would(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # After many mus rounds the core may find no deal that fits what was seen.
    def unsearchable(*args: object) -> None:
        raise ValueError("the score does not follow from the moves")

    monkeypatch.setattr("noaimus.agents.determinised.search", unsearchable)
    agent = DeterminisedAgent(0, worlds=5)
    expert = AGENTS["tuned-expert"](0)
    for _, seen in _decisions(range(1)):
        assert agent.act(seen) == expert.act(seen)
    assert agent.unsearched > 0
