"""Explanations as the page shows them.

See "Explanation mode" in docs/ENVIRONMENT.md. An agent is asked what it would
do in a position of a game, and why; its answer goes to the page as plain JSON.
"""

from typing import Any

from noaimus.agents import AGENTS, NeuralAgent
from noaimus.engine import Action
from noaimus.env import Environment, Explanation, Observation, action_text, card_text
from noaimus.runner.game import GameRecord, agent_seeds
from noaimus.runner.log import encode_action
from noaimus.web.table import encode_card

ATTRIBUTIONS = ("integrated gradients", "shapley")


def explain_position(
    name: str,
    environment: Environment,
    seed: int,
    attribution: str = "integrated gradients",
) -> dict[str, Any]:
    """What the agent called `name` would do at the current player's turn, and
    why, as JSON. The agent is new, so it remembers nothing of earlier hands.

    A neural agent shares its choice among the features by `attribution`,
    "integrated gradients" or "shapley"; other agents ignore it.
    """
    seat = environment.current_player
    if seat is None:
        raise ValueError("the game is over, so there is no decision to explain")
    if attribution not in ATTRIBUTIONS:
        raise ValueError("attribution is 'integrated gradients' or 'shapley'")
    observation = environment.observation()
    agent = AGENTS[name](agent_seeds(seed)[seat])
    if isinstance(agent, NeuralAgent):
        agent.attribution = attribution
    told = explanation_json(agent.explain(observation), observation, name)
    told["attribution"] = attribution if isinstance(agent, NeuralAgent) else None
    return told


def position_in(record: GameRecord, moves: int) -> Environment:
    """The game of the record after its first `moves` actions."""
    if not 0 <= moves <= len(record.actions):
        raise ValueError("the game has no such move")
    environment = Environment(record.config, record.seed)
    for _, action in record.actions[:moves]:
        environment.step(action)
    return environment


def explanation_json(
    explanation: Explanation, observation: Observation, agent: str
) -> dict[str, Any]:
    staked = observation.bet.stake if observation.bet else 0

    def told(action: Action) -> dict[str, Any]:
        return {**encode_action(action), "text": action_text(action, staked)}

    return {
        "agent": agent,
        "seat": observation.seat,
        "action": told(explanation.action),
        "summary": explanation.summary,
        "factors": [
            {
                "name": f.name,
                "value": f.value,
                "threshold": f.threshold,
                "weight": f.weight,
            }
            for f in explanation.factors
        ],
        "options": [
            {**told(o.action), "scores": dict(o.scores)} for o in explanation.options
        ],
        "worlds": [
            [[encode_card(card) for card in hand] for hand in world]
            for world in explanation.worlds
        ],
        "counterfactuals": [
            {
                "out": card_text(c.out),
                "into": card_text(c.into),
                "action": told(c.action),
                "chance": c.chance,
            }
            for c in explanation.counterfactuals
        ],
    }
