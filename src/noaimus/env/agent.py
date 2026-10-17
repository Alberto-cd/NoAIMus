"""The interface every strategy implements."""

from abc import ABC, abstractmethod

from noaimus.engine import Action
from noaimus.env.observation import HandSummary, Observation


class Agent(ABC):
    """A player: given what it can see, it picks one of the legal actions.

    An agent plays one seat of one game at a time. The runner builds one instance
    per seat and is the only one to call it, so the two players of a pair are
    separate instances that know nothing of each other. An agent keeps what it
    learns on itself, never on its class or its module, where a partner could
    read it.
    """

    @property
    def name(self) -> str:
        """How the agent is called in logs and tables."""
        return type(self).__name__

    @abstractmethod
    def act(self, observation: Observation) -> Action:
        """Choose one of `observation.legal_actions`."""

    def hand_ended(self, summary: HandSummary) -> None:  # noqa: B027
        """Called after every hand, with what was shown and scored.

        Optional: agents that learn about the other players override it.
        """
