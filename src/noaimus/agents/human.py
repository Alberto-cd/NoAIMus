"""A person playing from the terminal."""

from collections.abc import Callable

from noaimus.engine import (
    Action,
    Discard,
    Envido,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
    pair_of,
)
from noaimus.env import (
    Agent,
    HandSummary,
    Observation,
    action_text,
    award_text,
    card_text,
    hand_text,
)

_WORDS: dict[str, Action] = {
    "mus": Mus(),
    "no mus": NoMus(),
    "paso": Paso(),
    "envido": Envido(2),
    "ordago": Ordago(),
    "órdago": Ordago(),
    "quiero": Quiero(),
    "no quiero": NoQuiero(),
}


def parse_action(text: str, observation: Observation) -> Action | None:
    """The action a typed line stands for, or None if it is not understood.

    While discarding, the line is the cards to throw, as in "7 C". Otherwise it is
    the name of the action; "envido 5" bets or raises 5.
    """
    words = text.lower().split()
    if observation.phase is Phase.DISCARD:
        held = list(observation.hand)
        thrown = []
        for word in words:
            card = next((c for c in held if card_text(c).lower() == word), None)
            if card is None:
                return None
            held.remove(card)
            thrown.append(card)
        return Discard(frozenset(thrown)) if thrown else None
    if len(words) == 2 and words[0] == "envido" and words[1].isdecimal():
        return Envido(int(words[1]))
    return _WORDS.get(" ".join(words))


class HumanAgent(Agent):
    """Shows the game on the terminal and asks for each action."""

    def __init__(
        self,
        ask: Callable[[str], str] = input,
        show: Callable[[str], None] = print,
    ) -> None:
        self._ask = ask
        self._show = show
        self._seat = 0
        # The hand being shown, and how many of its moves have been shown.
        self._hand_number = -1
        self._shown = 0
        self._lance: Lance | None = None

    def act(self, observation: Observation) -> Action:
        self._seat = observation.seat
        self._show_news(observation)
        self._show(f"Your hand: {hand_text(observation.hand)}")
        if observation.bet is not None:
            bet = observation.bet
            size = "órdago" if bet.ordago else f"{bet.stake} stones"
            self._show(f"To answer: {size} from {self._who(bet.bettor)}")
        while True:
            action = parse_action(self._ask(f"{_options(observation)} > "), observation)
            if action in observation.legal_actions:
                assert action is not None
                # The player's own move is not news the next time round.
                self._shown += 1
                return action
            self._show("That is not one of the options.")

    def hand_ended(self, summary: HandSummary) -> None:
        if summary.hands is not None:
            for seat, cards in enumerate(summary.hands):
                self._show(f"{self._who(seat)}: {hand_text(cards)}")
        for award in summary.awards:
            self._show(award_text(award))
        self._show(self._score(summary.scores))
        if summary.winner is not None:
            won = summary.winner == pair_of(self._seat)
            self._show("You win the game." if won else "You lose the game.")

    def _show_news(self, observation: Observation) -> None:
        if observation.hand_number != self._hand_number:
            self._hand_number = observation.hand_number
            self._shown = 0
            self._lance = None
            self._show("")
            self._show(
                f"Hand {observation.hand_number + 1} · "
                f"mano: {self._who(observation.mano)} · "
                f"{self._score(observation.scores)} (to {observation.target})"
            )
        history = observation.history
        for i in range(self._shown, len(history)):
            move = history[i]
            # A lance closes once its bet is answered, so every envido before this
            # one in the lance is still on the table.
            staked = sum(
                earlier.action.stones
                for earlier in history[:i]
                if earlier.lance is move.lance and isinstance(earlier.action, Envido)
            )
            self._show_lance(move.lance)
            self._show(f"{self._who(move.seat)}: {action_text(move.action, staked)}")
        self._show_lance(observation.lance)
        self._shown = len(observation.history)

    def _show_lance(self, lance: Lance | None) -> None:
        if lance is not None and lance is not self._lance:
            self._lance = lance
            self._show(f"— {lance.value} —")

    def _who(self, seat: int) -> str:
        match (seat - self._seat) % 4:
            case 0:
                return "you"
            case 2:
                return "your partner"
            case _:
                return f"opponent {seat}"

    def _score(self, scores: tuple[int, int]) -> str:
        pair = pair_of(self._seat)
        return f"score: you {scores[pair]}, them {scores[1 - pair]}"


def _options(observation: Observation) -> str:
    if observation.phase is Phase.DISCARD:
        return "cards to discard"
    names = []
    for action in observation.legal_actions:
        if not isinstance(action, Envido):
            names.append(action_text(action))
        elif action.stones == 2:
            largest = max(
                a.stones for a in observation.legal_actions if isinstance(a, Envido)
            )
            names.append(f"envido [2-{largest}]")
    return ", ".join(names)
