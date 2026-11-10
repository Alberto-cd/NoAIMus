"""The Rust core. See core/src/python.rs; use it through noaimus.core."""

import os

class RawGame:
    def __init__(
        self,
        eight: bool,
        target: int,
        starting_score: tuple[int, int],
        starting_mano: int | None,
        seed_key: list[int],
        stock: list[int] | None = None,
    ) -> None: ...
    def copy(self) -> RawGame: ...
    @property
    def current_player(self) -> int | None: ...
    def legal_actions(self) -> list[int]: ...
    def step(self, code: int) -> None: ...
    def set_cards(
        self, hands: list[list[int]], stock: list[int], pile: list[int] | None = None
    ) -> None: ...
    @property
    def phase(self) -> int: ...
    @property
    def lance(self) -> int | None: ...
    @property
    def bet(self) -> tuple[int, int, int, bool] | None: ...
    @property
    def pots(self) -> list[tuple[int, int]]: ...
    @property
    def scores(self) -> tuple[int, int]: ...
    @property
    def mano(self) -> int: ...
    @property
    def winner(self) -> int | None: ...
    @property
    def hand_number(self) -> int: ...
    @property
    def hands(self) -> list[bytes]: ...
    @property
    def award_count(self) -> int: ...
    def awards(self, start: int = 0) -> list[tuple[int, int, int, int]]: ...
    @property
    def discard_counts(self) -> list[list[tuple[int, int]]]: ...
    @property
    def pares_declared(self) -> list[bool] | None: ...
    @property
    def juego_declared(self) -> list[bool] | None: ...
    @property
    def stock(self) -> bytes: ...
    @property
    def pile(self) -> bytes: ...

def play_random(games: int, seed_key: list[int]) -> tuple[int, int]: ...

class RawExpert:
    def __init__(self, parameters: list[float], seed_key: list[int]) -> None: ...
    def act(self, game: RawGame) -> int: ...

class RawPosition:
    def __init__(
        self,
        eight: bool,
        target: int,
        scores: tuple[int, int],
        mano: int,
        seat: int,
        hand: list[int],
        history: list[tuple[int, int]],
        discards: list[int],
        pares_declared: tuple[bool, ...] | None,
        juego_declared: tuple[bool, ...] | None,
    ) -> None: ...
    def world(self, seed_key: list[int]) -> RawGame: ...

def search(
    position: RawPosition,
    candidates: list[int],
    parameters: list[float],
    objective: str,
    worlds: int,
    seconds: float | None,
    seed_key: list[int],
    slip: float | None = None,
    blueprint: RawPolicy | None = None,
) -> list[list[float]]: ...
def deal_worlds(
    position: RawPosition,
    parameters: list[float],
    count: int,
    seed_key: list[int],
    slip: float | None = None,
    blueprint: RawPolicy | None = None,
) -> list[list[list[int]]]: ...
def ismcts(
    position: RawPosition,
    parameters: list[float],
    objective: str,
    iterations: int,
    seconds: float | None,
    seed_key: list[int],
    slip: float | None = None,
    bets: list[int] = ...,
    exploration: float = 0.7,
    blueprint: RawPolicy | None = None,
) -> tuple[list[tuple[int, int, float, float]], int, int]: ...
def win_chance(
    eight: bool,
    target: int,
    parameters: list[float],
    ours: int,
    theirs: int,
    mano_ours: bool,
) -> float: ...

class RawCfr:
    def __init__(
        self,
        eight: bool,
        target: int,
        parameters: list[float],
        seed_key: list[int],
        threads: int | None = None,
        abstraction: str = "v2",
        exploit: float = 0.0,
    ) -> None: ...
    def train(self, iterations: int) -> None: ...
    @property
    def iterations(self) -> int: ...
    @property
    def infosets(self) -> int: ...
    def policy(self) -> RawPolicy: ...
    def exploitability(
        self, iterations: int, hands: int, seed_key: list[int]
    ) -> tuple[float, float]: ...

class RawPolicy:
    @staticmethod
    def load(path: str | os.PathLike[str]) -> RawPolicy: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @property
    def infosets(self) -> int: ...
    @property
    def abstraction(self) -> str: ...
    def exploitability(
        self,
        eight: bool,
        target: int,
        parameters: list[float],
        iterations: int,
        hands: int,
        seed_key: list[int],
    ) -> tuple[float, float]: ...
    def act(self, position: RawPosition, seed_key: list[int]) -> int | None: ...
    def strategy(self, position: RawPosition) -> list[tuple[int, float]] | None: ...
