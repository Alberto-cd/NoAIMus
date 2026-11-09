"""Training a neural agent by self-play with PPO, logged as a run.

See "Self-play" in docs/STRATEGIES.md.
"""

import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, astuple, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import torch

from noaimus._core import win_chance
from noaimus.agents import AGENTS, TUNED_EXPERT
from noaimus.agents.neural import BETS, HIDDEN, Network, NeuralAgent
from noaimus.engine import GameConfig, Kings, pair_of
from noaimus.env import Agent, Environment
from noaimus.runner.game import agent_seeds
from noaimus.runner.runs import Checkpoint, EvaluationSettings, RunLog, Stats
from noaimus.training.tuning import SELF

type Floats = npt.NDArray[np.float32]

# The fixed opponents of the pool unless a run says otherwise: the strongest
# agents of each kind, a search among them, and a random agent that bluffs. The
# search searches fewer worlds than its usual self, to cost less.
POOL = ("tuned-expert", "expert", "cfr", "determinised-chance-20", "random-low")
# What a past checkpoint is called in the pool's results.
PAST = "past"


@dataclass(frozen=True, slots=True)
class SelfPlaySettings:
    """How long to train, against whom, and how the network learns."""

    # Games to train on, and how many are played between two updates.
    games: int = 200_000
    games_per_update: int = 256
    # A checkpoint is taken every this many games, and every this many
    # checkpoints is evaluated. The first and the last are always both.
    checkpoint_every: int = 10_000
    evaluate_every: int = 1
    # Each evaluated checkpoint plays this many of the ones before it, in a league.
    league: int = 4
    # The network: its hidden layers, and the bet sizes it plays besides órdago.
    hidden: tuple[int, ...] = HIDDEN
    bets: tuple[int, ...] = BETS
    # Whether the value has hidden layers of its own, rather than the policy's.
    separate_value: bool = False
    # The opponents: a share of games against the policy as it is, which then
    # trains both pairs; a share against the latest `past_kept` checkpoints;
    # and the rest against the fixed `opponents`, each as often.
    self_play: float = 0.5
    past: float = 0.2
    past_kept: int = 10
    opponents: tuple[str, ...] = POOL
    # PPO. With `anneal`, the learning rate falls linearly to 0 over the run.
    learning_rate: float = 3e-4
    anneal: bool = False
    epochs: int = 4
    minibatch: int = 4096
    clip: float = 0.2
    entropy: float = 0.01
    value: float = 0.5
    gae: float = 0.95
    max_norm: float = 0.5

    def __post_init__(self) -> None:
        if min(self.games, self.games_per_update, self.checkpoint_every) < 1:
            raise ValueError("a run plays, updates and checkpoints at least once")
        if min(self.evaluate_every, self.epochs, self.minibatch) < 1:
            raise ValueError("evaluate_every, epochs and minibatch are positive")
        if not self.hidden or min(self.hidden) < 1:
            raise ValueError("the network has at least one hidden layer")
        unknown = [name for name in self.opponents if name not in AGENTS]
        if unknown:
            raise ValueError(f"there is no agent called {unknown[0]!r}")
        if min(self.self_play, self.past) < 0 or self.self_play + self.past > 1:
            raise ValueError("self_play and past are shares that add up to 1 at most")
        if self.self_play + self.past < 1 and not self.opponents:
            raise ValueError("the fixed opponents' share needs fixed opponents")


def network_path(log: Path, step: int) -> Path:
    """Where a run's checkpoint at `step` keeps its network: beside the log."""
    return log.with_name(f"{log.stem}-{step}.pt")


class _Game(NamedTuple):
    """A training game: the learner's pair and who it plays."""

    seed: int
    pair: int
    # SELF, PAST or a name in AGENTS.
    opponent: str
    # The past checkpoint's network, if the opponent is one.
    network: str | None = None


class Trajectory(NamedTuple):
    """One seat's decisions in one game, in order, and the reward after each."""

    seat: int
    features: Floats
    masks: npt.NDArray[np.bool_]
    actions: npt.NDArray[np.int64]
    log_probs: Floats
    values: Floats
    rewards: Floats


class _Played(NamedTuple):
    opponent: str
    # Whether the learner's pair won.
    won: bool
    trajectories: list[Trajectory]


def play_game(
    network: Network, game: _Game, config: GameConfig, past: Network | None = None
) -> _Played:
    """Play a training game and keep the learner's decisions.

    Rewards are the change, hand by hand, in the pair's chance of winning the
    game (see "Winning chances" in docs/STRATEGIES.md), given to the last
    decision each seat made before the hand ended. They add up to the game's
    result, 1 or 0, less the chance at the start, so they lead to the same
    policy as the result alone, but say sooner which hands went well.
    """
    seeds = agent_seeds(game.seed)
    agents: list[Agent] = []
    for place, agent_seed in enumerate(seeds):
        if pair_of(place) == game.pair or game.opponent == SELF:
            agents.append(NeuralAgent(network, agent_seed, record=True))
        elif past is not None:
            agents.append(NeuralAgent(past, agent_seed))
        else:
            agents.append(AGENTS[game.opponent](agent_seed))
    environment = Environment(config, game.seed)
    rewards: list[list[float]] = [[] for _ in range(4)]
    chances = [_chance(config, pair, environment) for pair in (0, 1)]
    while (seat := environment.current_player) is not None:
        hands_over = len(environment.summaries)
        agent = agents[seat]
        environment.step(agent.act(environment.observation()))
        if isinstance(agent, NeuralAgent) and agent.decisions is not None:
            rewards[seat] += [0.0] * (len(agent.decisions) - len(rewards[seat]))
        for summary in environment.summaries[hands_over:]:
            for each in agents:
                each.hand_ended(summary)
            for pair in (0, 1):
                after = _chance(config, pair, environment)
                for player in (pair, pair + 2):
                    if rewards[player]:
                        rewards[player][-1] += after - chances[pair]
                chances[pair] = after
    winner = environment.game.winner
    assert winner is not None
    trajectories = []
    for place, agent in enumerate(agents):
        if not isinstance(agent, NeuralAgent) or not agent.decisions:
            continue
        decisions = agent.decisions
        trajectories.append(
            Trajectory(
                place,
                np.stack([d.features for d in decisions]),
                np.stack([d.mask for d in decisions]),
                np.array([d.action for d in decisions], np.int64),
                np.array([d.log_prob for d in decisions], np.float32),
                np.array([d.value for d in decisions], np.float32),
                np.array(rewards[place], np.float32),
            )
        )
    return _Played(game.opponent, winner == game.pair, trajectories)


def _chance(config: GameConfig, pair: int, environment: Environment) -> float:
    """The pair's chance of winning the game from where it stands, between hands."""
    game = environment.game
    if game.winner is not None:
        return float(game.winner == pair)
    return win_chance(
        config.kings is Kings.EIGHT,
        config.target,
        list(astuple(TUNED_EXPERT)),
        game.scores[pair],
        game.scores[1 - pair],
        pair_of(game.mano) == pair,
    )


type _Task = tuple[
    Mapping[str, torch.Tensor],
    tuple[int, ...],
    tuple[int, ...],
    bool,
    GameConfig,
    list[_Game],
]

# Networks of past checkpoints, loaded once per process.
_PAST: dict[str, Network] = {}


def _play_chunk(task: _Task) -> list[_Played]:
    weights, hidden, bets, separate, config, games = task
    network = Network(hidden, bets, separate=separate)
    network.load_state_dict(weights)
    played = []
    for game in games:
        past = None
        if game.network is not None:
            if game.network not in _PAST:
                _PAST[game.network] = Network.load(Path(game.network))
            past = _PAST[game.network]
        played.append(play_game(network, game, config, past))
    return played


def _one_thread() -> None:
    # A single game's network is too small to share among threads, and a
    # worker's games run beside the other workers'.
    torch.set_num_threads(1)


@contextmanager
def _single_threaded() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@contextmanager
def _rollouts(
    workers: int,
) -> Iterator[Callable[[Network, GameConfig, list[_Game]], list[_Played]]]:
    """A way to play many training games, in `workers` processes at once.

    The games come back in the order they were asked for, and every process
    plays on one thread, so a run is the same with any number of workers.
    """
    chunk = 8

    def tasks(network: Network, config: GameConfig, games: list[_Game]) -> list[_Task]:
        weights = {k: v.detach().clone() for k, v in network.state_dict().items()}
        return [
            (
                weights,
                network.hidden,
                network.bets,
                network.separate,
                config,
                games[i : i + chunk],
            )
            for i in range(0, len(games), chunk)
        ]

    if workers <= 1:

        def inline(
            network: Network, config: GameConfig, games: list[_Game]
        ) -> list[_Played]:
            with _single_threaded():
                return [
                    played
                    for task in tasks(network, config, games)
                    for played in _play_chunk(task)
                ]

        yield inline
        return
    with ProcessPoolExecutor(workers, initializer=_one_thread) as executor:
        yield lambda network, config, games: [
            played
            for result in executor.map(_play_chunk, tasks(network, config, games))
            for played in result
        ]


class Batch(NamedTuple):
    """Decisions to learn from, with what PPO needs for each."""

    features: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor


def batch_of(trajectories: Sequence[Trajectory], gae: float) -> Batch:
    """The decisions of the trajectories, with their advantages by generalised
    advantage estimation, undiscounted, and the returns the values learn."""
    advantages = []
    for trajectory in trajectories:
        values, rewards = trajectory.values, trajectory.rewards
        following = np.append(values[1:], np.float32(0))
        deltas = rewards + following - values
        advantage = np.zeros_like(deltas)
        running = 0.0
        for i in range(len(deltas) - 1, -1, -1):
            running = deltas[i] + gae * running
            advantage[i] = running
        advantages.append(advantage)
    advantage = np.concatenate(advantages)
    values = np.concatenate([t.values for t in trajectories])
    return Batch(
        torch.from_numpy(np.concatenate([t.features for t in trajectories])),
        torch.from_numpy(np.concatenate([t.masks for t in trajectories])),
        torch.from_numpy(np.concatenate([t.actions for t in trajectories])),
        torch.from_numpy(np.concatenate([t.log_probs for t in trajectories])),
        torch.from_numpy(advantage),
        torch.from_numpy(advantage + values),
        torch.from_numpy(values),
    )


def ppo_loss(
    network: Network,
    batch: Batch,
    *,
    clip: float,
    entropy: float,
    value: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """PPO's loss on the batch, and statistics of it.

    The loss is the clipped surrogate of the policy, plus `value` times the
    squared error of the values, less `entropy` times the policy's entropy.
    The advantages are normalised within the batch.
    """
    advantages = batch.advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    log_probs, values = network(batch.features, batch.masks)
    taken = log_probs.gather(1, batch.actions[:, None])[:, 0]
    ratio = torch.exp(taken - batch.log_probs)
    surrogate = torch.minimum(
        ratio * advantages, torch.clamp(ratio, 1 - clip, 1 + clip) * advantages
    )
    spread = -(torch.exp(log_probs) * log_probs).sum(dim=1)
    error = values - batch.returns
    loss = -surrogate.mean() + value * (error * error).mean() - entropy * spread.mean()
    with torch.no_grad():
        stats = {
            "policy loss": float(-surrogate.mean()),
            "value loss": float((error * error).mean()),
            "entropy": float(spread.mean()),
            "approximate kl": float((batch.log_probs - taken).mean()),
            "clipped": float(((ratio - 1).abs() > clip).float().mean()),
        }
    return loss, stats


def update(
    network: Network,
    optimiser: torch.optim.Optimizer,
    batch: Batch,
    settings: SelfPlaySettings,
    generator: torch.Generator,
) -> dict[str, float]:
    """Train the network on the batch for PPO's epochs; statistics of the update."""
    size = len(batch.actions)
    totals: defaultdict[str, float] = defaultdict(float)
    steps = 0
    for _ in range(settings.epochs):
        order = torch.randperm(size, generator=generator)
        for start in range(0, size, settings.minibatch):
            chosen = order[start : start + settings.minibatch]
            part = Batch(*(tensor[chosen] for tensor in batch))
            loss, stats = ppo_loss(
                network,
                part,
                clip=settings.clip,
                entropy=settings.entropy,
                value=settings.value,
            )
            optimiser.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            norm = torch.nn.utils.clip_grad_norm_(
                network.parameters(), settings.max_norm
            )
            optimiser.step()
            totals["gradient norm"] += float(norm)
            for name, number in stats.items():
                totals[name] += number
            steps += 1
    return {name: total / steps for name, total in totals.items()}


def train_selfplay(
    path: Path,
    settings: SelfPlaySettings,
    config: GameConfig | None = None,
    *,
    seed: int,
    evaluation: EvaluationSettings | None = None,
    workers: int = 1,
    on_update: Callable[[Stats], None] | None = None,
) -> Path:
    """Train a network by self-play, logging the run to `path`; the last
    network's file.

    Every update plays `games_per_update` games, the learner's pair against an
    opponent drawn from the pool, and learns from the learner's decisions by
    PPO. The run is the same with any number of workers.
    """
    config = config or GameConfig()
    rng = random.Random(seed)
    network = Network.initial(
        seed, settings.hidden, settings.bets, separate=settings.separate_value
    )
    optimiser = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    generator = torch.Generator().manual_seed(seed)
    past: list[Checkpoint] = []
    with (
        RunLog(
            path,
            method="self-play",
            config=config,
            seed=seed,
            settings={
                **asdict(settings),
                "hidden": list(settings.hidden),
                "bets": list(settings.bets),
                "opponents": list(settings.opponents),
            },
            evaluation=evaluation or EvaluationSettings(),
        ) as log,
        _rollouts(workers) as play,
    ):

        def take_checkpoint(step: int) -> Path:
            file = network_path(path, step)
            with log.aside():
                network.save(file)
            # With forward slashes, so that a log made on Windows plays elsewhere.
            checkpoint = log.checkpoint(step, "neural", {"policy": file.as_posix()})
            done = step >= settings.games
            if len(past) % settings.evaluate_every == 0 or done:
                log.evaluate(checkpoint)
                if past:
                    log.league(checkpoint, past[-settings.league :])
            past.append(checkpoint)
            recent = [c.id for c in past[-settings.past_kept :]]
            log.pool(step, [SELF, *recent, *settings.opponents])
            return file

        last = take_checkpoint(0)
        step = 0
        while step < settings.games:
            count = min(settings.games_per_update, settings.games - step)
            games = [_draw(rng, settings, past) for _ in range(count)]
            started = time.monotonic()
            played = play(network, config, games)
            playing = time.monotonic() - started
            trajectories = [t for p in played for t in p.trajectories]
            batch = batch_of(trajectories, settings.gae)
            if settings.anneal:
                rate = settings.learning_rate * (1 - step / settings.games)
                for group in optimiser.param_groups:
                    group["lr"] = rate
            stats = update(network, optimiser, batch, settings, generator)
            returns, values = batch.returns, batch.values
            stats["explained variance"] = 1 - float(
                (returns - values).var() / returns.var().clamp(min=1e-8)
            )
            stats["decisions"] = float(len(batch.actions))
            stats["learning rate"] = float(optimiser.param_groups[0]["lr"])
            stats["games per second"] = count / playing
            results: defaultdict[str, list[bool]] = defaultdict(list)
            for game in played:
                if game.opponent != SELF:
                    results[game.opponent].append(game.won)
            for opponent, won in sorted(results.items()):
                stats[f"training win rate against {opponent}"] = sum(won) / len(won)
            before = step
            step += count
            logged = log.stats(step, stats)
            if on_update is not None:
                on_update(logged)
            crossed = (
                step // settings.checkpoint_every > before // settings.checkpoint_every
            )
            if crossed or step >= settings.games:
                last = take_checkpoint(step)
        return last


def _draw(
    rng: random.Random, settings: SelfPlaySettings, past: Sequence[Checkpoint]
) -> _Game:
    """A training game: its seed, the learner's pair and its opponent."""
    seed = rng.randrange(2**32)
    pair = rng.randrange(2)
    share = rng.random()
    if share < settings.self_play or (
        share < settings.self_play + settings.past and not past
    ):
        return _Game(seed, pair, SELF)
    if share < settings.self_play + settings.past:
        checkpoint = rng.choice(past[-settings.past_kept :])
        return _Game(seed, pair, PAST, str(checkpoint.params["policy"]))
    return _Game(seed, pair, rng.choice(settings.opponents))
