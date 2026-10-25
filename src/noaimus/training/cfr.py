"""Training the CFR policy, logged as a run.

See "Counterfactual regret minimisation" in docs/STRATEGIES.md.
"""

import time
from collections.abc import Callable
from dataclasses import asdict, astuple, dataclass
from pathlib import Path

from noaimus._core import RawCfr
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.core import seed_key
from noaimus.engine import GameConfig, Kings
from noaimus.runner.runs import EvaluationSettings, RunLog, Stats

# The versions of the abstraction, as docs/STRATEGIES.md describes them.
ABSTRACTIONS = ("v1", "v2", "full")


@dataclass(frozen=True, slots=True)
class CfrSettings:
    """How long to train, and how often to stop and measure."""

    # Hands, one seat exploring its actions in each.
    iterations: int = 20_000_000
    # A checkpoint is taken every this many hands, and every this many
    # checkpoints is evaluated. The first and the last are always both.
    checkpoint_every: int = 2_000_000
    evaluate_every: int = 1
    # At each checkpoint, a best response to the policy for each pair is trained
    # for this many hands and plays this many against it.
    response: int = 400_000
    response_hands: int = 40_000
    # The version of the abstraction: "v1", "v2" or "full".
    abstraction: str = "v2"
    # The share of hands in which the exploring seat's opponents play as the
    # expert instead: a restricted Nash response, which learns to beat the
    # expert while staying hard to exploit. 0 is plain CFR.
    exploit: float = 0.0

    def __post_init__(self) -> None:
        if min(self.iterations, self.checkpoint_every, self.evaluate_every) < 1:
            raise ValueError("a run trains, and checkpoints, at least once")
        if min(self.response, self.response_hands) < 1:
            raise ValueError("a best response trains and plays at least one hand")
        if self.abstraction not in ABSTRACTIONS:
            raise ValueError("the abstraction is one of " + ", ".join(ABSTRACTIONS))
        if not 0 <= self.exploit <= 1:
            raise ValueError("exploit is a share, between 0 and 1")


def policy_path(log: Path, step: int) -> Path:
    """Where a run's checkpoint at `step` keeps its policy: beside the log."""
    return log.with_name(f"{log.stem}-{step}.policy")


def train_cfr(
    path: Path,
    settings: CfrSettings,
    config: GameConfig | None = None,
    *,
    seed: int,
    evaluation: EvaluationSettings | None = None,
    on_checkpoint: Callable[[Stats], None] | None = None,
) -> Path:
    """Train the CFR policy, logging the run to `path`; the last policy's file.

    The abstraction discards and scores hands as `tuned-expert` would. At each
    checkpoint the run logs the estimated exploitability, in chances of winning
    the game, with what it is made of and the number of information sets met.
    """
    config = config or GameConfig()
    with RunLog(
        path,
        method="cfr",
        config=config,
        seed=seed,
        # The expert the abstraction discards and falls back as, beside the
        # version of the abstraction, which it used to be logged in place of.
        settings={**asdict(settings), "expert": "tuned-expert"},
        evaluation=evaluation or EvaluationSettings(),
    ) as log:
        trainer = RawCfr(
            config.kings is Kings.EIGHT,
            config.target,
            list(astuple(TUNED_EXPERT)),
            seed_key(seed),
            abstraction=settings.abstraction,
            exploit=settings.exploit,
        )
        checkpoints = 0
        last = path
        trained = 0.0
        while True:
            step = trainer.iterations
            policy = trainer.policy()
            last = policy_path(path, step)
            with log.aside():
                policy.save(last)
                ours, theirs = trainer.exploitability(
                    settings.response, settings.response_hands, seed_key(seed + step)
                )
            stats = log.stats(
                step,
                {
                    "exploitability": ours + theirs - 1,
                    "best response, pair 0": ours,
                    "best response, pair 1": theirs,
                    "information sets": trainer.infosets,
                    "hands per second": step / trained if trained else 0.0,
                },
            )
            # With forward slashes, so that a log made on Windows plays elsewhere.
            checkpoint = log.checkpoint(step, "cfr", {"policy": last.as_posix()})
            done = step >= settings.iterations
            if checkpoints % settings.evaluate_every == 0 or done:
                log.evaluate(checkpoint)
            checkpoints += 1
            if on_checkpoint is not None:
                on_checkpoint(stats)
            if done:
                return last
            started = time.monotonic()
            trainer.train(min(settings.checkpoint_every, settings.iterations - step))
            trained += time.monotonic() - started
