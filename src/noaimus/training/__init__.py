"""Training: runs that improve an agent, and log how it improves as they go."""

from noaimus.training.tuning import (
    FITNESS,
    SELF,
    CmaSettings,
    TuningSettings,
    fitness_of,
    tune,
)

__all__ = ["FITNESS", "SELF", "CmaSettings", "TuningSettings", "fitness_of", "tune"]
