"""The covariance matrix adaptation evolution strategy (CMA-ES), maximising.

This follows N. Hansen, "The CMA Evolution Strategy: A Tutorial" (2016), with
its default settings. The search is over every real vector; bounds are left to
the caller.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

type Vector = NDArray[np.float64]


class CMA:
    """A search distribution that asks for points and is told how good they were."""

    def __init__(
        self,
        mean: Sequence[float],
        sigma: float,
        rng: np.random.Generator,
        population: int | None = None,
    ) -> None:
        n = len(mean)
        if n < 1 or sigma <= 0:
            raise ValueError("a search needs a dimension and a step size")
        self.mean: Vector = np.array(mean, dtype=float)
        self.sigma = sigma
        self.population = population or 4 + int(3 * math.log(n))
        if self.population < 2:
            raise ValueError("a generation has at least two points")
        self._rng = rng
        parents = self.population // 2
        weights = math.log(parents + 0.5) - np.log(np.arange(1, parents + 1))
        self._weights: Vector = weights / weights.sum()
        mu = 1 / float(np.sum(self._weights**2))
        self._mu = mu
        self._cs = (mu + 2) / (n + mu + 5)
        self._ds = 1 + 2 * max(0.0, math.sqrt((mu - 1) / (n + 1)) - 1) + self._cs
        self._cc = (4 + mu / n) / (n + 4 + 2 * mu / n)
        self._c1 = 2 / ((n + 1.3) ** 2 + mu)
        self._cmu = min(1 - self._c1, 2 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + mu))
        # The expected length of a standard normal vector.
        self._chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
        self._ps: Vector = np.zeros(n)
        self._pc: Vector = np.zeros(n)
        self._c: Vector = np.eye(n)
        self._b: Vector = np.eye(n)
        self._d: Vector = np.ones(n)
        self.generation = 0

    def ask(self) -> list[Vector]:
        """The points of the next generation."""
        z = self._rng.standard_normal((self.population, len(self.mean)))
        return [self.mean + self.sigma * (self._b @ (self._d * row)) for row in z]

    def tell(self, points: Sequence[Vector], fitness: Sequence[float]) -> None:
        """Move the distribution towards the points that did best."""
        if len(points) != self.population or len(fitness) != self.population:
            raise ValueError("a generation is told about all its points")
        self.generation += 1
        order = np.argsort(-np.asarray(fitness), kind="stable")
        best = order[: len(self._weights)]
        steps = (np.asarray(points)[best] - self.mean) / self.sigma
        step: Vector = self._weights @ steps
        self.mean = self.mean + self.sigma * step

        n, mu, cs, cc = len(self.mean), self._mu, self._cs, self._cc
        # The step as if drawn from the identity matrix.
        whitened = self._b @ ((self._b.T @ step) / self._d)
        self._ps = (1 - cs) * self._ps + math.sqrt(cs * (2 - cs) * mu) * whitened
        length = float(np.linalg.norm(self._ps))
        decay = math.sqrt(1 - (1 - cs) ** (2 * self.generation))
        # Whether the mean is moving not much faster than chance would move it.
        steady = length / decay < (1.4 + 2 / (n + 1)) * self._chi
        self._pc = (1 - cc) * self._pc
        if steady:
            self._pc += math.sqrt(cc * (2 - cc) * mu) * step
        rank_one = np.outer(self._pc, self._pc)
        if not steady:
            rank_one += cc * (2 - cc) * self._c
        rank_mu = (steps.T * self._weights) @ steps
        self._c = (
            (1 - self._c1 - self._cmu) * self._c
            + self._c1 * rank_one
            + self._cmu * rank_mu
        )
        self.sigma *= math.exp((cs / self._ds) * (length / self._chi - 1))

        self._c = (self._c + self._c.T) / 2
        eigenvalues, self._b = np.linalg.eigh(self._c)
        self._d = np.sqrt(np.maximum(eigenvalues, 1e-20))
