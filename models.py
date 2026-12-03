"""Synthetic models with exact reference probabilities."""
from functools import lru_cache

from scipy.stats import binom
import numpy as np


class FourLines:
    lines = 4
    p = 0.1
    target = 4

    def scores(self, rng, initial):
        return initial

    def exact(self):
        return self.p ** self.lines


class Cascade:
    """Exchangeable synthetic lines with stochastic overload propagation."""

    lines = 8
    p = 0.003
    target = 6
    stages = 3

    def hazard(self, newly_failed):
        return 1 - (1 - 0.12) ** newly_failed

    def scores(self, rng, initial):
        total = initial.copy()
        newly_failed = np.where(initial >= 2, initial, 0)
        for _ in range(self.stages):
            newly_failed = rng.binomial(self.lines - total, self.hazard(newly_failed))
            total += newly_failed
        return total

    def exact(self):
        @lru_cache(maxsize=None)
        def tail(total, newly_failed, stages):
            if total >= self.target:
                return 1.0
            if stages == 0 or newly_failed == 0:
                return 0.0
            remaining = self.lines - total
            return sum(
                binom.pmf(k, remaining, self.hazard(newly_failed))
                * tail(total + k, k, stages - 1)
                for k in range(1, remaining + 1)
            )

        return sum(
            binom.pmf(k, self.lines, self.p) * tail(k, k, self.stages)
            for k in range(2, self.lines + 1)
        )
