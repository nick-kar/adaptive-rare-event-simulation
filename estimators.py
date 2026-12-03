"""Monte Carlo estimators and cross-entropy proposal fitting."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    hits: int
    variance: float


def sample(model, rng, n, q):
    initial = rng.binomial(model.lines, q, size=n)
    scores = model.scores(rng, initial)
    log_weights = (
        initial * np.log(model.p / q)
        + (model.lines - initial) * np.log((1 - model.p) / (1 - q))
    )
    return initial, scores, log_weights


def estimate(model, rng, n, q):
    _, scores, log_weights = sample(model, rng, n, q)
    event = scores >= model.target
    hits = int(event.sum())
    values = np.where(event, np.exp(log_weights), 0.0)
    mean = float(values.mean())
    variance = float(values.var(ddof=1))
    if q == model.p:
        interval = binomtest(hits, n).proportion_ci(method="exact")
        low, high = interval.low, interval.high
    elif hits == 0:
        low, high = float("nan"), float("nan")
    else:
        margin = 1.95996398454 * np.sqrt(variance / n)
        low, high = max(0.0, mean - margin), min(1.0, mean + margin)
    return Estimate(mean, low, high, hits, variance)


def fit_proposal(model, rng, batch_size=500, iterations=4):
    """Fit a binomial proposal to progressively rarer elite scenarios."""
    q = 0.25
    history = []
    for _ in range(iterations):
        initial, scores, log_weights = sample(model, rng, batch_size, q)
        cutoff = min(model.target, int(np.quantile(scores, 0.8, method="higher")))
        elite = scores >= cutoff
        fitted = float(softmax(log_weights[elite]) @ initial[elite] / model.lines)
        history.append((q, cutoff, int(elite.sum()), fitted))
        # Smooth updates and keep every initial outcome in the proposal support.
        q = float(np.clip(0.25 * q + 0.75 * fitted, 0.02, 0.95))
    return q, history
