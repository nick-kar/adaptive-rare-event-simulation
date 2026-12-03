import math
import unittest

import numpy as np

from estimators import estimate, fit_proposal, sample
from models import Cascade, FourLines


class NeverFails(FourLines):
    def scores(self, rng, initial):
        return np.zeros_like(initial)


class SimulationTests(unittest.TestCase):
    def test_exact_four_lines(self):
        self.assertAlmostEqual(FourLines().exact(), 1e-4)

    def test_likelihood_ratio(self):
        model = FourLines()
        rng = np.random.default_rng(42)
        k, _, log_weights = sample(model, rng, 1000, 0.25)
        expected = (0.1 / 0.25) ** k * (0.9 / 0.75) ** (4 - k)
        np.testing.assert_allclose(np.exp(log_weights), expected)
        _, _, crude_weights = sample(model, rng, 1000, model.p)
        np.testing.assert_array_equal(crude_weights, 0.0)

    def test_four_line_estimate_is_hit_fraction_times_weight(self):
        n = 10_000
        result = estimate(FourLines(), np.random.default_rng(42), n, 0.25)
        self.assertAlmostEqual(result.value, result.hits / n * (0.1 / 0.25) ** 4)

    def test_zero_hit_intervals(self):
        model = NeverFails()
        crude = estimate(model, np.random.default_rng(42), 100, model.p)
        weighted = estimate(model, np.random.default_rng(42), 100, 0.25)
        self.assertEqual(crude.value, 0)
        self.assertAlmostEqual(crude.high, 1 - 0.025 ** (1 / 100))
        self.assertTrue(math.isnan(weighted.high))

    def test_adaptive_fit_is_reproducible_and_retains_support(self):
        model = FourLines()
        output = fit_proposal(model, np.random.default_rng(42))
        self.assertEqual(output, fit_proposal(model, np.random.default_rng(42)))
        q, history = output
        self.assertGreater(q, model.p)
        self.assertLess(q, 1)
        self.assertEqual(len(history), 4)

    def test_cascade_starts_only_after_two_failures(self):
        model = Cascade()
        initial = np.repeat([0, 1, 2, 8], 1000)
        result = model.scores(np.random.default_rng(42), initial)
        np.testing.assert_array_equal(result[:2000], initial[:2000])
        self.assertTrue(np.all(result >= initial))
        self.assertTrue(np.all(result <= model.lines))
        self.assertTrue(np.any(result[2000:3000] > 2))

    def test_cascade_reference_with_zero_rounds(self):
        model = Cascade()
        model.stages = 0
        expected = sum(
            math.comb(model.lines, k) * model.p ** k * (1 - model.p) ** (model.lines - k)
            for k in range(model.target, model.lines + 1)
        )
        self.assertTrue(math.isclose(model.exact(), expected, rel_tol=1e-12))

    def test_cascade_estimate_near_exact_reference(self):
        model = Cascade()
        result = estimate(model, np.random.default_rng(123), 100_000, 0.25)
        self.assertLess(abs(result.value / model.exact() - 1), 0.04)
