# Worked walkthrough

## 1. Crude Monte Carlo

In the four-line benchmark, independent failures with probability 0.1 give an all-failure probability of 0.1^4 = 0.0001. Each scenario contributes a 1 for the event and 0 otherwise. Three hits in 50,000 runs give 3/50,000 = 0.00006, or 0.006%. Zero hits yield an estimate of zero. Under the known model the chance of this outcome is (1 − 0.0001)^50000 ≈ 0.00674.

## 2. Fixed importance sampling

Simulate with a larger failure probability q, then restore the original probability by reweighting each scenario. With q = 0.25, the chance of four initial failures becomes 0.25^4 ≈ 0.003906. Each hit carries weight (0.1/0.25)^4 = 0.0256. Multiplying the new hit probability by that weight recovers 0.0001. If 40 of 10,000 draws hit, their weighted average is 40 × 0.0256 / 10,000 = 0.0001024.

For m lines and k initial failures, the general weight is (p/q)^k × [(1−p)/(1−q)]^(m−k). The first term accounts for failures and the second for survivors. The binomial coefficient cancels in the ratio. When propagation follows the same probability law under both distributions, those probabilities cancel too. Average all weighted contributions, including zeros. Drawing a hit more often can lower the estimator's variance even though each hit contributes less.

## 3. Confidence intervals and variance reduction

Variance measures spread across repeated estimates. A 95% confidence interval procedure aims to include the true probability in about 95% of repeated experiments. For crude sampling, the binomial model allows exact intervals. If 10,000 draws show zero hits, the two-sided exact 95% upper limit is 1 − 0.025^(1/10000) ≈ 0.000369.

For weighted draws, approximate the standard error as s/√N, where s is the sample standard deviation of the weighted contributions. For the 40-hit example, s ≈ 0.001616 and the approximate interval is 0.0001024 ± 1.96 × 0.00001616, or roughly [0.0000707, 0.0001341]. Sparse or extreme weighted hits can make this approximation unreliable, which is why the benchmark measures empirical coverage.

At the same budget, if the variance of crude estimates is 1 × 10⁻⁸ and the variance of IS estimates is 2.5 × 10⁻¹⁰, the variance reduction is 40× and the standard deviation is roughly 6.3× smaller.

## 4. Adaptive cross-entropy

An ideal proposal would draw scenarios in proportion to their original probability conditional on the rare event. Since that conditional law is generally unknown, we fit the closest proposal in our binomial family by minimizing cross-entropy. This is equivalent to maximizing the likelihood of pilot elite samples after weighting them back toward the original law.

For a concrete pilot example, suppose the elite set contains two four-line scenarios with 2 and 3 initial failures and relative likelihood weights 3 and 1. The fitted failure probability is (3×2 + 1×3) / [(3+1)×4] = 0.5625. Starting at q = 0.25, the smoothed update is 0.25×0.25 + 0.75×0.5625 = 0.484375.

The code uses the empirical 80th percentile of the final failure count, capped at the target, as the elite cutoff. All tied samples at the cutoff qualify. Each pilot batch refits the initial probability, and the final estimation uses a fresh stream with the fitted proposal held fixed. This makes the usual importance weights valid conditional on the fitted proposal.

## 5. Synthetic cascade

If exactly two of eight lines fail initially, six survive. Each survivor fails in the next round with probability 1 − 0.88² = 0.2256. The number of new failures is binomial. For example, exactly one new failure has probability 6 × 0.2256 × 0.7744⁵. In that branch, three lines have failed in total and five survive. With one new failure in the preceding round, each survivor now has a 0.12 chance of failing in the next round. The exact calculation sums over these branches and counts each branch once when it reaches six failures.
