# Adaptive Rare-Event Simulation & Risk Analytics

This project compares crude Monte Carlo, fixed importance sampling (IS), and adaptive cross-entropy importance sampling on two synthetic reliability problems with exact reference probabilities. The benchmark gives each method the same scenario budget and counts adaptive pilot scenarios against that budget.

## Results

The table shows 250 independently seeded repetitions per model and method, with 10,000 scenario draws per repetition. Adaptive CE uses 2,000 draws to fit the proposal and 8,000 fresh draws to estimate the event probability.

| Model | Method | Relative RMSE | Variance reduction vs. crude MC | 95% interval coverage | Median runtime |
|---|---|---:|---:|---:|---:|
| Four lines | Crude MC | 98.99% | 1× | 97.6% | 1.99 ms |
| Four lines | Fixed IS | 15.97% | 38.9× | 93.6% | 0.38 ms |
| Four lines | Adaptive CE | 0.55% | 32,861× | 96.0% | 0.57 ms |
| Synthetic cascade | Crude MC | 119.20% | 1× | 98.8% | 2.42 ms |
| Synthetic cascade | Fixed IS | 3.70% | 1,032× | 94.0% | 2.16 ms |
| Synthetic cascade | Adaptive CE | 3.87% | 970× | 96.0% | 2.72 ms |

![Estimate distributions and relative RMSE across both models](results/comparison.png)

- The exact probabilities are 0.0001 for the four-line model and approximately 0.000057949 for the cascade. Crude Monte Carlo saw zero events in 86 and 145 repetitions, respectively.
- Median adaptive proposals were 0.95 and 0.2514. The four-line event depends entirely on the initial failure count, so shifting the initial proposal directly targets the event. In the cascade, downstream random propagation still contributes uncertainty. The fixed proposal of 0.25 was already close to the adaptive result, and fixed IS gave slightly lower observed error while using the entire budget for estimation.
- Relative RMSE is the square root of the mean squared fractional error against the exact probability. Variance reduction divides the empirical variance of crude estimates by that of each method. Runtime includes scenario generation, adaptive fitting where applicable, and interval calculation. The methods use different interval routines, so these timings represent end-to-end implementation cost. Hardware and software versions affect timings.
- Crude MC uses exact two-sided binomial intervals. Weighted estimators use approximate normal intervals. Coverage is measured against the exact probability across repetitions. Runs with zero weighted event hits have undefined bounds and count as uncovered.

## Reproduce on Windows 11

From PowerShell in the extracted repository, with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe benchmark.py --output reproduced
```

The benchmark defaults to seed 20261202. Pass `--seed`, `--repeats`, or `--budget` to change the experiment. Output includes per-run results, summaries, pilot traces, environment metadata, and the plot. The committed results were generated on Linux. The CI workflow checks Ubuntu and Windows on push or pull request.

## Model and methods

- `models.py` implements two synthetic models. In the cascade, eight exchangeable lines have independent initial failure probability 0.003. Two or more initial failures trigger up to three rounds of stochastic propagation. If the preceding round had j new failures, each surviving line fails with probability 1 − 0.88^j. The event is six or more total failures. A finite-state recursion sums the probability over the possible failure counts. This stylized model represents overload feedback through failure counts and omits network topology, power flow, and operational grid data.
- `estimators.py` implements probability estimates, intervals, and adaptive proposal fitting. IS changes only the initial binomial failure probability. Consequently, the downstream simulation probabilities cancel in the likelihood ratio. The adaptive method updates the proposal from likelihood-weighted elite pilot runs, with smoothing and clipping to retain support.
- `benchmark.py` uses independent random streams for pilot and final draws and charges all simulated scenarios to the benchmark budget. The configuration is an illustrative benchmark on these two models. Results quantify measured performance at the stated budget.

See [the worked walkthrough](THEORY.md) for the derivations and [the CV entry](CV.md) for wording tied to the measured benchmark.
