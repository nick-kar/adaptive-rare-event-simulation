"""Run independent repetitions at equal total scenario budgets."""
import argparse
import csv
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from estimators import estimate, fit_proposal
from models import Cascade, FourLines


def run(output, repeats, budget, seed):
    output.mkdir(parents=True, exist_ok=True)
    pilot = 2000
    if budget < pilot + 2 or repeats < 2:
        raise ValueError("Use budget >= 2002 and repeats >= 2.")
    rows, summary, pilot_rows = [], [], []
    root = np.random.SeedSequence(seed)
    for model in (FourLines(), Cascade()):
        name = type(model).__name__
        exact = model.exact()
        for method in ("Crude MC", "Fixed IS", "Adaptive CE"):
            group = []
            for run_id, run_seed in enumerate(root.spawn(repeats)):
                fit_seed, evaluation_seed = run_seed.spawn(2)
                start = perf_counter()
                q, n = model.p, budget
                if method == "Fixed IS":
                    q = 0.25
                elif method == "Adaptive CE":
                    q, history = fit_proposal(model, np.random.default_rng(fit_seed))
                    n -= pilot
                result = estimate(model, np.random.default_rng(evaluation_seed), n, q)
                elapsed = perf_counter() - start
                if method == "Adaptive CE":
                    for iteration, (proposal, cutoff, elites, fitted) in enumerate(history, 1):
                        pilot_rows.append(dict(model=name, run=run_id, iteration=iteration,
                                               q=proposal, cutoff=cutoff, elites=elites,
                                               fitted_q=fitted))
                group.append(dict(model=name, method=method, run=run_id, exact=exact,
                                  q=q, n=n, estimate=result.value, low=result.low,
                                  high=result.high, hits=result.hits, seconds=elapsed,
                                  contribution_variance=result.variance,
                                  covered=result.low <= exact <= result.high))
            rows.extend(group)
            estimates = np.array([row["estimate"] for row in group])
            summary.append(dict(model=name, method=method, exact=exact,
                                mean=float(estimates.mean()),
                                relative_rmse=float(np.sqrt(np.mean((estimates / exact - 1) ** 2))),
                                empirical_variance=float(estimates.var(ddof=1)),
                                coverage=float(np.mean([row["covered"] for row in group])),
                                zero_hits=int(sum(row["hits"] == 0 for row in group)),
                                median_ms=float(1000 * np.median([row["seconds"] for row in group])),
                                median_q=float(np.median([row["q"] for row in group]))))
    for group in (summary[:3], summary[3:]):
        for row in group:
            row["variance_reduction"] = group[0]["empirical_variance"] / row["empirical_variance"] if row["empirical_variance"] else float("inf")
    for filename, records in (("runs.csv", rows), ("summary.csv", summary), ("pilot.csv", pilot_rows)):
        with (output / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    metadata = dict(seed=seed, repeats=repeats, budget=budget, pilot=pilot,
                    platform=platform.platform(), python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    (output / "benchmark.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    plot(rows, summary, output)
    return summary


def plot(rows, summary, output):
    colors = ["#53728d", "#237f87", "#a14b35"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for row_index, model in enumerate(("FourLines", "Cascade")):
        group = [item for item in summary if item["model"] == model]
        labels = [item["method"] for item in group]
        exact = group[0]["exact"]
        ax = axes[row_index, 0]
        distributions = [
            [row["estimate"] / exact for row in rows
             if row["model"] == model and row["method"] == method]
            for method in labels
        ]
        ax.boxplot(distributions, tick_labels=labels, showfliers=False)
        ax.axhline(1, color="#a14b35", linestyle="--", linewidth=1)
        ax.set_ylabel("Estimate / exact probability")
        ax.set_title(("Four independent lines", "Synthetic cascade")[row_index])
        ax = axes[row_index, 1]
        ax.bar(labels, [100 * item["relative_rmse"] for item in group], color=colors)
        ax.set_yscale("log")
        ax.set_ylabel("Relative RMSE (%)")
    fig.savefig(output / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=250)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    run(args.output, args.repeats, args.budget, args.seed)
