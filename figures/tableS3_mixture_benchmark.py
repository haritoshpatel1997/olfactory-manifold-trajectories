"""Table S3: same-partition baseline comparison for binary-mixture composition regression.

Inputs: binary-mixture sensor log, flow log and controller map (via ``sen.mixture``).
Static endpoint (final 30 s mean per channel, 10 inputs), S(t) (1,800), conventional transient descriptors
(40), z2(t) (360) and the seven-feature 2-PC geometry g_k are each evaluated with nested-tuned linear SVR
on the same 100 outer folds (``sen.mixture.run_benchmark``); values are fold-level mean +/- SD. The static
endpoint is compared with S(t) by the median paired fold RMSE difference (static - S(t)) with a 10,000-sample
bootstrap 95% CI, and by the number of folds in which S(t) has the lower RMSE.
Outputs: ``outputs/TableS3/TableS3_mixture_benchmark.csv`` (formatted table), ``TableS3_summary.csv``,
``TableS3_static_vs_St.csv``, ``TableS3_fold_metrics.csv``, ``TableS3_predictions.csv``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sen import mixture, paths

REPRESENTATIONS = ["static", "S(t)", "conventional", "z2(t)", "g_k"]
N_BOOTSTRAP = 10_000


def bootstrap_median_ci(values: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(mixture.RANDOM_STATE)
    medians = [np.median(rng.choice(values, size=len(values), replace=True)) for _ in range(N_BOOTSTRAP)]
    low, high = np.quantile(medians, [0.025, 0.975])
    return float(low), float(high)


def static_vs_full(folds: pd.DataFrame) -> pd.Series:
    rmse = folds.pivot(index=["repeat", "fold"], columns="representation", values="RMSE").sort_index()
    diff = (rmse["static"] - rmse["S(t)"]).to_numpy(dtype=float)
    ci_low, ci_high = bootstrap_median_ci(diff)
    return pd.Series({
        "median_paired_rmse_difference_static_minus_St": float(np.median(diff)),
        "bootstrap_95ci_low": ci_low,
        "bootstrap_95ci_high": ci_high,
        "folds_favoring_St": int((rmse["S(t)"] < rmse["static"]).sum()),
        "n_folds": len(diff),
    }, name="value", dtype=object).rename_axis("metric")


def main() -> None:
    out = paths.output_dir("TableS3")
    trials, traces = mixture.load_trials()
    folds, predictions = mixture.run_benchmark(trials, traces, REPRESENTATIONS)
    folds.to_csv(out / "TableS3_fold_metrics.csv", index=False)
    predictions.to_csv(out / "TableS3_predictions.csv", index=False)

    summary = mixture.summarize_folds(folds, REPRESENTATIONS)
    summary.insert(0, "label", summary["representation"].map(mixture.REPRESENTATION_LABELS))
    summary.to_csv(out / "TableS3_summary.csv", index=False)
    table = pd.DataFrame({
        "Representation": summary["label"],
        "Dim.": summary["input_dim"].map("{:,}".format),
        **{metric: [f"{m:.3f} ± {s:.3f}" for m, s in zip(summary[f"{key}_mean"], summary[f"{key}_SD"])]
           for metric, key in (("MAE", "MAE"), ("RMSE", "RMSE"), ("R²", "R2"))},
    })
    table.to_csv(out / "TableS3_mixture_benchmark.csv", index=False, encoding="utf-8-sig")

    paired = static_vs_full(folds)
    paired.to_csv(out / "TableS3_static_vs_St.csv")
    print(table.to_string(index=False))
    print(paired.to_string())


if __name__ == "__main__":
    main()
