"""Figure S3: trial-level identity controls compared with the complete response S(t).

Inputs: the 206 complete pure-analyte trials (six identity channels).
Method: one feature vector per trial (the per-channel means over a window) classified with a random forest under the
same repeated stratified five-fold partitions (three repeats, random_state=42) as the full six-channel, 180-sample
S(t) representation. Window definitions, applied to the "Relative time (s)" column of each file; files without
that column (the toluene files) use the sample index 0-179 as their time axis:
  pre-dose baseline  samples with relative time <= 30. Files whose relative-time values continue the acquisition
                     clock (first value above 30 s) have no such sample and use their first 30 samples (0-145 s);
                     files with a 0-based clock use samples 0-30 s (7 samples); index-based files use samples 0-30.
  static endpoint    samples with relative time >= (final relative time - 30): the last 30 s of the record
                     (6-7 samples) for files with the column, samples 149-179 for index-based files.
Control metrics are summarized as mean and population SD (ddof=0) across the 15 outer folds; S(t) as mean and
sample SD (ddof=1). The dashed line is the majority-class fraction.
Outputs (outputs/FigS3/): FigS3.png/.svg, FigS3_metrics.csv, FigS3_fold_metrics.csv, FigS3_predictions.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sen import identity, paths

WINDOW_S = 30


def window_mean(trial: identity.Trial, mask: pd.Series) -> np.ndarray:
    return trial.data.loc[mask].mean(axis=0).to_numpy(dtype=float)


def pre_dose_feature(trial: identity.Trial) -> np.ndarray:
    mask = trial.relative_time_s <= WINDOW_S
    if mask.sum() == 0:
        return trial.data.iloc[:WINDOW_S].mean(axis=0).to_numpy(dtype=float)
    return window_mean(trial, mask)


def static_endpoint_feature(trial: identity.Trial) -> np.ndarray:
    rel_time = trial.relative_time_s
    return window_mean(trial, rel_time >= rel_time.max() - WINDOW_S)


def per_trial_features(feature):
    def featurize(trials, train_idx, test_idx):
        return (np.vstack([feature(trials[i]) for i in train_idx]),
                np.vstack([feature(trials[i]) for i in test_idx]), {})
    return featurize


def plot(metrics: pd.DataFrame, majority: float, out_dir) -> None:
    rc = {"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 12,
          "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9}
    means = metrics["accuracy_mean"].to_numpy() * 100
    sds = metrics["accuracy_sd"].to_numpy() * 100
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.5, 4.3), dpi=300)
        bars = ax.bar(range(3), means, yerr=sds, capsize=4, color=["#b7b7b7", "#7c95bc", "#24a7a7"], width=0.68)
        for bar, value, sd in zip(bars, means, sds):
            ax.text(bar.get_x() + bar.get_width() / 2, value + sd + 2, f"{value:.1f}%", ha="center", va="bottom", fontsize=10)
        ax.axhline(majority * 100, color="black", linestyle="--", linewidth=1.2, label=f"Majority class ({majority * 100:.2f}%)")
        ax.set_xticks(range(3), ["Pre-dose\nbaseline", "Static\nendpoint", "Full S(t)"])
        ax.set_ylim(0, 112)
        ax.set_ylabel("Held-out accuracy (%)")
        ax.legend(frameon=False, loc="upper left")
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
        ax.tick_params(direction="out", width=1.2, length=4)
        fig.subplots_adjust(left=0.16, right=0.98, bottom=0.20, top=0.96)
        fig.savefig(out_dir / "FigS3.png", dpi=300)
        fig.savefig(out_dir / "FigS3.svg")
        plt.close(fig)


def main() -> None:
    out_dir = paths.output_dir("FigS3")
    trials = identity.load_trials()
    labels = np.array([t.analyte for t in trials])
    majority = float(np.max(np.unique(labels, return_counts=True)[1]) / len(labels))

    analyses = [
        ("Pre-dose baseline", per_trial_features(pre_dose_feature), 0),
        ("Static endpoint", per_trial_features(static_endpoint_feature), 0),
        ("Full S(t)", identity.full_trace_features, 1),
    ]
    rows, folds, preds = [], [], []
    for name, featurize, ddof in analyses:
        fold_df, pred_df = identity.cross_validate(trials, featurize, name)
        folds.append(fold_df)
        preds.append(pred_df)
        rows.append({"analysis": name, "n_trials": len(trials), "n_outer_folds": len(fold_df),
                     "n_features": int(fold_df["n_features"].iloc[0]), "sd_ddof": ddof,
                     **identity.summarize(fold_df, ddof=ddof), "majority_class_fraction": majority})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "FigS3_metrics.csv", index=False)
    pd.concat(folds, ignore_index=True).to_csv(out_dir / "FigS3_fold_metrics.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "FigS3_predictions.csv", index=False)
    for r in metrics.itertuples():
        print(f"{r.analysis}: accuracy {100 * r.accuracy_mean:.2f} +/- {100 * r.accuracy_sd:.2f}%, "
              f"macro-F1 {100 * r.macro_f1_mean:.2f} +/- {100 * r.macro_f1_sd:.2f}%")
    print(f"Majority class: {100 * majority:.2f}%")
    plot(metrics, majority, out_dir)


if __name__ == "__main__":
    main()
