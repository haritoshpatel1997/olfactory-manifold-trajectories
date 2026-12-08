"""Fig. S4: leave-one-concentration-level-out predictions for S(t) and z2(t) (matched linear SVR).

Input: the 206 pure-analyte trials. Method: each of the five concentration levels per analyte is held out in
turn; scaling, the two-PC pooled-timepoint PCA (z2 only) and a linear SVR are fitted on the four training
levels (``sen.trajectories.concentration_holdout``). Each point is one held-out trial (filled = intermediate
level, open = lowest/highest level). Outputs (outputs/FigS4): FigS4.png/.svg, FigS4_predictions.csv,
FigS4_metrics.csv (pooled RMSE/R^2, intermediate and edge RMSE), FigS4_fold_assignments.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from sen import paths
from sen.trajectories import (ANALYTE_COLORS, ANALYTES, CONCENTRATION_LEVELS, concentration_holdout,
                              holdout_category, holdout_metrics, parse_name, trial_files)

REPRESENTATIONS = {"euclid_temporal_svr": ("S(t)", "o"), "pca2_trajectory_svr": ("z₂(t)", "s")}
STYLE = {"font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10,
         "legend.fontsize": 9}


def fold_assignments() -> pd.DataFrame:
    rows = []
    for analyte in ANALYTES:
        y = np.array([parse_name(p.name)[1] for p in trial_files(analyte)])
        for level in CONCENTRATION_LEVELS[analyte]:
            n_test = int(np.isclose(y, level).sum())
            rows.append({"analyte": analyte, "held_out_level_ppm": level,
                         "holdout_category": holdout_category(analyte, level),
                         "n_train_trials": len(y) - n_test, "n_test_trials": n_test})
    return pd.DataFrame(rows)


def style_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.tick_params(direction="out", width=1.2, length=4)


def plot(pred: pd.DataFrame, out) -> None:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9), dpi=300)
        for ax, analyte in zip(axes, ANALYTES):
            sub = pred[pred["analyte"] == analyte]
            lo, hi = sub[["true_ppm", "pred_ppm"]].min().min(), sub[["true_ppm", "pred_ppm"]].max().max()
            pad = (hi - lo) * 0.08
            limits = [max(0, lo - pad), hi + pad]
            ax.plot(limits, limits, "--", color="0.35", linewidth=1.1, zorder=1)
            for rep, (_, marker) in REPRESENTATIONS.items():
                r = sub[sub["representation"] == rep]
                for category, filled in (("interpolation", True), ("edge-extrapolation", False)):
                    v = r[r["holdout_category"] == category]
                    ax.scatter(v["true_ppm"], v["pred_ppm"], marker=marker, s=28,
                               facecolors=ANALYTE_COLORS[analyte] if filled else "white",
                               edgecolors=ANALYTE_COLORS[analyte], linewidths=0.9, alpha=0.85, zorder=2)
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_title(analyte, color=ANALYTE_COLORS[analyte], fontsize=12, pad=7)
            ax.set_xlabel("Nominal delivered concentration (ppm)")
            if ax is axes[0]:
                ax.set_ylabel("Predicted concentration (ppm)")
            ax.set_aspect("equal", adjustable="box")
            style_axes(ax)
        grey = {"color": "black", "markerfacecolor": "0.55", "linestyle": "None"}
        handles = [
            Line2D([0], [0], marker="o", label=REPRESENTATIONS["euclid_temporal_svr"][0], **grey),
            Line2D([0], [0], marker="s", label=REPRESENTATIONS["pca2_trajectory_svr"][0], **grey),
            Line2D([0], [0], marker="o", label="Intermediate", **grey),
            Line2D([0], [0], marker="o", color="black", markerfacecolor="white", linestyle="None",
                   label="Lower/upper edge"),
            Line2D([0], [0], color="0.35", linestyle="--", label="1:1"),
        ]
        fig.legend(handles=handles, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.04))
        fig.subplots_adjust(left=0.08, right=0.99, bottom=0.25, top=0.87, wspace=0.32)
        fig.savefig(out / "FigS4.png", dpi=300)
        fig.savefig(out / "FigS4.svg")
        plt.close(fig)


def main() -> None:
    out = paths.output_dir("FigS4")
    pred = concentration_holdout()
    pred.to_csv(out / "FigS4_predictions.csv", index=False)
    holdout_metrics(pred).to_csv(out / "FigS4_metrics.csv", index=False)
    fold_assignments().to_csv(out / "FigS4_fold_assignments.csv", index=False)
    plot(pred, out)


if __name__ == "__main__":
    main()
