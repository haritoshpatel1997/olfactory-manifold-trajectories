"""Fig. 4E: held-out concentration prediction from the full temporal response S(t).

Input: the 206 pure-analyte trials (eight channels x 180 time points). Method: leave-one-concentration-level-out
linear SVR on the standardised, flattened S(t) (``sen.trajectories.concentration_holdout``); each point is one
held-out trial (filled = intermediate level, open = lowest/highest level); annotation = pooled RMSE and R^2.
Outputs (outputs/Fig4): Fig4E.png/.svg (three-panel row), Fig4E_<analyte>.png/.svg (single panels),
Fig4E_predictions.csv, Fig4E_metrics.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from sen import paths
from sen.trajectories import ANALYTE_COLORS, ANALYTES, concentration_holdout, holdout_metrics, regression_metrics

FONT_SIZE = 50
STYLE = {"font.family": "Consolas", "font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE,
         "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE,
         "legend.fontsize": FONT_SIZE}
ROW_FIGSIZE = (46.5, 10)
PANEL_FIGSIZE = (15, 10)
ROW_LEFT, ROW_RIGHT, ROW_GAP_IN = 0.04, 0.98, 0.5
SLOT_PAD = {"left": 0.18, "right": 0.02, "bottom": 0.18, "top": 0.02}


def plot_panel(ax, g, analyte: str) -> None:
    color = ANALYTE_COLORS[analyte]
    for spine in ax.spines.values():
        spine.set_linewidth(3)
        spine.set_color("black")
    ax.tick_params(direction="out", width=3, length=10, colors="black")
    inter = g["holdout_category"] == "interpolation"
    ax.scatter(g.loc[inter, "true_ppm"], g.loc[inter, "pred_ppm"], s=500, c=color,
               edgecolors="black", linewidths=2, zorder=3)
    ax.scatter(g.loc[~inter, "true_ppm"], g.loc[~inter, "pred_ppm"], s=500, facecolors="none",
               edgecolors=color, linewidths=2, zorder=3)
    lim = max(0.05, 1.08 * max(g["true_ppm"].max(), g["pred_ppm"].max()))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.plot([0, lim], [0, lim], linestyle="--", color="black", linewidth=5, alpha=0.8, zorder=1)
    ax.set_xlabel("True Conc. (ppm)", fontweight="bold", labelpad=12)
    ax.set_ylabel("Predicted Conc. (ppm)", fontweight="bold", labelpad=12)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    m = regression_metrics(g["true_ppm"], g["pred_ppm"])
    ax.text(0.05, 0.93, f"RMSE = {m['rmse_ppm'] * 1000:.2f} ppb\nR² = {m['r2']:.2f}", transform=ax.transAxes,
            va="top", ha="left",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": color, "linewidth": 3})


def main() -> None:
    out = paths.output_dir("Fig4")
    pred = concentration_holdout()
    pred = pred[pred["representation"] == "euclid_temporal_svr"]
    pred.to_csv(out / "Fig4E_predictions.csv", index=False)
    holdout_metrics(pred).to_csv(out / "Fig4E_metrics.csv", index=False)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=ROW_FIGSIZE, dpi=300)
        fig.patch.set_facecolor("white")
        gap = ROW_GAP_IN / ROW_FIGSIZE[0]
        slot = (ROW_RIGHT - ROW_LEFT - gap * (len(ANALYTES) - 1)) / len(ANALYTES)
        for i, analyte in enumerate(ANALYTES):
            left = ROW_LEFT + i * (slot + gap)
            ax = fig.add_axes([left + slot * SLOT_PAD["left"], SLOT_PAD["bottom"],
                               slot * (1 - SLOT_PAD["left"] - SLOT_PAD["right"]),
                               1 - SLOT_PAD["bottom"] - SLOT_PAD["top"]])
            plot_panel(ax, pred[pred["analyte"] == analyte], analyte)
        fig.savefig(out / "Fig4E.png", dpi=300, transparent=True)
        fig.savefig(out / "Fig4E.svg", transparent=True)
        plt.close(fig)

        for analyte in ANALYTES:
            fig, ax = plt.subplots(figsize=PANEL_FIGSIZE, dpi=300)
            fig.patch.set_facecolor("white")
            plot_panel(ax, pred[pred["analyte"] == analyte], analyte)
            fig.subplots_adjust(left=0.18, right=0.98, bottom=0.18, top=0.98)
            fig.savefig(out / f"Fig4E_{analyte}.png", dpi=300, transparent=True)
            fig.savefig(out / f"Fig4E_{analyte}.svg", transparent=True)
            plt.close(fig)


if __name__ == "__main__":
    main()
