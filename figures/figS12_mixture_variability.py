"""Fig. S12: channel-dependent mixture responses and trial-level trajectory variability.

Inputs: binary-mixture sensor log, flow log and controller map (via ``sen.mixture``).
A: mean +/- SD ENS160 R2 response per composition; shading marks the pre-dose baseline, the interval in
which the MFC dose is on in every trial, and the range of recorded MFC dose-off times (from the flow log).
B: all 70 trials and composition means in the descriptive PC1-PC2 space fitted to all standardised states.
Outputs: ``outputs/FigS12/FigS12.png/.svg``, ``FigS12A_ENS160R2_mean_traces.csv``, ``FigS12_metrics.csv``.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sen import mixture, paths

STYLE = {"font.family": "Consolas", "font.size": 12, "axes.labelsize": 11, "xtick.labelsize": 10,
         "ytick.labelsize": 10, "legend.fontsize": 9}
DOSE_COLOR = "#e6ab02"


def style_axes(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    ax.tick_params(direction="out", width=0.8, length=3, labelsize=10)
    ax.grid(False)


def main() -> None:
    out = paths.output_dir("FigS12")
    trials, traces = mixture.load_trials()
    scaler, pca = mixture.fit_state_pca(traces, 2)
    coords = mixture.project(traces, scaler, pca)
    dose_on_end = mixture.BASELINE_S + trials["dose_duration_s"].min()
    dose_off_end = mixture.BASELINE_S + trials["dose_duration_s"].max()
    channel = mixture.CHANNELS.index("ENS160 R2")
    time = mixture.TIME_GRID_S
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(vmin=0, vmax=1)
    fractions = sorted(trials["nominal_benzene_fraction"].unique())
    groups = [(f, np.flatnonzero(np.isclose(trials["nominal_benzene_fraction"], f, atol=0.001))) for f in fractions]

    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4))
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.87, wspace=0.28)

        ax1.axvspan(0, mixture.BASELINE_S, color="0.7", alpha=0.10, zorder=0)
        ax1.axvspan(mixture.BASELINE_S, dose_on_end, color=DOSE_COLOR, alpha=0.12, zorder=0)
        ax1.axvspan(dose_on_end, dose_off_end, color=DOSE_COLOR, alpha=0.06, zorder=0)
        rows = []
        for fraction, idx in groups:
            response = traces[idx, :, channel]
            mean, sd = response.mean(axis=0), response.std(axis=0, ddof=1)
            color = cmap(norm(round(fraction, 2)))
            ax1.fill_between(time, mean - sd, mean + sd, color=color, alpha=0.12, linewidth=0, zorder=1)
            ax1.plot(time, mean, color=color, linewidth=2.0, label=f"{fraction:.2g}", zorder=2)
            rows.append(pd.DataFrame({"nominal_benzene_fraction": fraction, "time_s": time,
                                      "mean_response": mean, "sd_response": sd}))
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Baseline-normalized response")
        ax1.legend(title="Benzene fraction", frameon=False, loc="upper right", title_fontsize=9)
        style_axes(ax1)

        for fraction, idx in groups:
            color = cmap(norm(round(fraction, 2)))
            for i in idx:
                ax2.plot(coords[i, :, 0], coords[i, :, 1], color=color, alpha=0.12, linewidth=0.7, zorder=1)
            mean = coords[idx].mean(axis=0)
            ax2.plot(mean[:, 0], mean[:, 1], color=color, alpha=0.9, linewidth=2.4, zorder=2)
        ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
        ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
        style_axes(ax2)

        fig.text(0.08, 0.90, "A", ha="left", va="bottom", fontsize=14, fontweight="bold")
        fig.text(0.57, 0.90, "B", ha="left", va="bottom", fontsize=14, fontweight="bold")
        fig.savefig(out / "FigS12.png", dpi=300, facecolor="white")
        fig.savefig(out / "FigS12.svg", facecolor="white")
        plt.close(fig)

    pd.concat(rows).to_csv(out / "FigS12A_ENS160R2_mean_traces.csv", index=False)
    metrics = pd.Series({
        "complete_trials": len(trials),
        "compositions": len(fractions),
        "trials_per_composition_min": min(len(idx) for _, idx in groups),
        "mfc_dose_on_start_s": mixture.BASELINE_S,
        "mfc_dose_on_common_end_s": dose_on_end,
        "mfc_dose_off_latest_s": dose_off_end,
        "PC1_explained_variance_pct": pca.explained_variance_ratio_[0] * 100,
        "PC2_explained_variance_pct": pca.explained_variance_ratio_[1] * 100,
    }, name="value", dtype=object).rename_axis("metric")
    metrics.to_csv(out / "FigS12_metrics.csv")
    print(metrics.to_string())


if __name__ == "__main__":
    main()
