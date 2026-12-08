"""Fig. S13: recovery and acquisition-order diagnostics for the 70-trial benzene:toluene series.

Inputs: binary-mixture sensor log, flow log and controller map (via ``sen.mixture``). For every channel and
trial (700 channel-trials) the 900 s cycle is normalised as Rb/R(t) - 1 with Rb the mean resistance over the
first 100 s of the pre-dose baseline. Peak response is the signed extremum while the MFC dose is on; the
end-of-recovery residual is the mean response over the final 30 s of the cycle as a fraction of |peak|.
A: response at 30, 60, 120 and 300 s after MFC dose-off (30 s windows) and at the end of recovery (600 s
label, final 30 s), mean +/- SD over trials for four representative channels. B: distribution of the absolute
end-of-recovery residual. C: pre-dose baseline resistance relative to the first trial, by acquisition order.
Outputs: ``outputs/FigS13/FigS13.png/.svg``, ``FigS13_trial_metrics.csv``, ``FigS13_recovery_metrics.csv``,
``FigS13_metrics.csv``.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sen import mixture, paths

NORMALIZATION_BASELINE_S = 100
END_WINDOW_S = 30
RECOVERY_LAGS_S = (30, 60, 120, 300, 600)
LAG_HALF_WINDOW_S = 15
REPRESENTATIVE_CHANNELS = ("ENS160 R2", "SGP41 VOC", "MQ138", "MiCS5914")
CHANNEL_COLORS = ("#762EB1", "#24a7a7", "#5c83b5", "#e6ab02")
STYLE = {"font.family": "Consolas", "font.size": 12, "axes.labelsize": 11, "xtick.labelsize": 10,
         "ytick.labelsize": 10, "legend.fontsize": 9}


def recovery_metrics(trials: pd.DataFrame, sensor: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    time = mixture.TIME_GRID_S
    final_mask = time >= mixture.CYCLE_S - END_WINDOW_S
    trial_rows, lag_rows = [], []
    for order, trial in enumerate(trials.itertuples(index=False), start=1):
        cycle_start = trial.dose_on_utc - pd.Timedelta(seconds=mixture.BASELINE_S)
        dose_off_s = (trial.dose_off_utc - cycle_start).total_seconds()
        for column, channel in mixture.SENSOR_COLUMNS.items():
            raw = mixture.raw_cycle_trace(sensor, column, cycle_start)
            response, rb = mixture.normalize(raw, NORMALIZATION_BASELINE_S)
            dosed = response[(time >= mixture.BASELINE_S) & (time < dose_off_s)]
            peak = float(dosed[np.argmax(np.abs(dosed))])
            final = float(response[final_mask].mean())
            trial_rows.append({
                "trial_order": order, "sensor_name": channel, "dose_duration_s": trial.dose_duration_s,
                "baseline_mean_ohm": rb, "peak_response_normalized": peak,
                "final_recovery_response_normalized": final,
                "normalized_recovery_residual_fraction_of_peak": final / abs(peak) if abs(peak) > 1e-12 else np.nan,
            })
            for lag in RECOVERY_LAGS_S:
                target = dose_off_s + lag
                mask = final_mask if lag == RECOVERY_LAGS_S[-1] else (
                    (time >= target - LAG_HALF_WINDOW_S) & (time < target + LAG_HALF_WINDOW_S))
                lag_rows.append({"trial_order": order, "sensor_name": channel, "lag_after_dose_off_s": lag,
                                 "mean_response_normalized": float(response[mask].mean())})
    return pd.DataFrame(trial_rows), pd.DataFrame(lag_rows)


def style_axes(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    ax.tick_params(direction="out", width=0.8, length=3, labelsize=10)
    ax.grid(False)


def plot(trial_metrics: pd.DataFrame, lags: pd.DataFrame, residual_pct: np.ndarray, out) -> None:
    median, q1, q3 = np.median(residual_pct), *np.quantile(residual_pct, [0.25, 0.75])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.065, right=0.99, bottom=0.17, top=0.87, wspace=0.34)

        ax = axes[0]
        for channel, color in zip(REPRESENTATIVE_CHANNELS, CHANNEL_COLORS):
            grouped = lags[lags["sensor_name"] == channel].groupby("lag_after_dose_off_s")["mean_response_normalized"]
            x, mean, sd = grouped.mean().index.to_numpy(), grouped.mean().to_numpy(), grouped.std().to_numpy()
            ax.plot(x, mean, marker="o", markersize=4, color=color, linewidth=1.8, label=channel, zorder=2)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.12, linewidth=0, zorder=1)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Seconds after MFC dose-off")
        ax.set_ylabel(r"$R_b/R(t) - 1$")
        ax.set_xlim(0, 620)
        ax.legend(frameon=False, loc="upper right")
        style_axes(ax)

        ax = axes[1]
        violin = ax.violinplot(residual_pct, positions=[1], widths=0.6, showmedians=False, showextrema=False)
        for body in violin["bodies"]:
            body.set_facecolor("#762EB1")
            body.set_edgecolor("#762EB1")
            body.set_alpha(0.30)
        ax.boxplot(residual_pct, positions=[1], widths=0.25, patch_artist=True, showfliers=False,
                   boxprops={"facecolor": "#762EB1", "alpha": 0.40, "linewidth": 1.0},
                   medianprops={"color": "black", "linewidth": 1.4},
                   whiskerprops={"color": "black", "linewidth": 0.9},
                   capprops={"color": "black", "linewidth": 0.9})
        ax.set_xticks([1], ["All channel-trials"])
        ax.set_ylabel("Absolute end-of-recovery residual\n(% of trial peak)")
        ax.text(0.06, 0.95, f"Median = {median:.1f}%\nIQR = {q1:.1f}-{q3:.1f}%\nn = {len(residual_pct)}",
                transform=ax.transAxes, va="top", fontsize=10)
        style_axes(ax)

        ax = axes[2]
        cmap = plt.get_cmap("tab10")
        for index, channel in enumerate(sorted(mixture.CHANNELS)):
            data = trial_metrics[trial_metrics["sensor_name"] == channel].sort_values("trial_order")
            baseline = data["baseline_mean_ohm"].to_numpy(dtype=float)
            ax.plot(data["trial_order"], (baseline / baseline[0] - 1.0) * 100, color=cmap(index), linewidth=1.2,
                    alpha=0.85, label=channel)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Acquisition order")
        ax.set_ylabel("Pre-dose baseline change (%)")
        ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper left")
        style_axes(ax)

        for x, letter in ((0.065, "A"), (0.395, "B"), (0.71, "C")):
            fig.text(x, 0.90, letter, ha="left", va="bottom", fontsize=14, fontweight="bold")
        fig.savefig(out / "FigS13.png", dpi=300, facecolor="white")
        fig.savefig(out / "FigS13.svg", facecolor="white")
        plt.close(fig)


def main() -> None:
    out = paths.output_dir("FigS13")
    trials = mixture.dose_segments(mixture.load_flow())
    trial_metrics, lags = recovery_metrics(trials, mixture.load_sensor())
    residual_pct = np.abs(trial_metrics["normalized_recovery_residual_fraction_of_peak"].dropna().to_numpy()) * 100
    plot(trial_metrics, lags, residual_pct, out)
    trial_metrics.to_csv(out / "FigS13_trial_metrics.csv", index=False)
    lags.to_csv(out / "FigS13_recovery_metrics.csv", index=False)
    metrics = pd.Series({
        "complete_trials": trial_metrics["trial_order"].nunique(),
        "channels": trial_metrics["sensor_name"].nunique(),
        "channel_trials": len(residual_pct),
        "median_abs_residual_pct_of_peak": float(np.median(residual_pct)),
        "iqr_low_pct": float(np.quantile(residual_pct, 0.25)),
        "iqr_high_pct": float(np.quantile(residual_pct, 0.75)),
    }, name="value", dtype=object).rename_axis("metric")
    metrics.to_csv(out / "FigS13_metrics.csv")
    print(metrics.to_string())


if __name__ == "__main__":
    main()
