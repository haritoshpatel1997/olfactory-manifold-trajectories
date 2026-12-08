"""Fig. 5A, 5C, 5D and 5E: response-phase deconstruction, S(t) vs z2(t) holdout, trajectory leaflets and
geometric-descriptor concentration regression (panel 5B is a schematic).

Input: the 206 pure-analyte trials (``Data/pure_analytes``).
- 5A: highest-concentration toluene trial; left, ENS160 R3 response vs time split into baseline, adsorption,
  equilibrium and desorption windows; right, the trial projected onto a two-PC PCA fitted on per-trial
  [mean, max] response vectors of all trials (both curves smoothed with a 5-point moving average).
- 5C: leave-one-concentration-level-out linear-SVR predictions for S(t) and z2(t); legend = pooled RMSE.
- 5D: per-analyte pooled-timepoint PCA leaflets (smoothed mean +/- 1 SD) for the three lowest concentrations.
- 5E: ten trajectory-shape descriptors per trial (from the trial's own 3-PC PCA) regressed on concentration
  with Gaussian-process regression, holding out each intermediate concentration level in turn (noise level
  selected by inner leave-one-level-out validation on the training levels). Two kernels are evaluated: the
  points show the Matern(nu=2.5) predictions; the per-panel annotation reports the pooled RMSE of the
  RBF-kernel run, whose RMSE, R^2 and RMSE as % of the tested range are given in the main text.
Outputs (outputs/Fig5): Fig5A.png, Fig5C.png/.svg, Fig5D.png, Fig5E.png/.svg and CSVs of the plotted values
and metrics (Fig5A_phase_traces.csv, Fig5C_predictions.csv, Fig5C_metrics.csv, Fig5D_mean_trajectories.csv,
Fig5D_pca_variance.csv, Fig5E_predictions.csv, Fig5E_metrics.csv).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.gaussian_process.kernels import RBF, Matern
from sklearn.preprocessing import StandardScaler

from sen import paths
from sen.trajectories import (ANALYTE_COLORS, ANALYTES, CONCENTRATION_LEVELS, concentration_holdout,
                              gpr_intermediate_holdout, holdout_metrics, leaflet_row, load_analyte,
                              parse_name, read_responses, regression_metrics, trial_shape_descriptors,
                              trial_files)

# ---------------------------------------------------------------- 5A
PHASE_ANALYTE = "Toluene"
PHASE_CHANNEL = "ENS160 R3 Response (-)"
SAMPLE_INTERVAL_S = 5.0
SMOOTH_WINDOW = 5
PHASES = {  # inclusive time-index windows
    "baseline": (0, 29), "adsorption": (29, 53), "equilibrium": (53, 59), "desorption": (59, None),
}
PHASE_COLORS = {"baseline": "#8c8c8c", "adsorption": "#fd7938", "equilibrium": "#762EB1",
                "desorption": "#24a7a7"}
A_STYLE = {"font.family": "Consolas", "font.size": 50, "axes.labelweight": "bold", "axes.grid": False,
           "xtick.labelsize": 50, "ytick.labelsize": 50}
A_FIGSIZE = (33.33, 10)
A_MARGINS_IN = {"left": 2.5, "right": 0.4, "bottom": 1.5, "top": 0.2, "gap": 3.0}

# ---------------------------------------------------------------- 5C / 5E (row style)
ROW_FIGSIZE = (15, 4.5)
SCALE = ROW_FIGSIZE[0] / 50  # proportional to the 50 x 15 in leaflet row
ROW_STYLE = {"font.family": "Consolas", "font.size": 50 * SCALE, "axes.titlesize": 50 * SCALE,
             "axes.labelsize": 50 * SCALE, "xtick.labelsize": 50 * SCALE, "ytick.labelsize": 50 * SCALE,
             "legend.fontsize": 12}
MARKER_AREA = 500 * SCALE ** 2
MARKER_EDGE = 3 * SCALE
REPRESENTATIONS = {  # name, marker, filled
    "euclid_temporal_svr": ("$S(t)$", "s", True),
    "pca2_trajectory_svr": ("$z_2(t)$", "o", False),
}
GPR_RUNS = {  # kernel, candidate noise levels, optimiser restarts
    "Matern_nu2.5": (lambda: Matern(nu=2.5), [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], 5),
    "RBF": (lambda: RBF(length_scale=1.0), [0.01, 0.05, 0.1, 0.2, 0.5, 1.0], 10),
}
PLOTTED_RUN, ANNOTATED_RUN = "Matern_nu2.5", "RBF"


def moving_average(y: np.ndarray, w: int = SMOOTH_WINDOW) -> np.ndarray:
    w = w + 1 if w % 2 == 0 else w
    return np.convolve(y, np.ones(w) / w, mode="same")


def phase_pca() -> tuple[StandardScaler, PCA]:
    """Two-PC PCA on per-trial [mean, max] vectors of all response channels of all 206 trials."""
    feats = []
    for analyte in ANALYTES:
        for path in trial_files(analyte):
            df = read_responses(path)
            feats.append(np.concatenate([df.mean().to_numpy(), df.max().to_numpy()]))
    X = np.vstack(feats)
    scaler = StandardScaler().fit(X)
    return scaler, PCA(n_components=2, random_state=0).fit(scaler.transform(X))


def fig5a(out) -> None:
    files = trial_files(PHASE_ANALYTE)
    path = max(files, key=lambda p: parse_name(p.name)[1])  # first file of the highest concentration
    df = read_responses(path)
    n = len(df)
    time_s = np.arange(n) * SAMPLE_INTERVAL_S
    signal = moving_average(df[PHASE_CHANNEL].to_numpy())
    scaler, pca = phase_pca()
    xy = pca.transform(scaler.transform(np.hstack([df.to_numpy(), df.to_numpy()])))
    xy = np.column_stack([moving_average(xy[:, 0]), moving_average(xy[:, 1])])
    windows = {k: np.arange(i0, (n - 1 if i1 is None else i1) + 1) for k, (i0, i1) in PHASES.items()}

    with plt.rc_context(A_STYLE):
        fig, (axA, axB) = plt.subplots(1, 2, figsize=A_FIGSIZE)
        w, h = A_FIGSIZE
        m = A_MARGINS_IN
        width = (1 - (m["left"] + m["right"]) / w) / 2
        fig.subplots_adjust(left=m["left"] / w, right=1 - m["right"] / w, bottom=m["bottom"] / h,
                            top=1 - m["top"] / h, wspace=(m["gap"] / w) / width)
        for name, idx in windows.items():
            axA.plot(time_s[idx], signal[idx], linewidth=10, color=PHASE_COLORS[name])
        axA.set_xlabel("Time (s)", labelpad=6.0)
        axA.set_ylabel("Response (-)", labelpad=6.0)
        axB.plot(xy[:, 0], xy[:, 1], color="gray", alpha=0.20, linewidth=10)
        for name, idx in windows.items():
            axB.plot(xy[idx, 0], xy[idx, 1], linewidth=10, color=PHASE_COLORS[name], label=name.capitalize(),
                     alpha=0.95)
            axB.scatter(xy[idx[0], 0], xy[idx[0], 1], s=60, edgecolor="k", linewidth=0.6)
            axB.scatter(xy[idx[-1], 0], xy[idx[-1], 1], s=70, marker="X", edgecolor="k", linewidth=0.6)
        axB.set_xlabel("PC1", labelpad=6.0)
        axB.set_ylabel("PC2", labelpad=6.0)
        handles, labels = axB.get_legend_handles_labels()
        axA.legend(handles, labels, loc="upper right", bbox_to_anchor=(1, 1), fontsize=50,
                   frameon=False).set_zorder(100)
        for ax in (axA, axB):
            ax.tick_params(axis="both", which="both", direction="in", width=3, length=10, labelsize=50,
                           top=True, right=True)
        fig.canvas.draw()
        for ax in (axA, axB):
            for sp in ax.spines.values():
                sp.set_zorder(6)
                sp.set_linewidth(3)
            for tline in ax.xaxis.get_ticklines() + ax.yaxis.get_ticklines():
                tline.set_zorder(5)
                tline.set_clip_on(False)
        fig.savefig(out / "Fig5A.png", dpi=300, transparent=True)
        plt.close(fig)

    phase = np.empty(n, dtype=object)
    for name, idx in windows.items():
        phase[idx] = name  # overlapping boundary indices take the later phase
    pd.DataFrame({"trial": path.stem, "time_s": time_s, "ens160_r3_smoothed": signal,
                  "pc1_smoothed": xy[:, 0], "pc2_smoothed": xy[:, 1], "phase": phase}
                 ).to_csv(out / "Fig5A_phase_traces.csv", index=False)


def style_row_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(3 * SCALE)
        spine.set_color("black")
    ax.tick_params(axis="both", which="both", direction="out", width=3 * SCALE, length=10 * SCALE,
                   colors="black")


def finish_row_axes(ax, lo: float, hi: float, handles, labels) -> None:
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("True conc. (ppm)", fontweight="bold", labelpad=10 * SCALE)
    ax.set_ylabel("Predicted conc. (ppm)", fontweight="bold", labelpad=10 * SCALE)
    ax.legend(handles, labels, fontsize=12, loc="upper left", framealpha=0.95, handlelength=1.0,
              handletextpad=0.4, borderpad=0.4, labelspacing=0.3, markerscale=0.6, edgecolor="black")
    ax.grid(False)


def identity_limits(true, pred) -> tuple[float, float]:
    lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def identity_line(ax, lo: float, hi: float) -> None:
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=3 * SCALE, color="black", alpha=0.9, zorder=1)


def save_row(fig, out, stem: str) -> None:
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.svg", format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig5c(out) -> None:
    pred = concentration_holdout()
    pred.to_csv(out / "Fig5C_predictions.csv", index=False)
    metrics = holdout_metrics(pred)
    metrics.to_csv(out / "Fig5C_metrics.csv", index=False)
    with plt.rc_context(ROW_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=ROW_FIGSIZE)
        fig.subplots_adjust(left=0.06, right=0.995, top=0.90, bottom=0.16, wspace=0.25)
        for ax, analyte in zip(axes, ANALYTES):
            style_row_axes(ax)
            sub = pred[pred["analyte"] == analyte]
            lo, hi = identity_limits(sub["true_ppm"], sub["pred_ppm"])
            identity_line(ax, lo, hi)
            handles, labels = [], []
            for rep, (name, marker, filled) in REPRESENTATIONS.items():
                r = sub[sub["representation"] == rep]
                rmse = metrics.set_index(["analyte", "representation"]).loc[(analyte, rep), "pooled_rmse_ppm"]
                label = f"{name}: RMSE = {rmse:.4f} ppm"
                if filled:
                    h = ax.scatter(r["true_ppm"], r["pred_ppm"], marker=marker, s=MARKER_AREA,
                                   color=ANALYTE_COLORS[analyte], alpha=0.85, edgecolors="black",
                                   linewidths=MARKER_EDGE * 0.6, zorder=3)
                else:
                    h = ax.scatter(r["true_ppm"], r["pred_ppm"], marker=marker, s=MARKER_AREA * 1.2,
                                   facecolors="none", edgecolors=ANALYTE_COLORS[analyte],
                                   linewidths=MARKER_EDGE, alpha=0.85, zorder=3)
                handles.append(h)
                labels.append(label)
            ax.set_title(analyte, fontsize=50 * SCALE + 2, fontweight="bold", pad=10 * SCALE,
                         color=ANALYTE_COLORS[analyte])
            finish_row_axes(ax, lo, hi, handles, labels)
        save_row(fig, out, "Fig5C")


def fig5e(out) -> None:
    runs = []
    for analyte in ANALYTES:
        X, y, _ = load_analyte(analyte)
        feats = np.array([trial_shape_descriptors(x) for x in X])
        for run, (kernel, alphas, restarts) in GPR_RUNS.items():
            runs.append(gpr_intermediate_holdout(feats, y, analyte, kernel, alphas, restarts).assign(gpr_kernel=run))
    pred = pd.concat(runs, ignore_index=True)
    pred.to_csv(out / "Fig5E_predictions.csv", index=False)

    rows = []
    for (run, analyte), g in pred.groupby(["gpr_kernel", "analyte"], sort=False):
        m = regression_metrics(g["true_ppm"], g["pred_ppm"])
        levels = CONCENTRATION_LEVELS[analyte]
        rows.append({"gpr_kernel": run, "analyte": analyte, "n_trials": len(g), **m,
                     "rmse_pct_of_range": 100 * m["rmse_ppm"] / (levels[-1] - levels[0])})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "Fig5E_metrics.csv", index=False)

    annotated = metrics[metrics["gpr_kernel"] == ANNOTATED_RUN].set_index("analyte")
    with plt.rc_context(ROW_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=ROW_FIGSIZE)
        fig.subplots_adjust(left=0.06, right=0.995, top=0.90, bottom=0.16, wspace=0.25)
        for ax, analyte in zip(axes, ANALYTES):
            style_row_axes(ax)
            sub = pred[(pred["gpr_kernel"] == PLOTTED_RUN) & (pred["analyte"] == analyte)]
            lo, hi = identity_limits(sub["true_ppm"], sub["pred_ppm"])
            identity_line(ax, lo, hi)
            label = f"RMSE = {annotated.loc[analyte, 'rmse_ppm']:.4f} ppm"
            h = ax.scatter(sub["true_ppm"], sub["pred_ppm"], marker="o", s=MARKER_AREA,
                           color=ANALYTE_COLORS[analyte], alpha=0.85, edgecolors="black",
                           linewidths=MARKER_EDGE * 0.6, zorder=3)
            finish_row_axes(ax, lo, hi, [h], [label])
        save_row(fig, out, "Fig5E")


def main() -> None:
    out = paths.output_dir("Fig5")
    fig5a(out)
    fig5c(out)
    leaflet_row(out, "Fig5D", lambda levels: levels[:-2])
    fig5e(out)


if __name__ == "__main__":
    main()
