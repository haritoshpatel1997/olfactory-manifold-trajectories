"""Fig. 7: binary benzene:toluene mixtures at 5 ppm total VOC (panels A-D).

Inputs: sensor log, flow log and controller map in ``Data/binary_mixture`` (via ``sen.mixture``).
A: mean +/- SD SGP41 VOC response per composition. B: composition-mean trajectories in a descriptive
3-PC space fitted to all standardised sensor states. C: radius of gyration of each trial's 2-PC
trajectory versus delivered benzene fraction (Spearman correlation). D: fold-level RMSE of nested-tuned
linear SVR on S(t), z3(t), z2(t) and g_k over the common 100 outer folds.
Outputs: ``outputs/Fig7/Fig7{A,B,C,D}.png/.svg`` and CSVs of the plotted values and metrics.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sen import mixture, paths

CMAP = plt.get_cmap("viridis")
NORM = plt.Normalize(vmin=0.0, vmax=1.0)
LABEL_SIZE = 13
TICK_SIZE = 12
ANNOTATION_SIZE = 12
SPINE_WIDTH = 1.4
TICK_WIDTH = 1.2
TICK_LENGTH = 5
D_REPRESENTATIONS = ["S(t)", "z3(t)", "z2(t)", "g_k"]
D_DISPLAY = {"S(t)": r"$S(t)$", "z3(t)": r"$z_3(t)$", "z2(t)": r"$z_2(t)$", "g_k": r"$g_k$"}
D_COLORS = ["#FF9D42", "#E8A23A", "#D65959", "#9D6BB8"]


def composition_groups(trials: pd.DataFrame) -> list[tuple[float, np.ndarray]]:
    """(nominal benzene fraction, trial indices) for each composition, in increasing fraction."""
    fractions = sorted(trials["nominal_benzene_fraction"].unique())
    return [(f, np.flatnonzero(np.isclose(trials["nominal_benzene_fraction"], f))) for f in fractions]


def save(fig: plt.Figure, out, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def style_box_axes(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.tick_params(direction="out", width=TICK_WIDTH, length=TICK_LENGTH)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)
        spine.set_color("black")


def panel_a(trials: pd.DataFrame, traces: np.ndarray, out) -> None:
    channel = mixture.CHANNELS.index("SGP41 VOC")
    time = mixture.TIME_GRID_S
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    fig.subplots_adjust(left=0.14, right=0.95, bottom=0.16, top=0.92)
    rows = []
    for fraction, idx in composition_groups(trials):
        response = traces[idx, :, channel]
        mean, sd = response.mean(axis=0), response.std(axis=0, ddof=1)
        color = CMAP(NORM(fraction))
        ax.plot(time, mean, color=color, lw=2.2, label=f"{fraction:.2g}", zorder=3)
        ax.fill_between(time, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
        rows.append(pd.DataFrame({"nominal_benzene_fraction": fraction, "time_s": time,
                                  "mean_response": mean, "sd_response": sd}))
    ax.set_xlim(time.min(), time.max())
    ax.set_xlabel("Time (s)", fontsize=LABEL_SIZE, fontweight="bold")
    ax.set_ylabel("Response (1e-2)", fontsize=LABEL_SIZE, fontweight="bold")
    ticks = np.arange(0, 25, 5)
    ax.set_yticks(ticks * 1e-2)
    ax.set_yticklabels([str(t) for t in ticks])
    style_box_axes(ax)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Benzene fraction", fontsize=ANNOTATION_SIZE)
    save(fig, out, "Fig7A")
    pd.concat(rows).to_csv(out / "Fig7A_SGP41_mean_traces.csv", index=False)


def panel_b(trials: pd.DataFrame, coords: np.ndarray, explained: np.ndarray, out) -> None:
    fig = plt.figure(figsize=(6.5, 5.5))
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d")
    for fraction, trajectory in zip(trials["nominal_benzene_fraction"], coords):
        ax.plot(*trajectory.T, color=CMAP(NORM(fraction)), alpha=0.12, lw=0.7, zorder=1)
    onset = int(mixture.BASELINE_S / mixture.SAMPLE_S)
    rows = []
    for fraction, idx in composition_groups(trials):
        mean = coords[idx].mean(axis=0)
        color = CMAP(NORM(fraction))
        ax.plot(*mean.T, color=color, lw=2.4, label=f"{fraction:.2g}", zorder=3)
        ax.scatter(*mean[onset, :, None], marker="o", s=35, facecolor="none", edgecolor=color,
                   linewidth=1.3, zorder=4)
        rows.append(pd.DataFrame({"nominal_benzene_fraction": fraction, "time_s": mixture.TIME_GRID_S,
                                  "PC1": mean[:, 0], "PC2": mean[:, 1], "PC3": mean[:, 2]}))
    for axis, (setter, pad) in enumerate(((ax.set_xlabel, 8), (ax.set_ylabel, 8), (ax.set_zlabel, 20))):
        setter(f"PC{axis + 1} ({explained[axis] * 100:.1f}%)", fontsize=LABEL_SIZE, fontweight="bold",
               labelpad=pad)
    for axis in ("x", "y", "z"):
        ax.tick_params(axis=axis, which="major", labelsize=TICK_SIZE)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=TICK_SIZE, frameon=True, fancybox=False,
              edgecolor="gray", title="Benzene fraction", title_fontsize=TICK_SIZE)
    for pane_axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane_axis.pane.fill = False
        pane_axis.pane.set_edgecolor("gray")
    ax.grid(True, alpha=0.25, linestyle="-", linewidth=0.5)
    ax.view_init(elev=20, azim=45)
    fig.subplots_adjust(left=0.08, right=0.78, bottom=0.08, top=0.95)
    save(fig, out, "Fig7B")
    pd.concat(rows).to_csv(out / "Fig7B_mean_trajectories.csv", index=False)


def panel_c(geometry: pd.DataFrame, out) -> dict[str, float]:
    x = geometry["delivered_benzene_fraction"].to_numpy(dtype=float)
    y = geometry["radius_of_gyration"].to_numpy(dtype=float)
    jitter = np.random.RandomState(mixture.RANDOM_STATE).normal(0, 0.01, len(x))
    summary = geometry.groupby("nominal_benzene_fraction").agg(
        delivered_mean=("delivered_benzene_fraction", "mean"),
        rg_mean=("radius_of_gyration", "mean"),
        rg_sd=("radius_of_gyration", "std"),
        n_trials=("radius_of_gyration", "size"),
    ).reset_index()
    rho, pval = spearmanr(x, y)

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    fig.subplots_adjust(left=0.12, right=0.92, bottom=0.14, top=0.92)
    ax.scatter(x + jitter, y, s=35, color="#5a8fc4", alpha=0.3, edgecolor="none")
    ax.errorbar(summary["delivered_mean"], summary["rg_mean"], yerr=summary["rg_sd"], fmt="o", color="#1e3a5f",
                ecolor="#1e3a5f", elinewidth=1.5, capsize=3, markersize=6, zorder=3)
    ax.plot(summary["delivered_mean"], summary["rg_mean"], color="#1e3a5f", alpha=0.4, lw=1.2, linestyle="--",
            zorder=2)
    ax.text(0.95, 0.95, f"Spearman $\\rho$ = {rho:.3f}".replace("-", "−") + f"\n$n$ = {len(geometry)}",
            transform=ax.transAxes, fontsize=ANNOTATION_SIZE, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#d0d0d0", alpha=0.9))
    ax.set_xlabel("Delivered benzene fraction", fontsize=LABEL_SIZE, fontweight="bold")
    ax.set_ylabel(r"Radius of gyration $R_g$ (PC units)", fontsize=LABEL_SIZE, fontweight="bold")
    style_box_axes(ax)
    ax.tick_params(labelsize=TICK_SIZE)
    save(fig, out, "Fig7C")
    geometry.to_csv(out / "Fig7C_trial_geometry.csv", index=False)
    summary.to_csv(out / "Fig7C_composition_summary.csv", index=False)
    return {"spearman_rho": rho, "spearman_p": pval, "n_trials": len(geometry)}


def panel_d(folds: pd.DataFrame, out) -> None:
    style = {"font.family": "Consolas", "font.size": ANNOTATION_SIZE, "axes.labelsize": LABEL_SIZE,
             "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE}
    dims = [int(folds.loc[folds["representation"] == r, "input_dim"].iloc[0]) for r in D_REPRESENTATIONS]
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        fig.subplots_adjust(left=0.14, right=0.92, bottom=0.14, top=0.92)
        parts = ax.violinplot([folds.loc[folds["representation"] == r, "RMSE"].to_numpy(float)
                               for r in D_REPRESENTATIONS],
                              positions=np.arange(len(D_REPRESENTATIONS)), widths=0.6, showmeans=True,
                              showmedians=True)
        for body, color in zip(parts["bodies"], D_COLORS):
            body.set_facecolor(color)
            body.set_alpha(0.7)
            body.set_edgecolor("black")
            body.set_linewidth(0.8)
        parts["cmeans"].set_color("black")
        parts["cmeans"].set_linewidth(1.5)
        parts["cmedians"].set_color("darkred")
        parts["cmedians"].set_linewidth(1.2)
        for name in ("cbars", "cmaxes", "cmins"):
            parts[name].set_edgecolor("black")
            parts[name].set_linewidth(0.8)
        ax.set_xticks(np.arange(len(D_REPRESENTATIONS)))
        ax.set_xticklabels([f"{D_DISPLAY[r]}\n[{d}]" for r, d in zip(D_REPRESENTATIONS, dims)],
                           fontsize=ANNOTATION_SIZE)
        ax.set_ylabel("RMSE (100 folds)", fontsize=LABEL_SIZE, fontweight="bold")
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(SPINE_WIDTH)
        ax.spines["bottom"].set_linewidth(SPINE_WIDTH)
        ax.tick_params(direction="out", width=TICK_WIDTH, length=TICK_LENGTH, axis="y", labelsize=TICK_SIZE)
        fig.patch.set_facecolor("white")
        save(fig, out, "Fig7D")


def main() -> None:
    out = paths.output_dir("Fig7")
    trials, traces = mixture.load_trials()

    scaler, pca2 = mixture.fit_state_pca(traces, 2)
    _, pca3 = mixture.fit_state_pca(traces, 3)
    coords2 = mixture.project(traces, scaler, pca2)
    coords3 = mixture.project(traces, scaler, pca3)
    geometry = pd.concat([
        trials[["trial_id", "nominal_benzene_fraction", "delivered_benzene_fraction"]],
        pd.DataFrame([mixture.geometry_features(xy) for xy in coords2]),
    ], axis=1)

    with plt.style.context("default"):
        panel_a(trials, traces, out)
        panel_b(trials, coords3, pca3.explained_variance_ratio_, out)
        stats = panel_c(geometry, out)

    folds, predictions = mixture.run_benchmark(trials, traces, D_REPRESENTATIONS)
    folds.to_csv(out / "Fig7D_fold_metrics.csv", index=False)
    predictions.to_csv(out / "Fig7D_predictions.csv", index=False)
    summary = mixture.summarize_folds(folds, D_REPRESENTATIONS)
    summary.to_csv(out / "Fig7D_summary.csv", index=False)
    panel_d(folds, out)

    metrics = {f"PC{i + 1}_explained_variance_pct": v * 100 for i, v in enumerate(pca3.explained_variance_ratio_)}
    metrics.update(stats)
    metrics = pd.Series(metrics, name="value", dtype=object).rename_axis("metric")
    metrics.to_csv(out / "Fig7_metrics.csv")
    print(metrics.to_string())
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
