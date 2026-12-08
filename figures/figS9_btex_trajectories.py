"""Fig. S9: PCA trajectories and radius of gyration for the fixed-composition BTEX dilution series.

Inputs: ``Data/calibration/dilution_series/BTEX/btex_{conc}_n{1,2}.csv`` (12 exports, six nominal total
concentrations 0.056-2 ppm).
Method: exports that are byte-identical to an earlier export at the same concentration are excluded as
duplicates. Seven VOC-response channels shared with the pure-analyte array (ENS160 R0/R2/R3, SGP41,
MQ138, SEN0566, MiCS5524) are baseline-normalised as 1/(R/R_baseline) - 1 (baseline = median of samples
15-26), standardised over the pooled time points of the unique trials and projected onto two principal
components (PCA, random_state=42). Each trial's radius of gyration in PC1-PC2 space is related to
concentration by Spearman's rank correlation.
Outputs (``outputs/FigS9``): ``FigS9.png`` (30 × 15 in, 300 dpi) and ``.svg``; ``FigS9_trajectories.csv``
(PC coordinates), ``FigS9_trials.csv``, ``FigS9_concentration_metrics.csv`` and ``FigS9_summary.csv``.
"""
import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sen import paths

LEVELS = [0.056, 0.1, 0.25, 0.5, 1.0, 2.0]
REPLICATES = [1, 2]
CHANNELS = ["R0 (Ohm)", "R2 (Ohm)", "R3 (Ohm)", "R_VOC (Ohm)", "MQ138 R (Ohm)", "SEN0566 R (Ohm)", "MICS5524 R (Ohm)"]
BASELINE_ROWS = slice(15, 27)
PHASE_MARKERS = ((0, "o", 80), (36, "^", 95), (60, "s", 90), (179, "X", 120))  # start, exposure, recovery, end
PHASE_LABELS = (("o", "Start"), ("^", "Exposure"), ("s", "Recovery"), ("X", "End"))
POINT_COLOUR = "#762EB1"


def load_trials() -> pd.DataFrame:
    """One row per export with its normalised channel matrix and a duplicate flag."""
    folder = paths.CALIBRATION_DIR / "dilution_series" / "BTEX"
    rows, seen = [], set()
    for conc in LEVELS:
        for rep in REPLICATES:
            path = folder / f"btex_{conc:g}_n{rep}.csv"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            x = pd.read_csv(path)[CHANNELS].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
            baseline = np.median(x[BASELINE_ROWS], axis=0)
            unique = (conc, digest) not in seen
            seen.add((conc, digest))
            rows.append({"file": path.name, "replicate": rep, "concentration_ppm": conc, "sha256": digest,
                         "is_included": unique, "exclusion_reason": "" if unique else "duplicate identical export",
                         "norm": (1.0 / (x / baseline)) - 1.0})
    return pd.DataFrame(rows)


def radius_of_gyration(coords: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1))))


def analyse():
    trials = load_trials()
    included = trials[trials["is_included"]].copy()
    pooled = np.vstack(included["norm"].tolist())
    scaler = StandardScaler().fit(pooled)
    pca = PCA(n_components=2, random_state=42).fit(scaler.transform(pooled))
    included["trial_id"] = np.arange(1, len(included) + 1)
    included["coords"] = pd.Series([pca.transform(scaler.transform(norm)) for norm in included["norm"]],
                                   index=included.index, dtype=object)
    included["radius_of_gyration"] = [radius_of_gyration(c) for c in included["coords"]]

    concentration = pd.DataFrame([
        {"concentration_ppm": conc, "n_unique_trials": len(rg), "mean_radius_of_gyration": float(np.mean(rg)),
         "sd_radius_of_gyration": float(np.std(rg, ddof=1)) if len(rg) > 1 else 0.0}
        for conc in LEVELS
        for rg in [included.loc[included["concentration_ppm"] == conc, "radius_of_gyration"].to_numpy(dtype=float)]
    ])
    rho = included["concentration_ppm"].rank().corr(included["radius_of_gyration"].rank(), method="pearson")
    summary = {
        "exports": len(trials),
        "duplicate_exports_excluded": int((~trials["is_included"]).sum()),
        "unique_trials": len(included),
        "nominal_concentrations": len(LEVELS),
        "concentration_range_ppm": f"{min(LEVELS):g}-{max(LEVELS):.2f}",
        "channels": len(CHANNELS),
        "pc1_explained_variance_pct": 100 * pca.explained_variance_ratio_[0],
        "pc2_explained_variance_pct": 100 * pca.explained_variance_ratio_[1],
        "spearman_rho_rg_vs_concentration": rho,
        "spearman_n": len(included),
    }
    return trials, included, concentration, summary


def style_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(3)
        spine.set_color("black")
    ax.tick_params(axis="both", which="major", width=3, length=10, direction="out", labelsize=34)
    ax.grid(False)


def plot(included: pd.DataFrame, concentration: pd.DataFrame, summary: dict, out) -> None:
    style = {"font.family": "Consolas", "font.size": 38, "axes.labelsize": 40, "xtick.labelsize": 34,
             "ytick.labelsize": 34, "legend.fontsize": 25}
    with plt.rc_context(style):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(30, 15), constrained_layout=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.18, top=0.86, wspace=0.30)
        cmap = plt.get_cmap("viridis", len(LEVELS))
        colours = {level: cmap(i) for i, level in enumerate(LEVELS)}

        # A: individual trajectories (thin) and concentration means (bold) with phase markers
        for conc in LEVELS:
            group = included[included["concentration_ppm"] == conc]
            for coords in group["coords"]:
                ax1.plot(coords[:, 0], coords[:, 1], color=colours[conc], alpha=0.25, linewidth=2.0, zorder=1)
            mean = np.mean(np.stack(group["coords"].tolist()), axis=0)
            ax1.plot(mean[:, 0], mean[:, 1], color=colours[conc], linewidth=6, label=f"{conc:g} ppm", zorder=2)
            for index, marker, size in PHASE_MARKERS:
                ax1.scatter(mean[index, 0], mean[index, 1], s=size, marker=marker, color=colours[conc],
                            edgecolor="black", linewidth=1.2, zorder=3)
        ax1.set_xlabel(f"PC1 ({summary['pc1_explained_variance_pct']:.1f}%)", labelpad=12, fontweight="bold")
        ax1.set_ylabel(f"PC2 ({summary['pc2_explained_variance_pct']:.1f}%)", labelpad=12, fontweight="bold")
        colour_handles = [Line2D([0], [0], color=colours[level], linewidth=6, label=f"{level:g} ppm") for level in LEVELS]
        marker_handles = [Line2D([0], [0], marker=marker, color="black", markerfacecolor="white", linestyle="None",
                                 markersize=10, label=label) for marker, label in PHASE_LABELS]
        legend = ax1.legend(handles=colour_handles, title="Nominal total BTEX", title_fontsize=25, frameon=False,
                            loc="upper right")
        ax1.add_artist(legend)
        ax1.legend(handles=marker_handles, frameon=False, loc="lower right")
        style_axes(ax1)

        # B: radius of gyration per trial and concentration mean ± SD
        ax2.scatter(included["concentration_ppm"], included["radius_of_gyration"], s=120, color=POINT_COLOUR,
                    alpha=0.9, zorder=3)
        ax2.errorbar(concentration["concentration_ppm"], concentration["mean_radius_of_gyration"],
                     yerr=concentration["sd_radius_of_gyration"], fmt="o", markersize=10, color=POINT_COLOUR,
                     capsize=7, elinewidth=3, zorder=4)
        ax2.set_xscale("log")
        ax2.set_xlabel("Nominal delivered total BTEX\nconcentration (ppm)", labelpad=12, fontweight="bold")
        ax2.set_ylabel("Radius of gyration (PC units)", labelpad=12, fontweight="bold")
        ax2.text(0.05, 0.95, f"Spearman rho = {summary['spearman_rho_rg_vs_concentration']:.2f}\n"
                             f"n = {summary['spearman_n']}", transform=ax2.transAxes, va="top", fontsize=30)
        style_axes(ax2)

        fig.text(0.085, 0.90, "A", ha="left", va="bottom", fontsize=50, fontweight="bold")
        fig.text(0.60, 0.90, "B", ha="left", va="bottom", fontsize=50, fontweight="bold")
        fig.savefig(out / "FigS9.png", dpi=300, facecolor="white")
        fig.savefig(out / "FigS9.svg", facecolor="white")
        plt.close(fig)


def main() -> None:
    out = paths.output_dir("FigS9")
    trials, included, concentration, summary = analyse()
    plot(included, concentration, summary, out)

    rg = included.set_index("file")["radius_of_gyration"]
    trials.drop(columns="norm").assign(radius_of_gyration=trials["file"].map(rg)).to_csv(out / "FigS9_trials.csv", index=False)
    concentration.to_csv(out / "FigS9_concentration_metrics.csv", index=False)
    pd.DataFrame([summary]).to_csv(out / "FigS9_summary.csv", index=False)
    pd.concat([
        pd.DataFrame({"trial_id": row.trial_id, "file": row.file, "concentration_ppm": row.concentration_ppm,
                      "sample_index": np.arange(len(row.coords)), "PC1": row.coords[:, 0], "PC2": row.coords[:, 1]})
        for row in included.itertuples()
    ]).to_csv(out / "FigS9_trajectories.csv", index=False)


if __name__ == "__main__":
    main()
