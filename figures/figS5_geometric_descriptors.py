"""Fig. S5: geometric trajectory descriptors of formaldehyde, benzene and toluene at comparable concentrations.

Input: the 206 pure-analyte trials. Method: per analyte, a StandardScaler + 3-PC PCA is fitted on all pooled
time points (seed 42); every trial is projected and ten geometric descriptors of its 3-D trajectory are
computed (``sen.trajectories.trajectory_descriptors``). Box plots compare 0.25 ppm formaldehyde, 0.25 ppm
benzene and 0.28 ppm toluene; values deviating from the group median by more than 300% of the median are
excluded from the boxes. Outputs (outputs/FigS5): FigS5_<descriptor>.png (one panel per descriptor),
FigS5.png (panels in the published arrangement), FigS5_geometric_features.csv (all trials),
FigS5_plotted_values.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sen import paths
from sen.trajectories import (ANALYTE_COLORS, ANALYTES, DESCRIPTOR_NAMES, SEED, fit_pooled_pca, load_analyte,
                              parse_name, project, trajectory_descriptors, trial_files)

COMPARED_LEVELS = {"Formaldehyde": 0.25, "Benzene": 0.25, "Toluene": 0.28}
MAX_DEVIATION_FROM_MEDIAN = 3.0
TITLES = {
    "hull_volume": "Convex Hull Volume", "path_length": "Arc Length", "straightness": "Straightness",
    "R_max": "Max Radius", "r_minor": "Transverse Width", "Rg": "Radius of Gyration",
    "v_mean": "Mean Velocity", "v_max": "Max Velocity", "kappa_mean": "Mean Curvature",
    "anisotropy": "Anisotropy",
}
LAYOUT = {  # (row, column) of each panel in the published figure
    "hull_volume": (0, 0), "R_max": (0, 1), "r_minor": (0, 2), "Rg": (0, 3),
    "path_length": (1, 0), "straightness": (1, 1), "v_max": (1, 2), "v_mean": (1, 3),
    "kappa_mean": (2, 1), "anisotropy": (2, 2),
}
PANEL_SIZE = (15, 10)
PANEL_RECT = (0.16, 0.16, 0.98 - 0.16, 0.90 - 0.16)  # left, bottom, width, height
STYLE = {"font.size": 50, "font.family": "Consolas"}
LW = 3


def compute_features() -> pd.DataFrame:
    frames = []
    for analyte in ANALYTES:
        files = sorted(trial_files(analyte), key=lambda p: parse_name(p.name)[1:])
        X, y, names = load_analyte(analyte, files)
        scaler, pca = fit_pooled_pca(X, 3, SEED)
        rows = [{"analyte": analyte, "file": name, "concentration": c, "trial": parse_name(name)[2],
                 **trajectory_descriptors(project(x, scaler, pca))} for x, c, name in zip(X, y, names)]
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)


def plotted_values(features: pd.DataFrame, descriptor: str) -> list[np.ndarray]:
    out = []
    for analyte in ANALYTES:
        sel = features[(features["analyte"] == analyte) & np.isclose(features["concentration"],
                                                                     COMPARED_LEVELS[analyte])]
        v = sel[descriptor].dropna().to_numpy()
        center = np.median(v)
        if abs(center) > 1e-12:
            v = v[np.abs(v - center) / abs(center) <= MAX_DEVIATION_FROM_MEDIAN]
        out.append(v)
    return out


def draw_boxplot(ax, values: list[np.ndarray], descriptor: str) -> None:
    box = ax.boxplot(values, tick_labels=list(ANALYTES), patch_artist=True, widths=0.6,
                     boxprops=dict(linewidth=LW, color="black"), whiskerprops=dict(linewidth=LW, color="black"),
                     capprops=dict(linewidth=LW, color="black"), medianprops=dict(linewidth=LW, color="black"),
                     flierprops=dict(marker="o", markersize=6, markerfacecolor="none", markeredgecolor="black",
                                     markeredgewidth=0.5))
    for patch, analyte in zip(box["boxes"], ANALYTES):
        patch.set_facecolor(ANALYTE_COLORS[analyte])
        patch.set_alpha(1)
    ax.set_title(TITLES[descriptor], fontweight="bold", color="black", pad=14)
    ax.set_xlabel("Analyte", fontweight="bold", color="black")
    ax.set_ylabel("Value", fontweight="bold", color="black")
    ax.tick_params(axis="both", which="major", width=LW, length=8, colors="black")
    for spine in ax.spines.values():
        spine.set_linewidth(LW)
        spine.set_color("black")
    ax.grid(False)
    ax.set_facecolor("white")
    ax.patch.set_alpha(1.0)


def main() -> None:
    out = paths.output_dir("FigS5")
    features = compute_features()
    features.to_csv(out / "FigS5_geometric_features.csv", index=False)
    values = {d: plotted_values(features, d) for d in DESCRIPTOR_NAMES}
    pd.DataFrame([{"descriptor": d, "analyte": a, "value": v}
                  for d, vals in values.items() for a, arr in zip(ANALYTES, vals) for v in arr]
                 ).to_csv(out / "FigS5_plotted_values.csv", index=False)

    with plt.rc_context(STYLE):
        for d in DESCRIPTOR_NAMES:
            fig = plt.figure(figsize=PANEL_SIZE)
            draw_boxplot(fig.add_axes(PANEL_RECT), values[d], d)
            fig.patch.set_alpha(0)
            fig.savefig(out / f"FigS5_{d}.png", dpi=300, transparent=True)
            plt.close(fig)

        n_rows, n_cols = 3, 4
        fig = plt.figure(figsize=(PANEL_SIZE[0] * n_cols, PANEL_SIZE[1] * n_rows))
        left, bottom, width, height = PANEL_RECT
        for d, (r, c) in LAYOUT.items():
            ax = fig.add_axes([(c + left) / n_cols, (n_rows - 1 - r + bottom) / n_rows,
                               width / n_cols, height / n_rows])
            draw_boxplot(ax, values[d], d)
        fig.patch.set_alpha(0)
        fig.savefig(out / "FigS5.png", dpi=150, transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    main()
