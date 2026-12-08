"""Fig. S7: shared descriptive PCA state space of all 206 pure-analyte trials.

Input: the 206 pure-analyte trials, six VOC-response channels shared by all trials (ENS160 R0, R2, R3, SGP41,
MQ138, MICS5524). Method: one StandardScaler + PCA is fitted on the pooled time points of all trials of all three
analytes (PC1-PC3 variance reported); every trial is projected into this common space and, per analyte and
concentration, the smoothed robust-mean PC1-PC2 trajectory with its +/- 1 SD band is drawn, in the style of the
Fig. 5D / S6 leaflets.
This all-data PCA is descriptive; predictive analyses fit scaling and PCA within each training partition.
Outputs (outputs/FigS7): FigS7.png, FigS7_mean_trajectories.csv, FigS7_pca_variance.csv (PC1-PC3 variance).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from sen import paths
from sen.trajectories import (ANALYTE_COLORS, ANALYTES, CHANNELS, CONCENTRATION_LEVELS, LEAFLET_STYLE, SEED,
                              fit_pooled_pca, label_pc_axes, load_analyte, plot_leaflets, raise_ticks_and_spines,
                              style_leaflet_axes)

SHARED_CHANNELS = ["ENS160 R0 Response (-)", "ENS160 R2 Response (-)", "ENS160 R3 Response (-)",
                   "SGP41 Response (-)", "MQ138 Response (-)", "MICS5524 Response (-)"]
GLOBAL_PCA_SEED = SEED + 999
N_REPORTED_COMPONENTS = 3
FIGSIZE = (12, 10)


def main() -> None:
    out = paths.output_dir("FigS7")
    columns = [CHANNELS.index(c) for c in SHARED_CHANNELS]
    data = {}
    for analyte in ANALYTES:
        X, y, _ = load_analyte(analyte)
        data[analyte] = (X[:, :, columns], y)
    pooled = np.concatenate([X for X, _ in data.values()])
    scaler, pca = fit_pooled_pca(pooled, 2, GLOBAL_PCA_SEED)
    variance = PCA(n_components=N_REPORTED_COMPONENTS, random_state=GLOBAL_PCA_SEED).fit(
        scaler.transform(pooled.reshape(-1, pooled.shape[2]))).explained_variance_ratio_

    records = []
    with plt.rc_context(LEAFLET_STYLE):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        fig.subplots_adjust(left=0.18, right=0.98, bottom=0.18, top=0.98)
        style_leaflet_axes(ax)
        for analyte, (X, y) in data.items():
            records += plot_leaflets(ax, X, y, CONCENTRATION_LEVELS[analyte], scaler, pca,
                                     ANALYTE_COLORS[analyte], analyte)
        label_pc_axes(ax, pca)
        raise_ticks_and_spines(fig, ax)
        fig.savefig(out / "FigS7.png", dpi=300, transparent=True)
        plt.close(fig)
    pd.DataFrame(records).to_csv(out / "FigS7_mean_trajectories.csv", index=False)
    pd.DataFrame({"component": [f"PC{i + 1}" for i in range(N_REPORTED_COMPONENTS)],
                  "explained_variance_pct": 100 * variance}
                 ).to_csv(out / "FigS7_pca_variance.csv", index=False)


if __name__ == "__main__":
    main()
