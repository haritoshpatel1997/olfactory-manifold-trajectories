"""Fig. S6: trajectory families of formaldehyde, benzene and toluene across all five measured concentrations.

Input: the 206 pure-analyte trials (eight channels). Method: per analyte, a StandardScaler + 2-PC PCA is fitted
on all pooled time points; each trial is projected, smoothed (repeated exponential moving average) and, per
concentration, trials whose RMS distance to the mean trajectory has a robust z-score above 3.5 are
excluded before plotting the mean trajectory with its +/- 1 SD tube
(``sen.trajectories.leaflet_row``; Fig. 5D shows the three lowest concentrations of the same spaces).
Outputs (outputs/FigS6): FigS6.png, FigS6_mean_trajectories.csv, FigS6_pca_variance.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from sen import paths
from sen.trajectories import leaflet_row


def main() -> None:
    leaflet_row(paths.output_dir("FigS6"), "FigS6", lambda levels: levels)


if __name__ == "__main__":
    main()
