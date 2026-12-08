"""Fig. 3A-C: log-log response scaling of the seven channels for formaldehyde, benzene and toluene.

Inputs: ``Data/calibration/dilution_series/{Formaldehyde,Benzene,Toluene}/*_n{1,2}.csv``.
Method: responses 1/(R/R_baseline) - 1 (baseline = median of samples 15-26); Smax is the maximum of the
replicate mean in samples 25-99, error bars the SD of the pooled baseline windows. A power law is
fitted in log-log space and drawn from the concentration where it meets the 3σ baseline-noise level.
Outputs (``outputs/Fig3``): ``Fig3{A,B,C}.png``/``.pdf`` (16.5 × 11 in, 300 dpi), the shared legend strip
``Fig3_legend.png``/``.pdf`` and ``Fig3_scaling.csv`` (Smax, SD, β, R², 3σ estimate per channel).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sen import paths
from sen.calibration import SCALING_STYLE, save, scaling_figure, scaling_legend_figure

PANELS = {"A": "formaldehyde", "B": "benzene", "C": "toluene"}


def main() -> None:
    out = paths.output_dir("Fig3")
    tables = []
    with plt.rc_context(SCALING_STYLE):
        for panel, analyte in PANELS.items():
            fig, fit, handles = scaling_figure(analyte, with_legend=False)
            save(fig, out / f"Fig3{panel}")
            plt.close(fig)
            tables.append(fit.to_frame())
        legend = scaling_legend_figure(handles)
        save(legend, out / "Fig3_legend")
        plt.close(legend)
    pd.concat(tables).to_csv(out / "Fig3_scaling.csv", index=False)


if __name__ == "__main__":
    main()
