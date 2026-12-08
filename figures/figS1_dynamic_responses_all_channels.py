"""Fig. S1: exposure-recovery response curves of all seven VOC-response channels.

Inputs: ``Data/calibration/per_sensor_cycles/{sensor} {Analyte} LOD Python.xlsx``.
Method: as Fig. 2 (replicate mean ± SD per concentration), arranged as sensor rows × analyte columns
(formaldehyde, benzene, toluene, BTEX). The figure is published in two parts: ENS160 R0/R2/R3 and SGP41,
then MiCS5524/MQ138/SEN0566.
Outputs (``outputs/FigS1``): ``FigS1_part1.png``/``.pdf``, ``FigS1_part2.png``/``.pdf`` (50 in wide,
10 in per row, 300 dpi) and ``FigS1_curves.csv`` with every plotted mean/SD curve.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sen import paths
from sen.calibration import ANALYTES, plot_dynamic_panel, save

PARTS = {
    "FigS1_part1": ["ENS160 R0", "ENS160 R2", "ENS160 R3", "SGP41"],
    "FigS1_part2": ["MiCS5524", "MQ138", "SEN0566"],
}
STYLE = {"font.size": 40, "font.family": "Consolas", "figure.constrained_layout.use": True}


def main() -> None:
    out = paths.output_dir("FigS1")
    tables = []
    with plt.rc_context(STYLE):
        for name, sensors in PARTS.items():
            fig, axes = plt.subplots(len(sensors), len(ANALYTES), figsize=(50, 10 * len(sensors)), squeeze=False)
            fig.patch.set_alpha(0)
            for r, sensor in enumerate(sensors):
                for c, analyte in enumerate(ANALYTES):
                    ax = axes[r, c]
                    curves = plot_dynamic_panel(ax, sensor, analyte, line_width=8, tick_width=2, tick_length=8,
                                                legend_fontsize=40)
                    tables.append(curves.melt(id_vars="time_s").assign(sensor=sensor, analyte=analyte))
                    if c == 0:
                        ax.text(-0.20, 0.5, sensor, transform=ax.transAxes, rotation=90, va="center", ha="center",
                                color="black", fontweight="bold", fontsize=50)
            save(fig, out / name)
            plt.close(fig)
    pd.concat(tables).to_csv(out / "FigS1_curves.csv", index=False)


if __name__ == "__main__":
    main()
