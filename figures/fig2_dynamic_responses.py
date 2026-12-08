"""Fig. 2A-C: exposure-recovery response curves of SGP41 (top row) and ENS160 R3 (bottom row).

Inputs: ``Data/calibration/per_sensor_cycles/{sensor} {Analyte} LOD Python.xlsx`` for formaldehyde (A),
benzene (B) and toluene (C).
Method: for each concentration the two replicate cycles are averaged; lines show the mean and shaded
bands the standard deviation.
Outputs (``outputs/Fig2``): ``Fig2{A,B,C}_{SGP41,ENS160_R3}.png``/``.pdf`` (15 × 10 in, 300 dpi) and
``Fig2{panel}_{sensor}_curves.csv`` with the plotted mean/SD curves.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sen import paths
from sen.calibration import plot_dynamic_panel, save

PANELS = {"A": "formaldehyde", "B": "benzene", "C": "toluene"}
SENSORS = ["SGP41", "ENS160 R3"]
STYLE = {"font.size": 50, "font.family": "Consolas", "figure.constrained_layout.use": True}


def main() -> None:
    out = paths.output_dir("Fig2")
    with plt.rc_context(STYLE):
        for panel, analyte in PANELS.items():
            for sensor in SENSORS:
                fig, ax = plt.subplots(figsize=(15, 10))
                curves = plot_dynamic_panel(ax, sensor, analyte, line_width=10.0, tick_width=3, tick_length=10)
                fig.patch.set_alpha(0)
                stem = out / f"Fig2{panel}_{sensor.replace(' ', '_')}"
                save(fig, stem)
                curves.to_csv(f"{stem}_curves.csv", index=False)
                plt.close(fig)


if __name__ == "__main__":
    main()
