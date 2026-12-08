"""Figure S10: humidity response curves of all seven analysed channels.

Inputs: Data/humidity/analysis_ready/per_sensor/<sensor> Humidity Python.xlsx.
Method: 10-90% RH response curves per sensor (150-750 s, y from 0 to 1.15x the visible maximum) on a 2x4 grid,
with a shared RH legend in the eighth slot.
Outputs: outputs/FigS10/FigS10.png and .pdf.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sen import humidity as hum
from sen import paths

ORDER = ["ENS160 R0", "ENS160 R2", "ENS160 R3", "SGP41", "MiCS5524", "MQ138", "SEN0566"]
# (tick values in label units, label exponent) per sensor
Y_TICKS = {
    "ENS160 R0": ([0, 2, 4, 6, 8], -2),
    "ENS160 R2": ([0, 5, 10, 15], -2),
    "ENS160 R3": ([0, 1, 2, 3, 4, 5], -1),
    "SGP41": ([0, 1, 2, 3, 4], -2),
    "MiCS5524": ([0, 3, 6, 9, 12], -1),
    "MQ138": ([0, 5, 10, 15], -2),
    "SEN0566": ([0, 2, 4, 6, 8, 10], -2),
}


def main() -> None:
    plt.rcParams.update(hum.RC_PARAMS)
    out = paths.output_dir("FigS10")
    ncols = 4
    nrows = int(np.ceil(len(ORDER) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(50, 25))
    axes = axes.ravel()
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.06, top=0.98, wspace=0.25, hspace=0.2)
    colours = hum.rh_colours()

    for ax, sensor in zip(axes, ORDER):
        x, ys = hum.load_sensor_curves(sensor)
        for rh, y, colour in zip(hum.HUMIDITIES, ys, colours):
            ax.plot(x, y, color=colour, linewidth=8, label=f"{rh}% RH")
        ticks, exp = Y_TICKS[sensor]
        ax.set_xlabel("Time (s)", color="black", labelpad=6, fontweight="bold")
        ax.set_ylabel(f"Response (1e{exp})", color="black", labelpad=6, fontweight="bold")
        ax.set_xlim(hum.XMIN, hum.XMAX)
        mask = (x >= hum.XMIN) & (x <= hum.XMAX)
        ax.set_ylim(0, np.nanmax(np.column_stack([y[mask] for y in ys])) * 1.15)
        ax.tick_params(axis="both", colors="black", width=2, length=8)
        ax.set_yticks(np.array(ticks) * 10.0 ** exp)
        ax.set_yticklabels([str(t) for t in ticks])
        for spine in ax.spines.values():
            spine.set_linewidth(2)
            spine.set_color("black")
        ax.text(0.02, 0.98, sensor, transform=ax.transAxes, ha="left", va="top", color="black",
                fontweight="bold", fontsize=50)

    handles, _ = axes[0].get_legend_handles_labels()
    for h in handles:
        h.set_linewidth(10)
    ax_leg = axes[len(ORDER)]
    ax_leg.axis("off")
    leg = ax_leg.legend(handles, [f"{rh}%" for rh in hum.HUMIDITIES], frameon=False, fontsize=50,
                        handlelength=8, loc="center", title="Relative Humidity", labelspacing=0.55)
    title = leg.get_title()
    title.set_fontsize(50)
    title.set_fontweight("bold")
    title.set_color("black")
    title.set_position((0, 50))
    for ax in axes[len(ORDER) + 1:]:
        ax.axis("off")

    fig.patch.set_alpha(0)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"FigS10.{ext}", dpi=300, facecolor="none")
    plt.close(fig)


if __name__ == "__main__":
    main()
