"""Fig. S2: log-log response scaling of the seven channels for the fixed-composition BTEX series.

Inputs: ``Data/calibration/dilution_series/BTEX/btex_{conc}_n{1,2}.csv``.
Method: identical to Fig. 3 (Smax of the replicate-mean response, baseline-SD error bars, power-law
fit drawn from its intersection with the 3σ baseline-noise level), with the channel legend in the panel.
Outputs (``outputs/FigS2``): ``FigS2.png``/``.pdf`` (16.5 × 11 in, 300 dpi) and ``FigS2_scaling.csv``.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sen import paths
from sen.calibration import SCALING_STYLE, save, scaling_figure


def main() -> None:
    out = paths.output_dir("FigS2")
    with plt.rc_context(SCALING_STYLE):
        fig, fit, _ = scaling_figure("btex", with_legend=True)
        save(fig, out / "FigS2")
        plt.close(fig)
    fit.to_frame().to_csv(out / "FigS2_scaling.csv", index=False)


if __name__ == "__main__":
    main()
