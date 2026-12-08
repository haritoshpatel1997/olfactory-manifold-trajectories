"""Calibration analysis shared by Fig. 2, Fig. 3, Fig. S1, Fig. S2 and Table S1.

Two input families from ``Data/calibration``:

* ``per_sensor_cycles/{sensor} {Analyte} LOD Python.xlsx``: per-channel response curves
  (columns ``C<k> Signal``; one group per concentration, two replicate cycles each).
  Used for the dynamic response plots and for τr, τf and SNR.
* ``dilution_series/{Analyte}/{analyte}_{conc}_n{1,2}.csv``: raw channel resistances of
  the dilution series. Used for the log-log response scaling (β, R², 3σ estimate).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from sen import paths

ANALYTES = ["formaldehyde", "benzene", "toluene", "btex"]

# Nominal delivered concentrations (ppm) of the calibration series, in cycle order.
CONCENTRATIONS = {
    "formaldehyde": [0.025, 0.04, 0.1, 0.25, 0.5],
    "benzene": [0.056, 0.1, 0.5, 1, 2, 5, 10],
    "toluene": [0.28, 0.5, 1, 2, 5, 10],
    "btex": [0.056, 0.1, 0.25, 0.5, 1, 2],
}

# Analyte and sensor spellings used in the data file names.
ANALYTE_FILE_LABEL = {"formaldehyde": "Formaldehyde", "benzene": "Benzene", "toluene": "Toluene", "btex": "BTEX"}
SENSOR_FILE_LABEL = {"MiCS5524": "MICS5524"}

# Channels of the dilution-series exports (column positions 0-12) and the channels
# retained for the scaling analysis, in plotting order.
DILUTION_COLUMNS = slice(0, 13)
DILUTION_DROPPED = [1, 5, 6, 7, 8, 9]  # R1, R_Nox, CO2, T, RH, MQ135
SCALING_SENSORS = ["ENS160 R0", "ENS160 R2", "ENS160 R3", "SGP41", "MQ138", "SEN0566", "MiCS5524"]
SCALING_COLOURS = ["tab:red", "tab:orange", "tab:olive", "tab:green", "tab:cyan", "tab:blue", "tab:purple"]

# OSHA-relevant exposure thresholds (ppm) marked in the scaling plots.
THRESHOLDS_PPM = {"benzene": 1.0, "toluene": 10.0, "formaldehyde": 0.5, "btex": 1.0}

# Sample indices (5 s sampling) defining the analysis windows.
BASELINE_ROWS = slice(15, 27)   # 75-135 s, baseline noise window
EXPOSURE_START = 36             # 180 s, analyte switched on
RECOVERY_START = 60             # 300 s, analyte switched off
SMAX_ROWS = slice(25, 100)      # window searched for the maximum response


# --------------------------------------------------------------------------- per-sensor cycles

def concentration_label(analyte: str, conc: float) -> str:
    """Legend label: formaldehyde in ppb, the other analytes in ppm."""
    if analyte == "formaldehyde":
        return f"{round(conc * 1000)} ppb"
    return f"{conc} ppm"


def load_cycles(sensor: str, analyte: str):
    """Return time (s) and the replicate mean and standard deviation per concentration group."""
    name = f"{SENSOR_FILE_LABEL.get(sensor, sensor)} {ANALYTE_FILE_LABEL[analyte]} LOD Python.xlsx"
    df = pd.read_excel(paths.CALIBRATION_DIR / "per_sensor_cycles" / name)
    time = df["Time (s)"].to_numpy()
    groups = defaultdict(list)
    for col in df.columns:
        if isinstance(col, str) and "Signal" in col:
            groups[col.split()[0]].append(col)
    avg = pd.DataFrame({key: df[cols].mean(axis=1) for key, cols in groups.items()})
    std = pd.DataFrame({key: df[cols].std(axis=1) for key, cols in groups.items()})
    return time, avg, std


def response_dynamics(time: np.ndarray, curve: pd.Series) -> dict:
    """Rise/fall time constants and SNR of one mean response curve.

    τr: time from exposure onset (180 s) to the first sample after onset reaching 63.2 % of the
    baseline-to-maximum excursion (baseline = mean of the first 10 samples).
    τf: time from exposure end (300 s) to the first sample at or below 36.8 % of that excursion.
    SNR: maximum response divided by three times the standard deviation in the 75-135 s window.
    """
    max_val = curve.max()
    baseline = curve.iloc[:10].mean()
    rise_target = baseline + 0.632 * (max_val - baseline)
    fall_target = baseline + 0.368 * (max_val - baseline)
    values = curve.to_numpy()
    rise = [j for j in range(EXPOSURE_START + 1, len(values)) if values[j] >= rise_target]
    fall = [j for j in range(RECOVERY_START, len(values)) if values[j] <= fall_target]
    noise = 3 * np.std(curve.iloc[BASELINE_ROWS], ddof=1)
    return {
        "max_response": max_val,
        "time_of_max_s": time[curve.idxmax()],
        "tau_rise_s": time[rise[0]] - time[EXPOSURE_START] if rise else np.nan,
        "tau_fall_s": time[fall[0]] - time[RECOVERY_START] if fall else np.nan,
        "noise_3sigma": noise,
        "snr": max_val / noise if noise > 0 else np.nan,
    }


# Y-axis tick positions (in data units) and the multiplier shown in the axis label.
DYNAMIC_YTICKS = {
    ("ENS160 R0", "formaldehyde"): ([0, 2, 4, 6, 8], 1e-1),
    ("ENS160 R0", "benzene"): ([0, 2, 4, 6, 8], 1e-1),
    ("ENS160 R0", "toluene"): ([0, 2, 4, 6, 8], 1e-1),
    ("ENS160 R0", "btex"): ([0, 3, 6, 9, 12], 1e-1),
    ("ENS160 R2", "formaldehyde"): ([0, 2, 4, 6, 8], 1e-1),
    ("ENS160 R2", "benzene"): ([0, 5, 10, 15], 1e-1),
    ("ENS160 R2", "toluene"): ([0, 5, 10, 15, 20, 25, 30], 1e-1),
    ("ENS160 R2", "btex"): ([0, 5, 10, 15, 20], 1e-1),
    ("ENS160 R3", "formaldehyde"): ([0, 2, 4, 6, 8, 10], 1e-1),
    ("ENS160 R3", "benzene"): ([0, 1, 2, 3, 4], 1),
    ("ENS160 R3", "toluene"): ([0, 1, 2, 3], 1),
    ("ENS160 R3", "btex"): ([0, 1, 2, 3], 1),
    ("SGP41", "formaldehyde"): ([0, 1, 2, 3, 4, 5, 6], 1e-2),
    ("SGP41", "benzene"): ([0, 3, 6, 9, 12], 1e-2),
    ("SGP41", "toluene"): ([0, 5, 10, 15, 20], 1e-2),
    ("SGP41", "btex"): ([0, 5, 10, 15], 1e-2),
    ("MQ138", "formaldehyde"): ([0, 5, 10, 15, 20, 25], 1e-2),
    ("MQ138", "benzene"): ([0, 10, 20, 30, 40], 1e-2),
    ("MQ138", "toluene"): ([0, 5, 10, 15, 20, 25], 1e-2),
    ("MQ138", "btex"): ([0, 10, 20, 30, 40], 1e-2),
    ("SEN0566", "formaldehyde"): ([0, 2, 4, 6, 8, 10], 1e-2),
    ("SEN0566", "benzene"): ([0, 5, 10, 15], 1e-2),
    ("SEN0566", "toluene"): ([0, 3, 6, 9, 12], 1e-2),
    ("SEN0566", "btex"): ([0, 5, 10, 15], 1e-2),
}
# The top tick label is padded with a space in these panels (keeps the label column aligned).
PADDED_TOP_TICK = {("SGP41", "formaldehyde"), ("ENS160 R3", "benzene"), ("ENS160 R3", "toluene"), ("ENS160 R3", "btex")}


def dynamic_ylabel(sensor: str, analyte: str) -> str:
    if sensor in ("SGP41", "MQ138", "SEN0566"):
        return "Response (1e-2)"
    if sensor in ("ENS160 R0", "ENS160 R2") or (sensor == "ENS160 R3" and analyte == "formaldehyde"):
        return "Response (1e-1)"
    return "Response (-)"


def plot_dynamic_panel(ax, sensor: str, analyte: str, line_width: float, tick_width: float,
                       tick_length: float, legend_fontsize=None) -> pd.DataFrame:
    """Draw mean ± SD response curves of one sensor/analyte; return the plotted values."""
    time, avg, std = load_cycles(sensor, analyte)
    concs = CONCENTRATIONS[analyte]
    cmap = plt.get_cmap("rainbow", len(concs))
    handles = []
    for i, key in enumerate(avg.columns):
        mean = avg[key].astype(float).to_numpy()
        sd = std[key].astype(float).to_numpy()
        (line,) = ax.plot(time, mean, label=concentration_label(analyte, concs[i]), color=cmap(i), linewidth=line_width)
        ax.fill_between(time, mean - sd, mean + sd, alpha=0.3, color=cmap(i))
        handles.append(line)
    ax.set_xlabel("Time (s)", color="black", fontweight="bold")
    ax.set_ylabel(dynamic_ylabel(sensor, analyte), color="black", fontweight="bold")
    ax.legend(handles=handles[::-1], frameon=False, fontsize=legend_fontsize)
    ax.set_xlim([0, 890])
    y_upper = np.nanmax((avg + std).to_numpy()) * 1.15
    if sensor == "SGP41" and analyte == "benzene":
        y_upper = max(y_upper, 0.12)
    ax.set_ylim([0, y_upper])
    if (sensor, analyte) in DYNAMIC_YTICKS:
        ticks, scale = DYNAMIC_YTICKS[(sensor, analyte)]
        labels = [str(t) for t in ticks]
        if (sensor, analyte) in PADDED_TOP_TICK:
            labels[-1] = " " + labels[-1]
        ax.set_yticks(np.array(ticks) * scale)
        ax.set_yticklabels(labels)
    ax.tick_params(axis="both", which="major", width=tick_width, length=tick_length, colors="black")
    for spine in ax.spines.values():
        spine.set_linewidth(tick_width)
        spine.set_color("black")
    ax.set_facecolor("white")
    ax.patch.set_alpha(1.0)

    table = {"time_s": time}
    for i, key in enumerate(avg.columns):
        table[f"mean_{concs[i]:g}ppm"] = avg[key].to_numpy()
        table[f"sd_{concs[i]:g}ppm"] = std[key].to_numpy()
    return pd.DataFrame(table)


def dynamics_table(sensors, analytes) -> pd.DataFrame:
    """τr, τf, maximum response and SNR for every sensor × analyte × concentration."""
    rows = []
    for sensor in sensors:
        for analyte in analytes:
            time, avg, _ = load_cycles(sensor, analyte)
            for i, key in enumerate(avg.columns):
                rows.append({"sensor": sensor, "analyte": analyte, "concentration_ppm": CONCENTRATIONS[analyte][i],
                             **response_dynamics(time, avg[key])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- dilution series

def load_dilution_trial(analyte: str, conc: float, replicate: int) -> np.ndarray:
    """Normalised response 1/(R/R_baseline) - 1 of the seven scaling channels (rows = samples)."""
    path = paths.CALIBRATION_DIR / "dilution_series" / ANALYTE_FILE_LABEL[analyte] / f"{analyte}_{conc}_n{replicate}.csv"
    matrix = pd.read_csv(path, header=None).iloc[1:180, DILUTION_COLUMNS].to_numpy()
    matrix = np.delete(matrix, DILUTION_DROPPED, axis=1).astype(float)
    baseline = np.median(matrix[BASELINE_ROWS, :], axis=0)
    return (1 / (matrix / baseline)) - 1


@dataclass
class ScalingFit:
    analyte: str
    concentrations: np.ndarray   # ppm
    smax: np.ndarray             # (n_conc, n_sensor) maximum of the replicate-mean response
    baseline_sd: np.ndarray      # (n_conc, n_sensor) SD of the pooled baseline windows
    noise_3sigma: np.ndarray     # (n_sensor,) three times the mean baseline SD
    slope: np.ndarray            # β, log-log slope
    intercept: np.ndarray        # log10 prefactor
    r2: np.ndarray
    lod_ppm: np.ndarray          # concentration where the fit reaches the 3σ level (NaN if undefined)

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for j, sensor in enumerate(SCALING_SENSORS):
            for i, conc in enumerate(self.concentrations):
                rows.append({"analyte": self.analyte, "sensor": sensor, "concentration_ppm": conc,
                             "smax": self.smax[i, j], "baseline_sd": self.baseline_sd[i, j],
                             "noise_3sigma": self.noise_3sigma[j], "slope": self.slope[j],
                             "log10_intercept": self.intercept[j], "r2": self.r2[j],
                             "sigma3_estimate_ppm": self.lod_ppm[j]})
        return pd.DataFrame(rows)


def scaling_fit(analyte: str) -> ScalingFit:
    """Log-log power-law fit of Smax versus concentration and the 3σ concentration estimate."""
    concs = CONCENTRATIONS[analyte]
    smax, baseline_sd = [], []
    for conc in concs:
        run1 = load_dilution_trial(analyte, conc, 1)
        run2 = load_dilution_trial(analyte, conc, 2)
        smax.append(np.max(((run1 + run2) / 2)[SMAX_ROWS, :], axis=0))
        baseline_sd.append(np.std(np.vstack([run1[BASELINE_ROWS, :], run2[BASELINE_ROWS, :]]), axis=0, ddof=1))
    smax, baseline_sd = np.array(smax), np.array(baseline_sd)
    noise = np.array([3 * np.mean(baseline_sd[:, j]) for j in range(len(SCALING_SENSORS))])

    x = np.array(concs)
    logx = np.log10(x)
    sxx = sum((lx - np.mean(logx)) ** 2 for lx in logx)
    slope, intercept, r2 = (np.zeros(len(SCALING_SENSORS)) for _ in range(3))
    for j in range(len(SCALING_SENSORS)):
        logy = np.log10(smax[:, j])
        sxy = sum((logx[k] - np.mean(logx)) * (logy[k] - np.mean(logy)) for k in range(len(concs)))
        slope[j] = sxy / sxx
        intercept[j] = np.mean(logy) - slope[j] * np.mean(logx)
        pred = intercept[j] + slope[j] * logx
        r2[j] = 1 - np.sum((logy - pred) ** 2) / np.sum((logy - np.mean(logy)) ** 2)

    defined = (noise < smax.max(axis=0)) & (slope > 0)
    with np.errstate(invalid="ignore"):
        lod = np.where(defined, (noise / 10 ** intercept) ** (1 / slope), np.nan)
    return ScalingFit(analyte, x, smax, baseline_sd, noise, slope, intercept, r2, lod)


def plot_scaling(ax, fit: ScalingFit) -> list:
    """Draw Smax ± baseline SD, the 3σ level and the power-law fit; return legend handles."""
    threshold = THRESHOLDS_PPM[fit.analyte]
    label = f"{int(threshold * 1000)} ppb" if threshold < 1 else f"{threshold:.0f} ppm"
    ax.axvline(x=threshold, color="silver", linestyle="--", linewidth=3)
    ax.text(threshold * 1.1, 0.01, label, transform=ax.get_xaxis_transform(), rotation=90,
            va="bottom", ha="left", fontsize=40, color="black")

    handles = []
    for j, sensor in enumerate(SCALING_SENSORS):
        colour = SCALING_COLOURS[j]
        ax.errorbar(fit.concentrations, fit.smax[:, j], yerr=fit.baseline_sd[:, j], linestyle="", ecolor=colour,
                    capsize=20, elinewidth=3.0, capthick=3.0)
        ax.plot(fit.concentrations, fit.smax[:, j], linestyle="", color=colour, marker="o", markersize=15, markeredgewidth=0.0)
        handles.append(Line2D([0], [0], linestyle="", marker="o", markersize=20, markerfacecolor=colour,
                              markeredgecolor=colour, markeredgewidth=0.0, label=sensor))
        if np.isnan(fit.lod_ppm[j]):
            x_vals = np.linspace(0.001, 1000, 1000)
            ax.plot(x_vals, np.full_like(x_vals, fit.noise_3sigma[j]), linestyle="-", color=colour, linewidth=3)
        else:
            x_noise = np.linspace(0.001, fit.lod_ppm[j], 1000)
            x_fit = np.linspace(fit.lod_ppm[j], 1000, 1000)
            ax.plot(x_noise, np.full_like(x_noise, fit.noise_3sigma[j]), linestyle="-", color=colour, linewidth=3)
            ax.plot(x_fit, (10 ** fit.intercept[j]) * (x_fit ** fit.slope[j]), linestyle="-", color=colour, linewidth=3)

    ax.set_xlabel("Concentration (ppm)", color="black", fontweight="bold")
    ax.set_ylabel("Response (-)", color="black", fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim([0.001, 100])
    ax.tick_params(axis="both", which="major", width=3, length=10, colors="black")
    for spine in ax.spines.values():
        spine.set_linewidth(3)
        spine.set_color("black")
    ax.set_facecolor("white")
    ax.patch.set_alpha(1.0)
    return handles


SCALING_STYLE = {"font.size": 50, "font.family": "Consolas"}


def scaling_figure(analyte: str, with_legend: bool):
    """Fig. 3 / Fig. S2 panel (16.5 × 11 in, fixed margins); returns (figure, fit, legend handles)."""
    fit = scaling_fit(analyte)
    fig, ax = plt.subplots(figsize=(16.5, 11))
    handles = plot_scaling(ax, fit)
    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.18, top=0.98)
    if with_legend:
        ax.legend(handles=handles, loc="upper left", ncol=3, frameon=False, handletextpad=-0.2, columnspacing=1,
                  bbox_to_anchor=(0.00001, 0.99999), fontsize=SCALING_STYLE["font.size"] * 0.80)
    return fig, fit, handles


def scaling_legend_figure(handles):
    """Stand-alone one-row legend of the seven channels (49.5 × 2 in)."""
    fig, ax = plt.subplots(figsize=(49.5, 2))
    ax.axis("off")
    fig.patch.set_alpha(0)
    ax.legend(handles=handles, loc="center", ncol=7, frameon=False, handletextpad=0, columnspacing=1.2, markerscale=1.0)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.05, top=0.95)
    return fig


def save(fig, path_stem, formats=("png", "pdf"), dpi=300, **kwargs) -> None:
    """Save a figure as ``<stem>.<fmt>`` for each format (transparent outside the axes)."""
    kwargs.setdefault("transparent", False)
    kwargs.setdefault("facecolor", "none")
    for fmt in formats:
        fig.savefig(f"{path_stem}.{fmt}", dpi=dpi, format=fmt, **kwargs)
