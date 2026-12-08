"""Figure 6: humidity perturbation of individual sensors and of the collective trajectory.

Inputs: Data/humidity/analysis_ready (per-sensor RH response curves and the condition-level table) and
Data/pure_analytes/Benzene (benzene-only PCA basis).
Panels:
  6A  SGP41 response curves at 10-90% RH (150-750 s).
  6B  humidity series projected into the benzene PC space (standardised timepoint PCA, EMA beta 0.18 x2).
  6B inset  elevation of the midpoint-origin R_max direction above the PC1-PC2 plane vs RH, linear fit.
  6C  per-sensor % deviation from the 10% RH mean (0% and 10% RH excluded).
  6D  RRMSE after LR / RF humidity calibration to the 10% RH baseline, mean over 10 shuffled 80/20 splits.
Outputs: outputs/Fig6/Fig6A.png, Fig6B.png, Fig6B_inset.png, Fig6C.png/.pdf, Fig6D.png/.pdf and CSVs of the
plotted values and metrics.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from sen import humidity as hum
from sen import paths

OUT = paths.output_dir("Fig6")
BLACK = "black"


def _style_2d(ax, tick_width=3, spine_width=3):
    ax.tick_params(axis="both", colors=BLACK, width=tick_width, length=10)
    for spine in ax.spines.values():
        spine.set_linewidth(spine_width)
        spine.set_color(BLACK)


def panel_6a(sensor: str = "SGP41") -> None:
    x, ys = hum.load_sensor_curves(sensor)
    pd.DataFrame({"time_s": x, **{f"{rh}% RH": y for rh, y in zip(hum.HUMIDITIES, ys)}}).to_csv(
        OUT / "Fig6A_curves.csv", index=False)

    fig, ax = plt.subplots(figsize=(16.5, 13.2))
    fig.subplots_adjust(left=0.1, right=0.95, bottom=0.15, top=0.95)
    for rh, y, colour in zip(hum.HUMIDITIES, ys, hum.rh_colours()):
        ax.plot(x, y, color=colour, linewidth=10, label=f"{rh}% RH")
    ax.set_xlabel("Time (s)", color=BLACK, labelpad=20, fontweight="bold")
    ax.set_ylabel("Response (1e-2)", color=BLACK, labelpad=20, fontweight="bold")
    ax.set_xlim(hum.XMIN, hum.XMAX)
    mask = (x >= hum.XMIN) & (x <= hum.XMAX)
    ax.set_ylim(0, np.nanmax(np.column_stack([y[mask] for y in ys])) * 1.15)
    _style_2d(ax, spine_width=2.5)
    # Tick labels in units of 1e-2.
    y0, y1 = ax.get_ylim()
    ticks = np.arange(7) * 1e-2
    ticks = ticks[(ticks >= y0 - 1e-12) & (ticks <= y1 + 1e-12)]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(v * 100):d}" for v in ticks])
    leg = ax.legend(frameon=False, fontsize=50, handlelength=2.5)
    for line in leg.get_lines():
        line.set_linewidth(10)
    fig.patch.set_alpha(0)
    fig.savefig(OUT / "Fig6A.png", dpi=300, facecolor="none")
    plt.close(fig)


def panel_6b(trajs, pca, t) -> pd.DataFrame:
    rows = [pd.DataFrame({"humidity_rh": rh, "time_s": t, "PC1": tr[:, 0], "PC2": tr[:, 1], "PC3": tr[:, 2]})
            for rh, tr in trajs.items()]
    pd.concat(rows).to_csv(OUT / "Fig6B_trajectories.csv", index=False)
    feats = hum.features_table(trajs)
    feats.to_csv(OUT / "Fig6B_features.csv", index=False)
    pd.DataFrame({"PC": ["PC1", "PC2", "PC3"], "explained_variance_pct": pca.explained_variance_ratio_ * 100}).to_csv(
        OUT / "Fig6B_explained_variance.csv", index=False)
    hum.plot_trajectories_3d(trajs, pca, hum.axis_limits(np.vstack(list(trajs.values()))), OUT / "Fig6B.png")
    return feats


def panel_6b_inset(feats: pd.DataFrame) -> None:
    rh = feats["humidity_rh"].to_numpy(float)
    elev = feats["R_max_elev_deg__mid"].to_numpy(float)
    slope, intercept = np.polyfit(rh, elev, 1)
    fit = slope * rh + intercept
    rmse = float(np.sqrt(np.mean((elev - fit) ** 2)))
    r2 = float(1.0 - np.sum((elev - fit) ** 2) / np.sum((elev - elev.mean()) ** 2))
    pd.DataFrame({"humidity_rh": rh, "elevation_deg": elev, "fit_deg": fit}).to_csv(
        OUT / "Fig6B_inset_points.csv", index=False)
    pd.DataFrame([{"slope_deg_per_pctRH": slope, "intercept_deg": intercept, "RMSE_deg": rmse, "R2": r2}]).to_csv(
        OUT / "Fig6B_inset_fit.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 13.2))
    fig.subplots_adjust(left=0.36, right=0.97, bottom=0.15, top=0.95)
    ax.plot(rh, fit, linestyle="--", color="0.2", linewidth=4, zorder=1)
    ax.scatter(rh, elev, c=rh, cmap="Blues", s=600, edgecolors=BLACK, linewidths=1.5, zorder=2)
    ax.text(0.03, 0.985, f"RMSE={rmse:.3f}\nR²={r2:.4f}", transform=ax.transAxes, ha="left", va="top")
    ax.set_xticks([25, 50, 75])
    ax.set_xlabel("RH (%)", color=BLACK, fontweight="bold")
    ax.set_ylabel("Elevation (deg)", color=BLACK, fontweight="bold")
    _style_2d(ax, spine_width=2.5)
    fig.patch.set_alpha(0)
    fig.savefig(OUT / "Fig6B_inset.png", dpi=300, facecolor="none")
    plt.close(fig)


def _finish_bar_box(fig, ax, name: str) -> None:
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", color=BLACK)
    plt.setp(ax.get_yticklabels(), color=BLACK)
    _style_2d(ax)
    ax.grid(False)
    fig.patch.set_alpha(0)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, transparent=True)
    plt.close(fig)


def panel_6c(df: pd.DataFrame) -> None:
    sensors = list(df.columns[1:])
    baseline = df.loc[df["Humidity"] == 0.10, sensors].mean()
    plotted = df[(df["Humidity"] > 0) & ~df["Humidity"].eq(0.10)]
    dev = [((plotted[s] - baseline[s]) / baseline[s] * 100).dropna().values for s in sensors]

    long = plotted[["Humidity"]].copy()
    for s in sensors:
        long[s] = (plotted[s] - baseline[s]) / baseline[s] * 100
    long.to_csv(OUT / "Fig6C_residual_pct.csv", index=False)
    stats = []
    for s, v in zip(sensors, dev):
        v = pd.Series(v)
        q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        beyond = v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)].tolist()  # drawn individually beyond the 1.5 IQR whiskers
        stats.append({"Sensor": s, "Min": v.min(), "Q1": q1, "Median": med, "Q3": q3, "Max": v.max(),
                      "Mean": v.mean(), "IQR": iqr, "Points beyond whiskers": beyond})
    pd.DataFrame(stats).to_csv(OUT / "Fig6C_boxplot_stats.csv", index=False)

    fig, ax = plt.subplots(figsize=(19.8, 13.2))
    box = ax.boxplot(
        dev, tick_labels=sensors, patch_artist=True,
        boxprops=dict(linewidth=2.0, color=BLACK), whiskerprops=dict(linewidth=2.0, color=BLACK),
        capprops=dict(linewidth=2.0, color=BLACK), medianprops=dict(linewidth=2.5, color=BLACK),
        flierprops=dict(markersize=6))
    for patch, colour in zip(box["boxes"], hum.SENSOR_COLOURS):
        patch.set_facecolor(colour)
        patch.set_alpha(1.0)
    ax.set_yticks([-50, 0, 50, 100, 150])
    ax.set_ylabel("Residual (%)", color=BLACK, fontweight="bold")
    ax.axhline(0, color="grey", linewidth=2, linestyle="dashed", zorder=0)
    ax.set_facecolor("white")
    _finish_bar_box(fig, ax, "Fig6C")


def calibration_rrmse(df: pd.DataFrame, sensor: str, model: str, n_scrambles: int = 10) -> np.ndarray:
    """Relative RMSE (%) of the calibrated signal to the 10% RH baseline for each shuffled 80/20 split.

    The model (RH -> signal) is fitted on the training split; the correction baseline - prediction is applied
    to every retained RH condition (0% RH excluded) and the RMSE is taken over all of them.
    """
    df_no_zero = df[df["Humidity"] > 0]
    baseline = df.loc[df["Humidity"] == 0.10, sensor].mean()
    values = []
    for seed in range(n_scrambles):
        shuffled = df_no_zero.sample(frac=1, random_state=seed)
        X, y = shuffled[["Humidity"]].values, shuffled[sensor].values
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=seed)
        reg = LinearRegression() if model == "LR" else RandomForestRegressor(n_estimators=100, random_state=42)
        reg.fit(X_train, y_train)
        y_cal = y + (baseline - reg.predict(X))
        rmse = np.sqrt(mean_squared_error(np.full_like(y_cal, baseline, dtype=float), y_cal))
        values.append(rmse / baseline * 100 if baseline != 0 else np.nan)
    return np.array(values, dtype=float)


def panel_6d(df: pd.DataFrame) -> None:
    df = df.copy()
    df["Humidity"] = df["Humidity"].round(1)
    sensors = hum.SENSORS
    rrmse = {(s, m): calibration_rrmse(df, s, m) for s in sensors for m in ("LR", "RF")}
    pd.DataFrame([{"Sensor": s, "Model": m, "seed": i, "RRMSE_pct": v}
                  for (s, m), vals in rrmse.items() for i, v in enumerate(vals)]).to_csv(
        OUT / "Fig6D_rrmse_per_split.csv", index=False)
    summary = pd.DataFrame({
        "Sensor": sensors,
        "LR Mean RRMSE (%)": [np.nanmean(rrmse[s, "LR"]) for s in sensors],
        "RF Mean RRMSE (%)": [np.nanmean(rrmse[s, "RF"]) for s in sensors],
        "LR Std RRMSE (%)": [np.nanstd(rrmse[s, "LR"], ddof=1) for s in sensors],
        "RF Std RRMSE (%)": [np.nanstd(rrmse[s, "RF"], ddof=1) for s in sensors],
    })
    summary.to_csv(OUT / "Fig6D_rrmse_summary.csv", index=False)

    x = np.arange(len(sensors), dtype=float)
    width = 0.4
    colours = hum.SENSOR_COLOURS
    fig, ax = plt.subplots(figsize=(19.8, 13.2))
    ax.bar(x - width / 2, summary["LR Mean RRMSE (%)"], width=width, color=colours, edgecolor=BLACK,
           linewidth=2, alpha=1.0, label="LR")
    ax.bar(x + width / 2, summary["RF Mean RRMSE (%)"], width=width, color=colours, edgecolor=BLACK,
           linewidth=2, hatch="//", alpha=0.65, label="RF")
    ax.set_ylabel("RRMSE (%)", fontweight="bold", color=BLACK)
    ax.set_xticks(x)
    ax.set_xticklabels(sensors)
    y_top = max((summary["LR Mean RRMSE (%)"] + summary["LR Std RRMSE (%)"]).max(),
                (summary["RF Mean RRMSE (%)"] + summary["RF Std RRMSE (%)"]).max())
    ax.set_ylim(0, float(y_top) * 1.25)
    ax.legend(frameon=False, loc="upper left")
    _finish_bar_box(fig, ax, "Fig6D")


def main() -> None:
    plt.rcParams.update(hum.RC_PARAMS)
    panel_6a()
    trajs, pca, t = hum.humidity_trajectories()
    feats = panel_6b(trajs, pca, t)
    panel_6b_inset(feats)
    table = hum.load_condition_table()
    panel_6c(table)
    panel_6d(table)


if __name__ == "__main__":
    main()
