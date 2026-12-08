"""Shared helpers for the humidity analyses (Fig. 6, Fig. S10, Fig. S11).

Inputs: ``Data/humidity/analysis_ready`` workbooks (per-sensor response curves at 0-90% RH and the
condition-level table) and ``Data/pure_analytes/Benzene`` trials, which define the benzene-only PCA basis
into which the humidity series is projected.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sen import paths

PER_SENSOR_DIR = paths.HUMIDITY_DIR / "analysis_ready" / "per_sensor"
ALL_CURVES_XLSX = paths.HUMIDITY_DIR / "analysis_ready" / "Humidity All Curves Python.xlsx"
BENZENE_DIR = paths.PURE_ANALYTES_DIR / "Benzene"

SENSORS = ["ENS160 R0", "ENS160 R2", "ENS160 R3", "SGP41", "MQ138", "SEN0566", "MiCS5524"]
HUMIDITIES = [10, 20, 30, 40, 50, 60, 70, 80, 90]  # workbook columns 2..10 (0% RH omitted)
XMIN, XMAX = 150, 750  # analysed time window (s)
EXCLUDED_RESPONSE_COLS = ["XBreakout Response (-)", "R_Nox Response (-)", "ENS160 R1 Response (-)"]

RC_PARAMS = {"font.size": 50, "font.family": "Consolas"}
SENSOR_COLOURS = ["tab:red", "tab:orange", "#FFD700", "tab:green", "tab:blue", "tab:purple", "tab:pink"]
EMA_BETA, EMA_PASSES = 0.18, 2
VIEW_ELEV, VIEW_AZIM = 10, 225


def rh_colours() -> list:
    """Blues colour per RH level (lightest = 10% RH), as used for curves and trajectories."""
    cmap = plt.get_cmap("Blues", len(HUMIDITIES) + 2)
    return [cmap(i + 2) for i in range(len(HUMIDITIES))]


# ---------------------------------------------------------------- workbooks
def load_sensor_curves(sensor: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Time axis and the nine 10-90% RH response curves of one sensor."""
    df = pd.read_excel(PER_SENSOR_DIR / f"{sensor} Humidity Python.xlsx")
    x = df.iloc[:, 0].to_numpy()
    return x, [df.iloc[:, i].to_numpy() for i in range(2, 11)]


def load_condition_table() -> pd.DataFrame:
    """Condition-level table: fractional RH ('Humidity') and one response column per sensor."""
    df = pd.read_excel(ALL_CURVES_XLSX)
    df.columns = df.columns.str.strip()
    return df


# ---------------------------------------------------------------- benzene PCA basis
def _response_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "Response" in c and c not in EXCLUDED_RESPONSE_COLS]


def _sensor_of(col: str) -> str:
    return col.replace(" Response (-)", "").strip()


def fit_benzene_pca() -> tuple[list[str], StandardScaler, PCA, int]:
    """Standardise + 3-component PCA fitted on all pooled benzene timepoints.

    Channels are the benzene response columns that have a humidity workbook (matched case-insensitively),
    in benzene CSV column order. Component signs follow the largest-loading-positive convention, which
    places high-RH trajectories toward +PC3. Returns (humidity sensor names, scaler, pca, number of pooled timepoints).
    """
    files = sorted(BENZENE_DIR.glob("*.csv"))
    by_lower = {s.lower(): s for s in SENSORS}
    cols = [c for c in _response_cols(pd.read_csv(files[0], nrows=0)) if _sensor_of(c).lower() in by_lower]
    pooled = []
    for f in files:
        df = pd.read_csv(f)
        if set(cols).issubset(_response_cols(df)):
            clean = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
            if not clean.empty:
                pooled.append(clean.values)
    X = np.vstack(pooled)
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=3, random_state=0).fit(scaler.transform(X))
    # Sign convention: each component points along its largest-magnitude loading (positive).
    rows = np.arange(pca.n_components_)
    signs = np.sign(pca.components_[rows, np.argmax(np.abs(pca.components_), axis=1)])
    pca.components_ *= signs[:, None]
    return [by_lower[_sensor_of(c).lower()] for c in cols], scaler, pca, X.shape[0]


def smooth_traj_ema(traj: np.ndarray, beta: float = EMA_BETA, passes: int = EMA_PASSES) -> np.ndarray:
    """Causal exponential moving average applied ``passes`` times along time."""
    out = traj.copy()
    for _ in range(passes):
        s = np.zeros_like(out)
        s[0] = out[0]
        for t in range(1, len(out)):
            s[t] = s[t - 1] + beta * (out[t] - s[t - 1])
        out = s
    return out


def humidity_trajectories() -> tuple[dict[int, np.ndarray], PCA, np.ndarray]:
    """Project the 150-750 s humidity series into the benzene PC space and smooth them.

    Returns ({RH: (T, 3) trajectory}, fitted PCA, time axis).
    """
    sensors, scaler, pca, _ = fit_benzene_pca()
    x_ref, curves = None, []
    for sensor in sensors:
        x, ys = load_sensor_curves(sensor)
        mask = (x >= XMIN) & (x <= XMAX)
        x_clip, ys = x[mask], [y[mask] for y in ys]
        if x_ref is None:
            x_ref = x_clip
        elif len(x_clip) != len(x_ref) or np.max(np.abs(x_clip - x_ref)) > 1e-9:
            ys = [np.interp(x_ref, x_clip, y) for y in ys]
        curves.append(ys)
    trajs = {}
    for i, rh in enumerate(HUMIDITIES):
        X = np.column_stack([c[i] for c in curves])
        trajs[rh] = smooth_traj_ema(pca.transform(scaler.transform(X)))
    return trajs, pca, x_ref


# ---------------------------------------------------------------- trajectory geometry
def midpoint_origin(traj: np.ndarray) -> np.ndarray:
    return 0.5 * (traj[0] + traj[-1])


def rmax_vector(traj: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Vector from ``origin`` to the trajectory point of maximum distance (R_max direction)."""
    diffs = traj - origin
    return diffs[int(np.argmax(np.linalg.norm(diffs, axis=1)))]


def spherical_angles(v: np.ndarray) -> tuple[float, float]:
    """(azimuth theta in the PC1-PC2 plane from +PC1, elevation phi from the PC1-PC2 plane), degrees."""
    theta = float(np.degrees(np.arctan2(v[1], v[0])))
    phi = float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))))
    return theta, phi


def convex_hull_volume(points: np.ndarray) -> float:
    """3D convex-hull volume (2D hull area of PC1-PC2 if the 3D hull is degenerate)."""
    try:
        vol = float(ConvexHull(points).volume)
        return vol if vol != 0.0 else float(ConvexHull(points[:, :2]).area)
    except Exception:
        try:
            return float(ConvexHull(points[:, :2]).area)
        except Exception:
            return 0.0


def trajectory_features(traj: np.ndarray) -> dict:
    """Rotation-invariant size descriptors and the midpoint-origin R_max orientation."""
    v = rmax_vector(traj, midpoint_origin(traj))
    theta, phi = spherical_angles(v)
    centre = traj.mean(axis=0)
    return {
        "hull_volume": convex_hull_volume(traj),
        "path_length": float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum()),
        "Rg": float(np.sqrt(np.mean(np.sum((traj - centre) ** 2, axis=1)))),
        "R_max__mid": float(np.linalg.norm(v)),
        "R_max_angle_12_deg__mid": theta,
        "R_max_elev_deg__mid": phi,
    }


def features_table(trajs: dict[int, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame([{"humidity_rh": rh, **trajectory_features(trajs[rh])} for rh in HUMIDITIES])


# ---------------------------------------------------------------- Rodrigues elevation alignment
def rodrigues_rotation_matrix(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """R = I cos(a) + (1 - cos(a)) k k^T + [k]_x sin(a) for the unit axis k."""
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    a = np.deg2rad(angle_deg)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) * np.cos(a) + (1.0 - np.cos(a)) * np.outer(k, k) + np.sin(a) * K


def fit_phi_vs_humidity(features: pd.DataFrame) -> tuple[float, float]:
    """Linear fit phi_hat(RH) = a RH + b of the midpoint-origin R_max elevation."""
    a, b = np.polyfit(features["humidity_rh"].to_numpy(float), features["R_max_elev_deg__mid"].to_numpy(float), 1)
    return float(a), float(b)


def align_trajectory(traj: np.ndarray, delta_phi_deg: float) -> dict:
    """Rotate a trajectory about its midpoint origin by -delta_phi around k(theta) = [sin, -cos, 0].

    The axis is perpendicular to the R_max azimuth theta, so only the elevation phi changes.
    """
    origin = midpoint_origin(traj)
    theta_pre, phi_pre = spherical_angles(rmax_vector(traj, origin))
    th = np.deg2rad(theta_pre)
    axis = np.array([np.sin(th), -np.cos(th), 0.0])
    R = rodrigues_rotation_matrix(axis, -delta_phi_deg)
    traj_rot = (traj - origin) @ R.T + origin
    theta_post, phi_post = spherical_angles(rmax_vector(traj_rot, origin))
    return {"traj": traj_rot, "origin": origin, "axis": axis, "R": R, "theta_pre": theta_pre,
            "phi_pre": phi_pre, "theta_post": theta_post, "phi_post": phi_post}


# ---------------------------------------------------------------- 3D trajectory plot
def axis_limits(xyz: np.ndarray, pad_frac: float = 0.04) -> list[tuple[float, float]]:
    """Independent per-axis limits with a pad of ``pad_frac``/2 of each span on both sides."""
    mins, maxs = np.nanmin(xyz, axis=0), np.nanmax(xyz, axis=0)
    pads = 0.5 * (maxs - mins) * pad_frac
    return [(mins[i] - pads[i], maxs[i] + pads[i]) for i in range(3)]


def plot_trajectories_3d(trajs: dict[int, np.ndarray], pca: PCA, limits, out_png: Path) -> None:
    """Orthographic 3D plot of the RH trajectory family (elev 10, azim 225), tick marks hidden."""
    fig = plt.figure(figsize=(16.5, 13.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax.set_position([0.01, 0.01, 1.02, 1.02])
    ax.set_proj_type("ortho")
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_zlim(*limits[2])
    ax.set_box_aspect((1, 1, 1), zoom=1.22)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor((1, 1, 1, 0.0))
    for rh, colour in zip(HUMIDITIES, rh_colours()):
        t = trajs[rh]
        ax.plot(t[:, 0], t[:, 1], t[:, 2], linewidth=8, color=colour, label=f"{rh}% RH")
    evr = pca.explained_variance_ratio_ * 100.0
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}%)", labelpad=8, fontweight="bold")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}%)", labelpad=8, fontweight="bold")
    ax.set_zlabel(f"PC3 ({evr[2]:.1f}%)", labelpad=6, fontweight="bold")
    ax.zaxis.set_rotate_label(False)
    ax.zaxis.label.set_rotation(90)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_fontsize(50 * 1.10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for name in ("x", "y", "z"):
        ax.tick_params(axis=name, which="both", direction="out", width=3, length=0, pad=12)
    ax.grid(False)
    fig.savefig(out_png, dpi=300, transparent=True)
    plt.close(fig)
