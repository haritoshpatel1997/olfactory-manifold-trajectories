"""Shared helpers for the trajectory and concentration-holdout figures (Fig. 4E, Fig. 5, Fig. S4-S7).

Inputs: the 206 pure-analyte trials in ``Data/pure_analytes/{Formaldehyde,Benzene,Toluene}`` (180 time points,
5 s sampling). Provides trial loading, the leave-one-concentration-level-out linear-SVR predictions for S(t)
(eight channels x 180 time points) and z2(t) (two pooled-timepoint PCs x 180 time points), PCA trajectory
leaflets (smoothed mean +/- 1 SD tubes), the geometric trajectory descriptors, and the intermediate-level
Gaussian-process holdout used in Fig. 5E.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from sen import paths

ANALYTES = ("Formaldehyde", "Benzene", "Toluene")
ANALYTE_COLORS = {"Formaldehyde": "#fd7938", "Benzene": "#762EB1", "Toluene": "#24a7a7"}
CHANNELS = [
    "ENS160 R0 Response (-)",
    "ENS160 R2 Response (-)",
    "ENS160 R3 Response (-)",
    "SGP41 Response (-)",
    "MQ138 Response (-)",
    "SEN0566 Response (-)",
    "MICS5524 Response (-)",
    "MICS5914 Response (-)",
]
CONCENTRATION_LEVELS = {
    "Formaldehyde": [0.025, 0.04, 0.07, 0.10, 0.25],
    "Benzene": [0.056, 0.10, 0.25, 0.50, 1.00],
    "Toluene": [0.28, 0.50, 1.00, 2.00, 5.00],
}
N_TIMEPOINTS = 180
SEED = 42
FILENAME_RE = re.compile(r"([a-zA-Z]+)_([0-9.]+)_n(\d+)_s\.csv")
HOLDOUT_REPRESENTATIONS = ("euclid_temporal_svr", "pca2_trajectory_svr")


# ---------------------------------------------------------------- data
def parse_name(name: str) -> tuple[str, float, int]:
    """Analyte, nominal concentration (ppm) and replicate number from a trial file name."""
    gas, conc, rep = FILENAME_RE.match(name).groups()
    return gas.capitalize(), float(conc), int(rep)


def trial_files(analyte: str) -> list[Path]:
    """Trial files of one analyte in file-name order."""
    folder = paths.PURE_ANALYTES_DIR / analyte
    return sorted(p for p in folder.glob("*_s.csv") if FILENAME_RE.match(p.name))


def read_responses(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Numeric response columns of one trial (all ``Response`` columns if ``columns`` is None)."""
    df = pd.read_csv(path)
    cols = columns if columns is not None else [c for c in df.columns if "Response" in c]
    return df[cols].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)


def load_analyte(analyte: str, files: list[Path] | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Trial tensor (N, 180, 8) of the eight analysed channels, concentrations and file names."""
    files = trial_files(analyte) if files is None else files
    X = []
    for path in files:
        x = read_responses(path, CHANNELS).to_numpy(float)
        if len(x) != N_TIMEPOINTS:
            raise ValueError(f"{path.name}: expected {N_TIMEPOINTS} complete rows, found {len(x)}")
        X.append(x)
    y = np.array([parse_name(p.name)[1] for p in files])
    return np.stack(X), y, [p.name for p in files]


def holdout_category(analyte: str, level: float) -> str:
    levels = CONCENTRATION_LEVELS[analyte]
    return "edge-extrapolation" if level in (levels[0], levels[-1]) else "interpolation"


def regression_metrics(true, pred) -> dict:
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    return {
        "rmse_ppm": float(np.sqrt(mean_squared_error(true, pred))),
        "mae_ppm": float(mean_absolute_error(true, pred)),
        "r2": float(r2_score(true, pred)),
    }


# ---------------------------------------------------------------- PCA trajectories
def fit_pooled_pca(X_ts: np.ndarray, n_components: int, seed: int) -> tuple[StandardScaler, PCA]:
    """StandardScaler + PCA fitted on all time points of the given trials pooled together.

    Each component is oriented so that its largest-magnitude loading is positive.
    """
    pooled = X_ts.reshape(-1, X_ts.shape[2])
    scaler = StandardScaler().fit(pooled)
    pca = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(pooled))
    loadings = pca.components_
    pca.components_ = loadings * np.sign(loadings[np.arange(len(loadings)), np.abs(loadings).argmax(axis=1)])[:, None]
    return scaler, pca


def project(trial: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    return pca.transform(scaler.transform(trial))


# ---------------------------------------------------------------- concentration holdout (linear SVR)
def _svr_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(X_train)
    model = SVR(kernel="linear", C=10.0, epsilon=0.01).fit(scaler.transform(X_train), y_train)
    return model.predict(scaler.transform(X_test))


def concentration_holdout() -> pd.DataFrame:
    """Leave-one-concentration-level-out predictions of S(t) and z2(t) linear SVR, one row per held-out trial.

    In each fold the scaler, the two-PC pooled-timepoint PCA (z2 only) and the SVR are fitted on the four
    training concentration levels; every trial of the held-out level is predicted.
    """
    rows = []
    for analyte in ANALYTES:
        X, y, names = load_analyte(analyte)
        for level in CONCENTRATION_LEVELS[analyte]:
            test = np.isclose(y, level)
            train = ~test
            for rep in HOLDOUT_REPRESENTATIONS:
                if rep == "euclid_temporal_svr":
                    feats = X.reshape(len(X), -1)
                else:
                    scaler, pca = fit_pooled_pca(X[train], 2, SEED)
                    feats = np.vstack([project(x, scaler, pca).reshape(-1) for x in X])
                pred = _svr_predict(feats[train], y[train], feats[test])
                for name, t, p in zip(np.array(names)[test], y[test], pred):
                    rows.append({
                        "analyte": analyte, "trial_id": Path(name).stem, "representation": rep,
                        "held_out_level_ppm": level, "holdout_category": holdout_category(analyte, level),
                        "true_ppm": t, "pred_ppm": p,
                    })
    return pd.DataFrame(rows)


def holdout_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    """Pooled, intermediate-level and edge-level metrics per analyte and representation."""
    rows = []
    for (analyte, rep), g in pred.groupby(["analyte", "representation"], sort=False):
        row = {"analyte": analyte, "representation": rep, "n_trials": len(g)}
        row.update({f"pooled_{k}": v for k, v in regression_metrics(g["true_ppm"], g["pred_ppm"]).items()})
        for cat, label in (("interpolation", "intermediate"), ("edge-extrapolation", "edge")):
            s = g[g["holdout_category"] == cat]
            row[f"{label}_rmse_ppm"] = regression_metrics(s["true_ppm"], s["pred_ppm"])["rmse_ppm"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- leaflet plots (Fig. 5D, S6, S7)
LEAFLET_STYLE = {
    "font.family": "Consolas", "font.size": 50, "axes.titlesize": 50, "axes.labelsize": 50,
    "xtick.labelsize": 50, "ytick.labelsize": 50, "legend.fontsize": 50,
}
SMOOTH_BETA, SMOOTH_PASSES = 0.12, 3
ROBUST_Z_MAX, MIN_TRIALS_FOR_ROBUST_MEAN = 3.5, 3
LIGHTEN_MIN, LIGHTEN_MAX = 0.35, 0.00
BAND_TRIM = 3
BAND_ALPHA, MEAN_LINEWIDTH = 0.22, 10


def smooth_ema(traj: np.ndarray, beta: float = SMOOTH_BETA, passes: int = SMOOTH_PASSES) -> np.ndarray:
    """Repeated forward exponential moving average along time."""
    out = traj.copy()
    for _ in range(passes):
        s = np.zeros_like(out)
        s[0] = out[0]
        for t in range(1, len(out)):
            s[t] = s[t - 1] + beta * (out[t] - s[t - 1])
        out = s
    return out


def representative_trials(trajs: np.ndarray, z_max: float = ROBUST_Z_MAX) -> np.ndarray:
    """Trials whose RMS distance to the mean trajectory lies within z_max robust (median-absolute-deviation) z-units.

    These trials define the robust mean trajectory and its band; the trial count is exported with the plotted values.
    """
    d = np.linalg.norm(trajs - trajs.mean(axis=0)[None], axis=2)
    rms = np.sqrt(np.mean(d ** 2, axis=1))
    med = np.median(rms)
    mad = np.median(np.abs(rms - med)) + 1e-12
    return np.abs(0.6745 * (rms - med) / mad) <= z_max


def mean_and_orthogonal_band(trajs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean 2-D trajectory and the +/- 1 SD band measured orthogonal to the mean curve."""
    mu = trajs.mean(axis=0)
    tan = np.zeros_like(mu)
    tan[1:-1] = mu[2:] - mu[:-2]
    tan[0] = mu[1] - mu[0]
    tan[-1] = mu[-1] - mu[-2]
    t_hat = tan / (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12)
    n_hat = np.stack([-t_hat[:, 1], t_hat[:, 0]], axis=1)
    proj = np.sum((trajs - mu[None]) * n_hat[None], axis=2)
    sig = np.std(proj, axis=0, ddof=1) if len(trajs) > 1 else np.zeros(len(mu))
    return mu, mu + sig[:, None] * n_hat, mu - sig[:, None] * n_hat


def concentration_color(base_hex: str, c: float, cmin: float, cmax: float) -> np.ndarray:
    """Analyte colour blended towards white for lower concentrations."""
    u = (c - cmin) / (cmax - cmin) if cmax > cmin else 1.0
    lighten = LIGHTEN_MIN + (LIGHTEN_MAX - LIGHTEN_MIN) * u
    return np.clip((1 - lighten) * np.array(to_rgb(base_hex)) + lighten, 0, 1)


def style_leaflet_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(3)
    ax.tick_params(axis="both", which="both", direction="out", width=3, length=10)


def raise_ticks_and_spines(fig, axes) -> None:
    """Draw ticks and spines above the plotted data."""
    fig.canvas.draw()
    for ax in np.ravel(axes):
        for sp in ax.spines.values():
            sp.set_zorder(10)
        for tline in ax.xaxis.get_ticklines() + ax.yaxis.get_ticklines():
            tline.set_zorder(11)
            tline.set_clip_on(False)


def plot_leaflets(ax, X_ts, y, concentrations, scaler, pca, base_hex, analyte) -> list[dict]:
    """Smoothed robust-mean PCA trajectory with a +/- 1 SD band for each concentration.

    Returns one record per plotted time point (mean trajectory) for export.
    """
    concentrations = np.asarray(concentrations, float)
    cmin, cmax = concentrations.min(), concentrations.max()
    records = []
    for c in concentrations:
        trajs = np.stack([smooth_ema(project(X_ts[i], scaler, pca)) for i in np.where(np.isclose(y, c))[0]])
        if len(trajs) >= MIN_TRIALS_FOR_ROBUST_MEAN:
            keep = representative_trials(trajs)
            trajs_in = trajs[keep] if keep.any() else trajs
        else:
            trajs_in = trajs
        mu, upper, lower = mean_and_orthogonal_band(trajs_in)
        color = concentration_color(base_hex, c, cmin, cmax)
        i0, i1 = BAND_TRIM, len(mu) - BAND_TRIM
        ax.fill(np.concatenate([upper[i0:i1, 0], lower[i0:i1, 0][::-1]]),
                np.concatenate([upper[i0:i1, 1], lower[i0:i1, 1][::-1]]),
                color=color, alpha=BAND_ALPHA, linewidth=0, zorder=1)
        ax.plot(mu[:, 0], mu[:, 1], linewidth=MEAN_LINEWIDTH, color=color, label=f"{c:g} ppm", zorder=2)
        ax.scatter(mu[0, 0], mu[0, 1], s=35, color=color, edgecolor="k", linewidth=0.6, zorder=3)
        ax.scatter(mu[-1, 0], mu[-1, 1], s=60, color=color, edgecolor="k", linewidth=0.8, zorder=3)
        records += [{"analyte": analyte, "concentration_ppm": c, "n_trials": len(trajs),
                     "n_trials_in_mean": len(trajs_in), "time_index": t, "pc1_mean": m[0], "pc2_mean": m[1]}
                    for t, m in enumerate(mu)]
    return records


def label_pc_axes(ax, pca: PCA) -> None:
    pc1, pc2 = 100.0 * pca.explained_variance_ratio_[:2]
    ax.set_xlabel(f"PC1 ({pc1:.1f}%)", labelpad=12, fontweight="bold")
    ax.set_ylabel(f"PC2 ({pc2:.1f}%)", labelpad=12, fontweight="bold")
    ax.grid(False)


def leaflet_row(out_dir: Path, stem: str, select_levels: Callable[[list], list]) -> None:
    """Three-panel leaflet figure (per-analyte pooled-timepoint PCA) for the selected concentration levels."""
    records, variance = [], []
    with plt.rc_context(LEAFLET_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(50, 15))
        fig.subplots_adjust(left=0.06, right=0.995, bottom=0.16, top=0.90, wspace=0.25, hspace=0.20)
        for j, (ax, analyte) in enumerate(zip(axes, ANALYTES)):
            style_leaflet_axes(ax)
            X, y, _ = load_analyte(analyte)
            scaler, pca = fit_pooled_pca(X, 2, SEED + j)
            levels = select_levels(CONCENTRATION_LEVELS[analyte])
            records += plot_leaflets(ax, X, y, levels, scaler, pca, ANALYTE_COLORS[analyte], analyte)
            label_pc_axes(ax, pca)
            variance.append({"analyte": analyte, "pc1_variance_pct": 100 * pca.explained_variance_ratio_[0],
                             "pc2_variance_pct": 100 * pca.explained_variance_ratio_[1]})
        raise_ticks_and_spines(fig, axes)
        fig.savefig(out_dir / f"{stem}.png", dpi=300, transparent=True)
        plt.close(fig)
    pd.DataFrame(records).to_csv(out_dir / f"{stem}_mean_trajectories.csv", index=False)
    pd.DataFrame(variance).to_csv(out_dir / f"{stem}_pca_variance.csv", index=False)


# ---------------------------------------------------------------- geometric descriptors
DESCRIPTOR_NAMES = ["hull_volume", "path_length", "straightness", "R_max", "r_minor",
                    "Rg", "v_mean", "v_max", "kappa_mean", "anisotropy"]


def _hull_volume(points: np.ndarray) -> float:
    """3-D convex-hull volume (2-D hull area of the first two axes if the 3-D hull is degenerate)."""
    try:
        vol = float(ConvexHull(points).volume)
        return vol if vol != 0.0 else float(ConvexHull(points[:, :2]).area)
    except Exception:
        try:
            return float(ConvexHull(points[:, :2]).area)
        except Exception:
            return 0.0


def trajectory_descriptors(traj: np.ndarray) -> dict:
    """Ten geometric descriptors of a 3-D PCA trajectory (Fig. S5)."""
    steps = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    length = float(steps.sum())
    disp = traj - traj[0]
    dists = np.linalg.norm(disp, axis=1)
    radial = disp[int(np.argmax(dists))]
    norm_rad = np.linalg.norm(radial)
    r_minor = (float(np.max(np.linalg.norm(np.cross(disp, radial), axis=1) / (norm_rad + 1e-12)))
               if norm_rad > 0 else 0.0)
    r1 = np.gradient(traj, 1.0, axis=0)
    r2 = np.gradient(r1, 1.0, axis=0)
    kappa = np.linalg.norm(np.cross(r1, r2), axis=1) / (np.linalg.norm(r1, axis=1) ** 3 + 1e-12)
    eig = np.sort(np.linalg.eigvalsh(np.cov(traj - traj.mean(axis=0), rowvar=False)))[::-1]
    return {
        "hull_volume": _hull_volume(traj),
        "path_length": length,
        "straightness": float(np.linalg.norm(traj[-1] - traj[0]) / length) if length else 0.0,
        "R_max": float(dists.max()),
        "r_minor": r_minor,
        "Rg": float(np.sqrt(np.mean(np.sum((traj - traj.mean(axis=0)) ** 2, axis=1)))),
        "v_mean": float(steps.mean()),
        "v_max": float(steps.max()),
        "kappa_mean": float(np.mean(np.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0))),
        "anisotropy": float(np.sqrt(eig[1] / eig[0])) if eig[0] > 0 and eig[1] > 0 else 0.0,
    }


def trial_shape_descriptors(trial: np.ndarray) -> np.ndarray:
    """Ten descriptors of the trial's own 3-PC trajectory (Fig. 5E): PC variances, hull volume, spread,
    mean/max/SD step length, anisotropy and path length."""
    pca = PCA(n_components=3)
    traj = pca.fit_transform(trial)
    try:
        hull = ConvexHull(traj).volume
    except Exception:
        hull = 0.0
    spread = np.sqrt(np.mean(np.sum((traj - traj.mean(axis=0)) ** 2, axis=1)))
    steps = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    eig = np.sort(np.linalg.eigvalsh(np.cov(traj.T)))[::-1]
    return np.array([*pca.explained_variance_[:3], hull, spread, steps.mean(), steps.max(), steps.std(),
                     np.sqrt(eig[1] / (eig[0] + 1e-10)), steps.sum()], dtype=float)


# ---------------------------------------------------------------- Gaussian-process intermediate holdout (Fig. 5E)
def _gpr_fit_predict(X_train, y_train, X_test, kernel_factory, alpha, n_restarts) -> np.ndarray:
    """Feature standardisation and min-max target scaling fitted on the training trials, then GPR."""
    scaler = StandardScaler().fit(X_train)
    lo, span = y_train.min(), y_train.max() - y_train.min() + 1e-10
    model = GaussianProcessRegressor(kernel=kernel_factory(), alpha=alpha, random_state=SEED,
                                     n_restarts_optimizer=n_restarts, normalize_y=True)
    model.fit(scaler.transform(X_train), (y_train - lo) / span)
    return model.predict(scaler.transform(X_test)) * span + lo


def gpr_intermediate_holdout(features: np.ndarray, y: np.ndarray, analyte: str, kernel_factory,
                             alphas: list[float], n_restarts: int) -> pd.DataFrame:
    """Hold out each intermediate concentration level in turn; the GPR noise level ``alpha`` is chosen by
    leave-one-level-out RMSE over the training levels only."""
    rows = []
    for level in CONCENTRATION_LEVELS[analyte][1:-1]:
        test = np.abs(y - level) < 1e-6
        Xtr, ytr = features[~test], y[~test]
        best_alpha, best_rmse = None, np.inf
        for alpha in alphas:
            inner = []
            for inner_level in np.unique(ytr):
                itest = np.abs(ytr - inner_level) < 1e-6
                pred = _gpr_fit_predict(Xtr[~itest], ytr[~itest], Xtr[itest], kernel_factory, alpha, n_restarts)
                inner.append(np.sqrt(mean_squared_error(ytr[itest], pred)))
            if np.mean(inner) < best_rmse:
                best_alpha, best_rmse = alpha, np.mean(inner)
        pred = _gpr_fit_predict(Xtr, ytr, features[test], kernel_factory, best_alpha, n_restarts)
        rows += [{"analyte": analyte, "held_out_level_ppm": level, "true_ppm": t, "pred_ppm": p,
                  "selected_alpha": best_alpha} for t, p in zip(y[test], pred)]
    return pd.DataFrame(rows)
