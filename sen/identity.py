"""Shared helpers for the pure-analyte identity analyses.

Used by Fig. 4 (panels A-D), Figs. S3, S8 and S16 and the identity-hierarchy table. Inputs are the 206 complete
trials in ``Data/pure_analytes/{Benzene,Formaldehyde,Toluene}/<analyte>_<ppm>_n<replicate>_s.csv`` (180 samples at
5 s spacing per trial). Trials are loaded analyte by analyte (Benzene, Formaldehyde, Toluene) in file-name order,
which fixes the trial indices used by the repeated stratified folds. Every predictive analysis keeps complete trials
intact and fits scaling, PCA and the classifier on the outer-training trials only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from sen import paths

ANALYTES = ["Benzene", "Formaldehyde", "Toluene"]
CLASS_ORDER = ["Formaldehyde", "Benzene", "Toluene"]
CLASS_LETTERS = {"Formaldehyde": "F", "Benzene": "B", "Toluene": "T"}
ANALYTE_COLORS = {"Formaldehyde": "#fd7938", "Benzene": "#762EB1", "Toluene": "#24a7a7"}
MATCHED_LEVELS = {"Benzene": 0.25, "Formaldehyde": 0.25, "Toluene": 0.28}

IDENTITY_CHANNELS = [
    "ENS160 R0 Response (-)",
    "ENS160 R2 Response (-)",
    "ENS160 R3 Response (-)",
    "SGP41 Response (-)",
    "MQ138 Response (-)",
    "MICS5524 Response (-)",
]
N_TIMEPOINTS = 180
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3


@dataclass(frozen=True)
class Trial:
    trial_id: str
    analyte: str
    concentration_ppm: float
    replicate: int
    data: pd.DataFrame  # selected response channels, one row per sample
    relative_time_s: pd.Series  # "Relative time (s)" column, or the sample index when the file has none


def parse_trial_name(stem: str) -> tuple[str, float, int]:
    """``benzene_0.25_n3_s`` -> ("Benzene", 0.25, 3)."""
    analyte, concentration, replicate = stem.split("_")[:3]
    return analyte.capitalize(), float(concentration), int(replicate.lstrip("n"))


def load_trials(channels: list[str] = IDENTITY_CHANNELS) -> list[Trial]:
    """Load all complete trials (Benzene, Formaldehyde, Toluene; file-name order within each analyte)."""
    trials = []
    for analyte in ANALYTES:
        for path in sorted((paths.PURE_ANALYTES_DIR / analyte).glob("*.csv")):
            name, concentration, replicate = parse_trial_name(path.stem)
            raw = pd.read_csv(path)
            data = (
                raw[channels].apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
            )
            if len(data) != N_TIMEPOINTS:
                raise ValueError(f"Expected {N_TIMEPOINTS} samples in {path.name}, found {len(data)}")
            if "Relative time (s)" in raw.columns:
                rel_time = pd.to_numeric(raw["Relative time (s)"], errors="coerce").reset_index(drop=True)
            else:
                rel_time = pd.Series(np.arange(len(raw)), dtype=float)
            trials.append(Trial(path.stem, name, concentration, replicate, data, rel_time))
    return trials


def trial_matrix(trials: list[Trial], channels: list[str] | None = None) -> np.ndarray:
    """(n_trials, n_samples, n_channels) array."""
    return np.stack([(t.data if channels is None else t.data[channels]).to_numpy(dtype=float) for t in trials])


def flatten(trials: list[Trial], channels: list[str] | None = None) -> np.ndarray:
    """One row per trial: the sample-major flattened channel trajectories."""
    return trial_matrix(trials, channels).reshape(len(trials), -1)


def repeated_folds(labels: np.ndarray) -> list[dict]:
    """RepeatedStratifiedKFold(5 x 3, random_state=42) over complete trials."""
    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    return [
        {"split": i, "repeat": (i - 1) // N_SPLITS + 1, "fold": (i - 1) % N_SPLITS + 1,
         "train_idx": np.asarray(train, dtype=int), "test_idx": np.asarray(test, dtype=int)}
        for i, (train, test) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1)
    ]


def random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1)


def classification_scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


# A featurizer maps (trials, train_idx, test_idx) to (X_train, X_test, fold-level descriptors).
Featurizer = Callable[[list, np.ndarray, np.ndarray], tuple]


def cross_validate(trials: list[Trial], featurize: Featurizer, representation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random-forest analyte classification over the repeated stratified complete-trial folds.

    Returns fold-level metrics and one prediction row per held-out trial and repeat.
    """
    labels = np.array([t.analyte for t in trials], dtype=object)
    fold_rows, pred_rows = [], []
    for f in repeated_folds(labels):
        X_train, X_test, extra = featurize(trials, f["train_idx"], f["test_idx"])
        clf = random_forest().fit(X_train, labels[f["train_idx"]])
        y_pred = clf.predict(X_test)
        fold_rows.append({
            "representation": representation, "repeat": f["repeat"], "fold": f["fold"],
            "n_train": len(f["train_idx"]), "n_test": len(f["test_idx"]), "n_features": X_train.shape[1],
            **classification_scores(labels[f["test_idx"]], y_pred), **extra,
        })
        for idx, pred in zip(f["test_idx"], y_pred):
            t = trials[idx]
            pred_rows.append({
                "representation": representation, "repeat": f["repeat"], "fold": f["fold"],
                "trial_id": t.trial_id, "concentration_ppm": t.concentration_ppm,
                "actual_analyte": t.analyte, "predicted_analyte": pred, "correct": bool(pred == t.analyte),
            })
    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows)


def confusion_counts(pred_df: pd.DataFrame) -> pd.DataFrame:
    cm = confusion_matrix(pred_df["actual_analyte"], pred_df["predicted_analyte"], labels=CLASS_ORDER)
    return pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER)


def summarize(fold_df: pd.DataFrame, ddof: int = 1) -> dict[str, float]:
    """Mean and SD across outer folds for each classification metric."""
    out = {}
    for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
        if metric in fold_df:
            out[f"{metric}_mean"] = float(fold_df[metric].mean())
            out[f"{metric}_sd"] = float(fold_df[metric].std(ddof=ddof))
    return out


# --- Representations -------------------------------------------------------------------------------------------

def full_trace_features(trials, train_idx, test_idx):
    """S(t): six channels x 180 samples per trial, standardized with training-fold statistics."""
    X_train = flatten([trials[i] for i in train_idx])
    X_test = flatten([trials[i] for i in test_idx])
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), {}


def fit_trajectory_basis(trials, train_idx, n_components: int) -> tuple[StandardScaler, PCA]:
    """Scaler and common PCA basis fitted to all time points of the training trials."""
    pool = np.vstack([trials[i].data.to_numpy(dtype=float) for i in train_idx])
    scaler = StandardScaler().fit(pool)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(scaler.transform(pool))
    return scaler, pca


def project(trial: Trial, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    """Ordered PC-space trajectory z_k(t) of one trial, shape (180, k)."""
    return pca.transform(scaler.transform(trial.data.to_numpy(dtype=float)))


def pc_trajectory_features(trials, train_idx, test_idx):
    """z2(t): the 180 x 2 trajectory in the training-fitted PC space, flattened per trial."""
    scaler, pca = fit_trajectory_basis(trials, train_idx, n_components=2)
    X = [np.stack([project(trials[i], scaler, pca).reshape(-1) for i in idx]) for idx in (train_idx, test_idx)]
    return X[0], X[1], {"explained_variance": float(pca.explained_variance_ratio_.sum())}


def geometry_features(trials, train_idx, test_idx):
    """g_k: ten geometric/kinematic descriptors of the training-fitted three-PC trajectory z3(t)."""
    scaler, pca = fit_trajectory_basis(trials, train_idx, n_components=3)
    X = [np.stack([trajectory_descriptors(project(trials[i], scaler, pca)) for i in idx]) for idx in (train_idx, test_idx)]
    return X[0], X[1], {"explained_variance": float(pca.explained_variance_ratio_.sum())}


# --- Trajectory descriptors (g_k) ------------------------------------------------------------------------------

def _path_length(xy: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))


def _r_minor(xy: np.ndarray) -> float:
    """Maximum perpendicular distance to the line from the start to the farthest point."""
    diffs = xy - xy[0]
    radial = diffs[int(np.argmax(np.linalg.norm(diffs, axis=1)))]
    norm_rad = np.linalg.norm(radial)
    if norm_rad == 0:
        return 0.0
    return float(np.max(np.linalg.norm(np.cross(diffs, radial), axis=1) / (norm_rad + 1e-12)))


def _curvature_mean(xy: np.ndarray) -> float:
    r1 = np.gradient(xy, 1.0, axis=0)
    r2 = np.gradient(r1, 1.0, axis=0)
    kappa = np.linalg.norm(np.cross(r1, r2), axis=1) / (np.linalg.norm(r1, axis=1) ** 3 + 1e-12)
    return float(np.mean(np.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0)))


def _anisotropy(xy: np.ndarray) -> float:
    """sqrt(lambda2 / lambda1) of the trajectory covariance."""
    vals = np.sort(np.linalg.eigvalsh(np.cov(xy - xy.mean(axis=0), rowvar=False)))[::-1]
    if vals.size < 2 or vals[0] <= 0 or vals[1] <= 0:
        return 0.0
    return float(np.sqrt(vals[1] / vals[0]))


def _hull_volume(points: np.ndarray) -> float:
    """3-D convex-hull volume; the 2-D hull area of the first two PCs if the 3-D hull is degenerate."""
    try:
        volume = float(ConvexHull(points).volume)
        return volume if volume != 0.0 else float(ConvexHull(points[:, :2]).area)
    except Exception:
        try:
            return float(ConvexHull(points[:, :2]).area)
        except Exception:
            return 0.0


def trajectory_descriptors(xy: np.ndarray) -> np.ndarray:
    """hull_volume, path_length, straightness, R_max, r_minor, Rg, v_mean, v_max, kappa_mean, anisotropy."""
    length = _path_length(xy)
    speeds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return np.array([
        _hull_volume(xy),
        length,
        float(np.linalg.norm(xy[-1] - xy[0]) / length) if length else 0.0,
        float(np.max(np.linalg.norm(xy - xy[0], axis=1))),
        _r_minor(xy),
        float(np.sqrt(np.mean(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1)))),
        float(np.mean(speeds)),
        float(np.max(speeds)),
        _curvature_mean(xy),
        _anisotropy(xy),
    ], dtype=float)


def full_trace_identity(trials: list[Trial]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pooled-concentration analyte identity from the complete six-channel response S(t)."""
    return cross_validate(trials, full_trace_features, "S(t)")
