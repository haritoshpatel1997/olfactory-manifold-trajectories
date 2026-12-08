"""Binary benzene:toluene mixture study: trial reconstruction, trajectory features and benchmark.

Shared by Fig. 7, Figs. S12-S13 and Table S3. Inputs (``paths.BINARY_MIXTURE_DIR``): the SNIFFIA sensor log,
the Bronkhorst flow log and ``mfc_channel_map.csv``, which assigns each mass-flow controller to the benzene,
toluene or dilution stream. Dose segments are the intervals with a non-zero benzene + toluene setpoint in the
1 s regularised flow log; each trial is the 900 s cycle starting 150 s before dose onset, interpolated on a
5 s grid (180 points) for the ten resistive channels and normalised as Rb/R(t) - 1.

The composition benchmark estimates the delivered benzene fraction with a nested-tuned linear SVR on the
100 outer folds of repeated stratified 5-fold validation (20 repeats). Feature scaling, sensor-state
standardisation and PCA are fitted on the outer-training trials only. Models are fitted to the delivered
toluene fraction and the benzene fraction is reported as 1 - prediction (equivalent under the symmetric
epsilon-insensitive loss, and the setting used for the reported results).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from sen import paths

SENSOR_CSV = paths.BINARY_MIXTURE_DIR / "SNIFFIA_v1_1_20260814T235209Z.csv"
FLOW_CSV = paths.BINARY_MIXTURE_DIR / "Bronkhorst FlowSuite Export 2026_08_15 17_41_43.csv"
CHANNEL_MAP_CSV = paths.BINARY_MIXTURE_DIR / "mfc_channel_map.csv"

BASELINE_S = 150
EXPOSURE_S = 150
RECOVERY_S = 600
CYCLE_S = BASELINE_S + EXPOSURE_S + RECOVERY_S
SAMPLE_S = 5
TIME_GRID_S = np.arange(0, CYCLE_S, SAMPLE_S, dtype=float)
N_TRIALS = 70
STABLE_TRIM_S = 30  # delivered flow is averaged after trimming 30 s at each end of the dose

SENSOR_COLUMNS = {  # raw log column -> channel name (feature order)
    "R0 (Ohm)": "ENS160 R0",
    "R2 (Ohm)": "ENS160 R2",
    "R3 (Ohm)": "ENS160 R3",
    "R_VOC (Ohm)": "SGP41 VOC",
    "R_Nox (Ohm)": "SGP41 NOx",
    "MQ135 R (Ohm)": "MQ135",
    "MQ138 R (Ohm)": "MQ138",
    "SEN0566 R (Ohm)": "SEN0566",
    "MICS5524 R (Ohm)": "MiCS5524",
    "MICS5914 R (Ohm)": "MiCS5914",
}
CHANNELS = list(SENSOR_COLUMNS.values())

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 20
INNER_SPLITS = 4
SVR_EPSILON = 0.01
C_GRID = [0.1, 1.0, 10.0, 100.0]
STATIC_WINDOW_S = 30.0
# Conventional transient descriptors are computed on rows 150-299 of the 180-point trace grid,
# i.e. the last 30 samples of the cycle (750-895 s).
CONVENTIONAL_ROWS = slice(150, 300)
GEOMETRY_FEATURES = ["path_length", "displacement", "straightness", "radius_of_gyration",
                     "orientation", "convex_hull_area", "anisotropy"]
REPRESENTATION_LABELS = {
    "static": "Static endpoint",
    "S(t)": "S(t)",
    "conventional": "Conventional transient",
    "z2(t)": "z2(t)",
    "z3(t)": "z3(t)",
    "g_k": "g_k",
}

_UNIT_TO_LPM = {"ln/min": 1.0, "mln/min": 1000.0}


# ----------------------------------------------------------------------------------------------
# Flow log and dose segments
# ----------------------------------------------------------------------------------------------
def stream_columns() -> dict[str, tuple[str, str, float]]:
    """Map flow-log columns to ``(stream_prefix, kind, divisor_to_lpm)`` from the controller map."""
    streams = pd.read_csv(CHANNEL_MAP_CSV)
    prefixes = {"benzene": "benz", "toluene": "tol", "dilution": "dil"}
    columns = {}
    for row in streams.itertuples(index=False):
        prefix = prefixes[row.stream]
        divisor = _UNIT_TO_LPM[row.flow_unit]
        columns[f"{row.controller_serial}: Flow setpoint ({row.flow_unit})"] = (prefix, "sp", divisor)
        columns[f"{row.controller_serial}: Flow ({row.flow_unit})"] = (prefix, "act", divisor)
    return columns


def load_flow() -> pd.DataFrame:
    """Flow log on a 1 s grid (UTC), in L/min per stream, restricted to rows with any active setpoint."""
    raw = pd.read_csv(FLOW_CSV)
    raw["TimeStamp"] = pd.to_datetime(raw["TimeStamp"])
    raw = raw.sort_values("TimeStamp").reset_index(drop=True)
    value_columns = [column for column in raw.columns if column != "TimeStamp"]
    raw[value_columns] = raw[value_columns].ffill()

    columns = stream_columns()
    first_complete = raw[list(columns)].notna().all(axis=1).idxmax()
    flow = raw.loc[first_complete:, ["TimeStamp"]].copy()
    for column, (prefix, kind, divisor) in columns.items():
        flow[f"{prefix}_{kind}_lpm"] = raw.loc[first_complete:, column] / divisor
    flow = flow.set_index("TimeStamp").resample("1s").last().ffill().reset_index()
    flow["TimeStamp"] = flow["TimeStamp"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    voc_setpoint = flow["benz_sp_lpm"].add(flow["tol_sp_lpm"])
    flow = flow.loc[voc_setpoint.gt(0) | flow["dil_sp_lpm"].gt(0)].reset_index(drop=True)
    flow["dose_on"] = flow["benz_sp_lpm"].add(flow["tol_sp_lpm"]).gt(1e-6)
    return flow


def dose_segments(flow: pd.DataFrame) -> pd.DataFrame:
    """One row per dose segment: timing, nominal (setpoint) and delivered (measured) benzene fraction."""
    groups = flow["dose_on"].ne(flow["dose_on"].shift(fill_value=False)).cumsum()
    dosed = flow.loc[flow["dose_on"]]
    rows = []
    for dose_index, (_, segment) in enumerate(dosed.groupby(groups[dosed.index]), start=1):
        stable = segment.iloc[STABLE_TRIM_S:-STABLE_TRIM_S]
        if stable.empty:
            stable = segment
        start = segment["TimeStamp"].iloc[0]
        end = segment["TimeStamp"].iloc[-1] + pd.Timedelta(seconds=1)
        benz_sp = float(segment["benz_sp_lpm"].mode().iloc[0])
        tol_sp = float(segment["tol_sp_lpm"].mode().iloc[0])
        benz_act = float(stable["benz_act_lpm"].mean())
        tol_act = float(stable["tol_act_lpm"].mean())
        repeat_index, mixture_index = divmod(dose_index - 1, 7)
        rows.append({
            "trial_id": f"dose_{dose_index:03d}_r{repeat_index + 1}_m{mixture_index + 1}",
            "dose_index": dose_index,
            "repeat_index": repeat_index + 1,
            "mixture_index": mixture_index + 1,
            "nominal_benzene_fraction": benz_sp / (benz_sp + tol_sp),
            "delivered_benzene_fraction": benz_act / (benz_act + tol_act),
            "delivered_toluene_fraction": tol_act / (benz_act + tol_act),
            "dose_on_utc": start,
            "dose_off_utc": end,
            "dose_duration_s": (end - start).total_seconds(),
        })
    segments = pd.DataFrame(rows)
    if len(segments) != N_TRIALS:
        raise RuntimeError(f"Expected {N_TRIALS} dose segments, found {len(segments)}")
    return segments


# ----------------------------------------------------------------------------------------------
# Sensor traces
# ----------------------------------------------------------------------------------------------
def load_sensor() -> pd.DataFrame:
    sensor = pd.read_csv(SENSOR_CSV)
    sensor["timestamp_utc"] = pd.to_datetime(sensor["timestamp_utc"], utc=True)
    return sensor.sort_values("timestamp_utc").reset_index(drop=True)


def raw_cycle_trace(sensor: pd.DataFrame, column: str, cycle_start: pd.Timestamp) -> np.ndarray:
    """Resistance (Ohm) of one channel linearly interpolated on the 5 s cycle grid."""
    margin = pd.Timedelta(seconds=SAMPLE_S)
    in_window = sensor["timestamp_utc"].between(
        cycle_start - margin, cycle_start + pd.Timedelta(seconds=CYCLE_S) + margin, inclusive="both")
    window = sensor.loc[in_window, ["timestamp_utc", column]].dropna(subset=[column]).copy()
    window["rel_s"] = (window["timestamp_utc"] - cycle_start).dt.total_seconds()
    window = window.sort_values("rel_s")
    samples = window.groupby("rel_s", as_index=False)[column].mean()
    if len(samples) < 2:
        raise ValueError(f"Not enough samples to interpolate {column} near {cycle_start}")
    return np.interp(TIME_GRID_S, samples["rel_s"].to_numpy(dtype=float), samples[column].to_numpy(dtype=float))


def normalize(raw: np.ndarray, baseline_s: float) -> tuple[np.ndarray, float]:
    """Rb/R(t) - 1 with Rb the mean resistance over the first ``baseline_s`` seconds of the cycle."""
    rb = float(np.mean(raw[TIME_GRID_S < baseline_s]))
    return rb / raw - 1.0, rb


def load_trials() -> tuple[pd.DataFrame, np.ndarray]:
    """Trial table (dose order) and traces of shape (70 trials, 180 time points, 10 channels).

    Traces are normalised to the full 150 s pre-dose baseline.
    """
    trials = dose_segments(load_flow())
    sensor = load_sensor()
    traces = np.stack([
        np.stack([
            normalize(raw_cycle_trace(sensor, column, start - pd.Timedelta(seconds=BASELINE_S)), BASELINE_S)[0]
            for column in SENSOR_COLUMNS
        ], axis=1)
        for start in trials["dose_on_utc"]
    ])
    return trials, traces


# ----------------------------------------------------------------------------------------------
# Trajectory geometry and descriptive PCA
# ----------------------------------------------------------------------------------------------
def geometry_features(xy: np.ndarray) -> dict[str, float]:
    """Seven descriptors of an ordered 2-PC trajectory."""
    diffs = np.diff(xy, axis=0)
    displacement = float(np.linalg.norm(xy[-1] - xy[0]))
    path_length = float(np.sum(np.linalg.norm(diffs, axis=1)))
    centroid = xy.mean(axis=0)
    try:
        hull_area = float(ConvexHull(xy).volume)
    except Exception:  # degenerate (collinear) trajectory has zero area
        hull_area = 0.0
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(np.cov((xy - centroid).T)), 0.0))
    return {
        "path_length": path_length,
        "displacement": displacement,
        "straightness": displacement / path_length if path_length > 0 else 0.0,
        "radius_of_gyration": float(np.sqrt(np.mean(np.sum((xy - centroid) ** 2, axis=1)))),
        "orientation": float(np.degrees(np.arctan2(xy[-1, 1] - xy[0, 1], xy[-1, 0] - xy[0, 0]))),
        "convex_hull_area": hull_area,
        "anisotropy": float(eigvals[-1] / eigvals[0]) if eigvals[0] > 1e-12 else np.nan,
    }


def fit_state_pca(traces: np.ndarray, n_components: int) -> tuple[StandardScaler, PCA]:
    """Standardise pooled sensor states (rows = time points of all given trials) and fit PCA."""
    pool = np.vstack(list(traces))
    scaler = StandardScaler().fit(pool)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(scaler.transform(pool))
    return scaler, pca


def project(traces: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    """Per-trial PC trajectories, shape (trials, 180, n_components)."""
    return np.stack([pca.transform(scaler.transform(trace)) for trace in traces])


# ----------------------------------------------------------------------------------------------
# Representations
# ----------------------------------------------------------------------------------------------
def static_features(traces: np.ndarray) -> np.ndarray:
    """Mean response of each channel over the final 30 s of the nominal exposure (270-295 s samples)."""
    end = BASELINE_S + EXPOSURE_S
    mask = (TIME_GRID_S >= end - STATIC_WINDOW_S) & (TIME_GRID_S < end)
    return traces[:, mask, :].mean(axis=1)


def conventional_features(traces: np.ndarray) -> np.ndarray:
    """Per channel: signed and absolute AUC, signed extremum and max |derivative| (40 features)."""
    time = TIME_GRID_S[CONVENTIONAL_ROWS]
    records = []
    for trace in traces:
        row = {}
        for ch, channel in enumerate(CHANNELS):
            x = trace[CONVENTIONAL_ROWS, ch]
            row[f"{channel}|signed_exposure_auc"] = float(np.trapz(x, x=time))
            row[f"{channel}|absolute_exposure_auc"] = float(np.trapz(np.abs(x), x=time))
            row[f"{channel}|signed_extremum"] = float(x[np.argmax(np.abs(x))])
            row[f"{channel}|max_abs_exposure_derivative"] = float(
                np.max(np.abs(np.gradient(x, time, edge_order=2))))
        records.append(row)
    frame = pd.DataFrame(records)
    return frame[sorted(frame.columns)].to_numpy(dtype=float)


def _fit_predict(x_train, y_train, x_test, inner_cv) -> tuple[np.ndarray, float]:
    grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="linear", epsilon=SVR_EPSILON))]),
        param_grid={"svr__C": C_GRID},
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        refit=True,
        n_jobs=1,
    )
    grid.fit(x_train, y_train)
    return grid.predict(x_test), float(grid.best_params_["svr__C"])


def run_benchmark(trials: pd.DataFrame, traces: np.ndarray, representations: list[str]):
    """Evaluate the requested representations on the common 100 outer folds.

    Returns ``(fold_metrics, predictions)`` DataFrames. Inner tuning uses 4-fold stratified CV
    (seed 42 + 100*repeat + fold); the conventional transient model uses 4-fold shuffled KFold with
    the same seed. Models are fitted to the toluene fraction; predictions are reported as benzene
    fraction (1 - prediction). Fold MAE, RMSE and R2 are computed on the fitted scale, where they equal
    the benzene-fraction values (the benzene error is the negated toluene error).
    """
    y_benzene = trials["delivered_benzene_fraction"].to_numpy(dtype=float)
    y = trials["delivered_toluene_fraction"].to_numpy(dtype=float)
    labels = trials["nominal_benzene_fraction"].astype(str).to_numpy()
    fixed = {
        "static": lambda: static_features(traces),
        "S(t)": lambda: traces.reshape(len(traces), -1),
        "conventional": lambda: conventional_features(traces),
    }
    fixed = {name: build() for name, build in fixed.items() if name in representations}
    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)

    fold_rows, pred_rows = [], []
    for split_index, (train, test) in enumerate(splitter.split(np.zeros_like(labels), labels)):
        repeat, fold = split_index // N_SPLITS + 1, split_index % N_SPLITS + 1
        seed = RANDOM_STATE + 100 * repeat + fold
        stratified = list(StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed)
                          .split(np.zeros(len(train)), labels[train]))
        features = {name: (x[train], x[test]) for name, x in fixed.items()}
        for name, k in (("z2(t)", 2), ("z3(t)", 3)):
            if name in representations or (name == "z2(t)" and "g_k" in representations):
                scaler, pca = fit_state_pca(traces[train], k)
                z_train, z_test = project(traces[train], scaler, pca), project(traces[test], scaler, pca)
                features[name] = (z_train.reshape(len(train), -1), z_test.reshape(len(test), -1))
                if k == 2:
                    features["g_k"] = tuple(
                        np.array([[geometry_features(xy)[f] for f in GEOMETRY_FEATURES] for xy in z])
                        for z in (z_train, z_test))
        for name in representations:
            x_train, x_test = features[name]
            inner = KFold(INNER_SPLITS, shuffle=True, random_state=seed) if name == "conventional" else stratified
            pred, best_c = _fit_predict(x_train, y[train], x_test, inner)
            fold_rows.append({
                "repeat": repeat, "fold": fold, "representation": name, "n_test": len(test),
                "input_dim": x_train.shape[1], "best_C": best_c,
                "MAE": mean_absolute_error(y[test], pred),
                "RMSE": float(np.sqrt(mean_squared_error(y[test], pred))),
                "R2": r2_score(y[test], pred),
            })
            pred_rows.extend({
                "trial_id": trials["trial_id"].iloc[i], "repeat": repeat, "fold": fold, "representation": name,
                "actual_benzene_fraction": y_benzene[i], "predicted_benzene_fraction": 1.0 - p,
            } for i, p in zip(test, pred))
    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows)


def summarize_folds(fold_metrics: pd.DataFrame, representations: list[str]) -> pd.DataFrame:
    """Fold-level mean and SD (ddof=1) of MAE, RMSE and R2 per representation."""
    grouped = fold_metrics.groupby("representation")
    summary = grouped.agg(
        input_dim=("input_dim", "first"),
        MAE_mean=("MAE", "mean"), MAE_SD=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_SD=("RMSE", "std"),
        R2_mean=("R2", "mean"), R2_SD=("R2", "std"),
        n_outer_folds=("RMSE", "size"),
    )
    return summary.loc[representations].reset_index()
