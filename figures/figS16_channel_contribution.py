"""Figure S16: sensor-channel contribution to identity classification and concentration regression.

Inputs: the 206 complete pure-analyte trials (eight response channels x 180 samples).
Method: two perturbations of the full multichannel response S(t), evaluated against the matched full-channel model.
  A  Classification (six identity channels): random forest (100 trees) on standardized flattened trajectories,
     repeated stratified five-fold cross-validation (three repeats, random_state=42); change in held-out accuracy.
  B  Regression (eight channels): extra-trees regressor (800 trees) per analyte, leaving out one concentration
     level at a time (15 evaluations); change in held-out RMSE.
  Leave-one-channel-out removes a complete channel before scaling and refits. Grouped held-out permutation keeps the
  fitted full-channel model and permutes one complete channel trajectory across the held-out trials (50
  permutations per channel and evaluation, numpy default_rng(42 + 1000 * evaluation + 100 * channel + repetition)),
  averaged within each evaluation. Points show mean change across the 15 evaluations, error bars the SD (ddof=1);
  positive values mean worse performance than the full-channel model. Ranks are taken over both perturbations
  within each task and metric.
Outputs (outputs/FigS16/): FigS16.png/.svg, FigS16_summary.csv, FigS16_full_reference.csv,
FigS16_ablation_folds.csv, FigS16_permutation_replicates.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from sen import identity, paths

CLASSIFICATION_CHANNELS = identity.IDENTITY_CHANNELS
REGRESSION_CHANNELS = [
    "ENS160 R0 Response (-)", "ENS160 R2 Response (-)", "ENS160 R3 Response (-)", "SGP41 Response (-)",
    "MQ138 Response (-)", "SEN0566 Response (-)", "MICS5524 Response (-)", "MICS5914 Response (-)",
]
N_PERMUTATIONS = 50
METHODS = {
    "leave_one_channel_out": ("Leave-one-channel-out refit", "#356DCB", -0.16),
    "grouped_held_out_permutation": ("Grouped held-out permutation", "#C94D5D", 0.16),
}
LOWER_IS_BETTER = {"rmse", "mae"}


def regression_scores(y_true, y_pred) -> dict[str, float]:
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))), "mae": float(mean_absolute_error(y_true, y_pred))}


def fit(model, trials, y, channels):
    X = identity.flatten(trials, channels)
    scaler = StandardScaler().fit(X)
    return scaler, model.fit(scaler.transform(X), y)


def permuted_test_matrix(test_trials, channels, channel, seed) -> np.ndarray:
    """Held-out trials with one complete channel trajectory permuted across trials (temporal order kept)."""
    matrix = identity.trial_matrix(test_trials, channels).copy()
    k = channels.index(channel)
    matrix[:, :, k] = matrix[np.random.default_rng(seed).permutation(matrix.shape[0]), :, k]
    return matrix.reshape(matrix.shape[0], -1)


def evaluate(task, folds, trials, targets, channels, make_model, score):
    """Full-channel reference, leave-one-channel-out refits and grouped held-out permutations for each evaluation."""
    full_rows, ablation_rows, perm_rows = [], [], []
    for f in folds:
        train = [trials[i] for i in f["train_idx"]]
        test = [trials[i] for i in f["test_idx"]]
        y_train, y_test = targets[f["train_idx"]], targets[f["test_idx"]]
        key = {"task": task, "evaluation": f["evaluation"], **f["info"]}

        scaler, model = fit(make_model(), train, y_train, channels)
        full = score(y_test, model.predict(scaler.transform(identity.flatten(test, channels))))
        full_rows.append({**key, **full})

        def changes(scores):
            """Scores and their change relative to the full-channel model (positive = worse)."""
            return {**scores, **{f"change_{m}": (v - full[m]) if m in LOWER_IS_BETTER else (full[m] - v)
                                 for m, v in scores.items()}}

        for c, channel in enumerate(channels):
            reduced = [ch for ch in channels if ch != channel]
            ab_scaler, ab_model = fit(make_model(), train, y_train, reduced)
            ab = score(y_test, ab_model.predict(ab_scaler.transform(identity.flatten(test, reduced))))
            ablation_rows.append({**key, "method": "leave_one_channel_out", "sensor_channel": channel, **changes(ab)})
            for rep in range(1, N_PERMUTATIONS + 1):
                seed = identity.RANDOM_STATE + f["evaluation"] * 1000 + c * 100 + rep
                X_perm = permuted_test_matrix(test, channels, channel, seed)
                perm = score(y_test, model.predict(scaler.transform(X_perm)))
                perm_rows.append({**key, "method": "grouped_held_out_permutation", "sensor_channel": channel,
                                  "permutation_rep": rep, **changes(perm)})
    return pd.DataFrame(full_rows), pd.DataFrame(ablation_rows), pd.DataFrame(perm_rows)


def classification_folds(trials):
    labels = np.array([t.analyte for t in trials], dtype=object)
    folds = [{"evaluation": f["split"], "info": {"repeat": f["repeat"], "fold": f["fold"]},
              "train_idx": f["train_idx"], "test_idx": f["test_idx"]} for f in identity.repeated_folds(labels)]
    return folds, labels


def regression_folds(trials):
    """Leave one concentration level out within each analyte."""
    folds = []
    for analyte in identity.ANALYTES:
        idx = [i for i, t in enumerate(trials) if t.analyte == analyte]
        for level in sorted({round(trials[i].concentration_ppm, 6) for i in idx}):
            folds.append({
                "evaluation": len(folds) + 1, "info": {"analyte": analyte, "held_out_level_ppm": level},
                "train_idx": np.array([i for i in idx if round(trials[i].concentration_ppm, 6) != level]),
                "test_idx": np.array([i for i in idx if round(trials[i].concentration_ppm, 6) == level]),
            })
    return folds, np.array([t.concentration_ppm for t in trials], dtype=float)


def summarize(task, metrics, channels, full_df, ablation_df, perm_df) -> pd.DataFrame:
    per_eval = {
        "leave_one_channel_out": ablation_df,
        "grouped_held_out_permutation": perm_df.groupby(["evaluation", "sensor_channel"], as_index=False).mean(numeric_only=True),
    }
    frames = []
    for metric in metrics:
        rows = []
        for method, source in per_eval.items():
            for channel in channels:
                sub = source[source["sensor_channel"] == channel]
                rows.append({
                    "task": task, "sensor_channel": channel, "method": method, "metric": metric,
                    "full_reference": float(full_df[metric].mean()),
                    "perturbed_performance": float(sub[metric].mean()),
                    "paired_change": float(sub[f"change_{metric}"].mean()),
                    "uncertainty": float(sub[f"change_{metric}"].std(ddof=1)),
                    "n_outer_evaluations": len(sub),
                    "n_permutations": N_PERMUTATIONS if method == "grouped_held_out_permutation" else 0,
                    "worsening_fraction": float((sub[f"change_{metric}"] > 0).mean()),
                })
        out = pd.DataFrame(rows)
        out["rank"] = out["paired_change"].rank(ascending=False, method="min").astype(int)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def short_name(channel: str) -> str:
    return channel.replace(" Response (-)", "").replace("MICS", "MiCS")


def plot_panel(ax, summary, channels, ylabel, ylim) -> None:
    x = np.arange(len(channels), dtype=float)
    for method, (label, color, offset) in METHODS.items():
        data = summary[summary["method"] == method].set_index("sensor_channel").reindex(channels)
        ax.errorbar(x + offset, data["paired_change"], yerr=data["uncertainty"], fmt="o", markersize=5.5,
                    markerfacecolor=color, markeredgecolor=color, color=color, elinewidth=1.2, capsize=3,
                    capthick=1.2, label=label, zorder=3)
    ax.axhline(0, color="black", linewidth=0.8, zorder=1)
    ax.set_xlim(-0.55, len(channels) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_xticks(x, [short_name(c) for c in channels], rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    ax.tick_params(direction="out", width=0.8, length=3, labelsize=10)
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left", handletextpad=0.5)


def plot(summary: pd.DataFrame, out_dir) -> None:
    rc = {"font.family": "Consolas", "font.size": 12, "axes.labelsize": 11, "xtick.labelsize": 10,
          "ytick.labelsize": 10, "legend.fontsize": 8.5}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), constrained_layout=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.075, right=0.99, bottom=0.26, top=0.88, wspace=0.28)
        plot_panel(axes[0], summary[(summary["task"] == "classification") & (summary["metric"] == "accuracy")],
                   CLASSIFICATION_CHANNELS, "Held-out accuracy decrease", (-0.025, 0.35))
        plot_panel(axes[1], summary[(summary["task"] == "regression") & (summary["metric"] == "rmse")],
                   REGRESSION_CHANNELS, "Held-out RMSE increase", (-0.045, 0.060))
        fig.text(0.075, 0.91, "A", fontsize=14, fontweight="bold", va="bottom")
        fig.text(0.545, 0.91, "B", fontsize=14, fontweight="bold", va="bottom")
        fig.savefig(out_dir / "FigS16.png", dpi=300, facecolor="white")
        fig.savefig(out_dir / "FigS16.svg", facecolor="white")
        plt.close(fig)


def main() -> None:
    out_dir = paths.output_dir("FigS16")
    trials = identity.load_trials(REGRESSION_CHANNELS)

    folds, labels = classification_folds(trials)
    class_results = evaluate("classification", folds, trials, labels, CLASSIFICATION_CHANNELS,
                             identity.random_forest, identity.classification_scores)
    folds, conc = regression_folds(trials)
    reg_results = evaluate("regression", folds, trials, conc, REGRESSION_CHANNELS,
                           lambda: ExtraTreesRegressor(n_estimators=800, random_state=identity.RANDOM_STATE, n_jobs=1),
                           regression_scores)

    summary = pd.concat([
        summarize("classification", ["accuracy", "macro_f1", "balanced_accuracy"], CLASSIFICATION_CHANNELS, *class_results),
        summarize("regression", ["rmse", "mae"], REGRESSION_CHANNELS, *reg_results),
    ], ignore_index=True)
    summary.to_csv(out_dir / "FigS16_summary.csv", index=False)
    for i, name in enumerate(["full_reference", "ablation_folds", "permutation_replicates"]):
        pd.concat([class_results[i], reg_results[i]], ignore_index=True).to_csv(out_dir / f"FigS16_{name}.csv", index=False)

    primary = summary[summary["metric"].isin(["accuracy", "rmse"])]
    print(primary[["task", "method", "sensor_channel", "paired_change", "uncertainty", "rank"]].to_string(index=False))
    plot(summary, out_dir)


if __name__ == "__main__":
    main()
