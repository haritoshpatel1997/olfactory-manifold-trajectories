"""Figure S8: matched-concentration analyte identity after removing trajectory position and scale.

Inputs: the 206 complete pure-analyte trials (six identity channels), ordered by analyte, concentration and replicate.
Method:
  B  Identity of the 40 matched-level trials (0.25 ppm benzene and formaldehyde, 0.28 ppm toluene) from the
     two-PC trajectory z2(t): repeated stratified five-fold cross-validation (three repeats, random_state=42), scaler
     and PCA fitted to the outer-training time points, random forest on the flattened 180 x 2 trajectory, either raw
     or centered at its temporal centroid and divided by the Frobenius norm of the centered path.
  A  Time-aligned distances (root-mean-square point distance) between centered, unit-norm z2(t) trajectories in a
     PCA basis fitted to all trials: within-analyte pairs at different concentrations versus between-analyte pairs
     at the matched levels; trial-resampling bootstrap (500 draws, default_rng(42)) of the difference of medians.
Outputs (outputs/FigS8/): FigS8.png/.svg, FigS8_identity_metrics.csv, FigS8_fold_metrics.csv,
FigS8_predictions.csv, FigS8_distance_summary.csv, FigS8_distances.csv.
"""
from __future__ import annotations

from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sen import identity, paths

N_BOOTSTRAP = 500
WITHIN_COLOR, BETWEEN_COLOR = "#762EB1", "#666666"


def is_matched(trial: identity.Trial) -> bool:
    return bool(np.isclose(trial.concentration_ppm, identity.MATCHED_LEVELS[trial.analyte]))


def center_and_unit_norm(traj: np.ndarray) -> np.ndarray:
    centered = traj - np.mean(traj, axis=0, keepdims=True)
    norm = float(np.linalg.norm(centered))
    if norm <= 0.0:
        raise ValueError("Zero-norm trajectory")
    return centered / norm


def z2_features(normalize: bool):
    def featurize(trials, train_idx, test_idx):
        scaler, pca = identity.fit_trajectory_basis(trials, train_idx, n_components=2)

        def rows(indices):
            trajs = [identity.project(trials[i], scaler, pca) for i in indices]
            return np.vstack([(center_and_unit_norm(z) if normalize else z).reshape(-1) for z in trajs])
        return rows(train_idx), rows(test_idx), {}
    return featurize


def rms_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def concentration_groups(trials) -> dict[str, dict[float, list[str]]]:
    groups: dict[str, dict[float, list[str]]] = {a: {} for a in identity.ANALYTES}
    for t in trials:
        groups[t.analyte].setdefault(t.concentration_ppm, []).append(t.trial_id)
    return groups


def within_pairs(groups: dict[float, list[str]]):
    """All trial pairs of one analyte drawn from two different concentrations (ascending concentration order)."""
    concs = sorted(groups)
    for i, conc_a in enumerate(concs):
        for conc_b in concs[i + 1:]:
            for a in groups[conc_a]:
                for b in groups[conc_b]:
                    yield a, b


def between_pairs(matched: dict[str, list[str]]):
    for key_a, key_b in combinations(matched, 2):
        for a in matched[key_a]:
            for b in matched[key_b]:
                yield a, b


def distance_analysis(trials) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    scaler, pca = identity.fit_trajectory_basis(trials, np.arange(len(trials)), n_components=2)
    shapes = {t.trial_id: center_and_unit_norm(identity.project(t, scaler, pca)) for t in trials}
    dist = {}

    def d(a: str, b: str) -> float:
        if (a, b) not in dist:
            dist[a, b] = rms_distance(shapes[a], shapes[b])
        return dist[a, b]

    groups = concentration_groups(trials)
    matched = {a: groups[a][level] for a, level in identity.MATCHED_LEVELS.items()}

    rows, pair_rows = [], []
    within_all, between_all = [], []
    for analyte in identity.ANALYTES:
        values = [d(a, b) for a, b in within_pairs(groups[analyte])]
        within_all += values
        rows.append(("within_analyte_across_concentration", analyte, values))
        pair_rows += [{"category": "within", "group": analyte, "distance": v} for v in values]
    for key_a, key_b in combinations(matched, 2):
        values = [d(a, b) for a in matched[key_a] for b in matched[key_b]]
        between_all += values
        label = f"{key_a} {identity.MATCHED_LEVELS[key_a]:g} ppm vs {key_b} {identity.MATCHED_LEVELS[key_b]:g} ppm"
        rows.append(("between_analyte_matched_concentration", label, values))
        pair_rows += [{"category": "between", "group": label, "distance": v} for v in values]
    rows.append(("within_analyte_across_concentration_pooled", "all", within_all))
    rows.append(("between_analyte_matched_concentration_pooled", "all", between_all))
    summary = pd.DataFrame([
        {"category": c, "group": g, "n_pairs": len(v), "median_distance": float(np.median(v)),
         "q1_distance": float(np.quantile(v, 0.25)), "q3_distance": float(np.quantile(v, 0.75))}
        for c, g, v in rows
    ])

    # Trial-resampling bootstrap of (between median - within median)
    rng = np.random.default_rng(identity.RANDOM_STATE)
    diffs = []
    for _ in range(N_BOOTSTRAP):
        boot_within = []
        for analyte in identity.ANALYTES:
            sampled = {conc: rng.choice(ids, size=len(ids), replace=True) for conc, ids in groups[analyte].items()}
            boot_within += [d(a, b) for a, b in within_pairs(sampled)]
        sampled = {key: rng.choice(ids, size=len(ids), replace=True) for key, ids in matched.items()}
        boot_between = [d(a, b) for a, b in between_pairs(sampled)]
        diffs.append(float(np.median(np.asarray(boot_between))) - float(np.median(np.asarray(boot_within))))
    summary = pd.concat([summary, pd.DataFrame([{
        "category": "bootstrap_between_minus_within", "group": "all", "n_pairs": N_BOOTSTRAP,
        "median_distance": float(np.median(diffs)), "q1_distance": float(np.quantile(diffs, 0.025)),
        "q3_distance": float(np.quantile(diffs, 0.975))}])], ignore_index=True)
    summary = summary.rename(columns={"q1_distance": "low_quantile", "q3_distance": "high_quantile"})
    return summary, pd.DataFrame(pair_rows), np.asarray(within_all), np.asarray(between_all)


def style_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(3)
        spine.set_color("black")
    ax.tick_params(axis="both", which="major", width=3, length=10, direction="out", colors="black", labelsize=50)
    ax.grid(False)


def plot(within, between, summary: pd.DataFrame, raw_fold, normalized_fold, out_dir) -> None:
    pooled = summary.set_index("category")
    within_med = pooled.loc["within_analyte_across_concentration_pooled", "median_distance"]
    between_med = pooled.loc["between_analyte_matched_concentration_pooled", "median_distance"]
    boot = pooled.loc["bootstrap_between_minus_within"]
    annotation = (f"Within median = {within_med:.4f}\nBetween median = {between_med:.4f}\n"
                  f"Difference = {boot['median_distance']:.4f}\n"
                  f"95% CI = [{boot['low_quantile']:.4f}, {boot['high_quantile']:.4f}]")
    rc = {"font.family": "Consolas", "font.size": 50, "axes.labelsize": 50, "xtick.labelsize": 50, "ytick.labelsize": 50}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(30, 15), constrained_layout=False)
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.86, wspace=0.32)

        ax = axes[0]
        colors = [WITHIN_COLOR, BETWEEN_COLOR]
        violins = ax.violinplot([within, between], positions=[1, 2], widths=0.72, showmedians=False, showextrema=False)
        for body, color in zip(violins["bodies"], colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.32)
        box = ax.boxplot(
            [within, between], positions=[1, 2], widths=0.34, patch_artist=True, showfliers=False,
            boxprops={"linewidth": 2, "edgecolor": "black"}, whiskerprops={"linewidth": 2, "color": "black"},
            capprops={"linewidth": 2, "color": "black"}, medianprops={"linewidth": 2.5, "color": "black"},
        )
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
        ax.set_xticks([1, 2], ["Within analyte\nacross\nconcentration", "Between analytes\nat matched\nconcentration"])
        ax.set_ylabel("Normalized distance", labelpad=10)
        ax.set_ylim(bottom=0)
        ax.text(0.04, 0.96, annotation, transform=ax.transAxes, va="top", ha="left", fontsize=28,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2.5})
        style_axes(ax)
        ax.tick_params(axis="x", labelsize=38)

        ax = axes[1]
        folds = [raw_fold, normalized_fold]
        values = [f["accuracy"].mean() * 100 for f in folds]
        bars = ax.bar([0, 1], values, color=[WITHIN_COLOR, identity.ANALYTE_COLORS["Toluene"]], width=0.65)
        for x, f in enumerate(folds):
            ax.scatter(np.full(len(f), x), f["accuracy"].to_numpy() * 100, s=95, color="white",
                       edgecolor="black", linewidth=1.5, zorder=3)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value - 8, f"{value:.1f}%", ha="center", va="top",
                    color="white", fontsize=42, fontweight="bold")
        ax.set_xticks([0, 1], [r"Raw $\mathit{z}_{2}(t)$", r"Centered +" "\n" r"unit-scale $\mathit{z}_{2}(t)$"])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Held-out identity accuracy (%)", labelpad=10)
        style_axes(ax)

        fig.text(0.09, 0.91, "A", ha="left", va="bottom", fontsize=50, fontweight="bold")
        fig.text(0.60, 0.91, "B", ha="left", va="bottom", fontsize=50, fontweight="bold")
        fig.savefig(out_dir / "FigS8.png", dpi=300)
        fig.savefig(out_dir / "FigS8.svg")
        plt.close(fig)


def main() -> None:
    out_dir = paths.output_dir("FigS8")
    trials = sorted(identity.load_trials(), key=lambda t: (t.analyte, t.concentration_ppm, t.replicate, t.trial_id))
    matched = [t for t in trials if is_matched(t)]

    folds, preds, rows = [], [], []
    for name, normalize in [("raw z2(t)", False), ("centered unit-scale z2(t)", True)]:
        fold_df, pred_df = identity.cross_validate(matched, z2_features(normalize), name)
        folds.append(fold_df)
        preds.append(pred_df)
        rows.append({"representation": name, "n_trials": len(matched),
                     **{f"n_{a.lower()}": sum(t.analyte == a for t in matched) for a in identity.ANALYTES},
                     "n_outer_folds": len(fold_df), **identity.summarize(fold_df),
                     "n_predictions": len(pred_df), "n_errors": int((~pred_df["correct"]).sum())})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "FigS8_identity_metrics.csv", index=False)
    pd.concat(folds, ignore_index=True).to_csv(out_dir / "FigS8_fold_metrics.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "FigS8_predictions.csv", index=False)

    summary, pairs, within, between = distance_analysis(trials)
    summary.to_csv(out_dir / "FigS8_distance_summary.csv", index=False)
    pairs.to_csv(out_dir / "FigS8_distances.csv", index=False)

    for r in metrics.itertuples():
        print(f"{r.representation}: {r.n_trials} trials, accuracy {100 * r.accuracy_mean:.2f}%, "
              f"macro-F1 {100 * r.macro_f1_mean:.2f}%, errors {r.n_errors}/{r.n_predictions}")
    print(summary[summary["group"] == "all"].to_string(index=False))
    plot(within, between, summary, folds[0], folds[1], out_dir)


if __name__ == "__main__":
    main()
