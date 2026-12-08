"""Figure 4A-D: pure-analyte responses and analyte identification.

Inputs: Data/pure_analytes (206 complete trials, 180 samples at 5 s spacing).
Panels:
  A  SGP41 response to 0.025 ppm formaldehyde: mean (line) and min-max envelope (shading) across trials.
  B  PCA of per-trial features (mean and maximum of every recorded numeric column) for the matched-level trials
     (0.25 ppm formaldehyde and benzene, 0.28 ppm toluene), standardized; Voronoi regions around the analyte
     centroids. Each PC is signed so that its largest-magnitude loading is positive.
  C  Confusion matrix of pooled-concentration analyte identification from the complete six-channel response S(t)
     (random forest, repeated stratified five-fold cross-validation with three repeats; 618 held-out predictions).
  D  Trial-averaged ENS160 R2, MICS5524 and SEN0566 responses at the matched levels (3 x 3 grid).
Outputs (outputs/Fig4/): Fig4A.png, Fig4B.png, Fig4C.png/.svg, Fig4D.png and the plotted values as CSV
(Fig4A_sgp41_trace.csv, Fig4B_pca_scores.csv, Fig4C_confusion_counts.csv, Fig4C_fold_metrics.csv,
Fig4C_predictions.csv, Fig4D_mean_traces.csv).
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import Voronoi
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sen import identity, paths

COLORS = identity.ANALYTE_COLORS
FONT = {"font.family": "Consolas", "font.size": 50}
NON_RESPONSE_COLUMNS = ["Timestamp", "Relative time (s)"]
SPINE_WIDTH, TICK_WIDTH, TICK_LENGTH = 3, 3, 10


def read_numeric(path) -> pd.DataFrame:
    """All recorded numeric columns of one trial file, rows with non-finite values removed."""
    df = pd.read_csv(path).drop(columns=NON_RESPONSE_COLUMNS, errors="ignore")
    return df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def style_frame(ax) -> None:
    ax.tick_params(axis="both", which="major", colors="black", width=TICK_WIDTH, length=TICK_LENGTH)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(SPINE_WIDTH)
    ax.set_facecolor("white")


# --- 4A -------------------------------------------------------------------------------------------------------

def panel_a(out_dir) -> None:
    channel = "SGP41 Response (-)"
    traces = []
    for path in sorted((paths.PURE_ANALYTES_DIR / "Formaldehyde").glob("*.csv")):
        if "0.025" in path.name:
            df = read_numeric(path).reset_index(drop=True)
            traces.append(pd.Series(df.loc[:179, channel].values, index=np.arange(0, 900, 5)))
    traces = pd.concat(traces, axis=1)
    time = traces.index.values
    mean, low, high = traces.mean(axis=1).values, traces.min(axis=1).values, traces.max(axis=1).values
    pd.DataFrame({"time_s": time, "mean": mean, "min": low, "max": high, "n_trials": traces.shape[1]}).to_csv(
        out_dir / "Fig4A_sgp41_trace.csv", index=False)

    with plt.rc_context({**FONT, "figure.constrained_layout.use": False}):
        fig, ax = plt.subplots(figsize=(15, 10))
        fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.95)
        color = COLORS["Formaldehyde"]
        ax.plot(time, mean, color=color, linewidth=10.0)
        ax.fill_between(time, low, high, color=color, alpha=0.3)
        ax.set_xlabel("Time (s)", fontsize=50, fontweight="bold", color="black", labelpad=20)
        ax.set_ylabel("Response (1e-2)", fontsize=50, fontweight="bold", color="black", labelpad=20)
        ax.set_xlim(50, 700)
        ax.set_ylim(-0.002, 0.015)
        y0, y1 = ax.get_ylim()
        ticks = np.arange(0, 6.5, 0.5) * 1e-2
        ticks = ticks[(ticks >= y0 - 1e-12) & (ticks <= y1 + 1e-12)]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{v * 100:g}" for v in ticks])
        style_frame(ax)
        fig.patch.set_facecolor("none")
        fig.patch.set_alpha(0.0)
        fig.savefig(out_dir / "Fig4A.png", dpi=300, transparent=True, facecolor="none")
        plt.close(fig)


# --- 4B -------------------------------------------------------------------------------------------------------

def voronoi_finite_polygons_2d(vor: Voronoi, radius: float = 1000):
    """Close the unbounded Voronoi regions with far points (after https://stackoverflow.com/a/20678647)."""
    new_regions, new_vertices = [], vor.vertices.tolist()
    center = vor.points.mean(axis=0)
    all_ridges: dict[int, list] = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region_idx in enumerate(vor.point_region):
        region = vor.regions[region_idx]
        if all(v >= 0 for v in region):
            new_regions.append(region)
            continue
        new_region = [v for v in region if v >= 0]
        for p2, v1, v2 in all_ridges[p1]:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue
            t = vor.points[p2] - vor.points[p1]
            t = t / np.linalg.norm(t)
            n = np.array([-t[1], t[0]])
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            far_point = vor.vertices[v2] + np.sign(np.dot(midpoint - center, n)) * n * radius
            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)
        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_regions.append(np.array(new_region)[np.argsort(angles)].tolist())
    return new_regions, np.asarray(new_vertices)


def panel_b(out_dir) -> None:
    pattern = re.compile(r"([a-zA-Z]+)_([\d\.]+)_n(\d+)_s\.csv", re.IGNORECASE)
    gases, trial_ids, features = [], [], []
    for folder in ["Benzene", "Toluene", "Formaldehyde"]:
        for path in sorted((paths.PURE_ANALYTES_DIR / folder).glob("*.csv")):
            match = pattern.match(path.name)
            gas, conc = match.group(1).capitalize(), round(float(match.group(2)), 3)
            if abs(conc - identity.MATCHED_LEVELS[gas]) >= 1e-6:
                continue
            df = read_numeric(path)
            gases.append(gas)
            trial_ids.append(path.stem)
            features.append(np.concatenate([df.mean().values, df.max().values]))

    pca = PCA(n_components=2)
    scores = pca.fit_transform(StandardScaler().fit_transform(np.vstack(features)))
    # PC sign convention: the largest-magnitude loading of each component is positive
    components = pca.components_
    scores *= np.sign(components[np.arange(len(components)), np.argmax(np.abs(components), axis=1)])
    explained = pca.explained_variance_ratio_ * 100
    pd.DataFrame({"trial_id": trial_ids, "analyte": gases, "PC1": scores[:, 0], "PC2": scores[:, 1],
                  "PC1_variance_pct": explained[0], "PC2_variance_pct": explained[1]}).to_csv(
        out_dir / "Fig4B_pca_scores.csv", index=False)

    gas_labels = sorted(set(gases))
    gases = np.array(gases)
    centroids = np.array([scores[gases == gas].mean(axis=0) for gas in gas_labels])
    vor = Voronoi(centroids)
    regions, vertices = voronoi_finite_polygons_2d(vor)
    markers = {"Benzene": "o", "Toluene": "^", "Formaldehyde": "s"}

    with plt.rc_context({**FONT, "figure.constrained_layout.use": False}):
        fig, ax = plt.subplots(figsize=(15, 10))
        fig.subplots_adjust(left=0.11, right=0.95, bottom=0.18, top=0.91)
        for gas, region in zip(gas_labels, regions):
            ax.fill(*zip(*vertices[region]), alpha=0.2, color=COLORS[gas], edgecolor="gray", linewidth=0.8)
        for gas in gas_labels:
            ax.scatter(scores[gases == gas, 0], scores[gases == gas, 1], label=gas, color=COLORS[gas],
                       marker=markers[gas], edgecolor="black", linewidth=2, s=500, zorder=2)
        for ridge in vor.ridge_vertices:
            if -1 not in ridge:
                line = vor.vertices[ridge]
                ax.plot(line[:, 0], line[:, 1], color="black", linestyle="--", linewidth=0.5, alpha=0.5, zorder=1)

        x_min, x_max = scores[:, 0].min(), scores[:, 0].max()
        y_min, y_max = scores[:, 1].min(), scores[:, 1].max()
        x_pad, y_pad = (x_max - x_min) * 0.05, (y_max - y_min) * 0.05
        ax.set_xlim(x_max + x_pad, x_min - x_pad)  # PC1 increases to the left
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"PC1 ({explained[0]:.1f}%)", fontsize=50, fontweight="bold", color="black", labelpad=20)
        ax.set_ylabel(f"PC2 ({explained[1]:.1f}%)", fontsize=50, color="black", fontweight="bold")

        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(gas) for gas in identity.CLASS_ORDER]
        ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
                  bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=50, frameon=False, handletextpad=0.2,
                  columnspacing=0.5, labelspacing=0.2, handlelength=0.6, borderpad=0.1, borderaxespad=0.0)
        style_frame(ax)
        fig.patch.set_facecolor("none")
        fig.patch.set_alpha(0.0)
        fig.savefig(out_dir / "Fig4B.png", dpi=300, transparent=False, facecolor="none")
        plt.close(fig)


# --- 4C -------------------------------------------------------------------------------------------------------

def panel_c(out_dir) -> None:
    fold_df, pred_df = identity.full_trace_identity(identity.load_trials())
    counts = identity.confusion_counts(pred_df)
    counts.to_csv(out_dir / "Fig4C_confusion_counts.csv")
    fold_df.to_csv(out_dir / "Fig4C_fold_metrics.csv", index=False)
    pred_df.to_csv(out_dir / "Fig4C_predictions.csv", index=False)
    summary = identity.summarize(fold_df)
    print(f"Fig4C: accuracy {100 * summary['accuracy_mean']:.2f} +/- {100 * summary['accuracy_sd']:.2f}%, "
          f"macro-F1 {100 * summary['macro_f1_mean']:.2f} +/- {100 * summary['macro_f1_sd']:.2f}%, "
          f"{len(pred_df)} predictions, counts {counts.values.tolist()}")

    color = COLORS["Toluene"]
    letters = [identity.CLASS_LETTERS[c] for c in identity.CLASS_ORDER]
    values = counts.to_numpy(dtype=float)
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(15, 10), dpi=300)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax.imshow((values > 0).astype(float), cmap=LinearSegmentedColormap.from_list("cm", ["#ffffff", color]),
                  vmin=0, vmax=1, interpolation="nearest")
        ticks = np.arange(len(letters))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(letters, fontsize=50, fontfamily="Consolas")
        ax.set_yticklabels(letters, fontsize=50, fontfamily="Consolas")
        ax.set_xlabel("Predicted Analyte", fontsize=50, fontweight="bold", labelpad=20)
        ax.set_ylabel("True Analyte", fontsize=50, fontweight="bold", labelpad=20)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = int(values[i, j])
                ax.text(j, i, str(value), ha="center", va="center", fontsize=50, color="black" if value > 0 else "0.6")
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(SPINE_WIDTH)
        ax.tick_params(axis="both", which="major", width=TICK_WIDTH, length=TICK_LENGTH, colors="black")
        fig.subplots_adjust(left=0.20, right=0.80, bottom=0.18, top=0.95)
        fig.savefig(out_dir / "Fig4C.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
        fig.savefig(out_dir / "Fig4C.svg", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


# --- 4D -------------------------------------------------------------------------------------------------------

GRID_ROWS = {"ENS160 R2": (-0.01, 1.5), "MICS5524": (-0.1, 1), "SEN0566": (-0.1, 0.8)}  # channel: y-limits


def mean_trace(analyte: str) -> pd.DataFrame:
    """Sample-wise mean over all trials at the matched level of one analyte."""
    level = f"_{identity.MATCHED_LEVELS[analyte]:g}_"
    dfs = []
    for path in sorted((paths.PURE_ANALYTES_DIR / analyte).glob("*.csv")):
        if level in path.name:
            df = pd.read_csv(path)
            df["relative time (s)"] = range(0, 5 * len(df), 5)
            dfs.append(df)
    return pd.concat(dfs).groupby("relative time (s)").mean(numeric_only=True).reset_index()


def enforce_ticks_on_top(ax) -> None:
    for spine in ax.spines.values():
        spine.set_zorder(50)
    for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks() + ax.xaxis.get_minor_ticks() + ax.yaxis.get_minor_ticks():
        for line in (tick.tick1line, tick.tick2line):
            line.set_zorder(50)
            line.set_clip_on(False)


def hide_tick_labels(ax) -> None:
    ax.tick_params(axis="x", labelbottom=False, labeltop=False)
    ax.tick_params(axis="y", labelleft=False, labelright=False)


def panel_d(out_dir) -> None:
    analytes = identity.CLASS_ORDER
    traces = {a: mean_trace(a) for a in analytes}
    columns = {(row, a): next(c for c in traces[a].columns if row.lower() in c.lower()) for row in GRID_ROWS for a in analytes}
    pd.concat({f"{a} | {row}": traces[a].set_index("relative time (s)")[columns[row, a]]
               for row in GRID_ROWS for a in analytes}, axis=1).to_csv(out_dir / "Fig4D_mean_traces.csv")

    rc = {**FONT, "axes.titlesize": 50, "axes.labelsize": 50, "xtick.labelsize": 50, "ytick.labelsize": 50}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(3, 3, figsize=(46.5, 23.25), constrained_layout=False)
        fig_w, fig_h = fig.get_size_inches()
        fig.subplots_adjust(left=0.04, right=0.98, bottom=0.06, top=0.98,
                            wspace=0.5 / (fig_w / 3), hspace=0.5 / (fig_h / 3))  # 0.5 inch gaps
        fig.patch.set_facecolor("white")
        for r, (row, ylim) in enumerate(GRID_ROWS.items()):
            for c, analyte in enumerate(analytes):
                ax = axes[r][c]
                ax.set_facecolor("white")
                for spine in ax.spines.values():
                    spine.set_linewidth(SPINE_WIDTH)
                    spine.set_color("black")
                    spine.set_zorder(50)
                ax.tick_params(axis="both", which="both", direction="out", width=TICK_WIDTH,
                               length=TICK_LENGTH, colors="black")
                ax.plot(traces[analyte]["relative time (s)"], traces[analyte][columns[row, analyte]],
                        color=COLORS[analyte], linewidth=10, alpha=1.0, zorder=1)
                ax.set_xlim(0, 800)
                ax.set_ylim(ylim)
                # mirrored inward ticks without tick labels
                ax.tick_params(axis="x", direction="in", top=True, bottom=True, labelbottom=False, labeltop=False)
                ax.tick_params(axis="y", direction="in", left=True, right=True, labelleft=False, labelright=False)
                if c == 0:
                    ax.set_ylabel(row, labelpad=10, fontweight="bold", fontsize=50, rotation=90)

        fig.canvas.draw()
        for ax in axes.flat:
            enforce_ticks_on_top(ax)
        fig.supxlabel("Time (s)", fontsize=50, fontweight="bold", color="black", y=0.005)
        fig.supylabel("Response (-)", fontsize=50, fontweight="bold", color="black", x=0.005)
        fig.canvas.draw()
        for ax in axes.flat:
            hide_tick_labels(ax)
            enforce_ticks_on_top(ax)
        fig.savefig(out_dir / "Fig4D.png", dpi=300, transparent=True)
        plt.close(fig)


def main() -> None:
    out_dir = paths.output_dir("Fig4")
    panel_a(out_dir)
    panel_b(out_dir)
    panel_c(out_dir)
    panel_d(out_dir)


if __name__ == "__main__":
    main()
