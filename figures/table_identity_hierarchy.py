"""Identity representation hierarchy (SI Section S3, main-text identity metrics).

Inputs: the 206 complete pure-analyte trials (six identity channels x 180 samples).
Method: random-forest analyte classification under repeated stratified five-fold cross-validation (three repeats,
random_state=42) for three representations of each trial: the full response S(t) (1,080 inputs, training-fold
standardization), the two-PC trajectory z2(t) (360 ordered coordinates) and ten geometric descriptors g_k of the
three-PC trajectory, with the scaler and common PCA basis fitted to the training-fold time points only.
Outputs (outputs/Identity/): identity_hierarchy_metrics.csv (mean +/- SD across the 15 outer folds, error counts,
training variance explained by the retained PCs), identity_hierarchy_fold_metrics.csv,
identity_hierarchy_predictions.csv and one confusion matrix per representation.
"""
from __future__ import annotations

import pandas as pd

from sen import identity, paths

REPRESENTATIONS = [
    ("S(t)", identity.full_trace_features),
    ("z2(t)", identity.pc_trajectory_features),
    ("gk", identity.geometry_features),
]


def main() -> None:
    out_dir = paths.output_dir("Identity")
    trials = identity.load_trials()

    folds, preds, rows = [], [], []
    for name, featurize in REPRESENTATIONS:
        fold_df, pred_df = identity.cross_validate(trials, featurize, name)
        folds.append(fold_df)
        preds.append(pred_df)
        row = {"representation": name, "n_features": int(fold_df["n_features"].iloc[0]),
               **identity.summarize(fold_df),
               "n_predictions": len(pred_df), "n_errors": int((~pred_df["correct"]).sum())}
        if "explained_variance" in fold_df:
            row["n_pcs"] = 2 if name == "z2(t)" else 3
            row["explained_variance_mean"] = float(fold_df["explained_variance"].mean())
            row["explained_variance_sd"] = float(fold_df["explained_variance"].std(ddof=1))
        rows.append(row)
        file_tag = name.replace("(t)", "")
        identity.confusion_counts(pred_df).to_csv(out_dir / f"identity_hierarchy_confusion_{file_tag}.csv")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "identity_hierarchy_metrics.csv", index=False)
    pd.concat(folds, ignore_index=True).to_csv(out_dir / "identity_hierarchy_fold_metrics.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "identity_hierarchy_predictions.csv", index=False)

    for r in metrics.itertuples():
        line = (f"{r.representation:6s} accuracy {100 * r.accuracy_mean:.2f} +/- {100 * r.accuracy_sd:.2f}%, "
                f"macro-F1 {100 * r.macro_f1_mean:.2f} +/- {100 * r.macro_f1_sd:.2f}%, "
                f"errors {r.n_errors}/{r.n_predictions}")
        if not pd.isna(r.explained_variance_mean):
            line += f", {int(r.n_pcs)} PCs explain {100 * r.explained_variance_mean:.2f} +/- {100 * r.explained_variance_sd:.2f}%"
        print(line)


if __name__ == "__main__":
    main()
