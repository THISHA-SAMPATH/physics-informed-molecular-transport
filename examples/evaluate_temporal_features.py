"""Experimental comparison of global vs. chronological temporal-window features.

Evaluates feature sets A, B, C, and D (plus scale-free temporal controls) on
the fixed ``randomized_reconstruction_20261216`` dataset using the exact train
and test track IDs in ``results/phase5_3_feature_ablation/split_definition.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import (
    build_random_forest_baseline,
    build_svm_baseline,
    evaluate_classification_predictions,
    select_observable_features,
)
from src.data import load_trajectory_csv
from src.features import (
    TEMPORAL_FEATURE_COLUMNS,
    TemporalWindowConfig,
    extract_temporal_window_features,
    extract_trajectory_features,
)


def main() -> None:
    dataset_dir = REPO_ROOT / "data" / "synthetic" / "randomized_reconstruction_20261216"
    split_path = (
        REPO_ROOT / "results" / "phase5_3_feature_ablation" / "split_definition.json"
    )
    out_dir = REPO_ROOT / "results" / "phase5_3_temporal_features"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_def = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = list(split_def["train_track_ids"])
    test_ids = list(split_def["test_track_ids"])
    if not set(train_ids).isdisjoint(set(test_ids)):
        raise ValueError("Loaded split contains overlapping train and test track IDs.")

    ds = load_trajectory_csv(dataset_dir / "trajectories.csv")
    gt_summary = pd.read_csv(dataset_dir / "ground_truth_summary.csv")
    gt_json = json.loads((dataset_dir / "ground_truth.json").read_text(encoding="utf-8"))

    global_df = extract_trajectory_features(ds).set_index("track_id", drop=False)
    win_cfg = TemporalWindowConfig(
        window_size=10,
        stride=10,
        min_window_observations=5,
        min_autocorr_pairs=3,
    )
    temporal_df = extract_temporal_window_features(ds, config=win_cfg).set_index(
        "track_id", drop=False
    )

    combined_df = global_df.join(
        temporal_df[list(TEMPORAL_FEATURE_COLUMNS)], how="inner"
    )
    label_lookup = gt_summary.set_index("track_id")["motion_model"].to_dict()

    full_cols = list(split_def["full_feature_columns"])
    scale_reduced_cols = list(split_def["scale_reduced_feature_columns"])
    temporal_cols = list(TEMPORAL_FEATURE_COLUMNS)
    scale_free_temporal_cols = [
        c for c in temporal_cols if not c.startswith("local_mean_step_length_")
    ]

    feature_sets: dict[str, list[str]] = {
        "A_global_full": select_observable_features(combined_df, full_cols),
        "B_global_scale_reduced": select_observable_features(
            combined_df, scale_reduced_cols
        ),
        "C_temporal_windows": select_observable_features(combined_df, temporal_cols),
        "D_scale_reduced_plus_temporal": select_observable_features(
            combined_df, scale_reduced_cols + temporal_cols
        ),
        "C_ctrl_temporal_scale_free": select_observable_features(
            combined_df, scale_free_temporal_cols
        ),
        "D_ctrl_scale_reduced_plus_temporal_scale_free": select_observable_features(
            combined_df, scale_reduced_cols + scale_free_temporal_cols
        ),
    }

    X_train_all = combined_df.loc[train_ids]
    X_test_all = combined_df.loc[test_ids]
    y_train = pd.Series([label_lookup[tid] for tid in train_ids], index=train_ids)
    y_test = pd.Series([label_lookup[tid] for tid in test_ids], index=test_ids)
    all_classes = sorted(set(y_train.tolist()) | set(y_test.tolist()))

    summary_rows: list[dict[str, object]] = []
    per_class_rows: list[pd.DataFrame] = []
    test_preds_df = pd.DataFrame({"track_id": test_ids, "y_true": y_test.values}).set_index(
        "track_id"
    )

    for set_name, cols in feature_sets.items():
        X_tr = X_train_all[cols]
        X_te = X_test_all[cols]

        rf = build_random_forest_baseline(
            random_state=42, feature_columns=cols
        ).fit(X_tr, y_train)
        svm = build_svm_baseline(
            random_state=42, feature_columns=cols
        ).fit(X_tr, y_train)

        for model_name, model in [("random_forest", rf), ("svm_rbf", svm)]:
            preds = model.predict(X_te)
            ev = evaluate_classification_predictions(
                y_test,
                preds,
                model_name=f"{set_name}__{model_name}",
                labels=all_classes,
            )
            summary_rows.append(
                {
                    "feature_set": set_name,
                    "num_features": len(cols),
                    "model": model_name,
                    "accuracy": ev.accuracy,
                    "balanced_accuracy": ev.balanced_accuracy,
                    "macro_f1": ev.macro_f1,
                }
            )
            pc = ev.per_class_metrics.copy()
            pc.insert(0, "model", model_name)
            pc.insert(0, "feature_set", set_name)
            per_class_rows.append(pc)
            ev.confusion_matrix.to_csv(
                out_dir / f"confusion_{set_name}__{model_name}.csv"
            )
            test_preds_df[f"{set_name}__{model_name}"] = preds

            if set_name in ("C_temporal_windows", "D_scale_reduced_plus_temporal") and model_name == "random_forest":
                imp = pd.Series(
                    model.pipeline_.named_steps["classifier"].feature_importances_,
                    index=model.selected_features_,
                ).sort_values(ascending=False)
                imp.to_csv(out_dir / f"rf_importance_{set_name}.csv", header=["importance"])

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.concat(per_class_rows, ignore_index=True)
    summary_df.to_csv(out_dir / "comparison_summary.csv", index=False)
    per_class_df.to_csv(out_dir / "per_class_metrics.csv", index=False)

    # Post-hoc switching subgroup evaluation
    sw_rows_meta = []
    for t in gt_json["tracks"]:
        if t["motion_model"] == "switching":
            out_lbls = t["state_labels"][:-1]
            n_trans = sum(1 for a, b in zip(out_lbls[:-1], out_lbls[1:]) if a != b)
            dir_frac = sum(1 for s in out_lbls if s == "directed") / len(out_lbls)
            min_frac = min(dir_frac, 1.0 - dir_frac)
            sw_rows_meta.append(
                {
                    "track_id": t["track_id"],
                    "num_transitions_outgoing": n_trans,
                    "directed_frac": dir_frac,
                    "min_state_frac": min_frac,
                }
            )
    sw_meta_df = pd.DataFrame(sw_rows_meta).set_index("track_id")
    sw_test = test_preds_df.loc[test_preds_df["y_true"] == "switching"].join(sw_meta_df)

    zero_trans_count = int((sw_test["num_transitions_outgoing"] == 0).sum())
    sw_test["trans_stratum"] = pd.cut(
        sw_test["num_transitions_outgoing"],
        bins=[-1, 0, 2, 1000],
        labels=["0 transitions", "1-2 transitions", ">2 transitions"],
    )
    sw_test["balance_stratum"] = np.where(
        sw_test["min_state_frac"] >= 0.30,
        "balanced (min_frac>=0.30)",
        "dominated (min_frac<0.30)",
    )

    pred_cols = [c for c in test_preds_df.columns if "__" in c]
    sw_strat_rows: list[dict[str, object]] = []
    for group_col in ("trans_stratum", "balance_stratum"):
        for stratum, grp in sw_test.groupby(group_col, observed=False):
            row: dict[str, object] = {
                "grouping": group_col,
                "stratum": str(stratum),
                "n": int(len(grp)),
            }
            for pc in pred_cols:
                row[f"{pc}_correct"] = int((grp[pc] == "switching").sum())
                row[f"{pc}_recall"] = (
                    float((grp[pc] == "switching").mean()) if len(grp) > 0 else float("nan")
                )
            sw_strat_rows.append(row)
    sw_strat_df = pd.DataFrame(sw_strat_rows)
    sw_strat_df.to_csv(out_dir / "switching_stratified_recall.csv", index=False)

    # Step 5: Scientific controls (correlations with length & localization noise + class distributions)
    ctrl_df = combined_df.join(
        gt_summary.set_index("track_id")[["motion_model", "localization_noise_std"]]
    )
    corr_rows = []
    for col in temporal_cols:
        valid_len = ctrl_df[[col, "num_observations"]].dropna()
        valid_noise = ctrl_df[[col, "localization_noise_std"]].dropna()
        r_len = (
            float(np.corrcoef(valid_len[col], valid_len["num_observations"])[0, 1])
            if len(valid_len) >= 3
            else float("nan")
        )
        r_noise = (
            float(np.corrcoef(valid_noise[col], valid_noise["localization_noise_std"])[0, 1])
            if len(valid_noise) >= 3
            else float("nan")
        )
        corr_rows.append(
            {
                "feature": col,
                "corr_with_num_observations": r_len,
                "corr_with_localization_noise_std": r_noise,
            }
        )
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "temporal_feature_confound_correlations.csv", index=False)

    dist_df = (
        ctrl_df.groupby("motion_model")[temporal_cols]
        .agg(["mean", "median", "std"])
        .round(4)
    )
    dist_df.to_csv(out_dir / "temporal_feature_class_distributions.csv")

    print("=== Overall Comparison (Exact 375 Train / 125 Test Split) ===")
    print(summary_df.round(4).to_string(index=False))
    print("\n=== Switching Recall & F1 by Feature Set / Model ===")
    sw_pc = per_class_df[per_class_df["class"] == "switching"]
    print(sw_pc.round(4).to_string(index=False))
    print(f"\nZero-transition switching tracks in test split: {zero_trans_count}")
    print("\n=== Switching Stratified Recall ===")
    print(sw_strat_df.round(4).to_string(index=False))
    print("\n=== Top Absolute Correlations with Length & Localization Noise ===")
    corr_df["abs_len"] = corr_df["corr_with_num_observations"].abs()
    corr_df["abs_noise"] = corr_df["corr_with_localization_noise_std"].abs()
    print(
        corr_df.sort_values("abs_len", ascending=False)
        .head(6)[["feature", "corr_with_num_observations", "corr_with_localization_noise_std"]]
        .round(4)
        .to_string(index=False)
    )
    print(
        corr_df.sort_values("abs_noise", ascending=False)
        .head(6)[["feature", "corr_with_num_observations", "corr_with_localization_noise_std"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
