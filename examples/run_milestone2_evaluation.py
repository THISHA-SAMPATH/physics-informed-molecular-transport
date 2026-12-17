"""Milestone 2 preliminary evaluation: mechanistic likelihood features (MLF) vs baselines.

Protocol: docs/milestone2/03_experimental_protocol.md. In outline:

* v1 benchmark, repeated stratified track-level 5-fold CV (4 repeats, seed 20261216).
  Identical splits for every method.
* Learned models are trained on *clean* v1 training folds only. No
  hyperparameter tuning: the existing baseline defaults are used.
* Evaluation conditions on the held-out folds each change one factor: added
  localization noise, truncation, missing observations.
* Simulated sets (new documented generator, paired seeds): ``sim_id`` control,
  ``sim_spatial_scale_x2`` and ``sim_diffusion_x4``. They are evaluated with
  every fold model.

Outputs go to ``--output`` (default results/milestone2_mlf_preliminary), which
must not already exist; nothing is overwritten. The v1 dataset is only read.

Run (PowerShell, repository root):
    $env:OMP_NUM_THREADS='1'
    .\\.venv\\Scripts\\python.exe examples\\run_milestone2_evaluation.py --n-jobs 4
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
# The existing SVM baseline uses SVC(probability=True), deprecated in sklearn 1.9; behaviour is unchanged.
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import (  # noqa: E402
    MOTION_TO_COARSE_CATEGORY,
    build_random_forest_baseline,
    build_svm_baseline,
    classify_trajectories_rule_based,
)
from src.evaluation.ood_benchmark import SHIFT_PRESETS, generate_evaluation_set  # noqa: E402
from src.evaluation.robustness import (  # noqa: E402
    add_localization_noise,
    bootstrap_mean_ci,
    classification_metrics,
    drop_observations,
    multiclass_brier,
    truncate_tracks,
)
from src.features.feature_extraction import OBSERVABLE_FEATURE_COLUMNS, extract_trajectory_features  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig  # noqa: E402
from src.physics.mechanistic_features import (  # noqa: E402
    MLF_FEATURE_COLUMNS,
    extract_mechanistic_features,
    fit_track,
)

V1_DIR = REPO_ROOT / "data" / "synthetic" / "randomized_reconstruction_20261216"
CLASSES = ["brownian", "confined", "directed", "subdiffusion_ctrw", "switching"]

SPLIT_SEED = 20261216
PERTURB_SEED = 20261217
SIM_SEED = 20270101
MODEL_SEED = 42  # existing baseline default
BOOT_SEED = 0
N_SPLITS, N_REPEATS = 5, 4

# Phase 5.3 scale-reduced set (results/phase5_3_feature_ablation/report.md, set B).
SCALE_REDUCED = [
    "num_missing_frames", "net_to_rg_ratio", "trajectory_efficiency", "directional_persistence",
    "mean_turning_angle", "std_turning_angle", "displacement_autocorrelation_lag1",
    "zero_step_fraction", "anomalous_exponent_alpha", "anomalous_fit_r2", "anomalous_fit_rmse_log",
]
# Shortcut probes (features carrying absolute spatial scale or length only).
SCALE_ONLY = [
    "path_length", "net_displacement", "mean_step_length", "median_step_length", "std_step_length",
    "mean_squared_step_displacement", "radius_of_gyration", "mean_speed", "anomalous_k_alpha",
]
LENGTH_ONLY = ["num_observations"]
MLF = list(MLF_FEATURE_COLUMNS)
MLF_NO_LEN = [c for c in MLF if c != "mlf_num_increments"]
NU_MLF = [f"nu_{c}" for c in MLF]

V1_CONDITIONS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "clean": lambda df: df,
    "noise_add_0.03um": lambda df: add_localization_noise(df, 0.03, base_seed=PERTURB_SEED, condition_code=1),
    "noise_add_0.06um": lambda df: add_localization_noise(df, 0.06, base_seed=PERTURB_SEED, condition_code=2),
    "truncate_20obs": lambda df: truncate_tracks(df, 20),
    "truncate_10obs": lambda df: truncate_tracks(df, 10),
    "missing_p0.2": lambda df: drop_observations(df, 0.2, base_seed=PERTURB_SEED, condition_code=3),
    "missing_p0.4": lambda df: drop_observations(df, 0.4, base_seed=PERTURB_SEED, condition_code=4),
}


def learned_methods() -> dict[str, tuple[Callable[[], Any], list[str]]]:
    rf = lambda cols: (lambda: build_random_forest_baseline(random_state=MODEL_SEED, feature_columns=cols))  # noqa: E731
    svm = lambda cols: (lambda: build_svm_baseline(random_state=MODEL_SEED, feature_columns=cols))  # noqa: E731
    full = list(OBSERVABLE_FEATURE_COLUMNS)
    return {
        "RF_A_full": (rf(full), full),
        "SVM_A_full": (svm(full), full),
        "RF_B_scale_reduced": (rf(SCALE_REDUCED), SCALE_REDUCED),
        "SVM_B_scale_reduced": (svm(SCALE_REDUCED), SCALE_REDUCED),
        "RF_MLF": (rf(MLF), MLF),
        "SVM_MLF": (svm(MLF), MLF),
        "RF_MLF_no_length": (rf(MLF_NO_LEN), MLF_NO_LEN),
        "RF_MLF_noise_unaware": (rf(NU_MLF), NU_MLF),
        "RF_A_full_plus_MLF": (rf(full + MLF), full + MLF),
        "RF_probe_length_only": (rf(LENGTH_ONLY), LENGTH_ONLY),
        "RF_probe_scale_only": (rf(SCALE_ONLY), SCALE_ONLY),
    }


def _git(*args: str) -> str | None:
    try:
        proc = subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def load_v1() -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = pd.read_csv(V1_DIR / "trajectories.csv")[["track_id", "frame", "x", "y", "time"]]
    tracks = json.loads((V1_DIR / "ground_truth.json").read_text(encoding="utf-8"))["tracks"]
    labels = pd.DataFrame(
        {
            "track_id": [t["track_id"] for t in tracks],
            "motion_model": [t["motion_model"] for t in tracks],
            "state_labels": [t["state_labels"] for t in tracks],
            "realized_num_jumps": [t["realized_details"].get("num_jumps") for t in tracks],
            "num_observations_gt": [t["num_observations"] for t in tracks],
        }
    )
    return obs, labels.sort_values("track_id").reset_index(drop=True)


def compute_features(obs: pd.DataFrame, n_jobs: int, timing: dict[str, float]) -> pd.DataFrame:
    n_tracks = obs.track_id.nunique()
    t0 = time.perf_counter()
    feats = extract_trajectory_features(obs).set_index("track_id")
    timing["existing_features_s_per_track"] = (time.perf_counter() - t0) / n_tracks
    t0 = time.perf_counter()
    mlf = extract_mechanistic_features(obs, MechanisticFitConfig(), n_jobs=n_jobs).set_index("track_id")
    timing["mlf_wall_s_per_track"] = (time.perf_counter() - t0) / n_tracks
    nu = extract_mechanistic_features(obs, MechanisticFitConfig(noise_aware=False), n_jobs=n_jobs).set_index("track_id")
    nu = nu.rename(columns={c: f"nu_{c}" for c in nu.columns})
    return feats.join(mlf, how="outer").join(nu, how="outer").sort_index()


def switching_state_inference(obs: pd.DataFrame, labels: pd.DataFrame) -> dict[str, float]:
    """Per-step diffusive/directed decoding (M4) vs ground truth; consecutive frames only."""
    sw = labels[labels.motion_model == "switching"]
    correct, total, truth_all, pred_all = 0, 0, [], []
    for tid, states in zip(sw.track_id, sw.state_labels):
        g = obs[obs.track_id == tid].sort_values("frame")
        tf = fit_track(tid, g.frame.values, g.x.values, g.y.values, g.time.values)
        frames = g.frame.to_numpy()
        # Label k governs step k -> k+1; an increment spanning consecutive frames f -> f+1 has truth states[f].
        for k in range(len(frames) - 1):
            if frames[k + 1] - frames[k] != 1:
                continue
            truth = states[frames[k]] == "directed"
            pred = bool(tf.switching_posterior[k] > 0.5)
            truth_all.append(truth)
            pred_all.append(pred)
    truth_arr, pred_arr = np.array(truth_all), np.array(pred_all)
    majority = truth_arr.mean() >= 0.5
    def bal(p: np.ndarray) -> float:
        return float(0.5 * (np.mean(p[truth_arr]) + np.mean(~p[~truth_arr])))
    return {
        "n_steps": int(truth_arr.size),
        "fraction_directed_steps": float(truth_arr.mean()),
        "step_accuracy_M4": float(np.mean(pred_arr == truth_arr)),
        "step_balanced_accuracy_M4": bal(pred_arr),
        "step_accuracy_constant_majority": float(np.mean(truth_arr == majority)),
        "step_balanced_accuracy_constant_majority": 0.5,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(REPO_ROOT / "results" / "milestone2_mlf_preliminary"))
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--sim-tracks-per-class", type=int, default=100)
    parser.add_argument("--max-v1-tracks-per-class", type=int, default=None,
                        help="smoke testing only: use the first N v1 tracks of each class (>= 5)")
    args = parser.parse_args(argv)

    out = Path(args.output)
    if out.exists():
        print(f"ERROR: output directory {out} already exists; refusing to overwrite.", file=sys.stderr)
        return 2
    if out.resolve().is_relative_to(V1_DIR.resolve()):
        print("ERROR: outputs must not be written inside the benchmark directory.", file=sys.stderr)
        return 2
    (out / "features").mkdir(parents=True)
    started = time.time()

    obs_v1, lab_v1 = load_v1()
    if args.max_v1_tracks_per_class is not None:
        lab_v1 = lab_v1.groupby("motion_model", sort=True).head(args.max_v1_tracks_per_class)
        lab_v1 = lab_v1.sort_values("track_id").reset_index(drop=True)
        obs_v1 = obs_v1[obs_v1.track_id.isin(lab_v1.track_id)].reset_index(drop=True)
    track_ids = lab_v1.track_id.to_numpy()
    y_v1 = lab_v1.set_index("track_id").motion_model

    # ---- datasets and features ------------------------------------------------
    datasets: dict[str, tuple[pd.DataFrame, pd.Series]] = {}
    for name, fn in V1_CONDITIONS.items():
        datasets[name] = (fn(obs_v1), y_v1)
    sim_labels: dict[str, pd.DataFrame] = {}
    for name, spec in SHIFT_PRESETS.items():
        sim_obs, sim_lab = generate_evaluation_set(spec, tracks_per_class=args.sim_tracks_per_class, base_seed=SIM_SEED)
        datasets[name] = (sim_obs, sim_lab.set_index("track_id").motion_model)
        sim_labels[name] = sim_lab

    features: dict[str, pd.DataFrame] = {}
    runtime: dict[str, dict[str, float]] = {}
    for name, (obs, _) in datasets.items():
        print(f"[features] {name} ({obs.track_id.nunique()} tracks)", flush=True)
        timing: dict[str, float] = {}
        features[name] = compute_features(obs, args.n_jobs, timing)
        runtime[name] = timing
        features[name].to_csv(out / "features" / f"{name}.csv")

    # ---- splits ---------------------------------------------------------------
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SPLIT_SEED)
    folds = []
    for i, (tr, te) in enumerate(rskf.split(track_ids, y_v1.loc[track_ids].to_numpy())):
        folds.append({"fold_index": i, "repeat": i // N_SPLITS, "fold": i % N_SPLITS,
                      "train_track_ids": track_ids[tr].tolist(), "test_track_ids": track_ids[te].tolist()})
    (out / "splits.json").write_text(json.dumps({"seed": SPLIT_SEED, "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
                                                 "folds": folds}, indent=1), encoding="utf-8")

    # ---- training and prediction ----------------------------------------------
    methods = learned_methods()
    v1_conditions = list(V1_CONDITIONS)
    sim_conditions = list(SHIFT_PRESETS)
    pred_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    train_time: dict[str, list[float]] = defaultdict(list)
    clean = features["clean"]

    def record(method: str, cond: str, fold: dict, ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
               proba: np.ndarray | None, classes: list[str] | None) -> None:
        met = classification_metrics(y_true, y_pred, CLASSES)
        row = {"method": method, "condition": cond, "fold_index": fold["fold_index"], "repeat": fold["repeat"],
               "accuracy": met.accuracy, "balanced_accuracy": met.balanced_accuracy, "macro_f1": met.macro_f1,
               "brier": multiclass_brier(y_true, proba, classes) if proba is not None else np.nan}
        fold_rows.append(row)
        for tid, yt, yp in zip(ids, y_true, y_pred):
            pred_rows.append({"method": method, "condition": cond, "fold_index": fold["fold_index"],
                              "repeat": fold["repeat"], "track_id": int(tid), "true": yt, "pred": yp})

    for fold in folds:
        print(f"[fold] {fold['fold_index'] + 1}/{len(folds)}", flush=True)
        tr = np.array(sorted(fold["train_track_ids"]))
        te = np.array(sorted(fold["test_track_ids"]))
        y_tr = y_v1.loc[tr].to_numpy()
        targets = [(c, te, y_v1.loc[te].to_numpy()) for c in v1_conditions]
        targets += [(c, features[c].index.to_numpy(), datasets[c][1].loc[features[c].index].to_numpy())
                    for c in sim_conditions]
        for name, (factory, cols) in methods.items():
            model = factory()
            t0 = time.perf_counter()
            model.fit(clean.loc[tr, cols], y_tr)
            train_time[name].append(time.perf_counter() - t0)
            classes = list(model.classes_)
            for cond, ids, y_true in targets:
                x = features[cond].loc[ids, cols]
                proba = model.predict_proba(x)
                y_pred = model.predict(x)  # SVC: decision function, not the Platt probabilities
                record(name, cond, fold, ids, y_true, y_pred, proba, classes)
        for strategy in ("most_frequent", "stratified"):
            dummy = DummyClassifier(strategy=strategy, random_state=fold["fold_index"])
            dummy.fit(np.zeros((len(tr), 1)), y_tr)
            for cond, ids, y_true in targets:
                record(f"reference_{strategy}", cond, fold, ids, y_true,
                       dummy.predict(np.zeros((len(ids), 1))), None, None)
        for cond, ids, y_true in targets:
            for tag, col in (("MECH_BIC", "diag_bic_prediction"), ("MECH_BIC_noise_unaware", "nu_diag_bic_prediction")):
                record(tag, cond, fold, ids, y_true, features[cond].loc[ids, col].to_numpy(), None, None)

    preds = pd.DataFrame(pred_rows)
    preds["correct"] = (preds["true"] == preds["pred"]).astype(float)
    preds.to_csv(out / "predictions.csv", index=False)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)

    # ---- summaries ------------------------------------------------------------
    per_track = preds.groupby(["method", "condition", "track_id"])["correct"].mean()
    summary_rows = []
    for (method, cond), grp in fold_df.groupby(["method", "condition"]):
        acc_mean, lo, hi = bootstrap_mean_ci(per_track.loc[(method, cond)].to_numpy(), seed=BOOT_SEED)
        summary_rows.append({
            "method": method, "condition": cond,
            "accuracy_mean": grp.accuracy.mean(), "accuracy_sd_folds": grp.accuracy.std(ddof=1),
            "accuracy_ci95_low_tracks": lo, "accuracy_ci95_high_tracks": hi,
            "balanced_accuracy_mean": grp.balanced_accuracy.mean(),
            "macro_f1_mean": grp.macro_f1.mean(), "macro_f1_sd_folds": grp.macro_f1.std(ddof=1),
            "brier_mean": grp.brier.mean(),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary.csv", index=False)

    per_class_rows, conf_rows = [], []
    for (method, cond), grp in preds.groupby(["method", "condition"]):
        met = classification_metrics(grp["true"], grp["pred"], CLASSES)  # pooled over repeats / fold models
        pc = met.per_class.assign(method=method, condition=cond)
        per_class_rows.append(pc)
        cm = met.confusion.reset_index().melt(id_vars="true", var_name="pred", value_name="count")
        conf_rows.append(cm.assign(method=method, condition=cond))
    pd.concat(per_class_rows).to_csv(out / "per_class_metrics_pooled.csv", index=False)
    pd.concat(conf_rows).to_csv(out / "confusion_matrices_pooled.csv", index=False)

    # ---- paired hypothesis contrasts (bootstrap over tracks) -------------------
    def track_vec(method: str, cond: str) -> pd.Series:
        return per_track.loc[(method, cond)]

    def paired(label: str, vec: pd.Series) -> dict[str, Any]:
        mean, lo, hi = bootstrap_mean_ci(vec.to_numpy(), seed=BOOT_SEED)
        return {"contrast": label, "mean_difference": mean, "ci95_low": lo, "ci95_high": hi, "n_tracks": int(vec.size)}

    contrasts = []
    drop = lambda m, a, b: track_vec(m, a) - track_vec(m, b)  # noqa: E731
    contrasts.append(paired("H1 drop sim_id->scale_x2: RF_A_full", drop("RF_A_full", "sim_id", "sim_spatial_scale_x2")))
    contrasts.append(paired("H1 drop sim_id->scale_x2: RF_MLF", drop("RF_MLF", "sim_id", "sim_spatial_scale_x2")))
    contrasts.append(paired("H1 drop sim_id->scale_x2: RF_B_scale_reduced", drop("RF_B_scale_reduced", "sim_id", "sim_spatial_scale_x2")))
    contrasts.append(paired("H1 (RF_A drop) - (RF_MLF drop)", drop("RF_A_full", "sim_id", "sim_spatial_scale_x2") - drop("RF_MLF", "sim_id", "sim_spatial_scale_x2")))
    contrasts.append(paired("H2 RF_MLF - RF_MLF_noise_unaware @ noise_add_0.06um", track_vec("RF_MLF", "noise_add_0.06um") - track_vec("RF_MLF_noise_unaware", "noise_add_0.06um")))
    contrasts.append(paired("H2b RF_MLF - RF_MLF_noise_unaware @ clean", track_vec("RF_MLF", "clean") - track_vec("RF_MLF_noise_unaware", "clean")))
    contrasts.append(paired("H3 (RF_B drop) - (RF_MLF drop) clean->missing_p0.4", drop("RF_B_scale_reduced", "clean", "missing_p0.4") - drop("RF_MLF", "clean", "missing_p0.4")))
    contrasts.append(paired("H4 RF_MLF - RF_B_scale_reduced @ clean", track_vec("RF_MLF", "clean") - track_vec("RF_B_scale_reduced", "clean")))
    contrasts.append(paired("RF_MLF - RF_A_full @ clean", track_vec("RF_MLF", "clean") - track_vec("RF_A_full", "clean")))
    contrasts.append(paired("RF_MLF - MECH_BIC @ clean", track_vec("RF_MLF", "clean") - track_vec("MECH_BIC", "clean")))
    contrasts.append(paired("RF_MLF - RF_MLF_no_length @ clean", track_vec("RF_MLF", "clean") - track_vec("RF_MLF_no_length", "clean")))
    contrasts.append(paired("RF_A_full_plus_MLF - RF_A_full @ clean", track_vec("RF_A_full_plus_MLF", "clean") - track_vec("RF_A_full", "clean")))
    for cond in v1_conditions[1:] + sim_conditions:
        contrasts.append(paired(f"RF_MLF - RF_A_full @ {cond}", track_vec("RF_MLF", cond) - track_vec("RF_A_full", cond)))
        contrasts.append(paired(f"RF_MLF - RF_B_scale_reduced @ {cond}", track_vec("RF_MLF", cond) - track_vec("RF_B_scale_reduced", cond)))
    pd.DataFrame(contrasts).to_csv(out / "paired_contrasts.csv", index=False)

    # ---- subgroup: trajectory length (clean, in distribution) -----------------
    n_obs = lab_v1.set_index("track_id").num_observations_gt
    sub_rows = []
    for method in ("RF_A_full", "RF_B_scale_reduced", "RF_MLF", "MECH_BIC"):
        vec = track_vec(method, "clean")
        for label, mask in (("n_obs<=45", n_obs.loc[vec.index] <= 45), ("n_obs>45", n_obs.loc[vec.index] > 45)):
            mean, lo, hi = bootstrap_mean_ci(vec[mask.to_numpy()].to_numpy(), seed=BOOT_SEED)
            sub_rows.append({"method": method, "subgroup": label, "n_tracks": int(mask.sum()),
                             "accuracy": mean, "ci95_low": lo, "ci95_high": hi})
    pd.DataFrame(sub_rows).to_csv(out / "subgroup_length_clean.csv", index=False)

    # ---- rule-based coarse baseline -------------------------------------------
    rule_rows = []
    for cond in v1_conditions + sim_conditions:
        feats = features[cond]
        rule_pred = classify_trajectories_rule_based(feats[list(OBSERVABLE_FEATURE_COLUMNS)].reset_index(drop=True))
        truth = datasets[cond][1].loc[feats.index].map(MOTION_TO_COARSE_CATEGORY).to_numpy()
        rule_rows.append({"condition": cond, "coarse_accuracy": float(np.mean(rule_pred.to_numpy() == truth)),
                          "coarse_balanced_accuracy": float(classification_metrics(truth, rule_pred.to_numpy(), sorted(set(truth))).balanced_accuracy),
                          "n_tracks": int(len(truth))})
    pd.DataFrame(rule_rows).to_csv(out / "rule_based_coarse.csv", index=False)

    # ---- switching per-step state inference (diagnostic, v1 switching tracks) --
    state_rows = []
    for cond in ("clean", "noise_add_0.06um", "truncate_20obs"):
        res = switching_state_inference(datasets[cond][0], lab_v1)
        state_rows.append({"condition": cond, **res})
    pd.DataFrame(state_rows).to_csv(out / "switching_state_inference.csv", index=False)

    # ---- configuration and provenance -----------------------------------------
    config = {
        "milestone": "2 (preliminary)",
        "dataset": str(V1_DIR.relative_to(REPO_ROOT)),
        "seeds": {"split": SPLIT_SEED, "perturbation": PERTURB_SEED, "simulation": SIM_SEED,
                  "model": MODEL_SEED, "bootstrap": BOOT_SEED},
        "cv": {"n_splits": N_SPLITS, "n_repeats": N_REPEATS, "type": "RepeatedStratifiedKFold (track-level)"},
        "v1_conditions": v1_conditions,
        "sim_conditions": {k: vars(v) for k, v in SHIFT_PRESETS.items()},
        "sim_tracks_per_class": args.sim_tracks_per_class,
        "max_v1_tracks_per_class": args.max_v1_tracks_per_class,
        "methods": {k: v[1] for k, v in methods.items()},
        "mechanistic_fit_config": vars(MechanisticFitConfig()),
        "hyperparameter_tuning": "none (existing baseline defaults: RF 200 trees, SVM C=1, gamma=scale, balanced)",
        "training_data": "clean v1 training folds only; rows sorted by track_id",
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "platform": platform.platform()},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_status_porcelain": _git("status", "--porcelain"),
        "runtime_feature_extraction": runtime,
        "mean_training_time_s": {k: float(np.mean(v)) for k, v in train_time.items()},
        "total_wall_time_s": time.time() - started,
        "cnn": "not run: PyTorch is not installed locally (by policy). splits.json allows a Colab run on identical folds.",
    }
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str), encoding="utf-8")
    print(f"done in {config['total_wall_time_s']:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
