"""Phase 3.1: conditional reliability audit of the Milestone 3 Colab identifiability run.

Reads the results ZIP in place (never modified), verifies every shard, and then:
  * fits Q / F / Q+F scale models per class on CALIBRATION tracks only;
  * evaluates on HELD-OUT tracks: pooled and within-condition Spearman, Gaussian NLL,
    Wald and split-conformal coverage and width by stratum, identifiability rates.

Usage:
  python examples/run_phase3_1_conditional_reliability_audit.py --zip <archive> --out results/phase3_1_conditional_reliability_audit
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import collect_provenance, sha256_file, write_json_atomic  # noqa: E402
from src.evaluation.conditional_reliability import (  # noqa: E402
    ALPHA,
    FEATURE_SETS,
    RIDGE,
    ScaleModel,
    build_observable_features,
    conformal_multiplier,
    gaussian_nll,
    spearman,
    stratified_bootstrap_indices,
    within_group_mean_rho,
)

MATCHED = {"brownian": "brownian", "directed": "directed", "confined": "confined"}
N_BOOT = 2000
BOOT_SEED = 31
SOURCES = ["examples/run_phase3_1_conditional_reliability_audit.py", "src/evaluation/conditional_reliability.py"]


# ---------------------------------------------------------------------------
# 1. Load and verify
# ---------------------------------------------------------------------------

def load_and_verify(zpath: Path) -> tuple[pd.DataFrame, dict, dict]:
    z = zipfile.ZipFile(zpath)
    names = z.namelist()
    root = names[0].split("/")[0] + "/"
    cfg = json.loads(z.read(root + "run_config.json"))
    expected = {f"{c['name']}_rep{r:02d}" for c in cfg["conditions"] for r in range(cfg["replicates"])}
    csvs = {n.split("/")[-1][:-4]: n for n in names if "/shards/" in n and n.endswith(".csv")}
    report = {"expected_shards": len(expected), "csv_found": len(csvs),
              "missing": sorted(expected - set(csvs)), "unexpected": sorted(set(csvs) - expected),
              "hash_mismatch": [], "row_mismatch": [], "condition_mismatch": []}
    parts = []
    for name in sorted(expected & set(csvs)):
        data = z.read(csvs[name])
        done = json.loads(z.read(csvs[name][:-4] + ".done.json"))
        if hashlib.sha256(data).hexdigest() != done["sha256"]:
            report["hash_mismatch"].append(name)
        df = pd.read_csv(io.BytesIO(data))
        if len(df) != done["rows"]:
            report["row_mismatch"].append(name)
        if not (df["condition"] == done["condition"]).all() or not name.startswith(done["condition"]):
            report["condition_mismatch"].append(name)
        parts.append(df)
    raw = pd.concat(parts, ignore_index=True)
    report["n_rows"] = len(raw)
    report["track_id_unique"] = bool(raw.track_id.is_unique)
    report["split_is_track_id_parity"] = bool((raw.split == np.where(raw.track_id % 2 == 0, "calibration", "heldout")).all())
    report["ok"] = (not report["missing"] and not report["unexpected"] and not report["hash_mismatch"]
                    and not report["row_mismatch"] and not report["condition_mismatch"]
                    and report["track_id_unique"] and report["split_is_track_id_parity"])
    provs = [json.loads(l) for l in z.read(root + "provenance_runs.jsonl").decode().splitlines() if l.strip()]
    report["n_run_sessions"] = len(provs)
    report["source_hashes_identical_across_sessions"] = all(p["source_sha256"] == provs[0]["source_sha256"] for p in provs)
    report["run_environment"] = {k: provs[0][k] for k in ("python", "packages", "platform")}
    report["run_source_sha256"] = provs[0]["source_sha256"]
    report["git_head_recorded"] = provs[0]["git_head"]
    summaries = sorted({n.split("/")[1] for n in names if n.split("/")[1].startswith("summary_")})
    report["archived_overall"] = json.loads(z.read(f"{root}{summaries[-1]}/overall_heldout.json")) if summaries else None
    return raw, cfg, report


def matched_table(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls, model in MATCHED.items():
        sub = raw[raw.truth_nominal_label == cls].copy()
        feats = build_observable_features(sub, model)
        t = pd.DataFrame({
            "track_id": sub.track_id, "class": cls, "condition": sub.condition, "split": sub.split,
            "fit_status": sub[f"{model}_fit_status"], "D_status": sub[f"{model}_D_status"],
            "D_conditional": sub[f"{model}_D_conditional"].astype(str).str.lower().eq("true"),
            "sigma_status": sub[f"{model}_sigma_status"], "fisher_se": sub[f"{model}_D_se"].astype(float),
            "e": np.log(sub[f"{model}_D_estimate"].astype(float)) - np.log(sub.truth_D.astype(float)),
        })
        rows.append(pd.concat([t, feats], axis=1))
    m = pd.concat(rows, ignore_index=True)
    m["abs_e"] = m.e.abs()
    parts = m.condition.str.extract(r"n(?P<n>\d+)_noise-(?P<noise>\w+)_gaps-(?P<gaps>\w+)")
    m["n_frames"] = parts.n.astype(int)
    m["noise"] = parts.noise
    m["gaps"] = parts.gaps
    m["fisher_finite"] = np.isfinite(m.fisher_se) & (m.fisher_se > 0) & np.isfinite(m.e)
    return m


# ---------------------------------------------------------------------------
# 2. Fit on calibration, predict on held-out
# ---------------------------------------------------------------------------

def fit_predict(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per class: fit Q/F/QF scale models and conformal multipliers on calibration tracks only."""
    out, coefs = [], []
    for cls, g in m.groupby("class"):
        g = g.copy()
        cal = g[(g.split == "calibration") & g.fisher_finite]
        g["s_fisher_raw"] = g.fisher_se
        for name, feats in FEATURE_SETS.items():
            model = ScaleModel(feats).fit(cal, cal.e.to_numpy())
            g[f"s_{name}"] = model.predict_scale(g)
            coefs.append({"class": cls, "predictor": name, "n_calibration": len(cal), "converged": model.converged_,
                          **{f"coef_{k}": v for k, v in zip(("intercept",) + feats, model.coef_)}})
        cal = g[(g.split == "calibration") & g.fisher_finite]  # re-slice: now carries predicted scales
        for name in ("fisher_raw",) + tuple(FEATURE_SETS):
            k = conformal_multiplier(cal.abs_e.to_numpy(), cal[f"s_{name}"].to_numpy())
            g[f"k_{name}"] = k
            coefs.append({"class": cls, "predictor": name, "conformal_k95": k, "n_calibration": len(cal)})
        out.append(g)
    return pd.concat(out), pd.DataFrame(coefs)


PREDICTORS = ("quality", "fisher_raw", "fisher", "quality_fisher")


def ranking_and_nll(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Held-out comparison on the common subset (finite Fisher SE), with paired stratified bootstrap."""
    rng = np.random.default_rng(BOOT_SEED)
    rows, contrasts = [], []
    for cls, g in h.groupby("class"):
        g = g[g.fisher_finite].reset_index(drop=True)
        groups = g.condition.to_numpy()

        def stats(d: pd.DataFrame) -> dict[str, float]:
            r = {}
            for p in PREDICTORS:
                r[f"pooled_rho_{p}"] = spearman(d[f"s_{p}"], d.abs_e)
                r[f"within_rho_{p}"] = within_group_mean_rho(d, f"s_{p}", "abs_e", "condition")
                r[f"nll_{p}"] = float(np.mean(gaussian_nll(d.e.to_numpy(), d[f"s_{p}"].to_numpy())))
            return r

        point = stats(g)
        boots = [stats(g.iloc[stratified_bootstrap_indices(groups, rng)]) for _ in range(N_BOOT)]
        bdf = pd.DataFrame(boots)
        for p in PREDICTORS:
            for metric in ("pooled_rho", "within_rho", "nll"):
                key = f"{metric}_{p}"
                rows.append({"class": cls, "predictor": p, "metric": metric, "estimate": point[key],
                             "ci_low": float(bdf[key].quantile(0.025)), "ci_high": float(bdf[key].quantile(0.975)),
                             "n_heldout": len(g), "n_conditions": int(g.condition.nunique())})
        for metric in ("pooled_rho", "within_rho", "nll"):
            for a, b in (("fisher", "quality"), ("fisher_raw", "quality"), ("quality_fisher", "fisher"), ("quality_fisher", "quality")):
                diff = bdf[f"{metric}_{a}"] - bdf[f"{metric}_{b}"]
                contrasts.append({"class": cls, "metric": metric, "contrast": f"{a} - {b}",
                                  "estimate": point[f"{metric}_{a}"] - point[f"{metric}_{b}"],
                                  "ci_low": float(diff.quantile(0.025)), "ci_high": float(diff.quantile(0.975)),
                                  "better_if": "positive" if metric != "nll" else "negative"})
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def within_condition_table(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(BOOT_SEED + 1)
    for (cls, cond), g in h[h.fisher_finite].groupby(["class", "condition"]):
        se = g.fisher_se.to_numpy()
        oracle = np.mean([spearman(se, np.abs(se * rng.standard_normal(len(se)))) for _ in range(200)])
        rows.append({"class": cls, "condition": cond, "n_heldout": len(g), "oracle_rho_fisher": oracle,
                     "fisher_se_cv": float(np.std(np.log(se))),
                     **{f"rho_{p}": spearman(g[f"s_{p}"], g.abs_e) for p in PREDICTORS}})
    return pd.DataFrame(rows)


def coverage_table(h: pd.DataFrame) -> pd.DataFrame:
    """Coverage and width of 95% intervals on held-out tracks.

    population="finite_se": tracks with a finite Fisher SE, the same population the conformal
    multipliers were calibrated on (primary). The fraction of each stratum that is excluded
    (Fisher abstains: non-finite SE) is reported as ``fisher_abstain_fraction``.
    population="nonfinite_se": the excluded tracks, quality interval only (secondary; its
    multiplier was calibrated on finite-SE tracks, so exchangeability does not hold).
    Revision r2: r1 imputed a median SE for non-finite tracks (fitted models) or counted infinite
    intervals as covering (raw Fisher); both were wrong and are superseded.
    """
    rows = []
    defs = {"wald_fisher_raw": ("fisher_raw", 1.959964), "conformal_fisher_raw": ("fisher_raw", None),
            "conformal_fisher": ("fisher", None), "conformal_quality": ("quality", None),
            "conformal_quality_fisher": ("quality_fisher", None)}
    for strat in (["class"], ["class", "n_frames"], ["class", "noise"], ["class", "gaps"], ["class", "n_frames", "noise", "gaps"]):
        for key, g_all in h.groupby(strat):
            key = key if isinstance(key, tuple) else (key,)
            abstain = float((~g_all.fisher_finite).mean())
            for population, g, names in (("finite_se", g_all[g_all.fisher_finite], tuple(defs)),
                                         ("nonfinite_se", g_all[~g_all.fisher_finite], ("conformal_quality",))):
              for name in names:
                p, z = defs[name]
                s = g[f"s_{p}"].to_numpy(float)
                k = z if z is not None else g_all[f"k_{p}"].iloc[0]  # per-class constant
                half = np.where(np.isfinite(s), k * s, np.inf)
                valid = np.isfinite(g.e.to_numpy())
                covered = np.abs(g.e.to_numpy()[valid]) <= half[valid]
                n = int(valid.sum())
                cov = float(covered.mean()) if n else math.nan
                lo_ok = 0.95 - 1.96 * math.sqrt(0.95 * 0.05 / n) if n else math.nan
                rows.append({"stratum": "+".join(strat), **dict(zip(strat, key)), "population": population,
                             "fisher_abstain_fraction": abstain, "interval": name, "n": n,
                             "coverage": cov, "binomial_lower_95": lo_ok,
                             "undercovers": bool(cov < lo_ok) if n else None,
                             "infinite_fraction": float(np.mean(~np.isfinite(half[valid]))) if n else math.nan,
                             "median_width_logD": float(np.median(2 * half[valid])) if n else math.nan})
    return pd.DataFrame(rows)


def at_bound_sensitivity(h: pd.DataFrame) -> pd.DataFrame:
    """Point estimates of rho with and without D-at-bound tracks (an observable flag). No CIs."""
    rows = []
    for cls, g in h[h.fisher_finite].groupby("class"):
        for label, d in (("all_finite_se", g), ("excluding_D_at_bound", g[g.D_status != "at_bound"])):
            rows.append({"class": cls, "subset": label, "n": len(d),
                         **{f"pooled_rho_{p}": spearman(d[f"s_{p}"], d.abs_e) for p in PREDICTORS},
                         **{f"within_rho_{p}": within_group_mean_rho(d, f"s_{p}", "abs_e", "condition") for p in PREDICTORS}})
    return pd.DataFrame(rows)


def identifiability_rates(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strat in (["class"], ["class", "n_frames"], ["class", "noise"], ["class", "gaps"]):
        for key, g in h.groupby(strat):
            key = key if isinstance(key, tuple) else (key,)
            rows.append({"stratum": "+".join(strat), **dict(zip(strat, key)), "n": len(g),
                         "fit_not_ok": float((g.fit_status != "ok").mean()),
                         "fisher_se_nonfinite": float((~g.fisher_finite).mean()),
                         "D_non_identifiable": float((g.D_status == "non_identifiable").mean()),
                         "D_at_bound": float((g.D_status == "at_bound").mean()),
                         "D_weakly_identified": float((g.D_status == "weakly_identified").mean()),
                         "D_not_assessed": float((g.D_status == "not_assessed").mean()),
                         "D_se_conditional_on_fixed_sigma": float(g.D_conditional.mean()),
                         "sigma_not_identified": float((g.sigma_status != "identified").mean())})
    return pd.DataFrame(rows)


def conditional_split(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cls, cond_flag), g in h[h.fisher_finite].groupby(["class", "D_conditional"]):
        rows.append({"class": cls, "D_se_conditional": bool(cond_flag), "n": len(g),
                     "pooled_rho_fisher_raw": spearman(g.fisher_se, g.abs_e),
                     "within_rho_fisher_raw": within_group_mean_rho(g, "fisher_se", "abs_e", "condition"),
                     "wald_coverage": float(np.mean(g.abs_e <= 1.959964 * g.fisher_se))})
    return pd.DataFrame(rows)


def plots(h: pd.DataFrame, rank: pd.DataFrame, wc: pd.DataFrame, cov: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = sorted(h["class"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ("pooled_rho", "within_rho")):
        r = rank[rank.metric == metric]
        w = 0.2
        for i, p in enumerate(PREDICTORS):
            rr = r[r.predictor == p].set_index("class").reindex(classes)
            x = np.arange(len(classes)) + (i - 1.5) * w
            ax.errorbar(x, rr.estimate, yerr=[rr.estimate - rr.ci_low, rr.ci_high - rr.estimate], fmt="o", label=p, capsize=3)
        ax.set_xticks(range(len(classes)), classes)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"held-out {metric.replace('_', ' ')} (95% bootstrap CI)")
        ax.set_ylabel("Spearman rho(predicted s, |log-D error|)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rho_pooled_vs_within.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, cls in zip(axes, classes):
        w = wc[wc["class"] == cls]
        ax.scatter(w.oracle_rho_fisher, w.rho_fisher_raw, label="Fisher (raw)", s=18)
        ax.scatter(w.oracle_rho_fisher, w.rho_quality, label="quality", s=18, marker="x")
        ax.plot([-0.2, 1], [-0.2, 1], "k--", lw=0.7)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(f"{cls}: per-condition held-out rho")
        ax.set_xlabel("oracle rho (if errors were exactly N(0, SE^2))")
    axes[0].set_ylabel("observed rho")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "within_condition_rho_vs_oracle.png", dpi=130)
    plt.close(fig)

    c = cov[(cov.stratum == "class+n_frames") & (cov.population == "finite_se")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, cls in zip(axes, classes):
        for name in ("wald_fisher_raw", "conformal_fisher", "conformal_quality", "conformal_quality_fisher"):
            cc = c[(c["class"] == cls) & (c.interval == name)].sort_values("n_frames")
            ax.plot(cc.n_frames, cc.coverage, "o-", label=name)
        ax.axhline(0.95, color="k", lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_title(f"{cls}: held-out coverage by track length")
        ax.set_xlabel("frames")
    axes[0].set_ylabel("coverage of 95% interval")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "coverage_by_length.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    zpath, out = Path(args.zip), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    zip_sha = sha256_file(zpath)
    raw, cfg, report = load_and_verify(zpath)
    if not report["ok"]:
        raise SystemExit(f"integrity verification failed: {json.dumps(report, default=str)[:2000]}")
    m = matched_table(raw)

    # Reproduce the archived pooled rho (same definition as the runner's summary) as a sanity check.
    held_all = m[m.split == "heldout"]
    rep = held_all[np.isfinite(held_all.fisher_se) & np.isfinite(held_all.abs_e)]
    report["reproduced_pooled_rho"] = spearman(rep.fisher_se, rep.abs_e)

    h_full, coefs = fit_predict(m)
    h = h_full[h_full.split == "heldout"].copy()
    rank, contrasts = ranking_and_nll(h)
    wc = within_condition_table(h)
    cov = coverage_table(h)
    ident = identifiability_rates(h)
    cond = conditional_split(h)
    bound = at_bound_sensitivity(h)

    out.mkdir(parents=True)
    write_json_atomic(out / "verification.json", {**report, "archive_path": str(zpath), "archive_sha256": zip_sha})
    rank.to_csv(out / "ranking_and_nll_heldout.csv", index=False)
    contrasts.to_csv(out / "paired_contrasts_heldout.csv", index=False)
    wc.to_csv(out / "within_condition_rho_heldout.csv", index=False)
    cov.to_csv(out / "coverage_heldout.csv", index=False)
    ident.to_csv(out / "identifiability_rates_heldout.csv", index=False)
    cond.to_csv(out / "conditional_se_split_heldout.csv", index=False)
    bound.to_csv(out / "at_bound_sensitivity_heldout.csv", index=False)
    coefs.to_csv(out / "calibration_fitted_parameters.csv", index=False)
    write_json_atomic(out / "config.json", {
        "archive_sha256": zip_sha, "run_config": cfg, "matched_models": MATCHED, "feature_sets": FEATURE_SETS,
        "ridge": RIDGE, "alpha": ALPHA, "n_bootstrap": N_BOOT, "bootstrap_seed": BOOT_SEED,
        "split_rule": "track_id even -> calibration, odd -> held-out (set by the runner before outcomes)",
        "fitted_on": "calibration tracks with finite Fisher SE, per class",
        "evaluated_on": "held-out tracks only",
        "provenance": collect_provenance(SOURCES)})
    plots(h, rank, wc, cov, out)
    print(json.dumps({"verification_ok": report["ok"], "reproduced_pooled_rho": report["reproduced_pooled_rho"],
                      "archived_rho": (report["archived_overall"] or {}).get("spearman_rho")}, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
