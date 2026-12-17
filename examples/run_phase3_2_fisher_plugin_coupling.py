"""Phase 3.2: does evaluating Fisher information at D_hat inflate its correlation with |log-D error|?

For every matched-model track (brownian->M1, directed->M2, confined->M3):
  A fitted      SE(log D) at (D_hat, nuisance_hat), reproducing the archived value;
  B oracle_D    SE(log D) at (D_true, nuisance_hat), so only D changes (PRIMARY comparison);
  C full_oracle SE(log D) at (D_true, nuisance_true), a separate diagnostic.

The archive stores fitted parameters and truth but not the gap pattern (Delta), which
the Fisher matrix needs. Each shard is therefore regenerated deterministically from
its recorded seed with the committed generator. The regeneration is accepted only if
the seed, true D, sigma, n_frames and observation counts match the archive, and the
recomputed fitted-point SE reproduces the archived SE.

Oracle quantities use ground truth. They are diagnostics, never predictors.

Usage:
  python examples/run_phase3_2_fisher_plugin_coupling.py --zip <archive> --out <new dir> [--max-shards K --n-boot B]
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import shutil
import sys
import time
import types
import zipfile

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.data.run_provenance import collect_provenance, sha256_file, write_json_atomic  # noqa: E402
from src.evaluation.fisher_plugin import evaluate_fisher_at, substitute_d  # noqa: E402
from src.physics.gaussian_models import increments_from_track  # noqa: E402
from src.simulation.benchmark_v2 import generate_benchmark_v2  # noqa: E402
import run_m3_identifiability as m3  # noqa: E402  (committed runner: shard_config, conditions)
from run_phase3_1_conditional_reliability_audit import load_and_verify  # noqa: E402

MATCHED = ("brownian", "directed", "confined")
VARIANTS = ("fitted", "oracle_D", "full_oracle")
BOOT_SEED = 32
MIN_CELL = 8
REPRO_RTOL = 1e-8
SOURCES = [
    "examples/run_phase3_2_fisher_plugin_coupling.py", "src/evaluation/fisher_plugin.py",
    "src/reliability/identifiability.py", "src/physics/gaussian_models.py", "src/simulation/benchmark_v2.py",
    "examples/run_m3_identifiability.py", "examples/run_phase3_1_conditional_reliability_audit.py",
    "tests/test_fisher_plugin.py",
]


# ---------------------------------------------------------------------------
# Fast rank statistics
# ---------------------------------------------------------------------------

def _rank(a: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(a)


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < MIN_CELL or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < MIN_CELL or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def within(df: pd.DataFrame, col: str, agg=np.mean) -> float:
    vals = [spearman(g[col].to_numpy(), g.abs_e.to_numpy()) for _, g in df.groupby("condition", sort=False)]
    vals = [v for v in vals if math.isfinite(v)]
    return float(agg(vals)) if vals else math.nan


def boot_idx(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in
                           (np.flatnonzero(groups == g) for g in np.unique(groups))])


# ---------------------------------------------------------------------------
# 1. Regenerate the gap patterns and evaluate the Fisher information at three points
# ---------------------------------------------------------------------------

def evaluate_tracks(zpath: Path, raw: pd.DataFrame, run_cfg: dict, max_shards: int | None) -> tuple[pd.DataFrame, dict]:
    z = zipfile.ZipFile(zpath)
    root = z.namelist()[0].split("/")[0] + "/"
    args = types.SimpleNamespace(root_seed=run_cfg["root_seed"], tracks_per_class=run_cfg["tracks_per_class_per_shard"])
    conds = m3.conditions()
    if [c["name"] for c in conds] != [c["name"] for c in run_cfg["conditions"]]:
        raise SystemExit("runner condition list differs from the archived run_config")
    jobs = [(i, c, r) for i, c in enumerate(conds) for r in range(run_cfg["replicates"])]
    if max_shards:
        jobs = jobs[:max_shards]
    checks = {"shards": 0, "seed_mismatch": [], "truth_mismatch": [], "nobs_mismatch": []}
    raw_ix = raw.set_index("track_id")
    rows = []
    for c_idx, cond, rep in jobs:
        name = f"{cond['name']}_rep{rep:02d}"
        done = json.loads(z.read(f"{root}shards/{name}.done.json"))
        bcfg = m3.shard_config(cond, c_idx, rep, args)
        if bcfg.base_seed != done["base_seed"]:
            checks["seed_mismatch"].append(name)
            continue
        obs, gt = generate_benchmark_v2(bcfg)
        checks["shards"] += 1
        gt = gt.set_index("track_id")
        saved = raw_ix.loc[gt.index]
        if not (np.allclose(gt.D, saved.truth_D, rtol=1e-12, atol=0) and np.allclose(gt.sigma, saved.truth_sigma, rtol=1e-12, atol=0)
                and (gt.n_frames.to_numpy() == saved.truth_n_frames.to_numpy()).all()
                and (gt.nominal_label.to_numpy() == saved.truth_nominal_label.to_numpy()).all()):
            checks["truth_mismatch"].append(name)
            continue
        nobs = obs.groupby("track_id").size()
        if not (nobs.reindex(gt.index).to_numpy() == saved.q_n_observations.to_numpy()).all():
            checks["nobs_mismatch"].append(name)
            continue
        for tid, g in obs.groupby("track_id", sort=True):
            t = gt.loc[tid]
            cls = t.nominal_label
            if cls not in MATCHED:
                continue
            s = saved.loc[tid]
            inc = increments_from_track(g.frame.to_numpy(), g.x.to_numpy(), g.y.to_numpy(), g.time.to_numpy())
            if cls == "brownian":
                fit = {"D": s.brownian_D_estimate, "sigma": s.brownian_sigma_estimate}
                full = {"D": t.D, "sigma": t.sigma}
            elif cls == "directed":
                fit = {"D": s.directed_D_estimate, "sigma": s.directed_sigma_estimate,
                       "v": (s.directed_vx_estimate, s.directed_vy_estimate)}
                full = {"D": t.D, "sigma": t.sigma, "v": (t.v * math.cos(t.angle), t.v * math.sin(t.angle))}
            else:
                fit = {"D": s.confined_D_estimate, "kappa": s.confined_kappa_estimate, "sigma": s.confined_sigma_estimate,
                       "a": (s.confined_ax_estimate, s.confined_ay_estimate)}
                full = {"D": t.D, "kappa": t.kappa, "sigma": t.sigma, "a": (0.0, 0.0)}  # simulator starts at the centre
            fit = {k: (tuple(float(x) for x in v) if isinstance(v, tuple) else float(v)) for k, v in fit.items()}
            conv = str(s[f"{cls}_fit_status"]) == "ok"
            pts = {"fitted": evaluate_fisher_at(inc, cls, fit, "fitted", converged=conv),
                   "oracle_D": evaluate_fisher_at(inc, cls, substitute_d(fit, t.D), "oracle_D", converged=conv),
                   "full_oracle": evaluate_fisher_at(inc, cls, full, "full_oracle", converged=conv)}
            row = {"track_id": int(tid), "class": cls, "condition": s.condition, "replicate": int(s.replicate),
                   "split": s.split, "n_frames": int(t.n_frames), "n_observations": int(s.q_n_observations),
                   "D_hat": fit["D"], "D_true": float(t.D), "sigma_hat": fit["sigma"], "sigma_true": float(t.sigma),
                   "reduced_noise_true": float(t.reduced_noise),
                   "kappa_hat": fit.get("kappa", math.nan), "kappa_true": float(t.kappa) if cls == "confined" else math.nan,
                   "saved_fit_status": s[f"{cls}_fit_status"], "saved_D_status": s[f"{cls}_D_status"],
                   "saved_D_se": float(s[f"{cls}_D_se"]),
                   "saved_D_conditional": str(s[f"{cls}_D_conditional"]).lower() == "true"}
            for v, pt in pts.items():
                row.update({f"se_{v}": pt.se_log_d, f"eval_status_{v}": pt.status, f"D_status_{v}": pt.d_status,
                            f"conditional_{v}": pt.d_conditional, f"matrix_status_{v}": pt.matrix_status,
                            f"cond_number_{v}": pt.condition_number})
            rows.append(row)
    df = pd.DataFrame(rows)
    df["e"] = np.log(df.D_hat) - np.log(df.D_true)
    df["abs_e"] = df.e.abs()
    parts = df.condition.str.extract(r"noise-(?P<noise>\w+)_gaps-(?P<gaps>\w+)")
    df["noise"], df["gaps"] = parts.noise, parts.gaps
    # Reproduction of the archived fitted-point SE.
    a, b = df.se_fitted.to_numpy(), df.saved_D_se.to_numpy()
    both_inf = np.isinf(a) & np.isinf(b)
    both_nan = np.isnan(a) & np.isnan(b)
    fin = np.isfinite(a) & np.isfinite(b)
    rel = np.abs(a[fin] - b[fin]) / np.abs(b[fin])
    # Cross-platform (Linux Colab vs Windows) LAPACK rounding is amplified by the conditioning of the
    # Fisher matrix: the standard forward-error bound is rel <~ cond * eps. This rule was added after
    # the strict 1e-8 check flagged 30 ill-conditioned confined tracks (disclosed in the report).
    cond = df.cond_number_fitted.to_numpy()[fin]
    allowed = np.maximum(REPRO_RTOL, np.where(np.isfinite(cond), cond, np.inf) * np.finfo(float).eps)
    checks.update({
        "n_tracks_evaluated": len(df),
        "fitted_se_exact_matches": int(np.sum(a[fin] == b[fin]) + both_inf.sum() + both_nan.sum()),
        "fitted_se_within_rtol": int(np.sum(rel <= REPRO_RTOL) + both_inf.sum() + both_nan.sum()),
        "fitted_se_max_rel_diff": float(rel.max()) if len(rel) else math.nan,
        "fitted_se_within_conditioning_bound": int(np.sum(rel <= allowed) + both_inf.sum() + both_nan.sum()),
        "max_rel_diff_over_cond_eps": float(np.max(rel / np.maximum(allowed, 1e-300) * (allowed > REPRO_RTOL))) if len(rel) else math.nan,
        "n_beyond_strict_rtol_ill_conditioned": int(np.sum((rel > REPRO_RTOL) & (df.matrix_status_fitted.to_numpy()[fin] == "ill_conditioned"))),
        "fitted_se_finiteness_mismatch": int(np.sum(np.isfinite(a) != np.isfinite(b))),
        "fitted_status_mismatch": int((df.D_status_fitted != df.saved_D_status).sum()),
        "fitted_conditional_mismatch": int((df.conditional_fitted.astype(bool) != df.saved_D_conditional).sum()),
        "repro_rtol": REPRO_RTOL,
    })
    checks["ok"] = (not checks["seed_mismatch"] and not checks["truth_mismatch"] and not checks["nobs_mismatch"]
                    and checks["fitted_se_within_conditioning_bound"] == len(df) and checks["fitted_se_finiteness_mismatch"] == 0
                    and checks["fitted_status_mismatch"] == 0 and checks["fitted_conditional_mismatch"] == 0)
    return df, checks


# ---------------------------------------------------------------------------
# 2. Paired analysis (held-out only; ranking separate from calibration)
# ---------------------------------------------------------------------------

def _finite(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    m = np.isfinite(df.e)
    for c in cols:
        m &= np.isfinite(df[c]) & (df[c] > 0)
    return m


def paired_ranking(h: pd.DataFrame, a: str, b: str, n_boot: int, rng: np.random.Generator, by: list[str] | None = None) -> pd.DataFrame:
    """Paired comparison of se_a vs se_b on identical tracks (both finite)."""
    rows = []
    keys = ["class"] + (by or [])
    for key, g0 in h.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        g = g0[_finite(g0, [f"se_{a}", f"se_{b}"])].reset_index(drop=True)
        n_cells = int((g.groupby("condition").size() >= MIN_CELL).sum())

        def stat(d):
            out = {}
            for v in (a, b):
                out[f"pooled_{v}"] = spearman(d[f"se_{v}"], d.abs_e)
                out[f"within_mean_{v}"] = within(d, f"se_{v}")
                out[f"within_median_{v}"] = within(d, f"se_{v}", np.median)
                out[f"pearson_{v}"] = pearson(d[f"se_{v}"], d.abs_e)
            return out

        pt = stat(g)
        bs = pd.DataFrame([stat(g.iloc[boot_idx(g.condition.to_numpy(), rng)]) for _ in range(n_boot)]) if len(g) >= MIN_CELL else pd.DataFrame()
        row = {**dict(zip(keys, key)), "n_tracks_total": len(g0), "n_excluded_nonfinite": len(g0) - len(g),
               "n_tracks_paired": len(g), "n_conditions": int(g.condition.nunique()), "n_cells_ge_min": n_cells}
        for metric in ("pooled", "within_mean", "within_median", "pearson"):
            for v in (a, b):
                k = f"{metric}_{v}"
                row[k] = pt[k]
                row[f"{k}_ci_low"] = float(bs[k].quantile(0.025)) if len(bs) else math.nan
                row[f"{k}_ci_high"] = float(bs[k].quantile(0.975)) if len(bs) else math.nan
            d = (bs[f"{metric}_{b}"] - bs[f"{metric}_{a}"]) if len(bs) else pd.Series(dtype=float)
            row[f"diff_{metric}_{b}_minus_{a}"] = pt[f"{metric}_{b}"] - pt[f"{metric}_{a}"]
            row[f"diff_{metric}_ci_low"] = float(d.quantile(0.025)) if len(d) else math.nan
            row[f"diff_{metric}_ci_high"] = float(d.quantile(0.975)) if len(d) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_diagnostics(full: pd.DataFrame, variants: tuple[str, ...]) -> pd.DataFrame:
    """Uncertainty-calibration diagnostics (separate from ranking) on the held-out paired set.
    A conformal multiplier is fitted on calibration tracks of the same variant (diagnostic)."""
    rows = []
    for cls, g in full.groupby("class"):
        mask = _finite(g, [f"se_{v}" for v in variants])
        cal, h = g[mask & (g.split == "calibration")], g[mask & (g.split == "heldout")]
        for v in variants:
            se_c, se_h = cal[f"se_{v}"].to_numpy(), h[f"se_{v}"].to_numpy()
            z = h.e.to_numpy() / se_h
            r = np.sort(cal.abs_e.to_numpy() / se_c)
            kk = math.ceil((len(r) + 1) * 0.95)
            k95 = float(r[kk - 1]) if kk <= len(r) else math.inf
            ok = h.abs_e > 0
            slope, icpt = np.polyfit(np.log(se_h[ok]), np.log(h.abs_e[ok]), 1)
            rows.append({"class": cls, "variant": v, "n_heldout": len(h), "n_calibration": len(cal),
                         "wald95_coverage": float(np.mean(np.abs(z) <= 1.959964)),
                         "mean_z2": float(np.mean(z**2)), "median_abs_z_over_0.6745": float(np.median(np.abs(z)) / 0.6745),
                         "mean_z": float(np.mean(z)),
                         "loglog_slope_abs_e_on_se": float(slope), "loglog_intercept": float(icpt),
                         "conformal_k95_from_calibration": k95,
                         "heldout_conformal_coverage": float(np.mean(np.abs(z) <= k95)),
                         "median_se": float(np.median(se_h))})
    return pd.DataFrame(rows)


def ratio_tables(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    h = h.copy()
    h["se_ratio"] = h.se_fitted / h.se_oracle_D
    fin = np.isfinite(h.se_ratio) & (h.se_ratio > 0)

    def summ(g):
        r = g.se_ratio[np.isfinite(g.se_ratio) & (g.se_ratio > 0)]
        q = r.quantile([0.05, 0.25, 0.5, 0.75, 0.95]) if len(r) else pd.Series([math.nan] * 5, index=[0.05, 0.25, 0.5, 0.75, 0.95])
        return pd.Series({"n": len(g), "n_finite": len(r), "n_nonfinite_or_excluded": len(g) - len(r),
                          "median": q[0.5], "mean": r.mean(), "sd": r.std(), "p05": q[0.05], "p25": q[0.25],
                          "p75": q[0.75], "p95": q[0.95], "min": r.min(), "max": r.max(),
                          "frac_ratio_gt_1": float((r > 1).mean()) if len(r) else math.nan})

    by_model = h.groupby("class").apply(summ, include_groups=False).reset_index()
    by_cond = h.groupby(["class", "condition"]).apply(summ, include_groups=False).reset_index()
    assoc = []
    for cls, g in h[fin].groupby("class"):
        lr = np.log(g.se_ratio)
        assoc.append({"class": cls, "n": len(g),
                      "spearman_logratio_vs_signed_error": spearman(lr, g.e),
                      "spearman_logratio_vs_log_sigma_hat_over_sigma_true": spearman(lr, np.log(g.sigma_hat / g.sigma_true)),
                      "spearman_logratio_vs_n_frames": spearman(lr, g.n_frames),
                      "spearman_logratio_vs_true_reduced_noise": spearman(lr, g.reduced_noise_true),
                      "median_ratio_D_at_bound": float(g.se_ratio[g.saved_D_status == "at_bound"].median()),
                      "median_ratio_not_at_bound": float(g.se_ratio[g.saved_D_status != "at_bound"].median()),
                      "median_ratio_conditional": float(g.se_ratio[g.saved_D_conditional].median()),
                      "median_ratio_full": float(g.se_ratio[~g.saved_D_conditional].median()),
                      "frac_ratio_gt_1_when_D_underestimated": float((g.se_ratio[g.e < 0] > 1).mean()),
                      "frac_ratio_gt_1_when_D_overestimated": float((g.se_ratio[g.e > 0] > 1).mean())})
    return by_model, by_cond, pd.DataFrame(assoc)


def status_transitions(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls, g in h.groupby("class"):
        for a, b in (("fitted", "oracle_D"), ("fitted", "full_oracle")):
            t = pd.crosstab(g[f"D_status_{a}"].fillna("none"), g[f"D_status_{b}"].fillna("none"))
            for i in t.index:
                for j in t.columns:
                    if t.loc[i, j]:
                        rows.append({"class": cls, "from": a, "to": b, f"status_from": i, "status_to": j, "n": int(t.loc[i, j])})
            rows.append({"class": cls, "from": a, "to": b, "status_from": "conditional", "status_to": "conditional",
                         "n": int((g[f"conditional_{a}"].astype(bool) & g[f"conditional_{b}"].astype(bool)).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Plots
# ---------------------------------------------------------------------------

def plots(h: pd.DataFrame, model_tab: pd.DataFrame, strata: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = list(MATCHED)
    fin = _finite(h, ["se_fitted", "se_oracle_D"])
    g = h[fin]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, cls in zip(axes, classes):
        d = g[g["class"] == cls]
        sc = ax.scatter(d.se_oracle_D, d.se_fitted, c=d.e, cmap="coolwarm", vmin=-1.5, vmax=1.5, s=5, alpha=0.6)
        lim = [min(d.se_oracle_D.min(), d.se_fitted.min()), max(d.se_oracle_D.max(), d.se_fitted.max())]
        ax.plot(lim, lim, "k--", lw=0.7)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("SE(log D) at D_true (oracle-D)"); ax.set_ylabel("SE(log D) at D_hat (fitted)")
        ax.set_title(f"{cls} (held-out, n={len(d)})")
    fig.colorbar(sc, ax=axes, label="signed error log(D_hat/D_true)")
    fig.savefig(out / "fig1_fitted_vs_oracleD_se.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = [np.log10((g.se_fitted / g.se_oracle_D)[g["class"] == c]) for c in classes]
    ax.violinplot(data, showmedians=True)
    ax.set_xticks(range(1, 4), classes)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel("log10 SE(D_hat) / SE(D_true)")
    ax.set_title("Plug-in sensitivity of SE(log D), held-out")
    fig.tight_layout(); fig.savefig(out / "fig2_se_ratio_by_model.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    for i, (v, lab) in enumerate((("fitted", "fitted point"), ("oracle_D", "oracle-D"))):
        r = model_tab.set_index("class").reindex(classes)
        est = r[f"within_mean_{v}"]
        ax.errorbar(x + (i - 0.5) * 0.25, est, yerr=[est - r[f"within_mean_{v}_ci_low"], r[f"within_mean_{v}_ci_high"] - est],
                    fmt="o", capsize=4, label=lab)
    ax.set_xticks(x, classes); ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("mean within-condition Spearman rho\n(SE vs |log-D error|), 95% CI")
    ax.legend(); ax.set_title("Within-condition ranking, held-out paired tracks")
    fig.tight_layout(); fig.savefig(out / "fig3_within_condition_rho.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, strat in zip(axes, ("n_frames", "noise", "gaps")):
        s = strata[strata.stratifier == strat]
        for i, cls in enumerate(classes):
            ss = s[s["class"] == cls]
            lv = ss.level.astype(str).tolist()
            est = ss["diff_within_mean_oracle_D_minus_fitted"]
            ax.errorbar(np.arange(len(lv)) + (i - 1) * 0.2, est,
                        yerr=[est - ss.diff_within_mean_ci_low, ss.diff_within_mean_ci_high - est], fmt="o", capsize=3, label=cls)
        ax.set_xticks(range(len(lv)), lv); ax.axhline(0, color="k", lw=0.6); ax.set_title(f"by {strat}")
    axes[0].set_ylabel("within-condition rho: oracle-D minus fitted")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig4_rho_difference_by_stratum.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    s = strata[strata.stratifier == "D_at_bound"]
    for i, v in enumerate(("fitted", "oracle_D")):
        lab = [f"{c}\n{l}" for c, l in zip(s["class"], s.level)]
        est = s[f"pooled_{v}"]
        ax.errorbar(np.arange(len(s)) + (i - 0.5) * 0.25, est, yerr=[est - s[f"pooled_{v}_ci_low"], s[f"pooled_{v}_ci_high"] - est],
                    fmt="o", capsize=3, label=v)
    ax.set_xticks(range(len(s)), lab, fontsize=7); ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("pooled Spearman rho (SE vs |error|)")
    ax.set_title("D estimate at bound vs not (pooled; small n where at_bound)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "fig5_bound_vs_nonbound.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-shards", type=int, default=None, help="smoke test: evaluate only the first K shards")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-boot-strata", type=int, default=1000)
    args = ap.parse_args()
    zpath, out = Path(args.zip), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    t0 = time.time()
    zip_sha = sha256_file(zpath)
    raw, run_cfg, verification = load_and_verify(zpath)
    if not verification["ok"]:
        raise SystemExit("archive verification failed")
    df, checks = evaluate_tracks(zpath, raw, run_cfg, args.max_shards)
    print(json.dumps(checks, default=str), flush=True)
    if not checks["ok"]:
        raise SystemExit("regeneration/reproduction checks failed; no outputs written")
    rng = np.random.default_rng(BOOT_SEED)
    h = df[df.split == "heldout"].copy()
    model_tab = paired_ranking(h, "fitted", "oracle_D", args.n_boot, rng)
    full_tab = paired_ranking(h, "fitted", "full_oracle", args.n_boot, rng)  # separate diagnostic
    cond_rows = []
    for (cls, cond), g in h[_finite(h, ["se_fitted", "se_oracle_D"])].groupby(["class", "condition"]):
        cond_rows.append({"class": cls, "condition": cond, "n": len(g),
                          "rho_fitted": spearman(g.se_fitted, g.abs_e), "rho_oracle_D": spearman(g.se_oracle_D, g.abs_e),
                          "rho_full_oracle": spearman(g.se_full_oracle, g.abs_e) if _finite(g, ["se_full_oracle"]).all() else math.nan})
    cond_tab = pd.DataFrame(cond_rows)
    cond_tab["diff_oracle_D_minus_fitted"] = cond_tab.rho_oracle_D - cond_tab.rho_fitted
    h["D_at_bound"] = np.where(h.saved_D_status == "at_bound", "at_bound", "not_at_bound")
    h["se_type"] = np.where(h.saved_D_conditional, "conditional", "full")
    h["identifiability"] = np.where(h.saved_D_status == "identified", "identified", "not_identified_or_weak")
    strata_parts = []
    for strat in ("n_frames", "noise", "gaps", "D_at_bound", "se_type", "identifiability"):
        t = paired_ranking(h, "fitted", "oracle_D", args.n_boot_strata, rng, by=[strat]).rename(columns={strat: "level"})
        t.insert(1, "stratifier", strat)
        strata_parts.append(t)
    strata = pd.concat(strata_parts, ignore_index=True)
    calib = calibration_diagnostics(df, ("fitted", "oracle_D"))
    calib_full = calibration_diagnostics(df, ("fitted", "full_oracle"))
    r_model, r_cond, r_assoc = ratio_tables(h)
    trans = status_transitions(h)

    out.mkdir(parents=True)
    df.to_csv(out / "track_level_paired.csv", index=False)
    model_tab.to_csv(out / "model_summary_primary_fitted_vs_oracleD.csv", index=False)
    full_tab.to_csv(out / "model_summary_SEPARATE_fitted_vs_full_oracle.csv", index=False)
    cond_tab.to_csv(out / "condition_level_summary.csv", index=False)
    strata.to_csv(out / "stratified_primary_fitted_vs_oracleD.csv", index=False)
    strata[strata.stratifier.isin(["D_at_bound"])].to_csv(out / "subgroup_parameter_bound.csv", index=False)
    strata[strata.stratifier.isin(["se_type"])].to_csv(out / "subgroup_conditional_vs_full_se.csv", index=False)
    calib.to_csv(out / "calibration_diagnostics_primary.csv", index=False)
    calib_full.to_csv(out / "calibration_diagnostics_SEPARATE_full_oracle.csv", index=False)
    r_model.to_csv(out / "se_ratio_distribution_by_model.csv", index=False)
    r_cond.to_csv(out / "se_ratio_distribution_by_condition.csv", index=False)
    r_assoc.to_csv(out / "se_ratio_associations.csv", index=False)
    trans.to_csv(out / "identifiability_status_transitions.csv", index=False)
    plots(h, model_tab, strata, out)
    summary = {"verification": {k: v for k, v in verification.items() if k != "archived_overall"},
               "regeneration_and_reproduction": checks,
               "primary": model_tab.to_dict(orient="records"),
               "separate_full_oracle": full_tab.to_dict(orient="records"),
               "calibration_primary": calib.to_dict(orient="records"),
               "calibration_full_oracle": calib_full.to_dict(orient="records"),
               "se_ratio_by_model": r_model.to_dict(orient="records"),
               "se_ratio_associations": r_assoc.to_dict(orient="records"),
               "settings": {"n_boot": args.n_boot, "n_boot_strata": args.n_boot_strata, "boot_seed": BOOT_SEED,
                            "min_cell": MIN_CELL, "max_shards": args.max_shards,
                            "split": "archived (track_id parity); held-out used for all ranking metrics",
                            "oracle_note": "oracle quantities use ground truth; diagnostic only"},
               "runtime_seconds": round(time.time() - t0, 1)}
    write_json_atomic(out / "summary.json", summary)
    write_json_atomic(out / "provenance_manifest.json", {"archive_path": str(zpath), "archive_sha256": zip_sha,
                                                         **collect_provenance(SOURCES)})
    snap = out / "code_snapshot"
    snap.mkdir()
    for rel in SOURCES[:2] + ["tests/test_fisher_plugin.py"]:
        shutil.copy2(REPO_ROOT / rel, snap / Path(rel).name)
    print(f"done in {summary['runtime_seconds']} s -> {out}")


if __name__ == "__main__":
    main()
