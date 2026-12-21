"""Phase 3.3 report v2: interval-category reporting of the completed B200 interval-validation run.

Read-only with respect to the historical run: shard CSVs are opened for reading, each is
checked against its completion marker (SHA-256 and row count), and every output goes to a
NEW directory that must not already exist. Nothing is recomputed from simulations; all
numbers come from the saved per-track results.

Usage (PowerShell, from the repository root):

    .\\.venv\\Scripts\\python.exe examples\\report_phase3_3_intervals.py `
        --run-dir D:\\Downloads\\phase3_3_B200_extract\\phase3_3_full_B200 `
        --out results\\phase3_3_report_v2

See src/evaluation/interval_reporting.py for the category definitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.evaluation.interval_reporting import (  # noqa: E402
    CATEGORIES, METHODS, ReportingPolicy, classify, common_informative_mask, covered, summarize, width_sensitivity,
)

SOURCES = ["examples/report_phase3_3_intervals.py", "src/evaluation/interval_reporting.py"]
EXPECTED_MAIN_SHARDS = 120
EXPECTED_TRACKS = 3600
CLASSES = ("brownian", "directed", "confined")
METHOD_LABELS = {"fisher_wald": "Fisher (Wald)", "profile": "Profile likelihood",
                 "bootstrap_percentile": "Bootstrap percentile", "bootstrap_basic": "Bootstrap basic"}
CAT_COLORS = {"informative_closed": "#2a7f62", "uninformative_closed": "#e0a030",
              "open_or_infinite": "#8a8fc7", "not_computable": "#c0392b"}
LENGTH_TICKS = [10, 20, 35, 60, 120]
# Display rule only (no effect on any table): a coverage point estimated from fewer than this many
# intervals is drawn as a hollow marker with its count, and is not joined to the line.
MIN_N_SOLID = 30
UNITS_NOTE = "log D = natural log of D; D in simulator units (length$^2$/time), no physical calibration"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_main_shards(run_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Load the per-track main shard CSVs, refusing any shard whose marker hash or row count disagrees."""
    shard_dir = run_dir / "shards"
    markers = sorted(p for p in shard_dir.glob("*.done.json") if not p.name.endswith("__replicates.done.json"))
    if len(markers) != EXPECTED_MAIN_SHARDS:
        raise SystemExit(f"expected {EXPECTED_MAIN_SHARDS} main shard markers, found {len(markers)}")
    frames, inputs = [], []
    for mk in markers:
        name = mk.name[: -len(".done.json")]
        csv = shard_dir / f"{name}.csv"
        meta = json.loads(mk.read_text(encoding="utf-8"))
        digest = _sha256(csv)
        if digest != meta.get("sha256"):
            raise SystemExit(f"{csv}: SHA-256 differs from its completion marker")
        f = pd.read_csv(csv)
        if len(f) != meta.get("rows"):
            raise SystemExit(f"{csv}: {len(f)} rows, marker says {meta.get('rows')}")
        frames.append(f)
        inputs.append({"shard": name, "sha256": digest, "rows": len(f)})
    df = pd.concat(frames, ignore_index=True)
    if len(df) != EXPECTED_TRACKS or df.track_id.duplicated().any():
        raise SystemExit(f"expected {EXPECTED_TRACKS} unique tracks, got {len(df)} rows, "
                         f"{int(df.track_id.duplicated().sum())} duplicates")
    parts = df.condition.str.extract(r"noise-(?P<noise>\w+)_gaps-(?P<gaps>\w+)")
    if parts.isna().any().any():
        raise SystemExit("could not parse noise/gaps from every condition string")
    df["noise"], df["gaps"] = parts.noise, parts.gaps
    return df, inputs


def estimator_table(df: pd.DataFrame, pol: ReportingPolicy) -> pd.DataFrame:
    """Point-estimator behaviour and interval coverage by class and length (evidence for findings A and D)."""
    lb, ub = pol.log_bounds
    rows = []
    for (cls, n), g in df.groupby(["class", "n_frames"]):
        err = g.log_D_hat - g.log_D_true
        row = {"class": cls, "n_frames": n, "n_tracks": len(g),
               "median_log_error": float(err.median()), "mean_log_error": float(err.mean()),
               "frac_log_error_negative": float((err < 0).mean()),
               "n_D_hat_at_lower_bound": int((g.log_D_hat <= lb + pol.bound_tol_log).sum()),
               "n_D_hat_at_upper_bound": int((g.log_D_hat >= ub - pol.bound_tol_log).sum()),
               "n_saved_status_at_bound": int((g.saved_D_status == "at_bound").sum())}
        not_at_bound = g.log_D_hat > lb + pol.bound_tol_log
        row["median_log_error_D_hat_not_at_bound"] = float(err[not_at_bound].median()) if not_at_bound.any() else math.nan
        for m in ("bootstrap_percentile", "bootstrap_basic", "profile"):
            cat = classify(g, m, pol).category
            cov = covered(g, m, cat)
            d = cat != "not_computable"
            lo_c, hi_c = METHODS[m]
            row[f"{m}_coverage_defined"] = float(cov[d].mean()) if d.any() else math.nan
            row[f"{m}_miss_above"] = int((d & (g.log_D_true > g[hi_c])).sum())
            row[f"{m}_miss_below"] = int((d & (g.log_D_true < g[lo_c])).sum())
            nb = d & not_at_bound
            row[f"{m}_n_D_hat_not_at_bound"] = int(nb.sum())
            row[f"{m}_coverage_D_hat_not_at_bound"] = float(cov[nb].mean()) if nb.any() else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_boundary_table(df: pd.DataFrame) -> pd.DataFrame:
    # A percentile end sits at the bound when >= 2.5% of the requested replicates hit it.
    df = df.assign(_ge=df.boot_n_D_at_lower_bound >= 0.025 * df.boot_n_requested)
    g = df.groupby(["class", "n_frames"])
    t = g.agg(n_tracks=("track_id", "size"), replicates_requested=("boot_n_requested", "sum"),
              replicates_success=("boot_n_success", "sum"), replicates_failed=("boot_n_failed", "sum"),
              replicates_not_converged=("boot_n_not_converged", "sum"),
              replicates_D_at_lower=("boot_n_D_at_lower_bound", "sum"), replicates_D_at_upper=("boot_n_D_at_upper_bound", "sum"),
              replicates_sigma_at_lower=("boot_n_sigma_at_lower_bound", "sum"),
              tracks_ge_2p5pct_D_at_lower=("_ge", "sum"),
              tracks_unreliable=("boot_status", lambda s: int((s == "unreliable_failures").sum())),
              tracks_not_computable=("boot_status", lambda s: int(s.isin(["not_computable", "simulation_failed"]).sum()))
              ).reset_index()
    t["frac_replicates_D_at_lower"] = t.replicates_D_at_lower / t.replicates_requested
    return t


def profile_failure_table(df: pd.DataFrame) -> pd.DataFrame:
    f = df[df.profile_status != "ok"]
    cols = ["track_id", "class", "condition", "n_frames", "noise", "gaps", "saved_D_status", "log_D_hat", "log_D_true",
            "profile_status", "profile_lower_status", "profile_upper_status", "profile_lower", "profile_upper",
            "profile_nonmonotone", "profile_fit_suboptimal", "profile_n_evals"]
    return f[[c for c in cols if c in f.columns]].sort_values(["class", "track_id"])


def verification_table(df, by_class, est, bnd, pfail, hist_by_model=None) -> pd.DataFrame:
    """Compare figures quoted in the earlier read-only investigation (and the historical summary) with the saved outputs."""
    chk = []
    q = 5e-4 + 1e-12  # quoted figures were rounded to 3 decimals

    def add(item, expected, observed, tol=0.0):
        ok = (abs(observed - expected) <= tol) if isinstance(expected, float) else (observed == expected)
        chk.append({"claim": item, "expected": expected, "observed": observed, "agrees": bool(ok)})

    quoted = {("brownian", "fisher_wald"): .944, ("brownian", "profile"): .932, ("brownian", "bootstrap_percentile"): .878,
              ("brownian", "bootstrap_basic"): .912, ("confined", "fisher_wald"): .852, ("confined", "profile"): .751,
              ("confined", "bootstrap_percentile"): .948, ("confined", "bootstrap_basic"): .772,
              ("directed", "fisher_wald"): .927, ("directed", "profile"): .834, ("directed", "bootstrap_percentile"): .616,
              ("directed", "bootstrap_basic"): .801}
    bc = by_class.set_index(["class", "method"])
    for (c, m), v in quoted.items():
        add(f"coverage {c} {m} (quoted to 3 d.p.)", v, float(bc.loc[(c, m), "coverage_defined"]), q)
    d = bc.loc[("directed", "bootstrap_percentile")]
    add("directed percentile misses (total)", 461, int(d.n_miss_above + d.n_miss_below))
    add("directed percentile misses with truth below the interval", 0, int(d.n_miss_below))
    e = est[est["class"] == "directed"].set_index("n_frames")
    for n, k, pc, bs in [(10, 136, .333, .408), (20, 44, .517, .771), (35, 12, .592, .929), (60, 1, .758, .950), (120, 0, .879, .946)]:
        add(f"directed n={n} D-hat at lower bound", k, int(e.loc[n, "n_D_hat_at_lower_bound"]))
        add(f"directed n={n} percentile coverage (quoted)", pc, float(e.loc[n, "bootstrap_percentile_coverage_defined"]), q)
        add(f"directed n={n} basic coverage (quoted)", bs, float(e.loc[n, "bootstrap_basic_coverage_defined"]), q)
    add("directed tracks with saved D status at_bound", 179, int((df[df["class"] == "directed"].saved_D_status == "at_bound").sum()))
    up = pfail[pfail.profile_upper_status == "failed"]
    add("profile failures on the upper side (all classes)", 11, len(up))
    add("profile upper-side failures that are directed", 9, int((up["class"] == "directed").sum()))
    lowc = pfail[(pfail["class"] == "confined") & (pfail.profile_lower_status == "failed")]
    add("confined profile failures on the lower side", 3, len(lowc))
    add("confined lower-side failures with non_identifiable status", 3, int((lowc.saved_D_status == "non_identifiable").sum()))
    add("confined lower-side failures with n_frames == 10", 3, int((lowc.n_frames == 10).sum()))
    cp = bc.loc[("confined", "bootstrap_percentile")]
    add("confined percentile intervals open at the bound", 511, int(cp.n_open_or_infinite))
    add("bootstrap replicates requested", 720000, int(bnd.replicates_requested.sum()))
    add("bootstrap replicates failed", 0, int(bnd.replicates_failed.sum()))
    add("bootstrap replicates not converged", 46, int(bnd.replicates_not_converged.sum()))
    add("bootstrap replicates with D at the lower bound", 80359, int(bnd.replicates_D_at_lower.sum()))
    # v2 'coverage_defined' must equal the historical 'coverage_all_defined' exactly: the new
    # categories only subdivide the historical set of defined intervals.
    if hist_by_model is not None:
        h = hist_by_model.set_index(["class", "method"])
        for (c, m), row in bc.iterrows():
            add(f"historical summary coverage_all_defined {c} {m} (exact)", float(h.loc[(c, m), "coverage_all_defined"]),
                float(row.coverage_defined), 1e-12)
            add(f"historical summary n_not_computable {c} {m}", int(h.loc[(c, m), "n_not_computable"]), int(row.n_not_computable))
    return pd.DataFrame(chk)


def make_figures(out: Path, by_len: pd.DataFrame, est: pd.DataFrame, bnd: pd.DataFrame, by_noise: pd.DataFrame,
                 by_len_noise: pd.DataFrame | None = None) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = []
    # Figure 1: coverage by length, all computed intervals vs informative closed only.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True)
    for j, cls in enumerate(CLASSES):
        for i, (col, title) in enumerate([("coverage_defined", "all computed intervals"),
                                          ("coverage_informative", "informative closed only")]):
            ax = axes[i, j]
            for k, m in enumerate(METHODS):
                s = by_len[(by_len["class"] == cls) & (by_len.method == m)].sort_values("n_frames")
                x = s.n_frames * (1 + 0.03 * (k - 1.5))
                y = s[col]
                n = s.n_tracks - s.n_not_computable if col == "coverage_defined" else s.n_informative_closed
                yerr = [(y - s[col + "_ci_low"]).clip(lower=0), (s[col + "_ci_high"] - y).clip(lower=0)]
                solid = (n >= MIN_N_SOLID).to_numpy()
                line = ax.errorbar(x[solid], y[solid], yerr=[e[solid] for e in yerr], marker="o", ms=4, capsize=2, lw=1.2,
                                   label=METHOD_LABELS[m])
                for xi, yi, ni in zip(x[~solid], y[~solid], n[~solid]):
                    if ni > 0:
                        ax.plot(xi, yi, marker="o", mfc="none", ms=6, color=line[0].get_color(), ls="none")
                        ax.annotate(f"n={int(ni)}", (xi, yi), textcoords="offset points", xytext=(4, -10), fontsize=7,
                                    color=line[0].get_color())
            ax.axhline(0.95, color="k", ls="--", lw=0.7)
            ax.set_title(f"{cls}: {title}", fontsize=10)
            ax.set_xscale("log")
            ax.set_xticks(LENGTH_TICKS, [str(t) for t in LENGTH_TICKS])
            ax.set_ylim(0.0, 1.02)
            if i == 1:
                ax.set_xlabel("trajectory length (frames)")
            if j == 0:
                ax.set_ylabel("empirical coverage (95% Wilson CI)")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Phase 3.3: empirical coverage of nominal 95% intervals for log D. Top: 240 tracks per point, minus "
                 "not-computable intervals.\nBottom: informative closed intervals only (count varies); hollow markers = "
                 f"fewer than {MIN_N_SOLID} intervals, with n shown. Error bars: 95% Wilson intervals.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig1_coverage_by_length.png", dpi=150)
    plt.close(fig)
    names.append("fig1_coverage_by_length.png")

    # Figure 2: interval category composition by length.
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
    for i, cls in enumerate(CLASSES):
        for j, m in enumerate(METHODS):
            ax = axes[i, j]
            s = by_len[(by_len["class"] == cls) & (by_len.method == m)].sort_values("n_frames")
            bottom = np.zeros(len(s))
            xs = np.arange(len(s))
            for c in CATEGORIES:
                v = s[f"n_{c}"].to_numpy() / s.n_tracks.to_numpy()
                ax.bar(xs, v, bottom=bottom, color=CAT_COLORS[c], label=c.replace("_", " "))
                bottom += v
            ax.set_xticks(xs, s.n_frames.astype(str))
            ax.set_title(f"{cls} — {METHOD_LABELS[m]}", fontsize=9)
            if j == 0:
                ax.set_ylabel("fraction of tracks")
            if i == 2:
                ax.set_xlabel("frames")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Interval categories by trajectory length (240 tracks per bar)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig2_interval_categories_by_length.png", dpi=150)
    plt.close(fig)
    names.append("fig2_interval_categories_by_length.png")

    # Figure 3: point-estimator error and boundary frequency.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for cls in CLASSES:
        s = est[est["class"] == cls].sort_values("n_frames")
        ln = axes[0].plot(s.n_frames, s.median_log_error_D_hat_not_at_bound, marker="o", label=f"{cls}, D-hat not at bound")
        axes[0].plot(s.n_frames, s.median_log_error.clip(lower=-1.5), marker="x", ls="--", color=ln[0].get_color(),
                     label=f"{cls}, all tracks")
        axes[1].plot(s.n_frames, s.n_D_hat_at_lower_bound / s.n_tracks, marker="o", label=cls)
        b = bnd[bnd["class"] == cls].sort_values("n_frames")
        axes[2].plot(b.n_frames, b.frac_replicates_D_at_lower, marker="o", label=cls)
    axes[0].axhline(0, color="k", lw=0.7)
    axes[0].set_ylim(-1.6, 2.3)
    d10 = est[(est["class"] == "directed") & (est.n_frames == 10)].median_log_error
    if len(d10) and float(d10.iloc[0]) < -1.5:
        axes[0].annotate(f"directed, all tracks, 10 frames:\nmedian {float(d10.iloc[0]):.2f} (off scale; >50% at bound)",
                         (10, -1.5), textcoords="offset points", xytext=(8, 12), fontsize=7)
    axes[0].set_ylabel("median of log D-hat − log D-true")
    axes[1].set_ylabel("fraction of tracks with D-hat at lower bound")
    axes[2].set_ylabel("fraction of bootstrap replicates with D* at lower bound")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(LENGTH_TICKS, [str(t) for t in LENGTH_TICKS])
        ax.set_xlabel("trajectory length (frames)")
        ax.legend(fontsize=8)
    fig.suptitle("Finite-sample behaviour of the D estimator (oracle model; 240 tracks per point; "
                 "48,000 bootstrap replicates per point in the right panel)\n" + UNITS_NOTE, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig3_estimator_bias_and_boundaries.png", dpi=150)
    plt.close(fig)
    names.append("fig3_estimator_bias_and_boundaries.png")

    # Figure 4: coverage (all computed) by noise level.
    order = ["low", "mid", "high"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for j, cls in enumerate(CLASSES):
        ax = axes[j]
        for k, m in enumerate(METHODS):
            s = by_noise[(by_noise["class"] == cls) & (by_noise.method == m)].set_index("noise").loc[order]
            x = np.arange(3) + 0.08 * (k - 1.5)
            y = s.coverage_defined
            ax.errorbar(x, y, yerr=[(y - s.coverage_defined_ci_low).clip(lower=0), (s.coverage_defined_ci_high - y).clip(lower=0)],
                        marker="o", ls="none", capsize=2, label=METHOD_LABELS[m])
        ax.axhline(0.95, color="k", ls="--", lw=0.7)
        ax.set_xticks(range(3), order)
        ax.set_title(f"{cls} (400 tracks per noise level)", fontsize=10)
        ax.set_xlabel("localisation-noise condition")
    axes[0].set_ylabel("coverage, all computed intervals (95% Wilson CI)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Coverage by localisation-noise condition, pooled over lengths and gap conditions", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig4_coverage_by_noise.png", dpi=150)
    plt.close(fig)
    names.append("fig4_coverage_by_noise.png")

    # Figure 5: confined class, coverage by length within each noise level (80 tracks per point).
    if by_len_noise is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
        for ax, m in zip(axes, ("profile", "fisher_wald")):
            for k, nz in enumerate(order):
                s = by_len_noise[(by_len_noise["class"] == "confined") & (by_len_noise.method == m)
                                 & (by_len_noise.noise == nz)].sort_values("n_frames")
                y = s.coverage_defined
                ax.errorbar(s.n_frames * (1 + 0.03 * (k - 1)), y,
                            yerr=[(y - s.coverage_defined_ci_low).clip(lower=0), (s.coverage_defined_ci_high - y).clip(lower=0)],
                            marker="o", capsize=2, label=f"{nz} noise")
            ax.axhline(0.95, color="k", ls="--", lw=0.7)
            ax.set_xscale("log")
            ax.set_xticks(LENGTH_TICKS, [str(t) for t in LENGTH_TICKS])
            ax.set_xlabel("trajectory length (frames)")
            ax.set_title(f"confined: {METHOD_LABELS[m]}", fontsize=10)
            ax.set_ylim(0, 1.02)
        axes[0].set_ylabel("coverage, all computed intervals (95% Wilson CI)")
        axes[0].legend(fontsize=8)
        fig.suptitle("Confined motion: coverage by length and noise (80 tracks per point, pooled over gap conditions)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fig5_confined_coverage_length_noise.png", dpi=150)
        plt.close(fig)
        names.append("fig5_confined_coverage_length_noise.png")
    return names


def _md_table(t: pd.DataFrame, cols: list[str], fmt: str = ".3f") -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in t.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("nan" if math.isnan(v) else format(float(v), fmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path, help="historical Phase 3.3 run directory (read only)")
    ap.add_argument("--out", required=True, type=Path, help="new output directory (must not exist)")
    args = ap.parse_args()
    run_dir, out = args.run_dir.resolve(), args.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new directory (outputs are never overwritten)")
    if out == run_dir or run_dir in out.parents:
        raise SystemExit("the output directory must be outside the historical run directory")

    pol = ReportingPolicy()
    df, inputs = load_main_shards(run_dir)
    summaries = sorted(run_dir.glob("summary_*/by_model.csv"))
    if len(summaries) > 1:
        raise SystemExit(f"several historical summaries found: {summaries}; cannot choose one silently")
    hist_by_model = pd.read_csv(summaries[0]) if summaries else None

    out.mkdir(parents=True)
    tables = {"by_class": ["class"], "by_class_length": ["class", "n_frames"], "by_class_noise": ["class", "noise"],
              "by_class_gaps": ["class", "gaps"], "by_class_identifiability": ["class", "saved_D_status"],
              "by_class_length_noise": ["class", "n_frames", "noise"]}
    res = {k: summarize(df, v, pol) for k, v in tables.items()}
    common = df[common_informative_mask(df, pol)]
    res["common_informative_by_class"] = summarize(common, ["class"], pol)
    res["common_informative_by_class_length"] = summarize(common, ["class", "n_frames"], pol)
    reasons = []
    for m in METHODS:
        cl = classify(df, m, pol)
        reasons.append(pd.concat([df[["class"]], cl], axis=1).value_counts().rename("n").reset_index().assign(method=m))
    res["category_reasons"] = pd.concat(reasons, ignore_index=True)[["class", "method", "category", "reason", "n"]] \
        .sort_values(["class", "method", "category", "reason"])
    res["width_sensitivity_posthoc"] = width_sensitivity(df, ["class"], {"factor_10_in_D": math.log(10),
                                                                         "factor_100_in_D": math.log(100)}, pol)
    res["estimator_by_class_length"] = estimator_table(df, pol)
    res["bootstrap_boundaries_by_class_length"] = bootstrap_boundary_table(df)
    res["profile_failures"] = profile_failure_table(df)
    res["verification_of_investigation_claims"] = verification_table(
        df, res["by_class"], res["estimator_by_class_length"], res["bootstrap_boundaries_by_class_length"],
        res["profile_failures"], hist_by_model)
    for k, t in res.items():
        t.to_csv(out / f"{k}.csv", index=False, lineterminator="\n")
    figs = make_figures(out, res["by_class_length"], res["estimator_by_class_length"],
                        res["bootstrap_boundaries_by_class_length"], res["by_class_noise"], res["by_class_length_noise"])

    hist_runs = [json.loads(line) for line in (run_dir / "provenance_runs.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    write_json_atomic(out / "provenance.json", {
        "report": "phase3_3_report_v2", "this_report": collect_provenance(SOURCES),
        "policy": {"d_bounds": pol.d_bounds, "bound_tol_log": pol.bound_tol_log, "max_log_width": pol.max_log_width},
        "input_run_dir": str(run_dir),
        "input_run_config_sha256": _sha256(run_dir / "run_config.json"),
        "input_historical_summary": str(summaries[0]) if summaries else None,
        "input_main_shards": inputs,
        "historical_run_sessions": [{"created_utc": r["created_utc"], "git_head": r.get("git_head"),
                                     "python": r["python"].split()[0], "packages": r.get("packages"),
                                     "platform": r.get("platform")} for r in hist_runs],
        "historical_source_sha256": hist_runs[0]["source_sha256"] if hist_runs else None,
        "historical_source_sha256_identical_across_sessions":
            len({json.dumps(r["source_sha256"], sort_keys=True) for r in hist_runs}) == 1,
        "outputs": sorted([f"{k}.csv" for k in res] + figs),
    })

    bc = res["by_class"]
    md = ["# Phase 3.3 report v2 — generated tables", "",
          "Generated by `examples/report_phase3_3_intervals.py`. Do not edit by hand.", "",
          "## Coverage and interval categories by class", "",
          _md_table(bc, ["class", "method", "n_tracks", "n_informative_closed", "n_uninformative_closed", "n_open_or_infinite",
                         "n_not_computable", "coverage_defined", "coverage_defined_ci_low", "coverage_defined_ci_high",
                         "coverage_informative", "coverage_informative_ci_low", "coverage_informative_ci_high",
                         "width_informative_median"]), "",
          "## Common informative-closed subset", "",
          _md_table(res["common_informative_by_class"], ["class", "method", "n_tracks", "coverage_informative",
                                                         "coverage_informative_ci_low", "coverage_informative_ci_high",
                                                         "n_miss_below", "n_miss_above", "width_informative_median"]), "",
          "## Verification of investigation claims", "",
          _md_table(res["verification_of_investigation_claims"], ["claim", "expected", "observed", "agrees"], ".4f"), ""]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    v = res["verification_of_investigation_claims"]
    print(bc[["class", "method", "n_informative_closed", "n_uninformative_closed", "n_open_or_infinite", "n_not_computable",
              "coverage_defined", "coverage_informative"]].round(3).to_string())
    print(f"verification: {int(v.agrees.sum())}/{len(v)} claims agree")
    if not v.agrees.all():
        print(v[~v.agrees].to_string())
    print(f"written to {out}")


if __name__ == "__main__":
    main()
