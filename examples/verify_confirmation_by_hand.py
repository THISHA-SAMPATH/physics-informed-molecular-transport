"""Check the confirmation results without using any project code (only pandas and the raw result files). Reads only; writes nothing.

    .\\.venv\\Scripts\\python.exe examples\\verify_confirmation_by_hand.py            all checks
    .\\.venv\\Scripts\\python.exe examples\\verify_confirmation_by_hand.py --cell 30  show 10 tracks of one cell, to check by eye
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN, DOCS = ROOT / "results/m13_confirmation_v1", ROOT / "docs/milestone13_confirmation"
NAMES = {"plain": "standard method", "abl_sigmafree": "your method, noise unknown", "full_known": "your method, noise known",
         "full_ext": "your method, noise roughly known"}

ap = argparse.ArgumentParser()
ap.add_argument("--cell", type=int)
ap.add_argument("--method", default="full_known")
args = ap.parse_args()

if args.cell is not None:
    d = pd.read_csv(RUN / f"shards/cell_{args.cell:04d}.csv")
    d = d[d.method == args.method].head(10)
    print(d.iloc[0][["class", "n_frames", "reduced_noise", "kappa_dt", "gaps", "blur_r"]].to_string(), "\n")
    d["true_inside"] = (d.lower <= d.log_D_true) & (d.log_D_true <= d.upper)
    print(d[["track", "category", "lower", "log_D_true", "upper", "true_inside"]].round(3).to_string(index=False))
    raise SystemExit

ok = True


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(("PASS  " if good else "FAIL  ") + name, detail)


frozen = json.loads((DOCS / "code_freeze.json").read_text(encoding="utf-8"))["source_sha256"]
changed = [f for f, h in frozen.items()
           if not (ROOT / f).exists() or hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h]
check("code is the same as when it was frozen", not changed, f"{len(frozen)} files {changed}")

df = pd.concat([pd.read_csv(f) for f in sorted((RUN / "shards").glob("cell_*.csv"))], ignore_index=True)
check("all 124 parts are present", df.cell.nunique() == 124, f"{len(df)} rows")
check("300 tracks for every part and method", (df.groupby(["cell", "method"]).track.nunique() == 300).all())
check("no duplicated results", not df.duplicated(["cell", "track", "method"]).any())
check("no errors recorded", not df.notes.astype(str).str.contains(r"(?:Error|Exception)\(").any())

df = df[df.cell < 108].copy()  # the 108 confirmation parts; the other 16 are the extrapolation set
closed = df.category == "identified"
one = df.category == "bounded_one_side"
low_open = df.lower_status.isin(["open_at_bound", "open_at_kappa_bound"])
high_open = df.upper_status.isin(["open_at_bound", "open_at_kappa_bound"])
above, below = df.lower <= df.log_D_true, df.log_D_true <= df.upper
df["gave_answer"] = closed | one
df["right"] = (closed & above & below) | (one & low_open & below) | (one & high_open & above)
saved = pd.read_csv(DOCS / "method_overall.csv").set_index(["class", "method"]).coverage_reported
print("\nHow often the true D was inside the 95% interval (one-sided answers included):")
same = True
for (cls, m), g in df[df.method.isin(NAMES)].groupby(["class", "method"]):
    n, k = int(g.gave_answer.sum()), int(g.right.sum())
    same &= abs(k / n - saved[(cls, m)]) < 1e-9
    print(f"  {cls:9s} {NAMES[m]:33s} {k:6d} of {n:6d} = {100 * k / n:.1f}%")
print()
check("these numbers match the saved report table", same)
print("\nALL CHECKS PASSED" if ok else "\nSOMETHING FAILED: do not write the paper yet")
