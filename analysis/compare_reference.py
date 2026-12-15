#!/usr/bin/env python3
"""Compare your results (3_analyze.sh output) with the paper's results in reference/.

    python3 analysis/compare_reference.py <reference dir> <your validacija dir>

For every reference table: missing / identical / the median and largest relative difference of its numeric columns
(rows matched in order; tables of a different shape are only reported). Then the validation summary of your run in the
form the paper reports it (Sec. V, Fig. 6): energies within 10 %, per set and board."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ref, mine = Path(sys.argv[1]), Path(sys.argv[2])


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-12)
    return np.abs(b[m] / a[m] - 1) * 100


print(f"{'table':58s} {'status':10s} {'median %':>9s} {'max %':>9s}")
for f in sorted(ref.rglob("*")):
    if f.suffix not in (".csv", ".json"): continue
    k = f.relative_to(ref); g = mine / k
    if not g.exists(): print(f"{str(k):58s} missing"); continue
    if f.read_bytes() == g.read_bytes(): print(f"{str(k):58s} identical"); continue
    if f.suffix == ".json":
        a, b = json.load(open(f)), json.load(open(g))
        x = rel([a[q] for q in a if isinstance(a[q], (int, float)) and q in b], [b[q] for q in a if isinstance(a[q], (int, float)) and q in b])
    else:
        a, b = pd.read_csv(f), pd.read_csv(g)
        if a.shape != b.shape: print(f"{str(k):58s} shape {a.shape} -> {b.shape}"); continue
        cols = [c for c in a.columns if c in b and pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
        x = np.concatenate([rel(a[c], b[c]) for c in cols]) if cols else np.array([])
    print(f"{str(k):58s} {'differs':10s} {np.median(x) if len(x) else np.nan:9.2f} {x.max() if len(x) else np.nan:9.2f}")

print("\nValidation (your run): |energy error| <= 10 %, counted as in the paper (Fig. 6: sum_row and the n300 TT-NN matmul excluded)")
tot = [0, 0]
for b in ("n300", "p100a"):
    p = mine / "r30_valid" / f"poredi_slepa_{b}.csv"
    if not p.exists(): print(f"  {b}: no poredi_slepa_{b}.csv"); continue
    d = pd.read_csv(p); d = d[(d.kernel != "sum_row") & d.errE.notna()]
    if b == "n300": d = d[~((d.set == "B") & (d.kernel == "matmul"))]
    for s, x in d.groupby("set"):
        print(f"  {b} set {s}: {(x.errE.abs() <= 10).sum()} / {len(x)} energies within 10 %, median |error| {x.errE.abs().median():.1f} %")
    tot[0] += int((d.errE.abs() <= 10).sum()); tot[1] += len(d)
print(f"  all: {tot[0]} / {tot[1]} within 10 %   (paper: 213 / 215)")
