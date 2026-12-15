#!/usr/bin/env python3
"""Final constant-power fit for one board from the three floor campaigns (pod: warm board, pod2c: cold board, pod2h: hot board).
Model per run: P = a_d(n) + beta (T_chip - 60 C), one a_d(n) per floor definition d and core count n, one beta shared by all runs
(least squares); 95 % interval of beta from 2000 bootstrap resamples of the runs.
Usage: pod_final.py <board>   (data in data30/{pod,pod2c,pod2h}/<board>)
Output: pod_all_runs_<board>.csv, pod_final_<board>.csv (d, n, a60, sd, runs), pod_final_beta_<board>.json."""
import csv, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

board = sys.argv[1] if len(sys.argv) > 1 else "p100a"
rows = []
for camp in ("pod", "pod2c", "pod2h"):
    for f in sorted(Path(f"data30/{camp}/{board}").glob("rep_*/*/*/regular/program_intervals.csv")):
        r = list(csv.DictReader(open(f)))[0]; t0, t1 = r["interval_start"], r["interval_end"]
        Tc = [float(re.search(r"Chip ([0-9.]+)", p[2]).group(1)) for p in (l.split(" - ") for l in open(f.parent / "telemetry.txt", errors="ignore"))
              if len(p) >= 3 and "Chip ID 0" in p[1] and t0 <= p[0] <= t1]
        if not Tc: continue
        rows.append(dict(camp=camp, rep=f.parents[3].name, d=f.parents[2].name, n=int(r["cores"]), P=float(r["avg_power_vi_w"]), Tc=float(np.mean(Tc))))
m = pd.DataFrame(rows); m.to_csv(f"pod_all_runs_{board}.csv", index=False)
keys = sorted(set(zip(m.d, m.n))); idx = {k: i for i, k in enumerate(keys)}
def fit(df):
    X = np.zeros((len(df), len(keys) + 1))
    for j, (d, n, Tc) in enumerate(zip(df.d, df.n, df.Tc)): X[j, idx[(d, n)]] = 1.0; X[j, -1] = Tc - 60
    c, *_ = np.linalg.lstsq(X, df.P.values, rcond=None); return c, df.P.values - X @ c
c, res = fit(m); m["res"] = res
rng = np.random.default_rng(1)
boot = [fit(m.iloc[rng.integers(0, len(m), len(m))])[0][-1] for _ in range(2000)]
t = pd.DataFrame([dict(d=d, n=n, a60=c[i], sd=float(m[(m.d == d) & (m.n == n)].res.std()), runs=int(((m.d == d) & (m.n == n)).sum()))
                  for (d, n), i in idx.items()])
t.to_csv(f"pod_final_{board}.csv", index=False)
json.dump(dict(beta_W_per_C=float(c[-1]), beta_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               residual_sd_W=float(np.std(res)), runs=len(m), Tc_range=[float(m.Tc.min()), float(m.Tc.max())]),
          open(f"pod_final_beta_{board}.json", "w"), indent=1)
print(f"{board}: beta = {c[-1]:.3f} W/C (95 % {np.percentile(boot, 2.5):.3f}-{np.percentile(boot, 97.5):.3f}), {len(m)} runs, "
      f"T_chip {m.Tc.min():.1f}-{m.Tc.max():.1f} C, residual sd {np.std(res):.3f} W")
print(t[t.d == "opf_base_k32"].round(3).to_string(index=False))
