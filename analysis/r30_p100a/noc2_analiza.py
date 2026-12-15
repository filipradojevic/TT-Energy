#!/usr/bin/env python3
"""Second method for eps_c2c and eps_mc (data/noc2/p100a, plan make_pod2_noc2_plans.py): at a FIXED core count the bandwidth is
varied (c2c: B = 1..16 requests in flight; multicast k = 7: BLK = 1..64 tiles per handshake). Power, brought to 60 C with beta,
is linear in the delivered bandwidth; the slope [W per GB/s = nJ/B] is the energy per delivered byte and the floor (intercept)
drops out. Compared with the idle-floor method of 17. 10. (gap_tabela_p100a.csv). Output: noc2_tabela_p100a.csv."""
import csv, json, re
from pathlib import Path
import numpy as np, pandas as pd
beta = json.load(open("pod_final_beta.json"))["beta_W_per_C"]
rows = []
for f in sorted(Path("data30/noc2/p100a").glob("rep_*/*/*/regular/program_intervals.csv")):
    name = f.parents[2].name; txt = open(f.parents[1] / "run.txt").read(); kv = dict(re.findall(r"\b([A-Z_]+)=(\S+)", txt))
    it = int(re.search(r"iters=(\d+)", txt).group(1)); r = list(csv.DictReader(open(f)))[0]; t0, t1 = r["interval_start"], r["interval_end"]
    Tc = np.mean([float(re.search(r"Chip ([0-9.]+)", p[2]).group(1)) for p in (l.split(" - ") for l in open(f.parent / "telemetry.txt", errors="ignore"))
                  if len(p) >= 3 and "Chip ID 0" in p[1] and t0 <= p[0] <= t1])
    mode = kv["NX_MODE"]; T = float(r["algo_time_s_reported"]); P = float(r["avg_power_vi_w"]); tiles = int(kv["NX_TILES"])
    if mode == "c2c": rcv = int(kv["NX_PAIRS"])
    elif mode == "mcast": rcv = int(kv["NX_ROWS"]) * int(kv["NX_K"])
    else: rcv = 0
    rows.append(dict(rep=f.parents[3].name, name=name, mode=mode, n=int(r["cores"]), P60=P - beta * (Tc - 60), BW=rcv * tiles * 2048 * it / T / 1e9,
                     B=int(kv["NX_B"]), BLK=int(kv["NX_BLK"])))
m = pd.DataFrame(rows); m.to_csv("noc2_runs_p100a.csv", index=False)
out = []
for (mode, n), s in m[m["mode"] != "idle"].groupby(["mode", "n"]):
    A = np.vstack([np.ones(len(s)), s.BW]).T; c, res, *_ = np.linalg.lstsq(A, s.P60, rcond=None)
    pred = A @ c; r2 = 1 - ((s.P60 - pred) ** 2).sum() / ((s.P60 - s.P60.mean()) ** 2).sum()
    # slope per repetition -> spread
    reps = [np.polyfit(x.BW, x.P60, 1)[0] * 1e3 for _, x in s.groupby("rep") if len(x) > 2]
    idle = m[(m["mode"] == "idle") & (m.n == n)].P60.median()
    out.append(dict(mode=mode, n=n, eps_slope_pJB=c[1] * 1e3, sd_reps=np.std(reps), intercept_W=c[0], idle_floor_W=idle, R2=r2, points=len(s),
                    BW_range=f"{s.BW.min():.0f}-{s.BW.max():.0f}"))
o = pd.DataFrame(out); o.round(3).to_csv("noc2_tabela_p100a.csv", index=False)
print(o.round(2).to_string(index=False))
g = pd.read_csv("gap_tabela_p100a.csv")
if "eps_idle_pJB" in g: print("idle-floor method (17. 10.), 56 cores: c2c", round(g[(g.plan == "gapc2c") & (g.n == 56)].eps_idle_pJB.median(), 1),
      "| mc k=7", round(g[(g.plan == "gapmc") & (g.rows == 7) & (g.k == 7)].eps_idle_pJB.median(), 1))
