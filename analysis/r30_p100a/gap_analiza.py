#!/usr/bin/env python3
"""Analiza merenja praznina (server/run_gap.sh) na p100a: D1, R3 (dmcal), P3/S1 c2c i P4/S2 multicast (nocx).
Po run-u: T, E, P, n (aktivna jezgra), T_cipa; bajtovi; eps = (E - P_floor(n, T_cipa) * T) / bajtovi  [pJ/B]
(pod iz floorT_model.json, isto kao dmcal). Medijane preko ponavljanja -> gap_runs_p100a.csv, gap_tabela_p100a.csv."""
import csv, re, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd

FM = json.load(open("floorT_model.json")); ALPHA = FM["alpha_W_per_C"]
fa = pd.Series({int(k): v for k, v in FM["a_W_at_60C"].items()}).sort_index()
P_floor = lambda n, Tc: float(np.interp(n, fa.index, fa.values)) + ALPHA * (Tc - 60)
TB = 2048


def chipT(tel, t0, t1):
    v = [float(re.search(r"Chip ([0-9.]+)", p[2]).group(1)) for p in (l.split(" - ") for l in open(tel))
         if len(p) >= 3 and "Chip ID 0" in p[1] and t0 <= p[0] <= t1]
    return np.mean(v) if v else np.nan


def parse_run(txt):
    kv = dict(re.findall(r"\b([A-Z_]+)=(\S+)", txt))
    m = re.search(r"args=(\d*)[\sx]*(\d*)", txt)
    kv["M"], kv["N"] = (int(m.group(1)), int(m.group(2))) if m and m.group(1) and m.group(2) else (0, 0)
    kv["iters"] = int(re.search(r"iters=(\d+)", txt).group(1)); kv["app"] = re.search(r"app=(\S+)", txt).group(1)
    return kv


def load(root):
    rows = []
    for f in sorted(Path(root).glob("*/p100a/rep_*/*/*/regular/program_intervals.csv")):
        rep, kernel, plan = f.parents[3].name, f.parents[2].name, f.parents[5].name
        kv = parse_run(open(f.parents[1] / "run.txt").read()); it = kv["iters"]
        for r in csv.DictReader(open(f)):
            n = int(r["cores"]); T = float(r["algo_time_s_reported"]); E = float(r["energy_j_vi"])
            Tc = chipT(f.parent / "telemetry.txt", r["interval_start"], r["interval_end"])
            d = dict(plan=plan, rep=rep, kernel=kernel, n=n, T=T, E=E, P=float(r["avg_power_vi_w"]), Tc=Tc, iters=it)
            if kv["app"] == "dmcal":
                tiles = kv["M"] // 32 * kv["N"] // 32; mode = kv["DM_MODE"]
                d.update(mode=mode, R=int(kv["DM_R"]), W=int(kv["DM_W"]), pg=int(kv["DM_PAGE"]), cbm=int(kv["DM_CB_MULT"]), tiles=tiles,
                         tpc=math.ceil(tiles / n), bytes=tiles * TB * (2 if mode == "copy" else 1) * it)
                d["tau_ns"] = T / it / d["tpc"] * 1e9
            else:
                mode = kv["NX_MODE"]; Tt = int(kv["NX_TILES"])
                if mode == "c2c":
                    snd = rcv = int(kv["NX_PAIRS"])
                else:
                    snd = int(kv["NX_ROWS"]); rcv = snd * int(kv["NX_K"])
                d.update(mode=mode, B=int(kv["NX_B"]), BLK=int(kv["NX_BLK"]), hop=int(kv["NX_HOP"]), pairs=int(kv["NX_PAIRS"]),
                         k=int(kv["NX_K"]), rows=int(kv["NX_ROWS"]), noc=int(kv["NX_NOC"]), Ttiles=Tt,
                         bytes=rcv * Tt * TB * it, bytes_inj=snd * Tt * TB * it)
                d["t_tile_ns"] = T / it / Tt * 1e9                       # per sender, per tile
                d["BW_pair_GBps"] = Tt * TB * it / T / 1e9               # per sender
            if d["mode"] == "idle":
                d["bytes"] = d["bytes_inj"] = np.nan                    # pod-referenca: nema prenosa
            d["BW_GBps"] = d["bytes"] / T / 1e9
            d["Pdyn"] = d["P"] - P_floor(n, Tc)
            d["eps_pJB"] = (E - P_floor(n, Tc) * T) / d["bytes"] * 1e12
            rows.append(d)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "data30/gap"
    d = load(root)
    if d.empty:
        sys.exit("nema podataka u " + root)
    # pod iz izmerenog praznog programa (NX_MODE=idle) na istom broju jezgara, sveden na temperaturu run-a (beta)
    idle = d[d["mode"] == "idle"].groupby("n").agg(Pi=("P", "median"), Tci=("Tc", "median"))
    if len(idle):
        print("prazan program (idle) P [W] po n:", idle.Pi.round(2).to_dict())
        print("a(n) na istoj temperaturi [W]:", {n: round(P_floor(n, r.Tci), 2) for n, r in idle.iterrows()})
        j = d.join(idle, on="n")
        d["Pfl_idle"] = j.Pi + ALPHA * (j.Tc - j.Tci)
        d["Pdyn_idle"] = d.P - d.Pfl_idle
        d["eps_idle_pJB"] = (d.E - d.Pfl_idle * d["T"]) / d["bytes"] * 1e12
    d.to_csv("gap_runs_p100a.csv", index=False)
    keys = [c for c in ["plan", "kernel", "n", "mode", "R", "W", "pg", "cbm", "tiles", "tpc", "B", "BLK", "hop", "pairs", "k", "rows", "noc", "Ttiles"] if c in d]
    vals = [c for c in ["tau_ns", "t_tile_ns", "BW_GBps", "BW_pair_GBps", "P", "Pdyn", "eps_pJB", "Pdyn_idle", "eps_idle_pJB", "Tc"] if c in d]
    g = d.groupby(keys, dropna=False)
    t = g[vals].median().join(g["eps_pJB"].std().rename("eps_sd")).join(g["T"].size().rename("reps")).reset_index()
    t.to_csv("gap_tabela_p100a.csv", index=False)
    pd.set_option("display.width", 250)
    for p in sorted(t.plan.unique()):
        s = t[t.plan == p].dropna(axis=1, how="all")
        print(f"\n=== {p} ===\n" + s.drop(columns=["plan"]).round(3).to_string(index=False))
