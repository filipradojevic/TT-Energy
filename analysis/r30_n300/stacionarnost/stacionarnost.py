#!/usr/bin/env python3
"""Is the power inside every measured window steady? For each n300 point of the 7-8 Dec re-measurement:
P(t) = VCORE * TDC of chip 0 from telemetry.txt; window = interval_start..interval_end of program_intervals.csv
(already 5 s trimmed at both ends of the program run, Start/End time in summary.txt).
Per point: P_win (window mean), dP_half = mean(2nd half) - mean(1st half) [W], slope over the window [W per window],
dP_trim10 = mean(window minus another 5 s at the start) - P_win [W] (what a longer trim would change),
P_head = mean of the discarded first 5 s - P_win [W] (the transient that was cut away), P_dyn = P_win - idle-floor estimate.
Output: stac_tacke.csv, stac_po_runu.csv, prints the summary."""
import re, glob, datetime as dt, numpy as np, pandas as pd, csv, sys
ROOT = "../../../ttem/runs/n300/"
RUNS = ["20261207_1853_all_n16", "20261207_1854_add_n56", "20261207_1855_pod", "20261207_1855_pod2c", "20261207_1855_pod2h",
        "20261207_1855_dmcal_rand", "20261207_1855_noc2", "20261207_1905_dmcal", "20261207_1855_gapc2c", "20261207_1855_gapmc"]
TS = lambda s: dt.datetime.strptime(s.strip()[:26], "%Y-%m-%d %H:%M:%S.%f").timestamp()
RX = re.compile(r"^(\S+ \S+) - Chip ID 0 - .*AICLK (\d+) MHz.*TDC (\d+) A, VCORE (\d+) mV")
def tele(f):
    t, p, a = [], [], []
    for l in open(f, errors="ignore"):
        m = RX.match(l)
        if m: t.append(TS(m.group(1))); p.append(int(m.group(3)) * int(m.group(4)) / 1000); a.append(int(m.group(2)))
    return np.array(t), np.array(p), np.array(a)
rows = []
for run in RUNS:
    for f in sorted(glob.glob(ROOT + run + "/rep_*/*/*/regular/program_intervals.csv")):
        d = f.rsplit("/", 1)[0]; r = list(csv.DictReader(open(f)))[0]
        w0, w1 = TS(r["interval_start"]), TS(r["interval_end"])
        st = re.search(r"Start time:\s+(\S+ \S+)", open(d + "/summary.txt").read()); s0 = TS(st.group(1)) if st else w0 - 5
        t, P, A = tele(d + "/telemetry.txt")
        win = (t >= w0) & (t <= w1)
        if win.sum() < 50: continue
        tw, pw = t[win], P[win]; mid = (w0 + w1) / 2
        k = np.polyfit(tw - w0, pw, 1)[0]
        head = (t >= s0) & (t < w0)
        rows.append(dict(run=run.split("_", 2)[2], rep=f.split("/")[-5], point=f.split("/")[-4], grid=f.split("/")[-3],
                         win_s=w1 - w0, n=int(win.sum()), P_win=pw.mean(), P_sd=pw.std(),
                         dP_half=pw[tw >= mid].mean() - pw[tw < mid].mean(), dP_slope=k * (w1 - w0),
                         dP_trim10=pw[tw >= w0 + 5].mean() - pw.mean(),
                         P_head=(P[head].mean() - pw.mean()) if head.sum() else np.nan,
                         aiclk_min=A[win].min()))
m = pd.DataFrame(rows)
FLOOR = 24.2                                   # W, n300 constant power near 44 C (pod, opf_base, 16 cores)
m["P_dyn"] = m.P_win - FLOOR
dyn = m.P_dyn > 2.0                            # points with a meaningful dynamic part
for c in ("dP_half", "dP_slope", "dP_trim10", "P_head"): m[c + "_pct_dyn"] = np.where(dyn, m[c] / m.P_dyn * 100, np.nan)
m.round(4).to_csv("stac_tacke.csv", index=False)
g = m.groupby("run")
s = pd.DataFrame({"tacaka": g.size(), "prozor_s": g.win_s.median(), "P_dyn_med_W": g.P_dyn.median(),
                  "|dP_half| med W": g.dP_half.apply(lambda x: x.abs().median()), "|dP_half| max W": g.dP_half.apply(lambda x: x.abs().max()),
                  "|dP_trim10| med W": g.dP_trim10.apply(lambda x: x.abs().median()), "|dP_trim10| max W": g.dP_trim10.apply(lambda x: x.abs().max()),
                  "|dP_trim10| % dyn med": g.dP_trim10_pct_dyn.apply(lambda x: x.abs().median()), "|dP_trim10| % dyn max": g.dP_trim10_pct_dyn.apply(lambda x: x.abs().max()),
                  "odbaceno P_head med W": g.P_head.median(), "AICLK<1000": g.aiclk_min.apply(lambda x: int((x < 1000).sum()))})
s.round(3).to_csv("stac_po_runu.csv"); pd.set_option("display.width", 250); print(s.round(3).to_string())
a = m[dyn]
print(f"\nsvih {len(m)} tacaka; sa P_dyn > 2 W: {len(a)}")
for c in ("dP_half_pct_dyn", "dP_trim10_pct_dyn", "P_head_pct_dyn"):
    x = a[c].abs(); print(f"|{c}|: median {x.median():.2f} %, 95. percentil {x.quantile(.95):.2f} %, max {x.max():.2f} %")
print("\nnajveci |dP_trim10| u % dinamicke snage:"); print(a.reindex(a.dP_trim10_pct_dyn.abs().sort_values(ascending=False).index)[["run", "rep", "point", "grid", "P_win", "P_dyn", "dP_half", "dP_trim10", "dP_trim10_pct_dyn", "P_head"]].head(10).round(3).to_string(index=False))
