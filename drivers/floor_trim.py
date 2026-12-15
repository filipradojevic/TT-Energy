#!/usr/bin/env python3
"""Floor runs of the validation chain: mean V*I and chip temperature of Chip ID 0 inside [start+ts, end-te] for several trims
(raw telemetry, 50 Hz). The floor intervals are shorter than the 5 s trim allows, so the validation scripts use ts = 2 s, te = 1 s.
Usage: floor_trim.py <plan>/<board> folder of run_r30val.sh > <plan>_<board>_trim.csv  (called by drivers/run_r30val.sh)"""
import csv, re, sys
from datetime import datetime, timedelta
from pathlib import Path
F = "%Y-%m-%d %H:%M:%S.%f"
TR = [(0, 0), (1, 0.5), (2, 1), (3, 1), (5, 5)]
AICLK = re.compile(r"AICLK (\d+) MHz")
w = csv.writer(sys.stdout); w.writerow(["path", "cores", "iters", "algo_s", "ts", "te", "P_w", "Tc", "n"])
for f in sorted(Path(sys.argv[1]).rglob("regular/program_intervals.csv")):
    r = list(csv.DictReader(open(f)))[0]; t0 = datetime.strptime(r["interval_start"], F) - timedelta(seconds=5); t1 = datetime.strptime(r["interval_end"], F) + timedelta(seconds=5)  # stored bounds are already trimmed by 5 s
    it = re.search(r"iters=(\d+)", (f.parents[1] / "run.txt").read_text()).group(1)
    S = []
    for l in open(f.parent / "telemetry.txt", errors="ignore"):
        q = l.split(" - ")
        if len(q) < 3 or "Chip ID 0" not in q[1]: continue
        m = re.search(r"Chip ([0-9.]+).*TDC (\d+) A, VCORE (\d+) mV", q[2])
        if m: S.append((datetime.strptime(q[0].strip(), F), float(m.group(1)), int(m.group(2)) * int(m.group(3)) / 1000.0))
    for ts, te in TR:
        a, b = t0 + timedelta(seconds=ts), t1 - timedelta(seconds=te)
        x = [s for s in S if a <= s[0] <= b]
        if x: w.writerow([str(f.parents[1].relative_to(sys.argv[1])), r["cores"], it, r["algo_time_s_reported"], ts, te,
                          sum(s[2] for s in x) / len(x), sum(s[1] for s in x) / len(x), len(x)])
