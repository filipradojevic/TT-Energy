#!/usr/bin/env python3
"""Server-side summary of measured intervals (only this small CSV is downloaded, not the telemetry):
for every <root>/**/regular/program_intervals.csv: path, run.txt, cores, algo time, energy (V*I), avg power/VCORE/current,
mean chip temperature, AICLK min/max and VCORE min/max (mV) of Chip ID 0 inside the interval.
Usage: python3 sazmi_intervale.py <root> > out.csv"""
import csv, re, sys
from pathlib import Path
w = csv.writer(sys.stdout); w.writerow(["path", "run", "cores", "algo_s", "energy_j_vi", "avg_power_vi_w", "avg_vcore_v", "avg_current_a", "window_s",
                                        "Tc", "aiclk_min", "aiclk_max", "vcore_min", "vcore_max", "n_tel", "interval_start", "interval_end"])
root = Path(sys.argv[1])
for f in sorted(root.rglob("regular/program_intervals.csv")):
    run = (f.parents[1] / "run.txt").read_text().strip() if (f.parents[1] / "run.txt").exists() else ""
    rr = list(csv.DictReader(open(f)))
    if not rr: continue
    r = rr[0]; t0, t1 = r["interval_start"], r["interval_end"]; T, A, V = [], [], []
    tel = f.parent / "telemetry.txt"
    if tel.exists():
        for l in open(tel, errors="ignore"):
            q = l.split(" - ")
            if len(q) < 3 or "Chip ID 0" not in q[1] or not (t0 <= q[0] <= t1): continue
            m = re.search(r"Chip ([0-9.]+).*AICLK (\d+) MHz.*VCORE (\d+) mV", q[2])
            if m: T.append(float(m.group(1))); A.append(int(m.group(2))); V.append(int(m.group(3)))
    mean = lambda x: sum(x) / len(x) if x else ""
    w.writerow([str(f.parents[1].relative_to(root)), run, r["cores"], r["algo_time_s_reported"], r["energy_j_vi"], r["avg_power_vi_w"], r["avg_vcore_v"],
                r["avg_current_a"], r["window_s"], mean(T), min(A) if A else "", max(A) if A else "", min(V) if V else "", max(V) if V else "", len(T), t0, t1])
