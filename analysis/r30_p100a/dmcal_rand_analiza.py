#!/usr/bin/env python3
"""DMCAL analiza (p100a): po obrascu kretanja podataka (mode, R, W, NoC) i broju jezgara n:
  tau  = vreme po tile-u po jezgru  = T_iter / ceil(2048/n)                      [ns]
  BW   = ukupna propusnost           = bajtovi po iteraciji / T_iter              [GB/s]
  eps  = energija po bajtu           = (E - P_floor(n, T_cipa)*T) / bajtovi       [pJ/B]   (pod iz floorT_model.json)
Izlaz: dmcal_rand_tabela_p100a.csv, slike slike_calib/dmcal_*.png."""
import csv, re, json, math
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FM=json.load(open("floorT_model.json")); ALPHA=FM["alpha_W_per_C"]; fa=pd.Series({int(k):v for k,v in FM["a_W_at_60C"].items()}).sort_index()
P_floor=lambda n,Tc: float(np.interp(n,fa.index,fa.values))+ALPHA*(Tc-60)
def chipT(tel,t0,t1):
    v=[float(re.search(r"Chip ([0-9.]+)",p[2]).group(1)) for p in (l.split(" - ") for l in open(tel)) if len(p)>=3 and "Chip ID 0" in p[1] and t0<=p[0]<=t1]
    return np.mean(v) if v else np.nan
rows=[]
for f in sorted(Path("data30/dmcal_rand/p100a").glob("rep_*/*/*/regular/program_intervals.csv")):
    run=dict(x.split("=",1) for x in open(f.parents[1]/"run.txt").read().split() if "=" in x); run.update(mode=run["DM_MODE"],R=run["DM_R"],W=run["DM_W"],nocr=run["DM_NOC_R"],nocw=run["DM_NOC_W"])
    for r in csv.DictReader(open(f)):
        n=int(r["cores"]); T=float(r["algo_time_s_reported"]); E=float(r["energy_j_vi"]); it=int(run["iters"]); Tc=chipT(f.parent/"telemetry.txt",r["interval_start"],r["interval_end"])
        m=run["mode"]; by=(2048*2048)*(2 if m=="copy" else 1)
        rows.append(dict(mode=m,R=int(run["R"]),W=int(run["W"]),nocr=int(run["nocr"]),nocw=int(run["nocw"]),n=n,T=T,E=E,iters=it,Tc=Tc,P=float(r["avg_power_vi_w"]),
                         tau_ns=T/it/math.ceil(2048/n)*1e9,BW_GBps=by*it/T/1e9,eps_pJB=(E-P_floor(n,Tc)*T)/(by*it)*1e12))
d=pd.DataFrame(rows); d.to_csv("dmcal_rand_tabela_p100a.csv",index=False)
for m in ["read","write"]:
    k="R" if m=="read" else "W"; nk="nocr" if m=="read" else "nocw"
    for noc in (0,1):
        s=d[(d["mode"]==m)&(d[nk]==noc)]
        print(f"\n{m.upper()} NoC{noc}: tau [ns/tile/jezgro]"); print(s.pivot_table(index="n",columns=k,values="tau_ns").round(0).to_string())
        print(f"{m.upper()} NoC{noc}: BW [GB/s]"); print(s.pivot_table(index="n",columns=k,values="BW_GBps").round(1).to_string())
        print(f"{m.upper()} NoC{noc}: eps [pJ/B] (n>=16)"); print(s[s.n>=16].pivot_table(index="n",columns=k,values="eps_pJB").round(1).to_string())
# copy naspram max(read, write) sa istim R, W, NoC
print("\nCOPY: izmereno tau naspram max(tau_read, tau_write)")
out=[]
for _,c in d[d["mode"]=="copy"].iterrows():
    rr=d[(d["mode"]=="read")&(d.R==c.R)&(d.nocr==c.nocr)&(d.n==c.n)]; ww=d[(d["mode"]=="write")&(d.W==c.W)&(d.nocw==c.nocw)&(d.n==c.n)]
    if len(rr) and len(ww):
        mx=max(rr.tau_ns.iloc[0],ww.tau_ns.iloc[0]); out.append(dict(R=c.R,W=c.W,nocr=c.nocr,n=c.n,tau_copy=c.tau_ns,tau_max=mx,odnos=c.tau_ns/mx,BW_copy=c.BW_GBps))
o=pd.DataFrame(out); print(o.round(2).to_string(index=False))
fig,ax=plt.subplots(1,2,figsize=(15,5.5))
for j,(m,k,nk) in enumerate([("read","R","nocr"),("write","W","nocw")]):
    for noc,ls in ((0,"-"),(1,"--")):
        for R,c in zip([1,2,4,8,16,32],plt.cm.viridis(np.linspace(0,.9,6))):
            s=d[(d["mode"]==m)&(d[k]==R)&(d[nk]==noc)].sort_values("n")
            if len(s): ax[j].plot(s.n,s.BW_GBps,ls,marker="o",ms=3,c=c,label=f"{k}={R} NoC{noc}")
    ax[j].set(xlabel="broj jezgara",ylabel="GB/s",title=f"{'ČITANJE' if m=='read' else 'UPIS'}: propusnost po broju zahteva u letu i mreži"); ax[j].grid(alpha=.3); ax[j].legend(fontsize=7,ncol=2)
plt.tight_layout(); plt.savefig("slike_calib/dmcal_rand_propusnost_p100a.png",dpi=120); print("slika ok")
