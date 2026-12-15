#!/usr/bin/env python3
"""eps_r, eps_w (Table VI): per core count n, slope of P60 = P - beta (Tc - 60) versus BW over all B and both NoCs;
Table VI = median over n = 9..56. Inputs: dmcal_rand_tabela_n300.csv (14 Oct), dmcal_tabela_p100a.csv (17-18 Nov),
pod_final_beta_<board>.json. Output: eps_dram_po_n.csv. Reproduces 37.4 / 34.6 / 25.6 / 23.1 pJ/B (7 Dec 2026)."""
import pandas as pd, numpy as np, json
out=[]
for b,f in (("n300","dmcal_rand_tabela_n300.csv"),("p100a","dmcal_tabela_p100a.csv")):
    beta=json.load(open(f"pod_final_beta_{b}.json"))["beta_W_per_C"]
    d=pd.read_csv(f); d["P60"]=d.P-beta*(d.Tc-60)
    print(f"\n===== {b}")
    for m in ("read","write"):
        x=d[d['mode']==m]; sel=[]
        print(f"-- {m}:   n pts  eps  SE  R2   BW[GB/s]      dyn.P range[W]  per-NoC")
        for n,g in x.groupby("n"):
            BW=g.BW_GBps.values; P=g.P60.values
            c=np.polyfit(BW,P,1); pred=np.polyval(c,BW); ssr=((P-pred)**2).sum(); sst=((P-P.mean())**2).sum()
            se=np.sqrt(ssr/(len(g)-2)/((BW-BW.mean())**2).sum())
            pn={k:np.polyfit(h.BW_GBps,h.P60,1)[0]*1e3 for k,h in g.groupby("nocr" if m=="read" else "nocw") if len(h)>=3}
            eps=c[0]*1e3
            if n>=9: sel.append(eps)
            out.append(dict(board=b,mode=m,n=n,eps=eps,se=se*1e3,R2=1-ssr/sst,BWmin=BW.min(),BWmax=BW.max(),Pdyn_max=BW.max()*eps/1e3,**{f"noc{k}":v for k,v in pn.items()}))
            print(f"   {n:3d} {len(g):3d} {eps:5.1f} {se*1e3:4.1f} {1-ssr/sst:4.2f}  {BW.min():5.1f}-{BW.max():5.1f}   {BW.min()*eps/1e3:4.2f}-{BW.max()*eps/1e3:4.2f}   "+" ".join(f"noc{k}:{v:.1f}" for k,v in pn.items()))
        print(f"   median n>=9: {np.median(sel):.1f}  range {min(sel):.1f}-{max(sel):.1f}")
pd.DataFrame(out).round(3).to_csv("eps_dram_po_n.csv",index=False)
