#!/usr/bin/env python3
"""Refined synchronization model (2 Dec 2026) on the same validation kernels as provera_v2.py (+ the valpaper set).

Compute time per tile of a kernel whose bottleneck stage is b:
    t_comp = t_b + s_b,0 + sum_f delta_b,f                                                   (replaces Eq. 11)
  t_b      stage time of the bottleneck (paper tables): unpack t_u, pack t_p, FPU op t_op, SFPU math t_copy + t_sfpu
           (the SFPU path first copies the tile into DST on the math processor: copy_tile = datacopy, t_copy).
  s_b,0    exposed synchronization of the kernel-ladder step (base structure: reader-resident inputs, output CB of 2 tiles
           with a writer that pops every tile, 1 tile per acquire), per bottleneck class, from lad_tabela_<b> (randn, 16 cores):
             pack  : CP - max(t_u, t_copy, t_p)          fpu : median over add/sub of (ladder - t_op)
             sfpu  : median over the 13 SFPU ops of (ladder - t_copy - t_sfpu)
  delta_b,f change of the step for ONE synchronization element f (sync ladder, sync_tabela_<b>, 16 cores), measured on the
           calibration op of class b:  pack -> cp, fpu -> add, sfpu -> the one of relu / tc_bf16_u16 / exp nearest in t_sfpu.
           Elements: nr (no output back-pressure: output CB is the resident output buffer), in (input wait + pop per tile with
           the data already there = iwp - pp), ie (op init every tile), vec (vecadd structure, measured directly),
           t8 (8 tiles per acquire, no back-pressure).
DRAM binary kernels (two reads per write): k_copy(2:1) of Fig. 4 (as in the paper's validation figure).
TT-NN calls on L1 (C, C2, ttexp, ttgelu) add the per-call trace-replay overhead t_call (ttovh campaign, R = 1, 2).
Dynamic energy: the paper terms + sum_f N_f dd_b,f (dd = change of the dynamic energy per tile in the same variants).
Kernel features (TT-NN source, tt-metal 1dca802d33):
  vsh            vecadd_sharding: no reader, no writer, pop without wait, push without reserve      -> vec
  C  (unary L1)  unary_ng sharded: input wait/pop per tile, output reserve/push per tile on the resident buffer (nothing pops),
                 SFPU init every tile (SFPU_OP_CHAIN_0); identity: no init; typecast: init every tile -> nr + in (+ ie)
  C2 (add/sub L1) binary_ng sharded: 8 tiles per acquire, wait/pop 8 per cycle, reserve/push 8 on the resident buffer -> t8 + in/8
  A, ttadd (DRAM) binary_ng / eltwise_binary: reader-fed inputs (wait/pop per tile), writer pops the 2-tile output -> in
  ttexp, ttgelu  as C
  multiply (binary_ng bf16 default) takes the SFPU binary path (2 copy_tile + mul_binary_tile, fp32 unpack-to-dest): its
  compute stage is not calibrated -> reported, not counted (DRAM sets: bounded by DRAM, kept as in provera_v2).
Usage: provera_v3.py predict <board> [tag]  -> predikcija_provera_v3_<board>[_tag].csv + lock;  compare <board> [tag] [dataroot]"""
import csv, datetime, hashlib, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import provera_v2 as V2
import predict_val_paper_tsync as PV

S_TILE, EL = 2048, 1024
K21 = {"n300": {1: 1.14, 4: 1.13, 16: 1.17, 36: 1.33, 56: 1.52}, "p100a": {1: 1.15, 16: 1.14, 36: 1.17, 56: 1.24}}   # k_copy, 2 reads per write (Fig. 4, np.sh)
def k21(b, n): k = K21[b]; ns = sorted(k); return float(np.interp(n, ns, [k[x] for x in ns]))
CAL_SF = {"relu": "opf_relu", "tc_bf16_u16": "opf_tc_bf16_u16", "exp": "opf_exp"}


def t_call_fit(b, f=None):
    """Per-call overhead of a traced TT-NN op [ms]: intercept of T(R) over R = 1, 2 (32 / 64 tiles per core) for identity and add
    on sharded L1 (ttovh campaign; summary CSV from server/sazmi_intervale.py). Returns (t_call_ms, details) or (0, None)."""
    f = f or f"ttovh_{b}_sazetak.csv"
    if not Path(f).exists(): return 0.0, None
    d = pd.read_csv(f); d["it"] = d.run.str.extract(r"iters=(\d+)").astype(int); d["T"] = d.algo_s / d.it * 1e3
    d["k"] = d.path.str.split("/").str[1]; d["op"] = d.k.str.extract(r"ov_(\w+)_r\d")[0]; d["R"] = d.k.str.extract(r"_r(\d+)")[0].astype(int)
    g = d.groupby(["op", "R"]).T.median().unstack()
    a = (2 * g[1] - g[2])                                  # intercept of the line through R = 1 and R = 2
    return float(a.mean()), dict(intercepts_ms=a.round(5).to_dict(), per_tile_ns=((g[2] - g[1]) / 32 * 1e6).round(2).to_dict())


class M:
    def __init__(s, b):
        p = V2.P(b); s.p, s.B, s.b = p, p.B, b
        V = pd.read_csv(f"valops_tabela_{b}.csv").set_index("key").t_A16
        G = pd.read_csv(f"gelu2_tabela_{b}.csv").set_index("key").t_A16
        s.t_copy = float(G["opf_copy"]); s.tu, s.tp = s.B.t_unpack, s.B.t_pack
        s.t_cal = {k: float(V[v]) for k, v in CAL_SF.items()}
        L = pd.read_csv(f"lad_tabela_{b}.csv").query("n == 16").set_index("const").t_ns
        s.s0 = dict(pack=float(L["pack"]) - max(s.tu, s.t_copy, s.tp),
                    fpu=float(np.median([L["fpu:add"] - p.t_op["add"], L["fpu:sub"] - p.t_op["sub"]])),
                    sfpu=float(np.median([L[f"sfpu:{k}"] - s.t_copy - s.t_sf(k2) for k2, k in V2.SF.items() if f"sfpu:{k}" in L.index])))
        s.t_call, s.t_call_det = t_call_fit(b)
        T = pd.read_csv(f"sync_tabela_{b}.csv").set_index(["op", "var"])
        s.dt = lambda op, v: float(T.loc[(op, v), "dt"]) if (op, v) in T.index else np.nan
        s.dd = lambda op, v: float(T.loc[(op, v), "dd"]) if (op, v) in T.index else np.nan

    def t_sf(s, op):                       # SFPU op time (ns per tile), op = ttnn name of provera_v2.SF
        if op == "gelu": return s.p.t_op["gelu_acc"]
        return s.p.t_op.get(op)

    def cal_op(s, cls, t_sfpu=None):
        if cls == "pack": return "cp"
        if cls == "fpu": return "add"
        return min(s.t_cal, key=lambda k: abs(s.t_cal[k] - t_sfpu))

    def delta(s, cls, feats, t_sfpu=None):
        """feats: dict element -> events per tile. Returns (dt ns per tile, dd pJ per tile)."""
        op = s.cal_op(cls, t_sfpu); dt = dd = 0.0
        for f, w in feats.items():
            if f == "in":
                a, e = s.dt(op, "iwp") - s.dt(op, "pp"), s.dd(op, "iwp") - s.dd(op, "pp")
                if np.isnan(a):          # no pp variant for this op: mean over the other ops of the class that have both
                    oth = [o for o in (["relu", "exp"] if cls == "sfpu" else ["cp", "c"] if cls == "pack" else ["add"]) if o != op]
                    a = float(np.nanmean([s.dt(o, "iwp") - s.dt(o, "pp") for o in oth])); e = float(np.nanmean([s.dd(o, "iwp") - s.dd(o, "pp") for o in oth]))
            else:
                a, e = s.dt(op, f), s.dd(op, f)
                if np.isnan(a) and f in ("t8", "t4"):   # variant not measured (p100a add t4 hangs, add t8 dropped by the smoke test):
                    for g in ("t4", "t2"):              # largest measured tiles-per-acquire of the same op (rule fixed before validation)
                        if not np.isnan(s.dt(op, g)): a, e = s.dt(op, g), s.dd(op, g); break
            dt += w * a; dd += w * e
        return dt, dd

    def tcomp(s, kind, op=None, feats=None):
        """kind: 'sfpu' (unary SFPU op), 'identity', 'fpu' (binary FPU op name), 'absdiff'."""
        feats = feats or {}
        if kind == "identity":
            stages = dict(u=s.tu, m=s.t_copy, p=s.tp); t_sfpu = None
        elif kind == "sfpu":
            t_sfpu = s.t_sf(op); stages = dict(u=s.tu, m=s.t_copy + t_sfpu, p=s.tp)
        elif kind == "absdiff":
            t_sfpu = None; stages = dict(u=s.tu, m=s.p.t_op["sub"] + s.p.t_op["abs"], p=s.tp)
        else:
            t_sfpu = None; stages = dict(u=s.tu, m=s.p.t_op[op], p=s.tp)
        tb = max(stages.values())
        if stages["p"] >= stages["m"] and stages["p"] >= stages["u"]: cls = "pack"
        elif kind in ("sfpu",): cls = "sfpu"
        else: cls = "fpu"
        dt, dd = s.delta(cls, feats, t_sfpu)
        return tb + s.s0[cls] + dt, dd, cls


def predict_rows(b):
    m = M(b); p, B = m.p, m.B; rows = []
    N = 32768
    for k, (op, sop) in V2.BIN.items():                                       # A: DRAM binary, reader-fed inputs, writer pops
        kind = "absdiff" if sop else "fpu"
        tc, dd, cls = m.tcomp(kind, op, {"in": 1})
        for n in V2.NS:
            tr = 2 * B.tau("read", 2, 0, n); tw = B.tau("write", 1, 1, n); kc = k21(b, n)
            tt = max(kc * max(tr, tw), tc); T = tt * math.ceil(N / n) * 1e-9
            e_op = B.e(f"fpu:{op}") + (B.e(f"sfpu:{sop}") if sop else 0)
            Edyn = (N * p.eps_sync + N * dd + N * EL * (e_op + B.e_pack) + 2 * N * S_TILE * p.er + N * S_TILE * p.ew) * 1e-12
            rows.append(dict(board=b, set="A", kernel=k, cores=n, T_pred_ms=T * 1e3, t_tile_ns=tt, t_comp_ns=tc, cls=cls, a60_W=B.a(n),
                             beta=B.beta, Edyn_mJ=Edyn * 1e3, limit="compute" if tc >= kc * max(tr, tw) else "read" if tr >= tw else "write"))
    for op in list(V2.SF) + ["identity"]:                                     # C: unary sharded L1, 56 x 256 tiles
        tpc = 256; n = 56; Nt = n * tpc; ELc = Nt * EL
        if op == "identity": tc, dd, cls = m.tcomp("identity", feats={"nr": 1, "in": 1}); e_o = 0.0
        else: tc, dd, cls = m.tcomp("sfpu", op, {"nr": 1, "in": 1, "ie": 1}); e_o = B.e(f"sfpu:{V2.SF[op]}")
        Ed = ELc * (B.e_unpack + e_o + B.e_pack) + Nt * p.eps_sync + Nt * dd
        rows.append(dict(board=b, set="C", kernel=op, cores=n, T_pred_ms=tc * tpc * 1e-6 + m.t_call, t_tile_ns=tc, t_comp_ns=tc, cls=cls, Edyn_mJ=Ed * 1e-9,
                         a60_W=B.a(n), beta=B.beta, limit="compute"))
    for op, k in (("add", "add"), ("subtract", "sub"), ("multiply", "mul")):  # C2: binary sharded L1, 56 x 128 tiles
        tpc = 128; n = 56; Nt = n * tpc; ELc = Nt * EL
        tc, dd, cls = m.tcomp("fpu", k, {"t8": 1, "in": 1 / 8})
        Ed = ELc * (B.e(f"fpu:{k}") + B.e_pack) + Nt * p.eps_sync + Nt * dd
        rows.append(dict(board=b, set="C2", kernel=op, cores=n, T_pred_ms=tc * tpc * 1e-6 + m.t_call, t_tile_ns=tc, t_comp_ns=tc, cls=cls, Edyn_mJ=Ed * 1e-9,
                         a60_W=B.a(n), beta=B.beta, limit="compute", note="SFPU binary path, not calibrated" if op == "multiply" else ""))
    # V: valpaper kernels (vecadd, ttnn add/mul DRAM, exp/gelu L1, matmul mcast): same as predict_val_paper_tsync, new t_comp
    S = 128
    for g in ("1x1", "4x4", "8x7"):
        gx, gy = map(int, g.split("x")); n = gx * gy; Nt = n * S
        tc, dd, cls = m.tcomp("fpu", "add", {"vec": 1})
        Ed = Nt * B.eps_sync + Nt * dd + Nt * EL * (B.e("fpu:add") + B.e_pack)
        rows.append(dict(board=b, set="V", kernel="vsh", grid=g, cores=n, T_pred_ms=tc * S * 1e-6, t_tile_ns=tc, t_comp_ns=tc, cls=cls,
                         Edyn_mJ=Ed * 1e-9, a60_W=B.a(n), beta=B.beta, limit="compute"))
    Nt = 32768
    for op in ("add", "mul"):
        grids = ("1x1", "2x2", "4x4", "6x6", "8x7") if op == "add" else ("1x1", "4x4", "8x7")
        tc, dd, cls = m.tcomp("fpu", op, {"in": 1})
        for g in grids:
            gx, gy = map(int, g.split("x")); n = gx * gy
            tr = 2 * B.tau("read", 2, 0, n); tw = B.tau("write", 1, 1, n); kc = k21(b, n)
            tt = max(kc * max(tr, tw), tc); T = tt * math.ceil(Nt / n) * 1e-9
            Ed = Nt * B.eps_sync + Nt * dd + Nt * EL * (B.e(f"fpu:{op}") + B.e_pack) + 2 * Nt * S_TILE * B.eps["r"] + Nt * S_TILE * B.eps["w"]
            rows.append(dict(board=b, set="V", kernel=f"tt{op}", grid=g, cores=n, T_pred_ms=T * 1e3, t_tile_ns=tt, t_comp_ns=tc, cls=cls,
                             Edyn_mJ=Ed * 1e-9, a60_W=B.a(n), beta=B.beta, limit="compute" if tc >= kc * max(tr, tw) else "read" if tr >= tw else "write"))
    for op, key in (("exp", "sfpu:exp"), ("gelu", "sfpu:gelu_acc")):
        n = 56; Nt = n * 256
        tc, dd, cls = m.tcomp("sfpu", op, {"nr": 1, "in": 1, "ie": 1})
        Ed = Nt * B.eps_sync + Nt * dd + Nt * EL * (B.e_unpack + B.e(key) + B.e_pack)
        rows.append(dict(board=b, set="V", kernel=f"tt{op}", grid="8x7", cores=n, T_pred_ms=tc * 256 * 1e-6 + m.t_call, t_tile_ns=tc, t_comp_ns=tc, cls=cls,
                         Edyn_mJ=Ed * 1e-9, a60_W=B.a(n), beta=B.beta, limit="compute"))
    old = pd.read_csv("predikcija_val_paper_tsync.csv").query("board == @b and kernel == 'mmc'")   # matmul: unchanged (paper model)
    for _, r in old.iterrows():
        rows.append(dict(board=b, set="V", kernel="mmc", grid=r.grid, cores=r.cores, T_pred_ms=r.T_ms, t_tile_ns=r.t_tile_ns, t_comp_ns=r.t_comp_ns,
                         cls="mm", Edyn_mJ=r.Edyn_mJ, a60_W=r.a_n_W, beta=r.beta, limit=r.limit))
    return pd.DataFrame(rows), m


def load_sum(f):
    """Runs from a server-side summary CSV (server/sazmi_intervale.py): path = rep_k/<kernel>/<grid>."""
    d = pd.read_csv(f); it = d.run.str.extract(r"iters=(\d+)")[0].astype(int); p = d.path.str.split("/")
    return pd.DataFrame(dict(kernel=p.str[1], grid=p.str[2], rep=p.str[0], cores=d.cores, T_ms=d.algo_s / it * 1e3, E_mJ=d.energy_j_vi / it * 1e3,
                             Tc=d.Tc, aiclk_min=d.aiclk_min))


def compare(b, tag="", root="../data"):
    pr = pd.read_csv(f"predikcija_provera_v3_{b}{tag}.csv"); res = []
    for name, sub, strip in (("A", "binval" if Path(f"{root}/binval/{b}").exists() else "binarni", "bin_"), ("C", "ladttnn", "lt_"),
                             ("C2", "ladttnnb", "lt_"), ("V", "valpaper", "vp_")):
        d0 = f"{root}/{sub}/{b}"; fs = f"{root}/{sub}_{b}_sazetak.csv"
        if Path(fs).exists(): m = load_sum(fs)
        elif Path(d0).exists(): m = V2.load(d0)
        else: print(f"{name}: no data in {d0}"); continue
        if m.empty: print(f"{name}: no data in {d0}"); continue
        m["kernel"] = m.kernel.str.replace(f"^{strip}", "", regex=True)
        g = m.groupby(["kernel", "grid", "cores"]).agg(T_meas_ms=("T_ms", "median"), E_meas_mJ=("E_mJ", "median"), Tc=("Tc", "median"),
                                                       reps=("T_ms", "size")).reset_index()
        q = pr[pr.set == name]
        on = ["kernel", "cores"] if name == "A" else (["kernel", "grid"] if name == "V" else ["kernel"])
        q = q.drop(columns=[c for c in ("cores", "grid") if c not in on and c in q])
        d = g.merge(q, on=on, how="inner")
        fl = d.a60_W + d.beta * (d.Tc - 60)
        d["E_pred_mJ"] = fl * d.T_pred_ms + d.Edyn_mJ
        d["E_predTm_mJ"] = fl * d.T_meas_ms + d.Edyn_mJ
        d["errT"] = (d.T_pred_ms / d.T_meas_ms - 1) * 100
        d["errE"] = (d.E_pred_mJ / d.E_meas_mJ - 1) * 100
        d["errE_Tm"] = (d.E_predTm_mJ / d.E_meas_mJ - 1) * 100
        res.append(d)
    if not res: print(f"{b}: no measurements"); return None
    d = pd.concat(res, ignore_index=True)
    cols = ["board", "set", "kernel", "grid", "cores", "reps", "cls", "limit", "t_comp_ns", "T_pred_ms", "T_meas_ms", "errT", "E_pred_mJ", "E_meas_mJ",
            "errE", "errE_Tm", "Tc", "note"]
    d = d[[c for c in cols if c in d]]
    d.round(4).to_csv(f"provera_v3_{b}{tag}.csv", index=False)
    return d


if __name__ == "__main__":
    mode, b = sys.argv[1], sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else ""
    if mode == "predict":
        df, m = predict_rows(b)
        f = f"predikcija_provera_v3_{b}{tag}.csv"; df.round(6).to_csv(f, index=False, lineterminator="\n")
        h = hashlib.sha256(open(f, "rb").read()).hexdigest(); hs = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
        ht = hashlib.sha256(open(f"sync_tabela_{b}.csv", "rb").read()).hexdigest()
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        open(f"PREDIKCIJA_PROVERA_V3_{b}{tag}_sha256.txt", "w").write(f"{stamp}\n{f} sha256 {h}\nprovera_v3.py sha256 {hs}\nsync_tabela_{b}.csv sha256 {ht}\n")
        print("s0:", {k: round(v, 1) for k, v in m.s0.items()}, " t_copy", m.t_copy, " t_call_ms", round(m.t_call, 5), m.t_call_det)
        print("locked", f, stamp, h)
    else:
        d = compare(b, tag, sys.argv[4] if len(sys.argv) > 4 else "../data")
        if d is not None:
            pd.set_option("display.width", 250)
            for s, x in d.groupby("set", sort=False):
                xx = x[x.get("note", "").fillna("") == ""] if "note" in x else x
                line = [f"{b}{tag} {s:3s} {len(xx):3d} pts"]
                for c, nm in (("errT", "time"), ("errE", "energy"), ("errE_Tm", "E @ meas. T")):
                    v = xx[c].dropna()
                    if len(v): line.append(f"{nm}: {v.min():+5.1f} .. {v.max():+5.1f} % (|med| {v.abs().median():.1f})")
                print(" | ".join(line))
            print(d[(d.errT.abs() > 10) | (d.errE.abs() > 10)][["set", "kernel", "grid", "cls", "errT", "errE", "errE_Tm"]].round(1).to_string(index=False))
