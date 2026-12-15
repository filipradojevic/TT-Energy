#!/usr/bin/env python3
"""Model v4 (3 Dec 2026): compute step of a kernel = the SAME step measured in the SHL micro-benchmarks (vsh harness, server/shl).

Why v4: the v3 constants (stage times + exposed sync s_b,0) come from the kernel ladder, which runs math-bound steps 10-15 %
slower than the real kernels (ttk test: TT-NN eltwise_sfpu code verbatim inside the ladder ran at ladder speed; the vsh harness
runs at real-kernel speed). v4 keeps the paper's structure (t_tile = max{k_copy max(t_r, t_w), t_comp}, E = pi0 T + E_dyn)
and replaces only t_comp and the compute part of E_dyn by SHL step costs, composed per kernel from the TT-NN source:

  unary SFPU (eltwise_sfpu, init every tile)  t = t(u_cp) + t_sfpu(op),  t_sfpu = [t(u_op_k4) - t(u_op_k1)] / 3   (op + its init)
  identity (eltwise_identity)                 t = t(u_cp)
  typecast (eltwise_typecast)                 t = t(u_typecast_n1)
  add / sub sharded (binary_ng, 8 per cycle)  t = t(b_op_t8)
  add / sub DRAM (binary_ng, 1 per cycle)     t = t(b_op_t1)
  multiply (binary_ng SFPU path)              t = t(m_mul_tT), T = tiles per cycle of the TT-NN factory (MUL_T below)
  vecadd_sharding (vsh)                       t = t(b_add_t1)   (identical step; consistency check, not a prediction)
  + w_in * delta_in   input wait on data that is already there (the SHL steps pop without waiting); delta_in = iwp - pp of
                      the sync ladder (difference of two ladder variants), w_in = events per tile.  USE_IN switches it.
Energy: E_dyn = N_t * (e_step + w_in dd_in) + DRAM terms of the paper (2 reads + 1 write per tile for DRAM binary kernels);
e_step from the same SHL runs, pi0 = a60(n) + beta (T_chip - 60) of the SAME card (opf_base_k32 floor runs).
All SHL values are 4x4 (16 cores) medians; 8x7 rows of SHL are reported as a check of the core-count dependence.
mmc (matmul multicast) is left out: at 56 cores the card hits its current limit (regulator), which this model does not cover.

Usage: provera_v4.py predict <board> <floor_summary.csv> [tag]   -> predikcija_provera_v4_<board><tag>.csv + sha256 lock
       provera_v4.py compare <board> <floor_summary.csv> [tag] [dataroot]"""
import datetime, hashlib, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
import provera_v2 as V2
import provera_v3 as V3

USE_IN = False     # decided 3 Dec 03:30 before any SHL data: delta_in is -5..+2 ns and dd changes sign (ladder noise), see STATUS
# binary_ng SFPU multiply: 2 tiles per cycle when all tensors are sharded, else 1 (binary_ng_program_factory.cpp:1072, server)
S_TILE, EL = 2048, 1024
SF_C = ["abs", "exp", "gelu", "gelu_approx", "log", "reciprocal", "relu", "sigmoid", "silu", "sqrt", "square", "tanh"]


def floor_a60(b, ff):
    beta = json.load(open(f"pod_final_beta_{b}.json"))["beta_W_per_C"]
    f = pd.read_csv(ff); f = f[f.path.str.contains("opf_base_k32")]
    f["a60"] = f.avg_power_vi_w - beta * (f.Tc - 60); fl = f.groupby("cores").a60.median()
    return (lambda n: float(np.interp(n, fl.index.values, fl.values))), beta, fl


RS_LIB = True


def rs_step(b, op, a60, beta, root="../data"):
    """(t ns, e pJ) per tile of a TT-NN op from its sharded-L1 R-sweep at 8x7, R in {1, 2, 4}."""
    d = pd.concat([pd.read_csv(f) for f in (f"{root}/ttrs_{b}_sazetak.csv", f"{root}/ttrs2_{b}_sazetak.csv", f"{root}/pv4/ttrs_{b}_sazetak.csv") if Path(f).exists()])
    d = d[d.path.str.contains(f"/rs_{op}_r")].copy()
    d["R"] = d.path.str.extract(r"_r(\d+)/")[0].astype(int); d = d[d.R <= 4]
    d["iters"] = d.run.str.extract(r"iters=(\d+)")[0].astype(float); d["T_it"] = d.algo_s / d.iters
    d["Ed_it"] = (d.avg_power_vi_w - [a60(n) + beta * (tc - 60) for n, tc in zip(d.cores, d.Tc)]) * d.T_it / d.cores
    g = d.groupby("R")[["T_it", "Ed_it"]].median(); x = 32.0 * g.index.values
    if len(g) < 2: raise ValueError(f"R-sweep of {op} missing")
    return float(np.polyfit(x, g.T_it.values, 1)[0] * 1e9), float(np.polyfit(x, g.Ed_it.values, 1)[0] * 1e12)


class M4:
    def __init__(s, b, ff):
        s.b = b; s.m3 = V3.M(b); s.B = s.m3.B
        s.a60, s.beta, s.fl = floor_a60(b, ff)
        t = pd.read_csv(f"shl_tabela_{b}.csv")
        q = t[t.grid == "4x4"].set_index("variant"); s.t, s.e = q.t.to_dict(), q.e.to_dict()
        o = pd.read_csv(f"shl_ops_{b}.csv").set_index("op"); s.ts, s.es = o.t_sfpu.to_dict(), o.e_sfpu.to_dict()
        s.t56 = t[t.grid == "8x7"].set_index("variant").t.to_dict()
        # library kernels (ckl::copy, ckl::unary<Typecast>): per-tile step from the TT-NN call itself, R = 1, 2, 4 (32 R tiles per core,
        # 8x7), slope of T_it and of (P - pi0) T_it / n over tiles per core (decided 3 Dec, 13:45 CET: the vsh harness runs these
        # handshake-bound kernels 6-11 % slow although the per-tile machine code is identical; R = 8 is the validation point, not used)
        s.rs = {k: rs_step(b, k, s.a60, s.beta) for k in ("identity", "typecast_u16")} if RS_LIB else {}
        # delta_in: input wait (data already there) per event, from the sync ladder, class = calibration op of v3
        # (sfpu: calibration op relu, sfpu_long: exp - the v3 rule "nearest calibration op in t_sfpu")
        s.din, s.ein = {}, {}
        for cls, base, t_sf in (("pack", "pack", None), ("fpu", "fpu", None), ("sfpu", "sfpu", 100.0), ("sfpu_long", "sfpu", 600.0)):
            s.din[cls], s.ein[cls] = s.m3.delta(base, {"in": 1}, t_sf)

    def step(s, kind, op=None):
        """Returns (t ns, e pJ per tile, w_in, class, source)."""
        if kind == "identity" and "identity" in s.rs: return (*s.rs["identity"], 1.0, "pack", "TT-NN R-sweep")
        if kind == "typecast" and "typecast_u16" in s.rs: return (*s.rs["typecast_u16"], 1.0, "sfpu", "TT-NN R-sweep")
        if kind == "identity": return s.t["u_idckl"], s.e["u_idckl"], 1.0, "pack", "u_idckl"   # server eltwise_identity = ckl::copy
        if kind == "sfpu":
            cls = "sfpu" if s.t[f"u_{op}_k1"] < 400 else "sfpu_long"
            # op cost = k1 step minus the identity step (decided 3 Dec 11:20, before p100a data: the k4-k1 slope overestimates
            # a single op per tile because back-to-back ops on one DST do not overlap with unpack/pack of neighbouring tiles)
            d_op, e_op = s.t[f"u_{op}_k1"] - s.t["u_cp"], s.e[f"u_{op}_k1"] - s.e["u_cp"]
            return s.t["u_cp"] + d_op, s.e["u_cp"] + e_op, 1.0, cls, f"u_cp + delta({op})"
        if kind == "typecast": return s.t["u_tcckl"], s.e["u_tcckl"], 1.0, "sfpu", "u_tcckl"     # server eltwise_typecast = ckl::unary<Typecast>
        if kind == "fpu8": return s.t[f"b_{op}_t8"], s.e[f"b_{op}_t8"], 1 / 8, "fpu", f"b_{op}_t8"
        if kind == "fpu1": return s.t[f"b_{op}_t1"], s.e[f"b_{op}_t1"], 1.0, "fpu", f"b_{op}_t1"
        if kind == "mul": return s.t["m_mul_t1"], s.e["m_mul_t1"], 1.0, "sfpu", "m_mul_t1"            # interleaved (DRAM): 1 tile per cycle
        if kind == "mul2": return s.t["m_mul_t2"], s.e["m_mul_t2"], 0.5, "sfpu", "m_mul_t2"           # sharded: 2 tiles per cycle
        if kind == "vsh": return s.t["b_add_t1"], s.e["b_add_t1"], 0.0, "fpu", "b_add_t1"
        raise ValueError(kind)

    def tcomp(s, kind, op=None):
        t, e, w, cls, src = s.step(kind, op)
        if USE_IN: t, e = t + w * s.din[cls], e + w * s.ein[cls]
        return t, e, src


def predict_rows(b, ff):
    m = M4(b, ff); B = m.B; rows = []; t_call = m.m3.t_call
    def row(**k):
        n = k["cores"]; k.update(board=b, a60_W=m.a60(n), beta=m.beta); rows.append(k)
    def dram(kind, op, n, Nt):
        tc, e, src = m.tcomp(kind, op)
        tr = 2 * B.tau("read", 2, 0, n); tw = B.tau("write", 1, 1, n); kc = V3.k21(b, n)
        tt = max(kc * max(tr, tw), tc); T = tt * math.ceil(Nt / n) * 1e-9
        Ed = (Nt * e + 2 * Nt * S_TILE * B.eps["r"] + Nt * S_TILE * B.eps["w"]) * 1e-12
        lim = "compute" if tc >= kc * max(tr, tw) else "read" if tr >= tw else "write"
        return dict(T_pred_ms=T * 1e3, t_tile_ns=tt, t_comp_ns=tc, Edyn_mJ=Ed * 1e3, limit=lim, src=src)
    for k, (op, sop) in V2.BIN.items():                                          # A: DRAM binary
        if sop: continue                                                          # absdiff: composite op, not in SHL
        kind, o = ("fpu1", op)        # set A runs on our ex3 host with the binary_ng FPU kernel (BINARY_OP_TYPE ELW<op>), 1 tile per cycle
        for n in V2.NS:
            row(set="A", kernel=k, cores=n, **dram(kind, o, n, 32768))
    for op in SF_C + ["identity", "typecast_u16"]:                               # C: unary sharded L1, 56 x 256 tiles
        tpc, n = 256, 56
        kind = "identity" if op == "identity" else "typecast" if op.startswith("typecast") else "sfpu"
        tc, e, src = m.tcomp(kind, op)
        row(set="C", kernel=op, cores=n, T_pred_ms=tc * tpc * 1e-6 + t_call, t_tile_ns=tc, t_comp_ns=tc, Edyn_mJ=n * tpc * e * 1e-9,
            limit="compute", src=src)
    for op, k in (("add", "add"), ("subtract", "sub"), ("multiply", "mul")):    # C2: binary sharded L1, 56 x 128 tiles
        tpc, n = 128, 56
        tc, e, src = m.tcomp("mul2", None) if k == "mul" else m.tcomp("fpu8", k)
        row(set="C2", kernel=op, cores=n, T_pred_ms=tc * tpc * 1e-6 + t_call, t_tile_ns=tc, t_comp_ns=tc, Edyn_mJ=n * tpc * e * 1e-9,
            limit="compute", src=src)
    for g in ("1x1", "4x4", "8x7"):                                              # V: vecadd_sharding
        gx, gy = map(int, g.split("x")); n = gx * gy; S = 128
        tc, e, src = m.tcomp("vsh")
        row(set="V", kernel="vsh", grid=g, cores=n, T_pred_ms=tc * S * 1e-6, t_tile_ns=tc, t_comp_ns=tc, Edyn_mJ=n * S * e * 1e-9,
            limit="compute", src=src, note="same step as SHL b_add_t1 (consistency check)")
    for op in ("add", "mul"):                                                    # V: ttnn add/mul DRAM
        grids = ("1x1", "2x2", "4x4", "6x6", "8x7") if op == "add" else ("1x1", "4x4", "8x7")
        for g in grids:
            gx, gy = map(int, g.split("x")); n = gx * gy
            row(set="V", kernel=f"tt{op}", grid=g, cores=n, **dram("fpu1", op, n, 32768))   # ex3 host: binary_ng FPU kernel (ELWADD/ELWMUL)
    for op in ("exp", "gelu"):                                                   # V: ttnn exp/gelu L1 sharded
        n, tpc = 56, 256; tc, e, src = m.tcomp("sfpu", op)
        row(set="V", kernel=f"tt{op}", grid="8x7", cores=n, T_pred_ms=tc * tpc * 1e-6 + t_call, t_tile_ns=tc, t_comp_ns=tc,
            Edyn_mJ=n * tpc * e * 1e-9, limit="compute", src=src)
    d = pd.DataFrame(rows)
    d["cls"] = "v4"
    return d, m


def compare(b, ff, tag="", root="../data"):
    pr = pd.read_csv(f"predikcija_provera_v4_{b}{tag}.csv"); res = []
    a60, beta, _ = floor_a60(b, ff)
    for name, sub, strip in (("A", "binval", "bin_"), ("C", "ladttnn", "lt_"), ("C2", "ladttnnb", "lt_"), ("V", "valpaper", "vp_")):
        fs = f"{root}/{sub}_{b}_sazetak.csv"
        if not Path(fs).exists(): print(f"{name}: no summary {fs}"); continue
        mm = V3.load_sum(fs); mm["kernel"] = mm.kernel.str.replace(f"^{strip}", "", regex=True)
        g = mm.groupby(["kernel", "grid", "cores"]).agg(T_meas_ms=("T_ms", "median"), E_meas_mJ=("E_mJ", "median"), Tc=("Tc", "median"),
                                                        T_min=("T_ms", "min"), T_max=("T_ms", "max"), reps=("T_ms", "size"),
                                                        aiclk=("aiclk_min", "min")).reset_index()
        q = pr[pr.set == name]
        on = ["kernel", "cores"] if name == "A" else (["kernel", "grid"] if name == "V" else ["kernel"])
        q = q.drop(columns=[c for c in ("cores", "grid") if c not in on and c in q])
        d = g.merge(q, on=on, how="inner")
        pi0 = d.a60_W + d.beta * (d.Tc - 60)
        d["E_pred_mJ"] = pi0 * d.T_pred_ms + d.Edyn_mJ
        d["errT"] = (d.T_pred_ms / d.T_meas_ms - 1) * 100
        d["errE"] = (d.E_pred_mJ / d.E_meas_mJ - 1) * 100
        d["errE_Tm"] = ((pi0 * d.T_meas_ms + d.Edyn_mJ) / d.E_meas_mJ - 1) * 100
        d["spread_T"] = (d.T_max - d.T_min) / d.T_meas_ms * 100
        res.append(d)
    if not res: return None
    d = pd.concat(res, ignore_index=True)
    cols = ["board", "set", "kernel", "grid", "cores", "reps", "src", "limit", "t_comp_ns", "T_pred_ms", "T_meas_ms", "spread_T", "errT",
            "E_pred_mJ", "E_meas_mJ", "errE", "errE_Tm", "Tc", "aiclk", "note"]
    d = d[[c for c in cols if c in d]]
    d.round(4).to_csv(f"provera_v4_{b}{tag}.csv", index=False)
    return d


if __name__ == "__main__":
    mode, b, ff = sys.argv[1], sys.argv[2], sys.argv[3]; tag = sys.argv[4] if len(sys.argv) > 4 else ""
    if mode == "predict":
        df, m = predict_rows(b, ff)
        f = f"predikcija_provera_v4_{b}{tag}.csv"; df.round(6).to_csv(f, index=False, lineterminator="\n")
        sha = lambda x: hashlib.sha256(open(x, "rb").read()).hexdigest()
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        open(f"PREDIKCIJA_PROVERA_V4_{b}{tag}_sha256.txt", "w").write(
            f"{stamp}\n{f} sha256 {sha(f)}\nprovera_v4.py sha256 {sha(__file__)}\nshl_tabela_{b}.csv sha256 {sha(f'shl_tabela_{b}.csv')}\n"
            f"shl_ops_{b}.csv sha256 {sha(f'shl_ops_{b}.csv')}\nUSE_IN={USE_IN}\n")
        print("floor a60:", m.fl.round(2).to_dict(), " delta_in:", {k: round(v, 1) for k, v in m.din.items()}, " t_call", round(m.m3.t_call, 5))
        print(df[["set", "kernel", "grid", "cores", "t_comp_ns", "T_pred_ms", "src"]].round(3).to_string(index=False))
        print("locked", f, stamp)
    else:
        d = compare(b, ff, tag, sys.argv[5] if len(sys.argv) > 5 else "../data")
        if d is not None:
            pd.set_option("display.width", 250)
            for s, x in d.groupby("set", sort=False):
                line = [f"{b}{tag} {s:3s} {len(x):3d} pts"]
                for c, nm in (("errT", "time"), ("errE", "energy"), ("errE_Tm", "E @ meas. T")):
                    v = x[c].dropna()
                    if len(v): line.append(f"{nm}: {v.min():+5.1f} .. {v.max():+5.1f} % (|med| {v.abs().median():.1f})")
                print(" | ".join(line))
            print(d[["set", "kernel", "grid", "src", "errT", "errE", "errE_Tm", "spread_T"]].round(1).to_string(index=False))
