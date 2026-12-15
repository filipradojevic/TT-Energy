#!/usr/bin/env python3
"""LOCKED PREDICTION for the model validation of paper_v3 (Section 3 equations, Section 5 parameters), n300 and p100a.

Nothing is fitted here: every parameter is read from the measurement tables that produce the paper's figures and tables
(Tables 4-6, Figs. 3-6), and the kernel execution time T and energy E of each run are computed with the paper equations:
  T = t_tile * ceil(N / n)                                                         (Eq. 5)
  t_tile = max{ k_copy * max(t_read, t_write), t_comp }                           (Eq. 6; k_copy = 1 if only one side uses DRAM)
  t_read = sum_p N_p tau_p,  t_write likewise                                      (Eqs. 7-8)
  tau_mc(k) = tau_mc,data(k) + t_sig(k) / N_blk                                    (Eq. 9)
  t_comp = (N_sync / N) t_sync + max{t_unpack, t_math, t_pack}                    (Eq. 11)
  E = pi0 T + N_sync eps_sync + sum_s W_s eps_comp,s + sum_p Q_p eps_p            (Eqs. 2-4, 12-18)
  pi0 = a(n) + beta (T_chip - 60 C)                                               (Eq. 4; T_chip = measured chip temperature)
The static energy needs the measured T_chip (an operating condition, not a result); E is therefore stored as
E = Estat60 + beta * (T_chip - 60) * T + Edyn and evaluated with the measured T_chip in uporedi_val_paper.py.

Kernels (none of them was used to extract any parameter):
  vsh     tt-metal vecadd_sharding, a + b on height-sharded L1, compute only. Per tile: acquire, add_tiles, commit, wait,
          pack, release (N_sync = 1 per tile). One launch = S = 128 tiles per core.
  ttadd   ttnn binary_ng add, DRAM interleaved [1,1,4096,8192] (32768 tiles), device code unchanged (ex3 harness):
          reader NoC0 reads the A and B tile then one barrier (N_r = 2, B_r = 2), writer NoC1 one tile + barrier
          (N_w = 1, B_w = 1); compute: one sync, add_tiles, pack per tile.
  ttmul   same as ttadd with multiply.
  ttexp / ttgelu   ttnn unary exp / exact gelu on height-sharded L1, 56 cores (8x7), 256 tiles per core, TRACE replay;
          per tile: acquire, copy_tile (unpack), SFPU op, commit, wait, pack, release; no transfers (n_u = 1).
  mmc     tt-metal matmul_multicore_reuse_mcast, HiFi4, Kt = 24, in0_block_w = 2 (nb = 12 K blocks), subblocks of
          sh x sw tiles. Left column reads A blocks (pM*2 tiles, one barrier) and multicasts them along the row to C-1
          cores; top row reads B blocks (pN*2 tiles) and multicasts down the column to R-1 cores; the corner core does
          both and is the busiest reader (reader NoC0, writer NoC1). Partials are packed after every K block and
          reloaded with copy_tile in the next one (an unpack and a copy op on the math processor, so t_math =
          Kt t_inner + (nb - 1) t_op,copy). Output written once per tile (B_w = subblock tiles).
Usage: predict_val_paper.py   -> predikcija_val_paper.csv + PREDIKCIJA_VAL_PAPER_sha256.txt (lock)"""
import csv, datetime, hashlib, json, math, sys
import numpy as np, pandas as pd

BOARDS = ("n300", "p100a")
S_TILE, EL = 2048, 1024
EPS_P = {"n300": dict(r=46.6, w=50.0, c2c=13.7, mc=8.87), "p100a": dict(r=26.2, w=23.4, c2c=4.67, mc=3.41)}   # pJ/B, Table 6 (r30, 30 s intervals)
sys.path.insert(0, "../faza10_novi/predikcija")
from bmm_params import grid as mm_grid

class Board:
    def __init__(s, b):
        s.b = b
        pod = pd.read_csv(f"pod_final_{b}.csv").query("d == 'opf_base_k32'").sort_values("n")
        s.a_n, s.a_v = pod.n.values, pod.a60.values
        s.beta = json.load(open(f"pod_final_beta_{b}.json"))["beta_W_per_C"]
        L = pd.read_csv(f"lad_tabela_{b}.csv")
        L16 = L.query("n == 16").set_index("const")
        s.t_sync = float(L16.loc["pack", "t_ns"])  # exposed: CP step minus max(t_unpack, t_pack), set below
        s.eps_sync = float(L.query("n == 56").set_index("const").loc["step", "value"])          # pJ per event (56 cores)
        s.e_unpack, s.e_pack = float(L16.loc["unpack", "value"]), float(L16.loc["pack", "value"])
        s.e = lambda k: float(L16.loc[k, "value"])
        O = pd.read_csv(f"opcal_tabela_{b}.csv"); O = O[(O.cores == 16)]
        s.t_unpack = float(O[O.op == "unpack"].t_op_ns_med.iloc[0]); s.t_pack = float(O[O.op == "pack"].t_op_ns_med.iloc[0]); s.t_sync -= max(s.t_unpack, s.t_pack)
        V = pd.read_csv(f"valops_tabela_{b}.csv").set_index("key").t_A16
        G = pd.read_csv(f"gelu2_tabela_{b}.csv").set_index("key").t_A16
        s.t_op = dict(add=float(V["opf_add"]), mul=float(V["opf_mul"]), exp=float(V["opf_exp"]), gelu=float(G["opf_geluacc"]),
                      inner_hifi4=float(V["opf_matmulHiFi4"]), copy=float(G["opf_copy"]))
        s.D = pd.read_csv(f"dmcal_tabela_{b}.csv")
        g = pd.read_csv(f"gap_tabela_{b}.csv"); mc = g[(g.plan == "gapmc") & (g.rows == 7)].set_index(["k", "BLK"]).t_tile_ns
        s.ks = [1, 2, 4, 7]
        s.mc_data = [(64 * mc[(k, 64)] - mc[(k, 1)]) / 63 for k in s.ks]
        s.t_sig = [64 * (mc[(k, 1)] - mc[(k, 64)]) / 63 for k in s.ks]
        s.eps = EPS_P[b]
    def a(s, n): return float(np.interp(n, s.a_n, s.a_v))
    def tau(s, mode, B, noc, n):
        """tau_r / tau_w [ns/tile] at B requests per barrier, NoC, n cores: linear in n, log-linear in B between table points."""
        cb, cn = ("R", "nocr") if mode == "read" else ("W", "nocw")
        d = s.D[(s.D["mode"] == mode) & (s.D[cn] == noc)]
        Bs = sorted(d[cb].unique()); B = min(max(B, Bs[0]), Bs[-1])
        def at(Bv):
            q = d[d[cb] == Bv].sort_values("n"); return float(np.interp(n, q.n.values, q.tau_ns.values))
        if B in Bs: return at(B)
        lo = max(x for x in Bs if x < B); hi = min(x for x in Bs if x > B)
        f = (math.log(B) - math.log(lo)) / (math.log(hi) - math.log(lo)); return at(lo) * (1 - f) + at(hi) * f
    def kcopy(s, n, nr=0, nw=1):
        d = s.D; pts = {}
        for _, q in d[(d["mode"] == "copy") & (d.nocr == nr) & (d.nocw == nw)].iterrows():
            r = d[(d["mode"] == "read") & (d.R == q.R) & (d.nocr == nr) & (d.n == q.n)]; w = d[(d["mode"] == "write") & (d.W == q.W) & (d.nocw == nw) & (d.n == q.n)]
            if len(r) and len(w): pts.setdefault(int(q.n), []).append(q.tau_ns / max(r.tau_ns.iloc[0], w.tau_ns.iloc[0]))
        ns = sorted(pts); return float(np.interp(n, ns, [np.median(pts[x]) for x in ns]))
    def tau_mc(s, k, nblk):
        return float(np.interp(k, s.ks, s.mc_data)) + float(np.interp(k, s.ks, s.t_sig)) / nblk

rows = []
def out(B, kernel, cfg, grid, n, N, t_read, t_write, t_comp, kc, Nsync, Ecomp, Q):
    """N: output tiles per launch; t_*: ns per output tile on the busiest core; Ecomp pJ; Q: bytes per path per launch."""
    t_tile = max(kc * max(t_read, t_write), t_comp)
    T = t_tile * math.ceil(N / n) * 1e-9
    lim = "compute" if t_comp >= kc * max(t_read, t_write) else ("read" if t_read >= t_write else "write")
    Esync = Nsync * B.eps_sync; Emove = sum(Q[p] * B.eps[p] for p in Q)
    Edyn = (Esync + Ecomp + Emove) * 1e-12
    Estat60 = B.a(n) * T
    rows.append(dict(board=B.b, kernel=kernel, cfg=cfg, grid=grid, cores=n, N_tiles=N,
                     t_read_ns=round(t_read, 2), t_write_ns=round(t_write, 2), t_comp_ns=round(t_comp, 2), k_copy=round(kc, 3),
                     t_tile_ns=round(t_tile, 2), limit=lim, T_ms=round(T * 1e3, 6), a_n_W=round(B.a(n), 4), beta=round(B.beta, 4),
                     Estat60_mJ=round(Estat60 * 1e3, 6), Esync_mJ=round(Esync * 1e-9, 6), Ecomp_mJ=round(Ecomp * 1e-9, 6),
                     Emove_mJ=round(Emove * 1e-9, 6), Edyn_mJ=round(Edyn * 1e3, 6), E60_mJ=round((Estat60 + Edyn) * 1e3, 6)))

for b in BOARDS:
    B = Board(b)
    # ---------------- vsh: compute only, S tiles per core per launch
    S = 128
    for g in ("1x1", "4x4", "8x7"):
        gx, gy = map(int, g.split("x")); n = gx * gy; N = n * S
        tc = B.t_sync + max(B.t_unpack, B.t_op["add"], B.t_pack)
        out(B, "vsh", f"S={S}", g, n, N, 0, 0, tc, 1.0, N, N * EL * (B.e("fpu:add") + B.e_pack), {})
    # ---------------- ttnn binary add / mul, DRAM -> DRAM, 32768 tiles
    N = 32768
    for op in ("add", "mul"):
        grids = ("1x1", "2x2", "4x4", "6x6", "8x7") if op == "add" else ("1x1", "4x4", "8x7")
        for g in grids:
            gx, gy = map(int, g.split("x")); n = gx * gy
            tr = 2 * B.tau("read", 2, 0, n); tw = 1 * B.tau("write", 1, 1, n)
            tc = B.t_sync + max(B.t_unpack, B.t_op[op], B.t_pack)
            out(B, f"tt{op}", "DRAM 32768 tiles", g, n, N, tr, tw, tc, B.kcopy(n), N, N * EL * (B.e(f"fpu:{op}") + B.e_pack),
                {"r": 2 * N * S_TILE, "w": N * S_TILE})
    # ---------------- ttnn unary SFPU on sharded L1, 56 cores x 256 tiles
    for op, key in (("exp", "sfpu:exp"), ("gelu", "sfpu:gelu_acc")):
        n = 56; N = n * 256
        tc = B.t_sync + max(B.t_unpack, B.t_op[op], B.t_pack)
        out(B, f"tt{op}", "L1 sharded 256 tiles/core", "8x7", n, N, 0, 0, tc, 1.0, N, N * EL * (B.e_unpack + B.e(key) + B.e_pack), {})
    # ---------------- mmc: multicast matmul, HiFi4, Kt = 24
    Kt, w = 24, 2; nb = Kt // w
    for (Mt, Nt), g in (((56, 76), "4x4"), ((84, 114), "6x6"), ((112, 96), "8x7")):
        gd = mm_grid(Mt, Nt); pM, pN, sh, sw, R, C = gd["pM"], gd["pN"], gd["sh"], gd["sw"], gd["rows"], gd["cols"]; n = R * C
        N = Mt * Nt; per = pM * pN; sub = sh * sw
        k0, k1 = C - 1, R - 1                                       # receivers of an A block (row) / B block (column)
        bA, bB = pM * w, pN * w                                     # tiles per block (N_blk) and per read barrier (B_r)
        # corner core, per output tile: reads nb*(bA+bB)/per tiles from DRAM (NoC0) and multicasts them
        t_read = nb * (bA * B.tau("read", bA, 0, n) + bB * B.tau("read", bB, 0, n) + bA * B.tau_mc(k0, bA) + bB * B.tau_mc(k1, bB)) / per
        t_write = B.tau("write", sub, 1, n)                         # one write per output tile, a barrier per subblock
        Nsync_tile = nb / sub                                       # one acquire per subblock per K block
        t_comp = Nsync_tile * B.t_sync + max((nb - 1) * B.t_unpack, Kt * B.t_op["inner_hifi4"] + (nb - 1) * B.t_op["copy"], nb * B.t_pack)
        Nsync = N * Nsync_tile
        Ecomp = N * EL * (Kt * 32 * B.e("mac:HiFi4") + nb * B.e_pack + (nb - 1) * B.e_unpack)
        Q = {"r": (Mt * Kt + Kt * Nt) * S_TILE, "mc": (Mt * Kt * k0 + Kt * Nt * k1) * S_TILE, "w": N * S_TILE}
        out(B, "mmc", f"M={Mt*32} N={Nt*32} K={Kt*32} pM={pM} pN={pN} sub={sh}x{sw}", g, n, N, t_read, t_write, t_comp, B.kcopy(n), Nsync, Ecomp, Q)

if __name__ == "__main__":
    f = "predikcija_val_paper_tsync.csv"
    with open(f, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); wr.writeheader(); wr.writerows(rows)
    h = hashlib.sha256(open(f, "rb").read()).hexdigest()
    hs = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    open("/dev/null", "w").write(f"{stamp}\n{f} sha256 {h}\npredict_val_paper.py sha256 {hs}\n")
    for r in rows:
        print(f'{r["board"]:6s} {r["kernel"]:6s} {r["grid"]:4s} n={r["cores"]:2d}  t_tile={r["t_tile_ns"]:8.1f} ns ({r["limit"]:7s})  '
              f'T={r["T_ms"]:9.4f} ms  E60={r["E60_mJ"]:9.4f} mJ  [stat {r["Estat60_mJ"]:.3f} sync {r["Esync_mJ"]:.3f} comp {r["Ecomp_mJ"]:.3f} move {r["Emove_mJ"]:.3f}]')
    print("locked", stamp, h)
